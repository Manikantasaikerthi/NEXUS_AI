"""Background laptop trigger listener: (2-clap + wake keyword) -> side popup session.

Initial standby:
- Opens the side popup ONLY when the user claps twice AND says a configured
  wake keyword (when both are enabled), verified against the owner voice if enabled.

Active popup session:
- Greets "Hello sir." and stays in a continuous command loop so the user can
  keep issuing work (e.g., "Nexus, open WhatsApp", "Nexus, check system status")
  until they say "stop listening" / "goodbye" or two silent timeouts occur.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd

from nexus_voice.account_settings import AccountSettingsStore
from nexus_voice.clap_detector import detect_double_clap
from nexus_voice.speaker_verification import SpeakerVerifier
from nexus_voice.vad import compute_rms, record_utterance_vad

_NEXUS_PREFIX_RE = re.compile(
    r"^\s*(?:hey\s+)?(?:nexus|nexis|nexas|next\s+us|xs)[\s,.:;-]+",
    re.IGNORECASE,
)
_NEXUS_WORD_RE = re.compile(r"\b(?:nexus|nexis|nexas|next\s+us|xs)\b", re.IGNORECASE)
_SLEEP_PHRASES = ("goodbye", "go to sleep", "stop listening", "close nexus")


def has_nexus_address(text: str) -> bool:
    """Return True only when the user explicitly addresses 'nexus'."""
    return bool(_NEXUS_WORD_RE.search(text))


def strip_nexus_prefix(text: str) -> str:
    """Strip leading 'Nexus, ...' or 'Hey Nexus, ...' address from a command."""
    return _NEXUS_PREFIX_RE.sub("", text).strip()


def _bring_nexus_window_to_front() -> None:
    """Force any window titled 'NEXUS Studio' to the foreground on Windows."""
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        matched_hwnd = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
        def _enum_cb(hwnd, _lparam):
            if user32.IsWindowVisible(hwnd):
                buf = ctypes.create_unicode_buffer(256)
                user32.GetWindowTextW(hwnd, buf, 256)
                if "NEXUS Studio" in buf.value:
                    matched_hwnd.append(hwnd)
            return True

        user32.EnumWindows(_enum_cb, 0)
        if not matched_hwnd:
            return

        hwnd = matched_hwnd[0]
        fg_hwnd = user32.GetForegroundWindow()
        fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None)
        cur_tid = kernel32.GetCurrentThreadId()
        if fg_tid != cur_tid:
            user32.AttachThreadInput(cur_tid, fg_tid, True)
        user32.ShowWindow(hwnd, 9)
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
        if fg_tid != cur_tid:
            user32.AttachThreadInput(cur_tid, fg_tid, False)
    except Exception:
        pass


def _open_side_popup(url: str) -> None:
    """Open NEXUS Studio as a right-side app popup and bring it to front."""
    popup_url = f"{url.rstrip('/')}/?popup=1"
    profile_dir = str(Path("voice_profiles/popup_browser").resolve())
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    launched = False
    for exe in candidates:
        resolved = exe if Path(exe).exists() else shutil.which(exe)
        if resolved:
            subprocess.Popen(
                [
                    resolved,
                    f"--app={popup_url}",
                    f"--user-data-dir={profile_dir}",
                    "--no-first-run",
                    "--window-size=440,780",
                    "--window-position=1060,30",
                ],
                shell=False,
            )
            launched = True
            print(f"[POPUP] opened {resolved}", flush=True)
            break
    if not launched:
        os.startfile(popup_url)  # noqa: S606
    time.sleep(0.9)
    _bring_nexus_window_to_front()


def _speak(text: str) -> None:
    """Speak text locally via offline Windows SAPI5 TTS."""
    import pyttsx3

    engine: Any = pyttsx3.init()
    engine.setProperty("rate", 180)
    engine.say(text)
    engine.runAndWait()


class LaptopTriggerService:
    """Runs a local microphone loop checking for (2 claps + wake keyword)."""

    def __init__(
        self,
        stt_loader,
        responder_loader=None,
        wake_stt_loader=None,
        studio_url: str = "http://127.0.0.1:5173",
        settings_store: AccountSettingsStore | None = None,
        verifier: SpeakerVerifier | None = None,
    ) -> None:
        self.stt_loader = stt_loader
        self.wake_stt_loader = wake_stt_loader or stt_loader
        self.responder_loader = responder_loader
        self.studio_url = studio_url
        self.settings_store = settings_store or AccountSettingsStore()
        self.verifier = verifier or SpeakerVerifier()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_trigger: str | None = None
        self.last_interaction: dict[str, str] | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        if self.running:
            return False
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def stop(self) -> bool:
        if not self.running:
            return False
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        return True

    def _run_active_session(self, reason: str) -> None:
        self.last_trigger = reason
        _open_side_popup(self.studio_url)
        _speak("Hello sir.")

        silent_turns = 0
        while not self._stop_event.is_set() and silent_turns < 4:
            cfg = self.settings_store.load()
            if cfg.muted:
                break

            cmd_audio = record_utterance_vad(start_timeout_sec=6.0, trailing_silence_sec=0.9)
            if cmd_audio.size == 0:
                silent_turns += 1
                continue
            silent_turns = 0

            stt = self.stt_loader()
            segments, _ = stt.transcribe(
                cmd_audio,
                language="en",
                beam_size=3,
                vad_filter=True,
                initial_prompt="NEXUS, WhatsApp, Chrome, Instagram, YouTube, Notepad, Calculator, VS Code, Explorer.",
            )
            transcript = " ".join(s.text.strip() for s in segments).strip()
            print(f"[SESSION] heard={transcript!r}", flush=True)
            if not transcript or not has_nexus_address(transcript):
                # Stay completely silent until the user explicitly says "Nexus".
                continue

            if cfg.require_owner_voice and self.verifier.is_enrolled():
                try:
                    self.verifier.threshold = cfg.speaker_threshold
                    ver = self.verifier.verify(cmd_audio, sample_rate=16000)
                    if not ver.verified:
                        continue
                except ValueError:
                    continue

            lower = transcript.lower()
            if any(p in lower for p in _SLEEP_PHRASES):
                _speak("Going to standby, sir.")
                break

            cleaned_cmd = strip_nexus_prefix(transcript) or transcript
            if self.responder_loader is not None:
                from nexus_agent.command_router import route_explicit_command
                from nexus_tools.web_search import format_search_context, needs_web_search, search_web_snippets

                responder = self.responder_loader()
                extra_context = ""
                fallback_reply = ""
                if route_explicit_command(cleaned_cmd) is None and needs_web_search(cleaned_cmd):
                    try:
                        snippets = search_web_snippets(cleaned_cmd, max_results=3)
                        print(f"[WEB] query={cleaned_cmd!r} results={len(snippets)}", flush=True)
                        if snippets:
                            extra_context = format_search_context(snippets)
                            fallback_reply = f"{snippets[0]['title']}. {snippets[0]['body']}"
                    except Exception as exc:
                        print(f"[WEB] error={exc}", flush=True)

                reply = responder.reply(cleaned_cmd, extra_context=extra_context)
                if fallback_reply and any(
                    p in reply.lower()
                    for p in ("i can't", "cannot provide", "sorry,", "without access", "don't have access")
                ):
                    reply = fallback_reply
                label = responder.label
            else:
                reply = f"Heard: {cleaned_cmd}"
                label = "NEXUS"

            self.last_interaction = {"user": transcript, "reply": reply, "model_label": label}
            _speak(reply)

    def _loop(self) -> None:
        sr = 16000
        block_size = int(sr * 0.2)
        ring_len = int(sr * 2.4)
        ring = np.zeros(ring_len, dtype=np.float32)
        last_wake_check = 0.0
        clap_armed_until = 0.0

        while not self._stop_event.is_set():
            pending_reason: str | None = None
            armed_by_claps = False
            with sd.InputStream(samplerate=sr, channels=1, dtype="float32", blocksize=block_size) as stream:
                while not self._stop_event.is_set():
                    cfg = self.settings_store.load()
                    if cfg.muted:
                        time.sleep(0.3)
                        continue

                    data, _ = stream.read(block_size)
                    mono_block = data[:, 0]
                    ring = np.concatenate([ring[len(mono_block) :], mono_block])
                    now = time.monotonic()
                    block_peak = float(np.max(np.abs(mono_block)))
                    if block_peak >= 0.015:
                        print(f"[MIC] peak={block_peak:.4f}", flush=True)

                    # Stage 1: If 2-clap trigger is enabled, wait for 2 claps, then release stream for clean VAD.
                    if cfg.clap_trigger_enabled:
                        if detect_double_clap(ring, sample_rate=sr):
                            print("[TRIGGER] 2 claps detected! Listening for wake keyword...", flush=True)
                            if not cfg.wake_keywords:
                                pending_reason = "2-clap trigger"
                            else:
                                armed_by_claps = True
                            break
                        continue

                    # Standalone wake keyword mode (when 2-clap trigger is disabled).
                    if cfg.wake_keywords and (now - last_wake_check) >= 0.7 and compute_rms(ring) >= 0.012:
                        last_wake_check = now
                        stt = self.wake_stt_loader()
                        prompt_hint = ", ".join(cfg.wake_keywords)
                        segments, _ = stt.transcribe(
                            ring, language="en", beam_size=1, vad_filter=True, initial_prompt=prompt_hint
                        )
                        raw_text = " ".join(s.text.strip().lower() for s in segments)
                        clean_text = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", raw_text)).strip()
                        print(f"[STAGE2] heard={clean_text!r}", flush=True)
                        if any(kw in clean_text for kw in cfg.wake_keywords):
                            if cfg.require_owner_voice and self.verifier.is_enrolled():
                                try:
                                    self.verifier.threshold = max(0.65, cfg.speaker_threshold - 0.12)
                                    ver = self.verifier.verify(ring, sample_rate=sr)
                                    print(f"[TRIGGER] wake={clean_text!r} speaker_score={ver.score} ok={ver.verified}", flush=True)
                                    if not ver.verified:
                                        continue
                                except ValueError:
                                    continue
                            pending_reason = f"keyword: {clean_text}"
                            break

            # Stage 2 (Clap-armed): record one clean VAD utterance with exclusive mic access.
            if armed_by_claps and not self._stop_event.is_set():
                cfg = self.settings_store.load()
                wake_audio = record_utterance_vad(start_timeout_sec=5.0, trailing_silence_sec=0.6)
                if wake_audio.size > 0:
                    stt = self.stt_loader()
                    prompt_hint = ", ".join(cfg.wake_keywords) + ", Hey NEXUS, wake up"
                    segments, _ = stt.transcribe(
                        wake_audio, language="en", beam_size=3, vad_filter=True, initial_prompt=prompt_hint
                    )
                    raw_text = " ".join(s.text.strip().lower() for s in segments)
                    clean_text = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", raw_text)).strip()
                    print(f"[STAGE2] heard={clean_text!r}", flush=True)
                    matched = any(kw in clean_text for kw in cfg.wake_keywords) or any(
                        alias in clean_text for alias in ("nexus", "nexis", "nexas", "next us", "wake up")
                    )
                    if matched:
                        owner_ok = True
                        if cfg.require_owner_voice and self.verifier.is_enrolled():
                            try:
                                self.verifier.threshold = max(0.65, cfg.speaker_threshold - 0.12)
                                ver = self.verifier.verify(wake_audio, sample_rate=sr)
                                print(f"[TRIGGER] wake={clean_text!r} speaker_score={ver.score} ok={ver.verified}", flush=True)
                                owner_ok = ver.verified
                            except ValueError:
                                owner_ok = False
                        if owner_ok:
                            pending_reason = f"claps + keyword: {clean_text}"

            # Run active session AFTER releasing the standby InputStream so VAD has exclusive mic access.
            if pending_reason and not self._stop_event.is_set():
                self._run_active_session(pending_reason)
                ring.fill(0.0)
                time.sleep(1.0)

"""NEXUS Voice CLI: Push-to-Talk, Wake Word, VAD, and Speaker Verification.

Workflow:
1. Records speech locally using RMS Voice Activity Detection (VAD) or wake-word trigger.
2. Normalizes audio and transcribes locally with faster-whisper (with domain prompt).
3. Checks transcription confidence (rejects low-confidence guesses).
4. Optionally verifies probabilistic owner speaker match before desktop actions.
5. Routes explicit allowlisted commands deterministically or replies via local LLM + TTS.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pyttsx3
from faster_whisper import WhisperModel

from nexus_voice.conversation import InstructResponder, NexusGPTResponder
from nexus_voice.speaker_verification import SpeakerVerifier
from nexus_voice.vad import record_utterance_vad
from nexus_voice.wake_word import WakeWordDetector

_STT_INITIAL_PROMPT = (
    "NEXUS, WhatsApp, Chrome, Instagram, YouTube, Notepad, Calculator, "
    "VS Code, Explorer, Edge, GitHub, Google, LinkedIn, Hyderabad."
)


def transcribe_audio(
    audio: np.ndarray,
    model: WhisperModel,
) -> tuple[str, float]:
    """Transcribe a 16 kHz mono float32 numpy array and return (text, avg_logprob)."""
    if audio.size == 0:
        return "", -10.0
    segments, _ = model.transcribe(
        audio,
        language="en",
        beam_size=3,
        vad_filter=True,
        initial_prompt=_STT_INITIAL_PROMPT,
    )
    seg_list = list(segments)
    text = " ".join(seg.text.strip() for seg in seg_list).strip()
    avg_logprob = (
        sum(seg.avg_logprob for seg in seg_list) / len(seg_list) if seg_list else -10.0
    )
    return text, avg_logprob


def speak_local(text: str) -> None:
    """Speak text locally using Windows SAPI5 offline TTS via pyttsx3."""
    engine: Any = pyttsx3.init()
    engine.setProperty("rate", 175)
    engine.say(text)
    engine.runAndWait()


def main() -> int:
    parser = argparse.ArgumentParser(description="NEXUS Local Voice Assistant.")
    parser.add_argument("--stt-model", default="base")
    parser.add_argument("--stt-device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--backend",
        default="instruct",
        choices=["instruct", "nexus-gpt", "echo"],
        help="Model backend: 'instruct' (Qwen2.5-0.5B + LoRA), 'nexus-gpt', or 'echo'.",
    )
    parser.add_argument("--wake", action="store_true", help="Listen for 'Hey NEXUS' wake phrase.")
    parser.add_argument("--enrol", action="store_true", help="Enrol owner voice profile (3 samples).")
    parser.add_argument("--verify-speaker", action="store_true", help="Require owner voice match.")
    parser.add_argument("--delete-profile", action="store_true", help="Delete saved voice profile.")
    parser.add_argument("--self-test", action="store_true", help="Verify STT, LLM, and TTS.")
    args = parser.parse_args()

    verifier = SpeakerVerifier()
    if args.delete_profile:
        deleted = verifier.delete_profile()
        print("Deleted local voice profile." if deleted else "No voice profile found.")
        return 0

    if args.enrol:
        print("Owner voice enrolment (3 clean utterances). Raw audio is NOT saved.")
        samples: list[np.ndarray] = []
        for idx in range(1, 4):
            input(f"Press Enter and speak sample {idx}/3...")
            clip = record_utterance_vad()
            if clip.size == 0:
                print("No speech detected. Please try again.")
                return 1
            samples.append(clip)
        verifier.enrol(samples)
        print("Owner voice profile enrolled locally.")
        return 0

    compute_type = "float16" if args.stt_device == "cuda" else "int8"
    print(f"Loading faster-whisper '{args.stt_model}' on {args.stt_device} ({compute_type})...")
    stt_model = WhisperModel(args.stt_model, device=args.stt_device, compute_type=compute_type)

    responder: InstructResponder | NexusGPTResponder | None = None
    if args.backend == "instruct":
        print("Loading local instruction model (Qwen2.5-0.5B-Instruct + NEXUS-Adapt LoRA)...")
        responder = InstructResponder()
    elif args.backend == "nexus-gpt":
        print("Loading from-scratch NEXUS-GPT checkpoint...")
        responder = NexusGPTResponder()

    if args.self_test:
        silence = np.zeros(16000, dtype=np.float32)
        text, _ = transcribe_audio(silence, stt_model)
        print(f"STT self-test OK (silence transcript='{text}')")
        if responder is not None:
            sample_reply = responder.reply("Who are you?")
            print(f"LLM self-test OK [{responder.label}]: {sample_reply}")
        engine: Any = pyttsx3.init()
        voices = engine.getProperty("voices")
        print(f"TTS self-test OK ({len(voices)} local Windows voice(s) available)")
        return 0

    wake_detector = WakeWordDetector(stt_model) if args.wake else None
    print("\nNEXUS Voice ready. [Enter = Talk | r = Reset chat | q = Quit]")

    while True:
        if wake_detector is not None:
            print("\n[STANDBY] Listening for 'Hey NEXUS'...")
            if not wake_detector.wait_for_wake():
                continue
            speak_local("I'm listening.")
        else:
            cmd = input("\n> ").strip().lower()
            if cmd == "q":
                break
            if cmd == "r" and responder is not None:
                responder.reset()
                print("Conversation history cleared.")
                continue

        audio = record_utterance_vad()
        transcript, avg_logprob = transcribe_audio(audio, stt_model)
        print(f"You        : {transcript or '(empty)'} (avg_logprob={avg_logprob:.2f})")

        if not transcript or avg_logprob < -1.15:
            reply = "I did not catch that clearly. Please repeat."
            label = "NEXUS System"
        elif args.verify_speaker:
            ver = verifier.verify(audio)
            print(f"Speaker    : verified={ver.verified} (score={ver.score}, thr={ver.threshold})")
            if not ver.verified:
                reply = f"Voice verification failed: {ver.reason}"
                label = "NEXUS Security"
            elif responder is None:
                reply = f"I heard: {transcript}"
                label = "Echo"
            else:
                reply = responder.reply(transcript)
                label = responder.label
        elif responder is None:
            reply = f"I heard: {transcript}"
            label = "Echo"
        else:
            reply = responder.reply(transcript)
            label = responder.label

        print(f"NEXUS [{label}]: {reply}")
        speak_local(reply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

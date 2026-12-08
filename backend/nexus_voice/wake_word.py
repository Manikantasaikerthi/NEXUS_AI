"""Local wake-word standby detector with hard-mute support."""

from __future__ import annotations

from enum import Enum

import numpy as np
import sounddevice as sd

from nexus_voice.vad import compute_rms


class VoiceState(str, Enum):
    OFFLINE = "OFFLINE"
    STANDBY = "STANDBY"
    WAKE_DETECTED = "WAKE DETECTED"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    MUTED = "MUTED"


class WakeWordDetector:
    """Listens locally in short windows for 'hey nexus' / 'nexus' when unmuted."""

    def __init__(self, stt_model, wake_phrases: tuple[str, ...] = ("hey nexus", "nexus")) -> None:
        self.stt_model = stt_model
        self.wake_phrases = wake_phrases
        self.muted = False
        self.state = VoiceState.STANDBY

    def set_muted(self, muted: bool) -> None:
        """Hard mute stops all microphone capture immediately."""
        self.muted = muted
        self.state = VoiceState.MUTED if muted else VoiceState.STANDBY

    def check_audio_for_wake(self, audio: np.ndarray) -> bool:
        """Transcribe a short audio window and check for the wake phrase."""
        if self.muted or audio.size == 0 or compute_rms(audio) < 0.01:
            return False
        segments, _ = self.stt_model.transcribe(
            audio,
            language="en",
            beam_size=1,
            initial_prompt="Hey NEXUS.",
        )
        text = " ".join(s.text.strip().lower() for s in segments)
        return any(phrase in text for phrase in self.wake_phrases)

    def wait_for_wake(self, sample_rate: int = 16000, window_sec: float = 2.0) -> bool:
        """Listen once for a short wake window. Returns False if muted."""
        if self.muted:
            self.state = VoiceState.MUTED
            return False
        self.state = VoiceState.STANDBY
        audio = sd.rec(
            int(window_sec * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
        )
        sd.wait()
        detected = self.check_audio_for_wake(audio.squeeze(-1))
        if detected:
            self.state = VoiceState.WAKE_DETECTED
        return detected

"""Unit tests for VAD, hard mute, and probabilistic speaker verification."""

from pathlib import Path

import numpy as np

from nexus_voice.speaker_verification import SpeakerVerifier
from nexus_voice.vad import compute_rms, normalize_audio
from nexus_voice.wake_word import VoiceState, WakeWordDetector


def _synth_tone(freq_hz: float, duration_sec: float = 1.0, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    return 0.3 * np.sin(2.0 * np.pi * freq_hz * t).astype(np.float32)


def test_vad_rms_and_normalization() -> None:
    silence = np.zeros(1600, dtype=np.float32)
    assert compute_rms(silence) == 0.0
    quiet = _synth_tone(220.0, 0.5) * 0.1
    normed = normalize_audio(quiet, target_peak=0.8)
    assert float(np.max(np.abs(normed))) > float(np.max(np.abs(quiet)))


def test_speaker_enrolment_verification_and_deletion(tmp_path: Path) -> None:
    profile = tmp_path / "owner_profile.npz"
    verifier = SpeakerVerifier(profile_path=profile, threshold=0.90)
    assert not verifier.is_enrolled()

    owner_u1 = _synth_tone(180.0) + 0.1 * _synth_tone(360.0)
    owner_u2 = _synth_tone(182.0) + 0.1 * _synth_tone(362.0)
    verifier.enrol([owner_u1, owner_u2])
    assert verifier.is_enrolled()

    same = verifier.verify(owner_u1)
    assert same.verified and same.score >= 0.90

    other = _synth_tone(1200.0) + 0.2 * _synth_tone(2400.0)
    diff = verifier.verify(other)
    assert not diff.verified

    assert verifier.delete_profile()
    assert not verifier.is_enrolled()


def test_wake_word_hard_mute_blocks_detection() -> None:
    detector = WakeWordDetector(stt_model=None)
    detector.set_muted(True)
    assert detector.state == VoiceState.MUTED
    assert not detector.check_audio_for_wake(_synth_tone(300.0))

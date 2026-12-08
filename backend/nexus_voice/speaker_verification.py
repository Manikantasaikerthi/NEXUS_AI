"""Local probabilistic owner speaker verification.

Extracts a compact spectral-band + log-energy acoustic embedding locally.
Raw enrolment recordings are NEVER retained; only the averaged L2-normalized
embedding is saved under voice_profiles/owner_profile.npz (gitignored).

Note: Speaker verification is probabilistic and cannot guarantee identity
against replayed or synthetic audio.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class VerificationResult:
    verified: bool
    score: float
    threshold: float
    reason: str


def extract_voice_embedding(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Compute a 48-dim L2-normalized log-mel-like spectral profile vector."""
    if audio.size < sample_rate // 4:
        raise ValueError("Audio clip too short for voice embedding.")

    frame_len = 512
    hop = 256
    window = np.hanning(frame_len)
    frames: list[np.ndarray] = []
    for start in range(0, len(audio) - frame_len + 1, hop):
        seg = audio[start : start + frame_len] * window
        if float(np.sqrt(np.mean(seg**2))) < 0.005:
            continue
        mag = np.abs(np.fft.rfft(seg)) + 1e-8
        log_mag = np.log(mag)
        # Pool 257 FFT bins into 24 bands and take mean + std = 48 features.
        bands = np.array_split(log_mag, 24)
        band_vec = np.array([float(np.mean(b)) for b in bands], dtype=np.float32)
        band_vec = band_vec - float(np.mean(band_vec))
        frames.append(band_vec)

    if not frames:
        raise ValueError("No voiced frames detected in audio clip.")

    mat = np.stack(frames, axis=0)
    emb = np.concatenate([np.mean(mat, axis=0), np.std(mat, axis=0)], axis=0)
    norm = float(np.linalg.norm(emb))
    if norm < 1e-8:
        raise ValueError("Zero-norm voice embedding.")
    return (emb / norm).astype(np.float32)


class SpeakerVerifier:
    """Manages local owner voice enrolment, verification, and profile deletion."""

    def __init__(
        self,
        profile_path: str | Path = "voice_profiles/owner_profile.npz",
        threshold: float = 0.88,
    ) -> None:
        self.profile_path = Path(profile_path)
        self.threshold = threshold

    def is_enrolled(self) -> bool:
        return self.profile_path.exists()

    def enrol(self, utterances: list[np.ndarray], sample_rate: int = 16000) -> np.ndarray:
        """Enrol owner from multiple clean utterances without saving raw audio."""
        if len(utterances) < 2:
            raise ValueError("Provide at least 2 utterances for enrolment.")
        embs = [extract_voice_embedding(u, sample_rate=sample_rate) for u in utterances]
        mean_emb = np.mean(np.stack(embs, axis=0), axis=0)
        mean_emb = (mean_emb / (np.linalg.norm(mean_emb) + 1e-8)).astype(np.float32)

        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.profile_path, embedding=mean_emb)
        return mean_emb

    def verify(self, audio: np.ndarray, sample_rate: int = 16000) -> VerificationResult:
        """Compare utterance against the stored owner embedding."""
        if not self.is_enrolled():
            return VerificationResult(
                verified=False,
                score=0.0,
                threshold=self.threshold,
                reason="No owner voice profile enrolled.",
            )
        stored = np.load(self.profile_path)["embedding"]
        probe = extract_voice_embedding(audio, sample_rate=sample_rate)
        score = float(np.dot(stored, probe))
        ok = score >= self.threshold
        return VerificationResult(
            verified=ok,
            score=round(score, 4),
            threshold=self.threshold,
            reason="Owner voice match." if ok else "Speaker mismatch or uncertain.",
        )

    def delete_profile(self) -> bool:
        """Delete the stored local voice profile."""
        if self.profile_path.exists():
            self.profile_path.unlink()
            return True
        return False

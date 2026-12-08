"""Local Voice Activity Detection (VAD) and audio normalization utilities."""

from __future__ import annotations

from collections import deque

import numpy as np
import sounddevice as sd


def compute_rms(chunk: np.ndarray) -> float:
    """Compute root-mean-square energy of a float32 audio chunk."""
    if chunk.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))


def normalize_audio(audio: np.ndarray, target_peak: float = 0.85) -> np.ndarray:
    """Peak-normalize non-silent audio without clipping."""
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-4:
        return audio
    scale = min(target_peak / peak, 10.0)
    return np.clip(audio * scale, -1.0, 1.0).astype(np.float32)


def record_utterance_vad(
    sample_rate: int = 16000,
    silence_threshold: float = 0.007,
    start_timeout_sec: float = 4.0,
    trailing_silence_sec: float = 0.9,
    max_duration_sec: float = 10.0,
) -> np.ndarray:
    """Record one utterance with a 0.3s pre-roll buffer so initial syllables aren't clipped."""
    block_sec = 0.1
    block_size = int(sample_rate * block_sec)
    max_blocks = int(max_duration_sec / block_sec)
    start_timeout_blocks = int(start_timeout_sec / block_sec)
    silence_blocks_needed = int(trailing_silence_sec / block_sec)

    preroll: deque[np.ndarray] = deque(maxlen=3)
    frames: list[np.ndarray] = []
    speech_started = False
    silent_blocks = 0

    print("Listening... Speak now.")
    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", blocksize=block_size) as stream:
        for i in range(max_blocks):
            data, _ = stream.read(block_size)
            mono = data[:, 0].copy()
            rms = compute_rms(mono)

            if rms >= silence_threshold:
                if not speech_started:
                    speech_started = True
                    frames.extend(preroll)
                silent_blocks = 0
                frames.append(mono)
            elif speech_started:
                frames.append(mono)
                silent_blocks += 1
                if silent_blocks >= silence_blocks_needed:
                    break
            else:
                preroll.append(mono)
                if i >= start_timeout_blocks:
                    break

    if not speech_started or not frames:
        return np.zeros(0, dtype=np.float32)

    audio = np.concatenate(frames, axis=0)
    return normalize_audio(audio)

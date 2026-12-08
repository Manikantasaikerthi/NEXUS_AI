"""Local acoustic 2-clap transient detector (precise 2-clap matching)."""

from __future__ import annotations

import numpy as np


def count_claps(
    audio: np.ndarray,
    sample_rate: int = 16000,
    peak_threshold: float = 0.08,
) -> list[int]:
    """Return 20 ms window indices of sharp impulsive clap peaks."""
    if audio.size < int(sample_rate * 0.25):
        return []

    win = max(1, int(sample_rate * 0.02))
    n_wins = len(audio) // win
    if n_wins < 5:
        return []

    trimmed = audio[: n_wins * win].reshape(n_wins, win)
    peaks = np.max(np.abs(trimmed), axis=1)
    rms = np.sqrt(np.mean(trimmed**2, axis=1))

    is_clap_win = (peaks >= peak_threshold) & ((peaks / (rms + 1e-6)) >= 2.0)
    refractory_wins = max(2, int(0.10 / 0.02))

    clap_indices: list[int] = []
    i = 0
    while i < n_wins:
        if is_clap_win[i]:
            clap_indices.append(i)
            i += refractory_wins
        else:
            i += 1
    return clap_indices


def detect_double_clap(
    audio: np.ndarray,
    sample_rate: int = 16000,
    peak_threshold: float = 0.08,
    min_gap_sec: float = 0.10,
    max_gap_sec: float = 1.0,
) -> bool:
    """Return True when the buffer contains 2 sharp claps in [min_gap_sec, max_gap_sec]."""
    claps = count_claps(audio, sample_rate=sample_rate, peak_threshold=peak_threshold)
    if len(claps) < 2 or len(claps) > 3:
        return False

    min_gap_wins = max(2, int(min_gap_sec / 0.02))
    max_gap_wins = int(max_gap_sec / 0.02)
    return any(min_gap_wins <= (b - a) <= max_gap_wins for a, b in zip(claps, claps[1:]))

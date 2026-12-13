"""Speech regions: Silero VAD and helpers to merge and split regions."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .windows import Region

VAD = Callable[[np.ndarray, int], list[Region]]
"""A function (mono 16 kHz audio, sample rate) -> list of (start, end) in seconds."""


class SileroVAD:
    """Silero VAD (runs on CPU). Install with ``pip install "voicesieve[models]"``.

    Defaults are the ones the original tool used for conversations.
    """

    sample_rate = 16000

    def __init__(self, threshold: float = 0.5, min_speech: float = 0.25, min_silence: float = 0.2,
                 pad: float = 0.05) -> None:
        from silero_vad import load_silero_vad

        self.model = load_silero_vad()
        self.threshold = threshold
        self.min_speech = min_speech
        self.min_silence = min_silence
        self.pad = pad

    def __call__(self, wav: np.ndarray, sr: int) -> list[Region]:
        import torch
        from silero_vad import get_speech_timestamps

        if sr != self.sample_rate:
            raise ValueError(f"Silero VAD expects {self.sample_rate} Hz, got {sr}")
        ts = get_speech_timestamps(
            torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)), self.model,
            sampling_rate=sr, threshold=self.threshold,
            min_speech_duration_ms=int(self.min_speech * 1000),
            min_silence_duration_ms=int(self.min_silence * 1000),
            speech_pad_ms=int(self.pad * 1000), return_seconds=False,
        )
        return [(t["start"] / sr, t["end"] / sr) for t in ts]


def merge_gaps(regions: list[Region], min_gap: float) -> list[Region]:
    """Join regions separated by less than ``min_gap`` seconds."""
    out: list[list[float]] = []
    for s, e in sorted(regions):
        if out and s - out[-1][1] < min_gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def _smoothed_rms(x: np.ndarray, hop: int) -> np.ndarray:
    n = len(x) // hop
    if n == 0:
        return np.zeros(1)
    r = np.sqrt((x[: n * hop].astype(np.float64).reshape(n, hop) ** 2).mean(axis=1) + 1e-12)
    return np.convolve(r, np.ones(5) / 5, mode="same")  # 100 ms


def split_at_valleys(wav: np.ndarray, sr: int, start: float, end: float, lo: float, hi: float) -> list[Region]:
    """Split a region longer than ``hi`` seconds at its quietest point, recursively, into pieces of
    ``lo``..``hi`` seconds. Among equally quiet points the one nearer the middle wins."""
    if end - start <= hi:
        return [(start, end)]
    step = 0.02
    hop = max(1, int(step * sr))
    r = _smoothed_rms(wav[int(start * sr): int(end * sr)], hop)
    t = np.arange(len(r)) * step
    d = end - start
    ok = (t >= lo) & (t <= d - lo)
    if not ok.any():
        mid = start + d / 2
        return split_at_valleys(wav, sr, start, mid, lo, hi) + split_at_valleys(wav, sr, mid, end, lo, hi)
    score = np.where(ok, r * (1.0 + 0.2 * np.abs(t - d / 2) / d), np.inf)
    cut = start + float(t[int(np.argmin(score))])
    return split_at_valleys(wav, sr, start, cut, lo, hi) + split_at_valleys(wav, sr, cut, end, lo, hi)

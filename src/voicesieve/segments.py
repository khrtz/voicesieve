"""Turn window decisions into time segments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .audio import frame_rms
from .windows import Windows


@dataclass(frozen=True)
class Segment:
    """One span of the target speaker, in seconds."""

    start: float
    """Start including padding."""
    end: float
    """End including padding."""
    similarity: float
    """Turns: mean (adapted) similarity of the windows inside. Utterances: similarity of the whole
    utterance to the re-centred profile."""
    core_start: float
    """Start of the span judged to be the target (no padding)."""
    core_end: float
    window_min: float | None = None
    """Utterances only: similarity of the lowest window inside."""

    @property
    def duration(self) -> float:
        return self.end - self.start


def union(spans: list[tuple[float, float]]) -> list[list[float]]:
    """Merge overlapping or touching spans."""
    out: list[list[float]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def split_long(s: float, e: float, max_len: float, rms: np.ndarray, hop: float = 0.05) -> list[tuple[float, float]]:
    """Cut spans longer than ``max_len`` at the quietest point between 0.5 and 1.0 x max_len
    (RMS smoothed over 0.3 s so that a longer pause wins over a click of silence)."""
    pieces = []
    while e - s > max_len:
        lo, hi = s + max_len * 0.5, s + max_len
        a, b = int(lo / hop), min(int(hi / hop), len(rms))
        if b - a < 3:
            cut = hi
        else:
            sm = np.convolve(rms[a:b], np.ones(6) / 6, mode="same")
            cut = (a + int(np.argmin(sm))) * hop
        pieces.append((s, cut))
        s = cut
    pieces.append((s, e))
    return pieces


def build_turn_segments(w: Windows, similarity: np.ndarray, decided: np.ndarray, threshold: float,
                        wav: np.ndarray, sr: int, *, max_gap: float = 1.0, min_length: float = 1.5,
                        max_length: float = 120.0, pad: float = 0.3) -> list[Segment]:
    """Windows with ``decided >= threshold`` -> merged, gap-joined, length-filtered segments.

    ``similarity`` is what gets reported per segment (mean over the windows whose centre is inside).
    """
    duration = len(wav) / sr
    target = decided >= threshold
    if not target.any():
        return []
    merged = union([(w.own_start[i], w.own_end[i]) for i in np.flatnonzero(target)])
    joined: list[list[float]] = []
    for s, e in merged:
        if joined and s - joined[-1][1] < max_gap:
            joined[-1][1] = e
        else:
            joined.append([s, e])

    rms = frame_rms(wav, sr, 0.05)
    centers = w.center
    out: list[Segment] = []
    for s, e in joined:
        if e - s < min_length:
            continue
        pieces = split_long(s, e, max_length, rms)
        for pi, (ps, pe) in enumerate(pieces):
            if pe - ps < min(min_length, 1.0):
                continue
            inside = (centers >= ps) & (centers <= pe)
            sim = float(similarity[inside].mean()) if inside.any() else float("nan")
            pad_l = pad if pi == 0 else 0.0  # no padding at split points
            pad_r = pad if pi == len(pieces) - 1 else 0.0
            out.append(Segment(start=max(0.0, ps - pad_l), end=min(duration, pe + pad_r), similarity=sim,
                               core_start=float(ps), core_end=float(pe)))
    return out

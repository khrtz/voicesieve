"""Short analysis windows inside speech regions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

Region = tuple[float, float]


@dataclass(frozen=True)
class Windows:
    """Windows over speech regions, in time order.

    ``own_start``/``own_end`` is the part of the timeline a window decides for:
    up to the midpoint with its neighbours, and to the region edge for the first and last window.
    """

    start: np.ndarray
    end: np.ndarray
    own_start: np.ndarray
    own_end: np.ndarray
    region: np.ndarray
    """Index of the speech region each window belongs to."""

    def __len__(self) -> int:
        return len(self.start)

    @property
    def center(self) -> np.ndarray:
        return (self.start + self.end) / 2

    def subset(self, idx: np.ndarray) -> "Windows":
        return Windows(self.start[idx], self.end[idx], self.own_start[idx], self.own_end[idx], self.region[idx])

    @classmethod
    def empty(cls) -> "Windows":
        z = np.zeros(0, dtype=np.float64)
        return cls(z, z, z, z, np.zeros(0, dtype=np.int64))


def make_windows(regions: Sequence[Region], window: float = 1.5, hop: float = 0.75,
                 min_region: float = 0.5) -> Windows:
    """Cover every region of at least ``min_region`` seconds with windows of ``window`` seconds.

    A region shorter than ``window`` gets one window of its own length. The last window of a
    longer region is aligned to the region end.
    """
    starts: list[float] = []
    ends: list[float] = []
    own_s: list[float] = []
    own_e: list[float] = []
    reg: list[int] = []
    for ri, (s, e) in enumerate(regions):
        length = e - s
        if length < min_region:
            continue
        if length <= window:
            ws, we = [s], [e]
        else:
            n = int(np.ceil((length - window) / hop)) + 1
            ws = [min(s + i * hop, e - window) for i in range(n)]
            we = [w + window for w in ws]
        centers = [(a + b) / 2 for a, b in zip(ws, we)]
        for i, (a, b) in enumerate(zip(ws, we)):
            lo = s if i == 0 else (centers[i - 1] + centers[i]) / 2
            hi = e if i == len(ws) - 1 else (centers[i] + centers[i + 1]) / 2
            starts.append(a)
            ends.append(b)
            own_s.append(lo)
            own_e.append(hi)
            reg.append(ri)

    def f(x: list[float]) -> np.ndarray:
        return np.asarray(x, dtype=np.float64)

    return Windows(f(starts), f(ends), f(own_s), f(own_e), np.asarray(reg, dtype=np.int64))


def sample_windows(n: int, sr: int, window: float, hop: float) -> list[tuple[int, int]]:
    """Sample index ranges of fixed windows over a clip of ``n`` samples; the last one ends at ``n``."""
    w, h = int(window * sr), int(hop * sr)
    if n <= w:
        return [(0, n)]
    starts = list(range(0, n - w + 1, h))
    if starts[-1] + w < n:
        starts.append(n - w)
    return [(s, s + w) for s in starts]


def region_groups(region: np.ndarray) -> list[np.ndarray]:
    """Split window indices at region boundaries (windows are in time order)."""
    if not len(region):
        return []
    cuts = np.flatnonzero(np.diff(region)) + 1
    return np.split(np.arange(len(region)), cuts)

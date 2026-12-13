"""Choose a similarity threshold from target / other score distributions."""

from __future__ import annotations

import numpy as np

GRID = np.linspace(0.0, 0.9, 181)
"""Candidate thresholds (step 0.005)."""
CLIP = (0.3, 0.6)
"""The chosen threshold is clipped to this range (ECAPA cosine similarities)."""
MIN_SAMPLES = 20
"""Both distributions need at least this many scores for the error-minimising rule."""


def error_curves(target: np.ndarray, others: np.ndarray, grid: np.ndarray = GRID) -> tuple[np.ndarray, np.ndarray]:
    """(miss rate, false-accept rate) at each threshold of ``grid``."""
    t = np.asarray(target, dtype=np.float64)
    o = np.asarray(others, dtype=np.float64)
    miss = (t[None, :] < grid[:, None]).mean(axis=1)
    fa = (o[None, :] >= grid[:, None]).mean(axis=1)
    return miss, fa


def suggest_threshold(target: np.ndarray, others: np.ndarray | None = None,
                      clip: tuple[float, float] = CLIP) -> tuple[float, str]:
    """Pick a threshold.

    - With enough target and other scores: the threshold where miss rate + false-accept rate
      is smallest. If several thresholds tie, the middle of the tied range.
    - Otherwise (target only): the 10th percentile of the target scores minus 0.05.

    Returns (threshold, method).
    """
    target = np.asarray(target, dtype=np.float64)
    others = np.zeros(0) if others is None else np.asarray(others, dtype=np.float64)
    if len(target) >= MIN_SAMPLES and len(others) >= MIN_SAMPLES:
        miss, fa = error_curves(target, others)
        cost = miss + fa
        best = np.flatnonzero(cost <= cost.min() + 1e-9)
        t = float(GRID[best].mean())
        how = "minimum of miss + false-accept rate"
    elif len(target):
        t = float(np.percentile(target, 10) - 0.05)
        how = "10th percentile of target scores - 0.05"
    else:
        t, how = 0.4, "fallback"
    return float(np.clip(t, *clip)), how

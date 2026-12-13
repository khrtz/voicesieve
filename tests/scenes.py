"""Synthetic recordings built from tone voices (shared by tests and scripts/make_figures.py)."""

from __future__ import annotations

import numpy as np

from synth import SR, ToneEmbedder, Turn, make_voices, render, unit


def conversation(seed: int = 0, minutes: float = 6.0, partner: int = 1) -> tuple[list[Turn], float]:
    """Alternating turns: target (0) and a partner, with short replies and a few lines of voice 2."""
    rng = np.random.default_rng(seed)
    turns: list[Turn] = []
    t, who = 1.0, 0
    end = minutes * 60
    while t < end - 15:
        if rng.random() < 0.15:
            length = rng.uniform(1.6, 2.5)  # short reply
        else:
            length = rng.uniform(3.0, 12.0)
        spk = who if rng.random() > 0.08 else 2
        turns.append(Turn(t, t + length, (spk,)))
        t += length + rng.uniform(0.4, 1.2)
        who = partner if who == 0 else 0
    return turns, end


def target_time(turns: list[Turn]) -> list[tuple[float, float]]:
    return [(x.start, x.end) for x in turns if x.speakers == (0,)]


def overlap_seconds(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    total = 0.0
    for s1, e1 in a:
        for s2, e2 in b:
            total += max(0.0, min(e1, e2) - max(s1, s2))
    return total


def setup(seed: int = 0):
    """Voices, an enrollment embedder (clean) and a recording embedder (shifted microphone)."""
    v = make_voices(seed)
    centers = [v.target, v.similar, v.distant]
    clean = ToneEmbedder(centers)
    rng = np.random.default_rng(seed + 100)
    mic = 0.35 * unit(rng.standard_normal(len(v.target)))
    shifted = ToneEmbedder(centers, channel=mic)
    return v, clean, shifted


def enrollment_audio(seed: int = 0) -> list[np.ndarray]:
    out = []
    for k in range(2):
        rng = np.random.default_rng(seed + 10 + k)
        turns, t = [], 0.5
        while t < 30:
            length = rng.uniform(3, 8)
            turns.append(Turn(t, t + length, (0,)))
            t += length + 0.6
        out.append(render(turns, t + 0.5, SR, seed=seed + 20 + k))
    return out

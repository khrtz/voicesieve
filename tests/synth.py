"""Synthetic voices for tests and figures. No model, no real speech.

A "voice" is a unit vector in 192-D. A window embedding of that voice is the vector turned away
by a fixed angle in a random direction, so its cosine to the voice centre is exactly ``spread``.
For end-to-end tests, each voice is also a sine tone; :class:`ToneEmbedder` reads which tones are
in a clip (by FFT energy) and returns the energy-weighted mix of their voice vectors, turned away
by the same angle. Overlapping speakers therefore give a mixed embedding, as real embedders do.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

DIM = 192
SR = 16000


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def orthogonal_unit(c: np.ndarray, rng: np.random.Generator, n: int | None = None) -> np.ndarray:
    """Random unit vector(s) orthogonal to unit vector ``c``."""
    u = rng.standard_normal((1 if n is None else n, len(c)))
    u -= (u @ c)[:, None] * c[None]
    u = unit(u)
    return u[0] if n is None else u


def turn(c: np.ndarray, cos: float, rng: np.random.Generator, n: int | None = None) -> np.ndarray:
    """Unit vector(s) with cosine exactly ``cos`` to ``c``."""
    sin = np.sqrt(max(0.0, 1 - cos * cos))
    u = orthogonal_unit(c, rng, n)
    return cos * c + sin * u if n is None else cos * c[None] + sin * u


@dataclass
class Voices:
    target: np.ndarray
    similar: np.ndarray
    """cos(target, similar) = 0.65"""
    distant: np.ndarray
    """cos(target, distant) = 0.15"""
    profile: np.ndarray
    """The target as seen through a different microphone: cos(profile, target) = 0.95."""


def make_voices(seed: int = 0) -> Voices:
    rng = np.random.default_rng(seed)
    a = unit(rng.standard_normal(DIM))
    return Voices(a, turn(a, 0.65, rng), turn(a, 0.15, rng), turn(a, 0.95, rng))


def windows_of(center: np.ndarray, n: int, spread: float = 0.62, seed: int = 0) -> np.ndarray:
    """``n`` window embeddings of one voice; each has cosine ``spread`` to the centre."""
    return turn(center, spread, np.random.default_rng(seed), n)


# ----------------------------------------------------------------- audio + embedder

TONES = (220.0, 330.0, 470.0)  # target, similar, distant


@dataclass
class Turn:
    start: float
    end: float
    speakers: tuple[int, ...]  # indexes into TONES; two = overlapping speech


def render(turns: list[Turn], duration: float, sr: int = SR, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * sr)) / sr
    wav = 0.002 * rng.standard_normal(len(t))
    for tr in turns:
        a, b = int(tr.start * sr), int(tr.end * sr)
        for k in tr.speakers:
            wav[a:b] += 0.3 * np.sin(2 * np.pi * TONES[k] * t[a:b])
    return wav.astype(np.float32)


class ToneEmbedder:
    """Fake speaker embedder for synthetic tone 'voices' (see module doc)."""

    name = "synthetic-tone"
    sample_rate = SR

    def __init__(self, centers: list[np.ndarray], spread: float = 0.62, channel: np.ndarray | None = None) -> None:
        self.centers = np.stack(centers)
        self.spread = spread
        self.channel = channel  # added before normalising: a recording-wide shift (microphone, room)

    def embed(self, clips) -> np.ndarray:
        out = []
        for c in clips:
            c = np.asarray(c, dtype=np.float32)
            spec = np.abs(np.fft.rfft(c * np.hanning(len(c)))) if len(c) > 1 else np.zeros(1)
            freqs = np.fft.rfftfreq(len(c), 1 / self.sample_rate) if len(c) > 1 else np.zeros(1)
            e = np.array([spec[np.abs(freqs - f) < 8].sum() if len(c) > 1 else 0.0 for f in TONES]) ** 2
            w = e / e.sum() if e.sum() > 0 else np.full(len(TONES), 1 / len(TONES))
            base = w @ self.centers
            if self.channel is not None:
                base = base + self.channel
            base = unit(base)
            rng = np.random.default_rng(zlib.crc32(c.tobytes()))
            out.append(turn(base, self.spread, rng))
        return np.asarray(out, dtype=np.float32)


def whole_clip_vad(wav: np.ndarray, sr: int) -> list[tuple[float, float]]:
    return [(0.0, len(wav) / sr)]


def tone_vad(wav: np.ndarray, sr: int, hop: float = 0.05, level: float = 0.05) -> list[tuple[float, float]]:
    """Energy gate: frames with RMS above ``level`` are speech."""
    n = int(hop * sr)
    m = len(wav) // n
    rms = np.sqrt((wav[: m * n].reshape(m, n) ** 2).mean(axis=1))
    on = rms > level
    out, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((start * hop, i * hop))
            start = None
    if start is not None:
        out.append((start * hop, m * hop))
    return out

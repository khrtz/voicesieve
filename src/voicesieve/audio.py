"""Small audio helpers: mono, resampling, loading. No torch, no torchaudio."""

from __future__ import annotations

from math import gcd
from os import PathLike
from typing import Union

import numpy as np

AudioInput = Union[np.ndarray, str, PathLike]


def to_mono(wav: np.ndarray) -> np.ndarray:
    """Average channels. Accepts (n,), (n, ch) or (ch, n) with ch <= 8."""
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim == 1:
        return x
    if x.ndim != 2:
        raise ValueError(f"expected a 1-D or 2-D array, got shape {x.shape}")
    if x.shape[0] <= 8 and x.shape[0] < x.shape[1]:
        return x.mean(axis=0)
    return x.mean(axis=1)


def resample(wav: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Polyphase resampling along the last axis (scipy)."""
    if sr_from == sr_to:
        return np.asarray(wav, dtype=np.float32)
    from scipy.signal import resample_poly

    g = gcd(int(sr_from), int(sr_to))
    return resample_poly(wav, sr_to // g, sr_from // g, axis=-1).astype(np.float32)


def load(path: str | PathLike) -> tuple[np.ndarray, int]:
    """Read an audio file with soundfile. Returns (mono float32, sample rate)."""
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return to_mono(wav), int(sr)


def prepare(audio: AudioInput, sr: int | None, target_sr: int) -> np.ndarray:
    """Array or file path -> mono float32 at ``target_sr``."""
    if isinstance(audio, (str, PathLike)):
        wav, file_sr = load(audio)
        return resample(wav, file_sr, target_sr)
    if sr is None:
        raise ValueError("sr is required when passing an array")
    return resample(to_mono(audio), int(sr), target_sr)


def frame_rms(wav: np.ndarray, sr: int, hop: float = 0.05) -> np.ndarray:
    """RMS per frame of ``hop`` seconds."""
    n = max(1, int(hop * sr))
    m = len(wav) // n
    if m == 0:
        return np.zeros(1, dtype=np.float64)
    frames = wav[: m * n].astype(np.float64).reshape(m, n)
    return np.sqrt((frames**2).mean(axis=1) + 1e-12)

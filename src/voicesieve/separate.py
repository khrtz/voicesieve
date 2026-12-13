"""Vocals only, with Demucs, before speaker matching. Install with ``pip install "voicesieve[separate]"``.

Music, game sound and effects lower speaker similarity. Separating the voice first helps.

- ``htdemucs_ft`` is a bag of 4 models whose weights are one-hot per source: exactly one model
  produces ``vocals``. Running only that model gives the same vocals as the whole bag with
  about a quarter of the compute.
- ``shifts=1`` applies one random time shift, so the result changes from run to run unless the
  random generator is seeded. The seed is fixed here.
- Long audio is processed in 240 s chunks with 4 s of linear cross-fade, to bound memory.
- Only ``demucs.pretrained.get_model`` and ``demucs.apply.apply_model`` are used; audio I/O and
  resampling do not go through torchaudio.
"""

from __future__ import annotations

import random

import numpy as np

from .audio import resample, to_mono

CHUNK_S = 240.0
OVERLAP_S = 4.0


class VocalSeparator:
    """Demucs vocals extractor.

    >>> sep = VocalSeparator()                    # doctest: +SKIP
    >>> vocals16k = sep.vocals_mono(wav, sr, 16000)  # doctest: +SKIP
    """

    def __init__(self, model: str = "htdemucs_ft", device: str | None = None, shifts: int = 1,
                 seed: int = 0) -> None:
        import torch
        from demucs.apply import BagOfModels
        from demucs.pretrained import get_model

        m = get_model(model)
        self.vocals_index = list(m.sources).index("vocals")
        self.single_model = False
        if isinstance(m, BagOfModels):
            col = [list(ws)[self.vocals_index] for ws in m.weights]
            nz = [i for i, x in enumerate(col) if x != 0]
            if len(nz) == 1:
                m = m.models[nz[0]]
                self.single_model = True
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = m.to(self.device).eval()
        self.shifts = shifts
        self.seed = seed
        self.sample_rate = int(m.samplerate)
        self.channels = int(m.audio_channels)

    def _run(self, x: np.ndarray) -> np.ndarray:
        import torch
        from demucs.apply import apply_model

        random.seed(self.seed)  # apply_model draws its shift offsets from `random`
        with torch.inference_mode():
            out = apply_model(self.model, torch.from_numpy(x)[None], device=self.device, shifts=self.shifts,
                              split=True, overlap=0.25, progress=False)[0]
        return out[self.vocals_index].cpu().numpy()

    def vocals(self, wav: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        """Audio (n,), (n, ch) or (ch, n) at ``sr`` -> vocals (channels, n) at the model's sample rate."""
        x = np.asarray(wav, dtype=np.float32)
        if x.ndim == 1:
            x = x[None]
        elif x.shape[0] > x.shape[1]:
            x = x.T
        x = resample(x, sr, self.sample_rate)
        if x.shape[0] == 1 and self.channels == 2:
            x = np.repeat(x, 2, axis=0)
        elif x.shape[0] > self.channels:
            x = np.repeat(x.mean(axis=0, keepdims=True), self.channels, axis=0)
        ref = x.mean(axis=0)
        mu, sd = float(ref.mean()), float(ref.std()) + 1e-8
        x = (x - mu) / sd
        n = x.shape[1]
        chunk, ov = int(CHUNK_S * self.sample_rate), int(OVERLAP_S * self.sample_rate)
        out = np.zeros_like(x)
        pos = 0
        while pos < n:
            s, e = max(0, pos - ov), min(n, pos + chunk)
            v = self._run(np.ascontiguousarray(x[:, s:e])) * sd + mu
            if s < pos:
                k = pos - s
                fade = np.linspace(0.0, 1.0, k, dtype=np.float32)
                out[:, s:pos] = out[:, s:pos] * (1 - fade) + v[:, :k] * fade
                out[:, pos:e] = v[:, k:]
            else:
                out[:, s:e] = v
            pos = e
        return out, self.sample_rate

    def vocals_mono(self, wav: np.ndarray, sr: int, target_sr: int = 16000) -> np.ndarray:
        """Vocals as mono float32 at ``target_sr`` (ready for :func:`voicesieve.extract`)."""
        v, vsr = self.vocals(wav, sr)
        return resample(to_mono(v), vsr, target_sr)

    def close(self) -> None:
        import gc

        import torch

        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

"""Speaker embedding models.

Any object with ``sample_rate``, ``name`` and ``embed(clips)`` can be used. The default is
SpeechBrain's ECAPA-TDNN trained on VoxCeleb (install with ``pip install "voicesieve[models]"``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from .windows import Windows


@runtime_checkable
class Embedder(Protocol):
    """A speaker embedding model."""

    sample_rate: int
    """Sample rate the model expects. Audio is resampled to this before ``embed``."""
    name: str
    """Stored in profiles so that a profile is not used with a different model."""

    def embed(self, clips: Sequence[np.ndarray]) -> np.ndarray:
        """Mono float32 clips at ``sample_rate`` -> (N, D) L2-normalised embeddings."""
        ...


def l2_normalize(x: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, 1e-9)


def centroid(emb: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Weighted mean direction of unit vectors."""
    if weights is None:
        weights = np.ones(len(emb))
    c = (emb * weights[:, None]).sum(axis=0)
    return c / (np.linalg.norm(c) + 1e-9)


def embed_windows(embedder: Embedder, wav: np.ndarray, w: Windows) -> np.ndarray:
    """Embed every window of ``w`` (times in seconds) from ``wav`` at ``embedder.sample_rate``."""
    sr = embedder.sample_rate
    clips = [wav[int(round(s * sr)): int(round(e * sr))] for s, e in zip(w.start, w.end)]
    if not clips:
        return np.zeros((0, 0), dtype=np.float32)
    return l2_normalize(np.asarray(embedder.embed(clips), dtype=np.float32))


def _default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class EcapaEmbedder:
    """SpeechBrain ``speechbrain/spkrec-ecapa-voxceleb`` (192-D, 16 kHz).

    The weights are downloaded from Hugging Face on first use into ``savedir``
    (default ``~/.cache/voicesieve/spkrec-ecapa-voxceleb``).
    """

    name = "speechbrain/spkrec-ecapa-voxceleb"
    sample_rate = 16000

    def __init__(self, device: str | None = None, savedir: str | os.PathLike | None = None,
                 batch_size: int = 32) -> None:
        from speechbrain.inference.speaker import EncoderClassifier

        kwargs = {}
        try:  # Windows often cannot create symlinks; copy the files instead (speechbrain >= 1.0)
            from speechbrain.utils.fetching import LocalStrategy

            kwargs["local_strategy"] = LocalStrategy.COPY
        except ImportError:  # pragma: no cover
            pass
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        self.device = device or _default_device()
        save = Path(savedir) if savedir else Path.home() / ".cache" / "voicesieve" / "spkrec-ecapa-voxceleb"
        self.model = EncoderClassifier.from_hparams(
            source=self.name, savedir=str(save), run_opts={"device": self.device}, **kwargs,
        )
        self.model.eval()
        self.batch_size = batch_size

    def embed(self, clips: Sequence[np.ndarray]) -> np.ndarray:
        import torch

        if not len(clips):
            return np.zeros((0, 192), dtype=np.float32)
        min_len = self.sample_rate // 10  # clips under 0.1 s are tiled up to 0.1 s
        order = np.argsort([len(c) for c in clips])  # similar lengths in one batch = less padding
        out = np.zeros((len(clips), 192), dtype=np.float32)
        with torch.inference_mode():
            for b in range(0, len(order), self.batch_size):
                idx = order[b: b + self.batch_size]
                length = max(min_len, max(len(clips[j]) for j in idx))
                x = np.zeros((len(idx), length), dtype=np.float32)
                rel = np.zeros(len(idx), dtype=np.float32)
                for k, j in enumerate(idx):
                    c = np.asarray(clips[j], dtype=np.float32)
                    if len(c) < min_len:
                        c = np.tile(c, int(np.ceil(min_len / max(1, len(c)))))[:min_len] if len(c) else np.zeros(min_len, np.float32)
                    x[k, : len(c)] = c
                    rel[k] = len(c) / length
                e = self.model.encode_batch(torch.from_numpy(x).to(self.device), torch.from_numpy(rel).to(self.device))
                out[idx] = e.squeeze(1).float().cpu().numpy()
        return l2_normalize(out)

    def close(self) -> None:
        """Free the model (and the GPU memory it holds)."""
        import gc

        import torch

        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

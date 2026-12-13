"""Speaker profiles: enroll from samples of one voice, or discover the recurring voice in recordings."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .audio import AudioInput, prepare
from .embedders import Embedder, centroid, embed_windows, l2_normalize
from .scoring import cluster_cosine
from .threshold import suggest_threshold
from .vad import VAD
from .windows import Windows, make_windows

OUTLIER_PERCENTILE = 15
"""When enrolling, windows below this percentile of similarity (music-only parts, noise) are dropped
and the centroid is computed again."""
TARGET_ONLY_CAP = 0.45
"""Without samples of other voices the threshold is capped here; with ECAPA, other people rarely
reached it in the original tool."""


@dataclass
class Profile:
    """The voice to look for."""

    embedding: np.ndarray
    """Unit vector in the embedder's space."""
    threshold: float
    """Suggested window threshold for :class:`~voicesieve.TurnConfig`."""
    threshold_method: str = "given"
    model: str = ""
    """Name of the embedder that produced ``embedding``."""
    stats: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.embedding = l2_normalize(np.asarray(self.embedding, dtype=np.float32))

    def similarity(self, emb: np.ndarray) -> np.ndarray:
        return np.asarray(emb) @ self.embedding

    def save(self, path: str | os.PathLike) -> None:
        data = {"format": "voicesieve.profile/1", "model": self.model, "threshold": self.threshold,
                "threshold_method": self.threshold_method, "stats": self.stats,
                "embedding": [round(float(x), 7) for x in self.embedding]}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "Profile":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(np.asarray(d["embedding"], dtype=np.float32), float(d["threshold"]),
                   d.get("threshold_method", "given"), d.get("model", ""), d.get("stats", {}))


def _stats(x: np.ndarray) -> dict[str, float]:
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "mean": round(float(x.mean()), 3), "median": round(float(np.median(x)), 3),
            "p10": round(float(np.percentile(x, 10)), 3), "p90": round(float(np.percentile(x, 90)), 3)}


def default_embedder() -> Embedder:
    from .embedders import EcapaEmbedder

    return EcapaEmbedder()


def default_vad() -> VAD:
    from .vad import SileroVAD

    return SileroVAD()


def _defaults(embedder: Embedder | None, vad: VAD | None) -> tuple[Embedder, VAD]:
    return embedder or default_embedder(), vad or default_vad()


def _as_list(samples: AudioInput | Sequence[AudioInput]) -> list[AudioInput]:
    if isinstance(samples, np.ndarray) and samples.ndim == 1:
        return [samples]
    if isinstance(samples, (str, os.PathLike)):
        return [samples]
    return list(samples)  # type: ignore[arg-type]


def _embed_recording(audio: AudioInput, sr: int | None, embedder: Embedder, vad: VAD,
                     window: float, hop: float) -> tuple[np.ndarray, Windows]:
    wav = prepare(audio, sr, embedder.sample_rate)
    w = make_windows(vad(wav, embedder.sample_rate), window, hop)
    if not len(w):
        return np.zeros((0, 0), dtype=np.float32), w
    return embed_windows(embedder, wav, w), w


def enroll(samples: AudioInput | Sequence[AudioInput], sr: int | None = None, *,
           negatives: Sequence[AudioInput] | None = None, embedder: Embedder | None = None,
           vad: VAD | None = None, window: float = 1.5, hop: float = 0.75) -> Profile:
    """Build a profile from recordings where only the target speaks.

    ``samples`` are arrays (with ``sr``) or file paths; about a minute in total is enough.
    ``negatives`` are optional recordings of *other* voices; with them the threshold is the
    point of fewest errors between the two distributions, otherwise it is derived from the
    target's own spread and capped at 0.45.

    The threshold is measured leave-one-out: each sample is scored against a profile built
    without it (one sample is split into halves), because scoring a sample against a profile
    that contains it is too optimistic.
    """
    embedder, vad = _defaults(embedder, vad)
    embs = []
    for a in _as_list(samples):
        e, _ = _embed_recording(a, sr, embedder, vad, window, hop)
        if len(e):
            embs.append(e)
    if not embs:
        raise ValueError("no speech found in the samples")
    emb = np.concatenate(embs)
    c = centroid(emb)
    keep = emb @ c >= np.percentile(emb @ c, OUTLIER_PERCENTILE)
    c = centroid(emb[keep])
    sims = emb @ c

    group = np.concatenate([np.full(len(e), k) for k, e in enumerate(embs)])
    if len(embs) == 1:
        group = (np.arange(len(emb)) >= len(emb) // 2).astype(int)
    loo = sims.copy()
    for g in np.unique(group):
        m = keep & (group != g)
        if m.sum() >= 5:
            loo[group == g] = emb[group == g] @ centroid(emb[m])
    target = loo[keep]

    other = np.zeros(0)
    if negatives:
        neg = [e for e, _ in (_embed_recording(a, sr, embedder, vad, window, hop) for a in negatives) if len(e)]
        if neg:
            other = np.concatenate(neg) @ c
    thr, how = suggest_threshold(target, other)
    if len(other) < 20:
        if thr > TARGET_ONLY_CAP:
            thr, how = TARGET_ONLY_CAP, how + f" (capped at {TARGET_ONLY_CAP})"
    return Profile(c, round(thr, 3), how, embedder.name, {"target": _stats(target), "others": _stats(other)})


@dataclass
class Candidate:
    """A voice that recurs across recordings (see :func:`discover`)."""

    profile: Profile
    windows: int
    """Windows assigned to this voice (each window stands for ``hop`` seconds)."""
    n_recordings: int
    """Recordings where this voice has at least 5 % of the windows."""
    share: list[float]
    """Fraction of each recording's windows that belong to this voice."""

    @property
    def score(self) -> float:
        return self.windows * self.n_recordings / max(1, len(self.share))


def discover(recordings: Sequence[AudioInput], sr: int | None = None, *, embedder: Embedder | None = None,
             vad: VAD | None = None, distance: float = 0.7, max_windows_per_recording: int = 1500,
             top: int = 3, window: float = 1.5, hop: float = 0.75) -> list[Candidate]:
    """Find the voices that talk the most across several recordings, ranked.

    The voice that speaks a lot *and* appears in many recordings ranks first. Mixing recordings
    where the target is alone with recordings where they talk with others makes the target the
    only voice common to all of them. Listen to the result before using it.
    """
    embedder, vad = _defaults(embedder, vad)
    embs = []
    for a in recordings:
        e, _ = _embed_recording(a, sr, embedder, vad, window, hop)
        if len(e) > max_windows_per_recording:
            e = e[np.linspace(0, len(e) - 1, max_windows_per_recording).round().astype(int)]
        embs.append(e)
    embs = [e for e in embs if len(e)]
    if not embs:
        raise ValueError("no speech found in the recordings")
    emb = np.concatenate(embs)
    rec = np.concatenate([np.full(len(e), k) for k, e in enumerate(embs)])
    labels = cluster_cosine(emb, distance)
    per_rec = np.bincount(rec, minlength=len(embs))

    stats = []
    for g in np.unique(labels):
        m = labels == g
        share = np.bincount(rec[m], minlength=len(embs)) / np.maximum(1, per_rec)
        n_rec = int((share >= 0.05).sum())
        stats.append((int(m.sum()) * n_rec / len(embs), int(g), int(m.sum()), n_rec, share))
    stats.sort(key=lambda s: -s[0])

    out = []
    for _, g, n, n_rec, share in stats[:top]:
        is_t = labels == g
        c = centroid(emb[is_t])
        # threshold from scores against a voice built without the recording being scored
        loo = emb @ c
        if len(embs) >= 2:
            for k in range(len(embs)):
                m = is_t & (rec != k)
                if m.sum() >= 20:
                    loo[rec == k] = emb[rec == k] @ centroid(emb[m])
        big = [s[1] for s in stats if s[1] != g and s[2] >= 0.02 * len(labels)]  # skip music fragments
        others = np.isin(labels, big)
        if others.sum() < 20:
            others = ~is_t
        thr, how = suggest_threshold(loo[is_t], loo[others])
        prof = Profile(c, round(thr, 3), how, embedder.name,
                       {"target": _stats(loo[is_t]), "others": _stats(loo[others])})
        out.append(Candidate(prof, n, n_rec, [round(float(x), 3) for x in share]))
    return out

"""extract(): audio + profile -> segments of the target speaker."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Sequence, Union

import numpy as np

from .audio import AudioInput, prepare
from .config import TurnConfig, UtteranceConfig
from .embedders import Embedder, centroid, embed_windows, l2_normalize
from .profile import Profile, default_embedder, default_vad
from .scoring import VoiceGroups, anchor_adapt, discriminate, group_adjust, smooth_scores
from .segments import Segment, build_turn_segments
from .vad import VAD, merge_gaps, split_at_valleys
from .windows import Region, Windows, make_windows, sample_windows

Config = Union[TurnConfig, UtteranceConfig]


@dataclass
class Extraction:
    """Everything :func:`extract_detailed` computed, for inspection and plotting."""

    segments: list[Segment]
    regions: list[Region]
    """Speech regions (seconds) the decision started from."""
    windows: Windows
    similarity: np.ndarray
    """Per window: raw similarity to the profile (turns) or to the re-centred profile (utterances)."""
    score: np.ndarray
    """Per window: the value compared with ``threshold`` (turns: after adaptation, groups,
    classifier and smoothing). Same as ``similarity`` for utterances."""
    threshold: float
    duration: float
    adapted: bool = False
    """Turns: the profile was combined with this recording's own target voice."""
    groups: VoiceGroups | None = None
    discriminator: dict | None = None
    rejected: list[tuple[Segment, str]] = field(default_factory=list)
    """Utterances: the utterances that were not kept, with the reason."""


def extract(audio: AudioInput, sr: int | None, profile: Profile, config: Config | None = None, *,
            embedder: Embedder | None = None, vad: VAD | None = None,
            regions: Sequence[Region] | None = None) -> list[Segment]:
    """Segments of ``audio`` spoken by the voice in ``profile``.

    ``audio`` is a mono or multi-channel array (with ``sr``) or a file path. ``config`` is a
    :class:`TurnConfig` (default: turns inside conversations) or an :class:`UtteranceConfig`
    (whole utterances that contain only the target). ``regions`` skips voice activity detection.
    """
    return extract_detailed(audio, sr, profile, config, embedder=embedder, vad=vad, regions=regions).segments


def extract_detailed(audio: AudioInput, sr: int | None, profile: Profile, config: Config | None = None, *,
                     embedder: Embedder | None = None, vad: VAD | None = None,
                     regions: Sequence[Region] | None = None) -> Extraction:
    """Like :func:`extract`, but also returns the per-window scores, voice groups and rejections."""
    cfg = config if config is not None else TurnConfig()
    if embedder is None:
        embedder = default_embedder()
    if vad is None and regions is None:
        vad = default_vad()
    if profile.model and profile.model != embedder.name:
        warnings.warn(f"profile was made with {profile.model!r}, embedder is {embedder.name!r}", stacklevel=2)
    sr16 = embedder.sample_rate
    wav = prepare(audio, sr, sr16)
    if regions is None:
        assert vad is not None
        regions = vad(wav, sr16)
    regions = [(float(s), float(e)) for s, e in regions]
    if isinstance(cfg, UtteranceConfig):
        return _utterances(wav, sr16, profile, cfg, embedder, regions)
    return _turns(wav, sr16, profile, cfg, embedder, regions)


def _turns(wav: np.ndarray, sr: int, profile: Profile, cfg: TurnConfig, embedder: Embedder,
           regions: list[Region]) -> Extraction:
    thr = float(cfg.threshold if cfg.threshold is not None else profile.threshold)
    duration = len(wav) / sr
    w = make_windows(regions, cfg.window, cfg.hop, cfg.min_region)
    if not len(w):
        z = np.zeros(0)
        return Extraction([], regions, w, z, z, thr, duration)
    p = profile.embedding
    emb = embed_windows(embedder, wav, w)
    raw = emb @ p
    score, adapted = anchor_adapt(emb, p, thr, cfg.anchor_margin, cfg.min_anchor)
    eff, groups, dinfo = score, None, None
    rlen = np.array([e - s for s, e in regions])
    if cfg.use_groups:
        eff, groups = group_adjust(
            emb, score, p, thr, distance=cfg.group_distance, owner_similarity=cfg.group_owner_similarity,
            band=cfg.group_band, candidate_margin=cfg.candidate_margin, min_size=cfg.group_min_size,
            max_windows=cfg.group_max_windows, join_similarity=cfg.group_join_similarity,
            region=w.region, region_length=rlen, vote_max_region=cfg.vote_max_region, seed=cfg.seed)
        if cfg.use_discriminator:
            eff2, dinfo = discriminate(
                emb, score, raw, groups, thr, anchor_margin=cfg.anchor_margin,
                candidate_margin=cfg.candidate_margin, min_other=cfg.disc_min_other,
                min_other_frac=cfg.disc_min_other_frac, min_anchor=cfg.disc_min_anchor,
                spread=cfg.disc_spread, region=w.region, region_length=rlen, vote_max_region=cfg.vote_max_region)
            if dinfo is not None:
                eff = eff2
    sm = smooth_scores(eff, w, cfg.smooth_k, cfg.smooth_max_dist)
    segs = build_turn_segments(w, score, sm, thr, wav, sr, max_gap=cfg.max_gap, min_length=cfg.min_length,
                               max_length=cfg.max_length, pad=cfg.pad)
    return Extraction(segs, regions, w, raw, sm, thr, duration, adapted, groups, dinfo)


def _utterances(wav: np.ndarray, sr: int, profile: Profile, cfg: UtteranceConfig, embedder: Embedder,
                regions: list[Region]) -> Extraction:
    duration = len(wav) / sr
    core: list[Region] = []
    for s, e in merge_gaps(regions, cfg.merge_gap):
        core += split_at_valleys(wav, sr, s, e, cfg.split_min, cfg.split_max)
    utts = [(max(0.0, a - cfg.pad), min(duration, b + cfg.pad)) for a, b in core]
    if not utts:
        z = np.zeros(0)
        return Extraction([], regions, Windows.empty(), z, z, cfg.threshold, duration)

    clips, wins, off, wtimes = [], [], [0], []
    for ui, (s, e) in enumerate(utts):
        c = wav[int(round(s * sr)): int(round(e * sr))]
        clips.append(c)
        ws = sample_windows(len(c), sr, cfg.window, cfg.hop)
        wins += [c[a:b] for a, b in ws]
        wtimes += [(s + a / sr, s + b / sr, ui) for a, b in ws]
        off.append(off[-1] + len(ws))
    seg_emb = l2_normalize(np.asarray(embedder.embed(clips), dtype=np.float32))
    win_emb = l2_normalize(np.asarray(embedder.embed(wins), dtype=np.float32))
    dur = np.array([e - s for s, e in utts])

    def scores(c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ws = win_emb @ c
        wmin = np.array([ws[off[i]: off[i + 1]].min() for i in range(len(utts))])
        return seg_emb @ c, wmin, ws

    c0 = profile.embedding
    sim, wmin, _ = scores(c0)
    first = np.flatnonzero((sim >= cfg.threshold) & (wmin >= cfg.window_min_threshold))
    c1 = c0
    if len(first):
        k = min(len(first), max(cfg.recenter_min, math.ceil(cfg.recenter_top * len(first))))
        top = first[np.argsort(-sim[first])[:k]]
        c1 = centroid(seg_emb[top], dur[top]) + c0
        c1 = c1 / np.linalg.norm(c1)
    sim, wmin, wsim = scores(c1)

    kept: list[Segment] = []
    rejected: list[tuple[Segment, str]] = []
    for i, ((s, e), (cs, ce)) in enumerate(zip(utts, core)):
        seg = Segment(float(s), float(e), float(sim[i]), float(cs), float(ce), float(wmin[i]))
        if sim[i] < cfg.threshold:
            rejected.append((seg, f"similarity {sim[i]:.3f} < {cfg.threshold}"))
        elif wmin[i] < cfg.window_min_threshold:
            rejected.append((seg, f"lowest window {wmin[i]:.3f} < {cfg.window_min_threshold} (mixed voices?)"))
        elif not cfg.min_length <= e - s <= cfg.max_length:
            rejected.append((seg, f"length {e - s:.2f} s outside {cfg.min_length}-{cfg.max_length}"))
        else:
            kept.append(seg)

    t = np.array(wtimes, dtype=np.float64)
    w = Windows(t[:, 0], t[:, 1], t[:, 0], t[:, 1], t[:, 2].astype(np.int64))
    return Extraction(kept, regions, w, wsim, wsim, cfg.threshold, duration, rejected=rejected)

"""Window scores: adapt to the recording, group voices, re-learn the boundary, smooth.

All functions take L2-normalised embeddings ``emb`` (N, D) and a unit profile vector (D,).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .windows import Windows, region_groups


def cluster_cosine(emb: np.ndarray, distance: float) -> np.ndarray:
    """Average-linkage agglomerative clustering with cosine distance; returns labels."""
    from sklearn.cluster import AgglomerativeClustering

    if len(emb) < 2:
        return np.zeros(len(emb), dtype=np.int64)
    model = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                    distance_threshold=distance)
    return model.fit_predict(emb)


def anchor_adapt(emb: np.ndarray, profile: np.ndarray, threshold: float, margin: float = 0.1,
                 min_anchor: int = 20) -> tuple[np.ndarray, bool]:
    """Average the profile similarity with the similarity to this recording's own target voice.

    Microphone, room and music shift every window of a recording, so the target can drop well
    below its usual similarity. Windows that are certainly the target (raw >= threshold + margin)
    are averaged into a per-recording voice; the score is the mean of the two similarities.
    With fewer than ``min_anchor`` such windows the raw similarity is returned unchanged.

    Returns (score, adapted).
    """
    raw = emb @ profile
    anchor = raw >= threshold + margin
    if int(anchor.sum()) < min_anchor:
        return raw, False
    cv = emb[anchor].mean(axis=0)
    cv /= np.linalg.norm(cv)
    return (raw + emb @ cv) / 2, True


@dataclass
class VoiceGroups:
    """Voices found inside one recording."""

    sizes: list[int]
    """Windows per group, largest first."""
    similarities: list[float]
    """Similarity of each group's mean voice to the profile (same order as ``sizes``)."""
    is_target: list[bool]
    member: np.ndarray = field(repr=False)
    """Group index per window (-1: not grouped). Indexes into ``target_flag``."""
    target_flag: np.ndarray = field(repr=False)
    """Per-group target flag, in the order used by ``member``."""

    @property
    def n_groups(self) -> int:
        return len(self.sizes)

    @property
    def target_windows(self) -> np.ndarray:
        g = self.member >= 0
        out = np.zeros(len(self.member), dtype=bool)
        out[g] = self.target_flag[self.member[g]]
        return out

    @property
    def other_windows(self) -> np.ndarray:
        return (self.member >= 0) & ~self.target_windows


def group_adjust(emb: np.ndarray, score: np.ndarray, profile: np.ndarray, threshold: float, *,
                 distance: float = 0.7, owner_similarity: float = 0.75, band: float = 0.12,
                 candidate_margin: float = 0.25, min_size: int = 10, max_windows: int = 5000,
                 join_similarity: float = 0.3, region: np.ndarray | None = None,
                 region_length: np.ndarray | None = None, vote_max_region: float = 8.0,
                 seed: int = 0) -> tuple[np.ndarray, VoiceGroups | None]:
    """Cluster the voices of the recording and decide target / not-target per group.

    One 1.5 s window of a similar-sounding person can score as high as the target, but the mean
    of many windows of one person is stable. So:

    - windows in the target's group count as the target if score >= threshold - band;
    - windows in another person's group count as the target only if score >= threshold + band;
    - ungrouped windows keep their score.

    Windows of a short region (<= ``vote_max_region`` s) take the majority group of the region.
    Returns (adjusted score, groups) or (score, None) when there is too little to cluster.
    """
    candidate = score > threshold - candidate_margin  # clearly other voices are never clustered
    idx = np.flatnonzero(candidate)
    if len(idx) < 3 * min_size:
        return score, None
    rng = np.random.default_rng(seed)
    sub = idx if len(idx) <= max_windows else np.sort(rng.choice(idx, max_windows, replace=False))
    lab = cluster_cosine(emb[sub], distance)
    labels, sizes = np.unique(lab, return_counts=True)
    big = labels[sizes >= min_size]
    if not len(big):
        return score, None
    cents = np.stack([emb[sub[lab == g]].mean(axis=0) for g in big])
    cents /= np.linalg.norm(cents, axis=1, keepdims=True)
    sims = emb[idx] @ cents.T
    near, near_sim = np.argmax(sims, axis=1), np.max(sims, axis=1)

    member = np.full(len(score), -1, dtype=np.int64)
    flag = np.zeros(len(big), dtype=bool)
    info = []
    for k in range(len(big)):
        members = idx[(near == k) & (near_sim >= join_similarity)]
        member[members] = k
        csim = float(cents[k] @ profile)
        flag[k] = csim >= owner_similarity
        info.append((len(members), round(csim, 3), bool(flag[k])))

    grouped = member >= 0
    own = np.zeros(len(score), dtype=bool)
    own[grouped] = flag[member[grouped]]
    if region is not None and region_length is not None:
        for seg in region_groups(region):
            m = seg[grouped[seg]]
            if len(m) >= 2 and region_length[region[seg[0]]] <= vote_max_region:
                own[m] = own[m].mean() >= 0.5

    eff = score.copy()
    up = grouped & own & (score >= threshold - band)
    down = grouped & ~own & (score < threshold + band)
    eff[up] = np.maximum(eff[up], threshold + 0.01)
    eff[down] = np.minimum(eff[down], threshold - 0.01)
    info.sort(key=lambda x: -x[0])
    vg = VoiceGroups([i[0] for i in info], [i[1] for i in info], [i[2] for i in info], member, flag)
    return eff, vg


def discriminate(emb: np.ndarray, score: np.ndarray, raw: np.ndarray, groups: VoiceGroups | None,
                 threshold: float, *, anchor_margin: float = 0.1, candidate_margin: float = 0.25,
                 min_other: int = 150, min_other_frac: float = 0.05, min_anchor: int = 50,
                 spread: float = 0.2, region: np.ndarray | None = None,
                 region_length: np.ndarray | None = None, vote_max_region: float = 8.0,
                 ) -> tuple[np.ndarray, dict | None]:
    """Learn, inside this recording, a line between the target and the other voices.

    The profile similarity only asks "how close to the target?", so a similar-sounding partner
    scores about the same as the target. Here a logistic regression is trained on

    - positives: windows with raw similarity >= threshold + anchor_margin,
    - negatives: windows of groups judged to be someone else,

    and its probability p is mapped back to a score ``threshold + spread * 2 * (p - 0.5)``.
    Nothing is done when the other groups are small (solo recordings): learning from a few
    other-voice windows also cut away the target's own voice.

    Returns (score, {"positives": n, "negatives": n}) or (score, None) when skipped.
    """
    if groups is None:
        return score, None
    grouped = groups.member >= 0
    pos = raw >= threshold + anchor_margin
    neg = groups.other_windows & ~pos
    if neg.sum() < max(min_other, min_other_frac * grouped.sum()) or pos.sum() < min_anchor:
        return score, None
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(class_weight="balanced", max_iter=2000)
    lr.fit(np.concatenate([emb[pos], emb[neg]]), np.r_[np.ones(pos.sum()), np.zeros(neg.sum())])
    p = lr.predict_proba(emb)[:, 1]
    if region is not None and region_length is not None:
        for seg in region_groups(region):
            if len(seg) >= 2 and region_length[region[seg[0]]] <= vote_max_region:
                p[seg] = p[seg].mean()
    candidate = score > threshold - candidate_margin  # clearly other voices keep their score
    eff = score.copy()
    eff[candidate] = threshold + spread * 2 * (p[candidate] - 0.5)
    return eff, {"positives": int(pos.sum()), "negatives": int(neg.sum())}


def smooth_scores(scores: np.ndarray, w: Windows, k: int = 2, max_dist: float = 2.0) -> np.ndarray:
    """Median over the ``k`` windows on each side, within the same speech region only.

    Smoothing across regions erased the target's short replies between someone else's turns.
    """
    c = w.center
    n = len(scores)
    out = np.empty_like(scores, dtype=np.float64)
    for i in range(n):
        lo, hi = max(0, i - k), min(n, i + k + 1)
        nb = [scores[j] for j in range(lo, hi) if abs(c[j] - c[i]) <= max_dist and w.region[j] == w.region[i]]
        out[i] = float(np.median(nb))
    return out

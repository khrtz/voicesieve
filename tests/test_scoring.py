import numpy as np

from synth import make_voices, turn, unit, windows_of
from voicesieve.scoring import anchor_adapt, cluster_cosine, discriminate, group_adjust, smooth_scores
from voicesieve.windows import make_windows

THR = 0.45


def _conversation(n_target=400, n_similar=300, n_distant=100, seed=0):
    v = make_voices(seed)
    emb = np.concatenate([
        windows_of(v.target, n_target, seed=seed + 1),
        windows_of(v.similar, n_similar, seed=seed + 2),
        windows_of(v.distant, n_distant, seed=seed + 3),
    ]).astype(np.float32)
    who = np.r_[np.zeros(n_target), np.ones(n_similar), np.full(n_distant, 2)].astype(int)
    return v, emb, who


def test_clustering_recovers_separated_voices():
    rng = np.random.default_rng(0)
    centers = [unit(rng.standard_normal(192)) for _ in range(3)]
    emb = np.concatenate([turn(c, 0.8, rng, 40) for c in centers])
    lab = cluster_cosine(emb, 0.7)
    assert len(np.unique(lab)) == 3
    for k in range(3):
        assert len(np.unique(lab[k * 40:(k + 1) * 40])) == 1


def test_same_voice_windows_cluster_together_at_default_distance():
    # windows with cosine 0.62 to their centre: pairwise ~0.38 (distance 0.62 < 0.7)
    v, emb, who = _conversation()
    lab = cluster_cosine(emb[who == 0], 0.7)
    values, counts = np.unique(lab, return_counts=True)
    assert counts.max() >= 0.95 * (who == 0).sum()


def test_anchor_adapt_recovers_a_shifted_recording():
    v = make_voices(0)
    rng = np.random.default_rng(5)
    mic = 0.6 * unit(rng.standard_normal(192))  # the same shift on every window of this recording
    emb = unit(windows_of(v.target, 200, spread=0.75, seed=1) + mic)
    raw = emb @ v.profile
    score, adapted = anchor_adapt(emb, v.profile, threshold=0.4)
    assert adapted
    assert score.mean() > raw.mean() + 0.05
    _, adapted = anchor_adapt(emb[:5], v.profile, threshold=0.4, min_anchor=20)
    assert not adapted


def test_groups_separate_target_from_similar_voice():
    v, emb, who = _conversation()
    raw = emb @ v.profile
    adj, groups = group_adjust(emb, raw, v.profile, THR)
    assert groups is not None
    # group means: the target close to the profile, the similar voice clearly lower (cf. 0.95 / 0.65)
    assert groups.is_target.count(True) == 1
    sims = dict(zip(groups.is_target, groups.similarities))
    assert sims[True] > 0.9 and sims[False] < 0.75
    false_accepts_raw = int(((raw >= THR) & (who == 1)).sum())
    false_accepts_adj = int(((adj >= THR) & (who == 1)).sum())
    misses_adj = int(((adj < THR) & (who == 0)).sum())
    assert false_accepts_raw > 10
    assert false_accepts_adj < false_accepts_raw / 3
    assert misses_adj <= int(((raw < THR) & (who == 0)).sum())


def test_too_few_windows_skip_grouping():
    v, emb, _ = _conversation(10, 5, 0)
    score = emb @ v.profile
    out, groups = group_adjust(emb, score, v.profile, THR)
    assert groups is None and np.array_equal(out, score)


def test_short_regions_vote_as_one_speaker():
    v, emb, who = _conversation()
    raw = emb @ v.profile
    region = np.arange(len(emb)) // 4  # 4 windows per 3-second region
    rlen = np.full(region.max() + 1, 3.0)
    _, groups = group_adjust(emb, raw, v.profile, THR, region=region, region_length=rlen)
    t = groups.target_windows
    for r in np.unique(region):
        m = (region == r) & (groups.member >= 0)
        if m.sum() >= 2:
            assert len(np.unique(t[m])) == 1


def test_discriminator_trains_on_conversation_and_skips_solo():
    v, emb, who = _conversation()
    raw = emb @ v.profile
    adj, groups = group_adjust(emb, raw, v.profile, THR)
    eff, info = discriminate(emb, raw, raw, groups, THR)
    assert info is not None and info["negatives"] >= 150
    assert ((eff >= THR) & (who == 1)).sum() < ((raw >= THR) & (who == 1)).sum()
    assert ((eff >= THR) & (who == 0)).mean() / (who == 0).mean() > 0.9

    solo = emb[who == 0]
    s = solo @ v.profile
    _, g = group_adjust(solo, s, v.profile, THR)
    out, info = discriminate(solo, s, s, g, THR)
    assert info is None and np.array_equal(out, s)


def test_smoothing_stays_inside_a_region():
    w = make_windows([(0.0, 6.0), (6.0, 7.0)], 1.5, 0.75)
    scores = np.full(len(w), 0.6)
    mid = int((w.region == 0).sum()) // 2
    scores[mid] = 0.1  # one bad window in the middle of the first region
    scores[w.region == 1] = 0.1  # a short reply in another region
    out = smooth_scores(scores, w, k=2)
    assert out[mid] == 0.6
    assert np.all(out[w.region == 1] == 0.1)

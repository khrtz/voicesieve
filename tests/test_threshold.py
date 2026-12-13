import numpy as np

from voicesieve.threshold import error_curves, suggest_threshold


def test_threshold_sits_between_separated_distributions():
    rng = np.random.default_rng(0)
    target = rng.normal(0.55, 0.05, 500)
    others = rng.normal(0.35, 0.05, 500)
    t, how = suggest_threshold(target, others)
    assert "miss" in how
    assert 0.42 <= t <= 0.48  # equal spread -> crossing near the midpoint 0.45


def test_threshold_moves_toward_the_narrower_overlap():
    rng = np.random.default_rng(1)
    target = rng.normal(0.55, 0.03, 2000)
    others = rng.normal(0.35, 0.08, 2000)
    t, _ = suggest_threshold(target, others)
    assert t > 0.45  # the wide "others" tail pushes the threshold up


def test_target_only_rule_and_clipping():
    target = np.linspace(0.5, 0.9, 100)
    t, how = suggest_threshold(target)
    assert "10th percentile" in how
    assert np.isclose(t, np.percentile(target, 10) - 0.05)
    assert suggest_threshold(np.full(50, 0.2))[0] == 0.3  # clipped to the lower bound
    assert suggest_threshold(np.full(50, 0.95))[0] == 0.6  # clipped to the upper bound


def test_error_curves_are_monotonic():
    rng = np.random.default_rng(2)
    miss, fa = error_curves(rng.random(100), rng.random(100))
    assert np.all(np.diff(miss) >= 0) and np.all(np.diff(fa) <= 0)

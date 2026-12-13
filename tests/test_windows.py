import numpy as np

from voicesieve.windows import make_windows, region_groups, sample_windows


def test_windows_cover_regions_and_skip_short_ones():
    w = make_windows([(0.0, 0.3), (1.0, 5.0), (6.0, 7.0)], window=1.5, hop=0.75, min_region=0.5)
    assert set(w.region.tolist()) == {1, 2}  # region 0 is shorter than min_region
    r1 = w.region == 1
    assert w.start[r1][0] == 1.0
    assert np.isclose(w.end[r1][-1], 5.0)  # last window aligned to the region end
    assert np.allclose(w.end[r1] - w.start[r1], 1.5)
    # a region shorter than the window gets one window of its own length
    r2 = w.region == 2
    assert r2.sum() == 1 and w.start[r2][0] == 6.0 and w.end[r2][0] == 7.0


def test_owned_spans_tile_each_region():
    w = make_windows([(2.0, 9.3)], window=1.5, hop=0.75)
    assert w.own_start[0] == 2.0 and w.own_end[-1] == 9.3
    assert np.allclose(w.own_end[:-1], w.own_start[1:])
    assert np.all(w.own_end > w.own_start)


def test_sample_windows_end_at_clip_end():
    ws = sample_windows(16000 * 4, 16000, 1.5, 0.75)
    assert ws[0] == (0, 24000)
    assert ws[-1][1] == 64000
    assert sample_windows(100, 16000, 1.5, 0.75) == [(0, 100)]


def test_region_groups_split_at_boundaries():
    g = region_groups(np.array([0, 0, 2, 2, 2, 5]))
    assert [x.tolist() for x in g] == [[0, 1], [2, 3, 4], [5]]

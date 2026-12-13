import numpy as np

from voicesieve.segments import build_turn_segments, split_long, union
from voicesieve.windows import make_windows

SR = 16000


def _silence(seconds):
    return np.zeros(int(seconds * SR), dtype=np.float32)


def test_union_merges_touching_spans():
    assert union([(3, 4), (0, 1), (1, 2)]) == [[0, 2], [3, 4]]


def test_short_gaps_are_joined_and_short_segments_dropped():
    w = make_windows([(0.0, 3.0), (3.5, 6.0), (10.0, 11.0)], 1.5, 0.75)
    decided = np.ones(len(w))
    segs = build_turn_segments(w, decided, decided, 0.5, _silence(20), SR, max_gap=1.0, min_length=1.5, pad=0.3)
    assert len(segs) == 1  # 0-3 and 3.5-6 joined (gap 0.5 s); 10-11 is shorter than 1.5 s
    s = segs[0]
    assert (s.core_start, s.core_end) == (0.0, 6.0)
    assert s.start == 0.0 and np.isclose(s.end, 6.3)  # padding, clipped at 0


def test_only_windows_over_threshold_count():
    w = make_windows([(0.0, 9.0)], 1.5, 0.75)
    decided = np.where(w.center < 4.5, 0.7, 0.2)
    segs = build_turn_segments(w, decided, decided, 0.5, _silence(10), SR, pad=0.0)
    assert len(segs) == 1 and segs[0].core_end <= 5.0
    assert np.isclose(segs[0].similarity, 0.7)


def test_long_segments_split_at_the_quiet_point():
    hop = 0.05
    rms = np.ones(int(300 / hop))
    rms[int(80 / hop): int(81 / hop)] = 0.0  # a pause at 80 s
    pieces = split_long(0.0, 300.0, 120.0, rms, hop)
    assert np.isclose(pieces[0][1], 80.0, atol=0.2)
    assert all(b - a <= 120.0 for a, b in pieces)
    assert pieces[-1][1] == 300.0

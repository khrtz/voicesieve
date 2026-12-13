import warnings

import numpy as np
import pytest

from scenes import conversation, enrollment_audio, overlap_seconds, setup, target_time
from synth import SR, ToneEmbedder, Turn, render, tone_vad
from voicesieve import Profile, TurnConfig, UtteranceConfig, discover, enroll, extract, extract_detailed


@pytest.fixture(scope="module")
def world():
    v, clean, shifted = setup(0)
    profile = enroll(enrollment_audio(0), SR, embedder=clean, vad=tone_vad)
    return v, clean, shifted, profile


def test_enroll_finds_the_voice_and_a_threshold(world):
    v, clean, _, profile = world
    assert profile.embedding @ v.target > 0.98
    assert 0.3 <= profile.threshold <= 0.45
    assert profile.model == clean.name
    assert profile.stats["target"]["n"] > 50


def test_enroll_with_negatives_uses_both_distributions(world):
    v, clean, _, _ = world
    other = render([Turn(0.5, 29.5, (1,))], 30.0, SR, seed=3)
    p = enroll(enrollment_audio(0), SR, negatives=[other], embedder=clean, vad=tone_vad)
    assert "miss" in p.threshold_method
    assert p.stats["others"]["n"] >= 20


def test_profile_roundtrip(tmp_path, world):
    profile = world[3]
    path = tmp_path / "p.json"
    profile.save(path)
    q = Profile.load(path)
    assert np.allclose(q.embedding, profile.embedding, atol=1e-6)
    assert q.threshold == profile.threshold and q.model == profile.model


def _scores(segments, truth):
    found = [(s.core_start, s.core_end) for s in segments]
    tp = overlap_seconds(found, truth)
    return tp / sum(e - s for s, e in truth), tp / max(1e-9, sum(e - s for s, e in found))


def test_turns_in_a_conversation_with_a_similar_voice(world):
    _, _, shifted, profile = world
    turns, dur = conversation(seed=1)
    wav = render(turns, dur, SR, seed=1)
    ex = extract_detailed(wav, SR, profile, TurnConfig(min_length=1.0), embedder=shifted, vad=tone_vad)
    assert ex.adapted and ex.groups is not None and ex.discriminator is not None
    recall, precision = _scores(ex.segments, target_time(turns))
    assert recall > 0.85 and precision > 0.9

    plain = extract(wav, SR, profile, TurnConfig(min_length=1.0, use_groups=False), embedder=shifted, vad=tone_vad)
    _, precision_plain = _scores(plain, target_time(turns))
    assert precision >= precision_plain


def test_regions_can_be_given_instead_of_vad(world):
    _, _, shifted, profile = world
    turns, dur = conversation(seed=2, minutes=2)
    wav = render(turns, dur, SR, seed=2)
    regions = [(t.start, t.end) for t in turns]
    segs = extract(wav, SR, profile, TurnConfig(min_length=1.0), embedder=shifted, regions=regions)
    recall, precision = _scores(segs, target_time(turns))
    assert recall > 0.8 and precision > 0.9


def test_utterances_drop_other_voices_and_mixed_ones(world):
    _, clean, _, profile = world
    turns = [
        Turn(1.0, 6.0, (0,)),      # target only -> kept
        Turn(7.0, 12.0, (1,)),     # similar voice -> similarity too low
        Turn(13.0, 21.5, (0,)),    # target ...
        Turn(21.5, 23.0, (2,)),    # ... then another voice in the same utterance -> lowest window too low
        Turn(24.0, 29.0, (0,)),    # target only -> kept
        Turn(30.0, 33.0, (0,)),
    ]
    wav = render(turns, 34.0, SR, seed=4)
    ex = extract_detailed(wav, SR, profile, UtteranceConfig(), embedder=clean, vad=tone_vad)
    kept = [(round(s.core_start), round(s.core_end)) for s in ex.segments]
    assert kept == [(1, 6), (24, 29), (30, 33)]
    reasons = {round(s.core_start): r for s, r in ex.rejected}
    assert reasons[7].startswith("similarity")
    assert reasons[13].startswith("lowest window")
    assert all(s.window_min is not None for s in ex.segments)


def test_discover_ranks_the_recurring_voice_first():
    v, clean, _ = setup(0)
    recs = []
    for k, partner in enumerate([1, 2, 1]):
        turns, dur = conversation(seed=10 + k, minutes=2, partner=partner)
        recs.append(render(turns, dur, SR, seed=10 + k))
    cands = discover(recs, SR, embedder=clean, vad=tone_vad)
    assert cands[0].profile.embedding @ v.target > 0.95
    assert cands[0].n_recordings == 3


def test_model_mismatch_warns(world):
    profile = world[3]
    other = ToneEmbedder([np.eye(192)[0]])
    other.name = "another-model"
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        extract(np.zeros(SR, np.float32), SR, profile, embedder=other, regions=[])
    assert any("another-model" in str(r.message) for r in rec)


def test_file_input_is_read_and_resampled(tmp_path, world):
    import soundfile as sf

    _, _, shifted, profile = world
    turns, dur = conversation(seed=3, minutes=1.5)
    wav = render(turns, dur, SR, seed=3)
    path = tmp_path / "rec.wav"
    from voicesieve.audio import resample

    sf.write(path, resample(wav, SR, 48000), 48000)
    from_file = extract(path, None, profile, TurnConfig(min_length=1.0), embedder=shifted, vad=tone_vad)
    recall, precision = _scores(from_file, target_time(turns))
    assert recall > 0.8 and precision > 0.9

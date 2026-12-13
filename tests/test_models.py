"""Checks that need torch and model weights. Deselected by default; run with ``pytest -m model``.

They use noise and tones only, so they check shapes, determinism and plumbing, not accuracy.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.model


def _noise(seconds, seed, sr=16000):
    return (0.1 * np.random.default_rng(seed).standard_normal(int(seconds * sr))).astype(np.float32)


def test_ecapa_embeddings_are_unit_and_deterministic():
    pytest.importorskip("speechbrain")
    from voicesieve import EcapaEmbedder

    emb = EcapaEmbedder(device="cpu")
    clips = [_noise(1.5, 0), _noise(0.05, 1), _noise(4.0, 2), _noise(1.5, 0)]
    e = emb.embed(clips)
    assert e.shape == (4, 192)
    assert np.allclose(np.linalg.norm(e, axis=1), 1.0, atol=1e-4)
    assert np.allclose(e[0], e[3], atol=1e-4)  # same clip in another batch position


def test_silero_finds_no_speech_in_silence():
    pytest.importorskip("silero_vad")
    from voicesieve import SileroVAD

    assert SileroVAD()(np.zeros(16000 * 3, np.float32), 16000) == []


def test_pipeline_runs_end_to_end_with_real_models():
    pytest.importorskip("speechbrain")
    pytest.importorskip("silero_vad")
    from voicesieve import EcapaEmbedder, Profile, SileroVAD, TurnConfig, UtteranceConfig, extract

    emb = EcapaEmbedder(device="cpu")
    profile = Profile(emb.embed([_noise(3.0, 5)])[0], threshold=0.45, model=emb.name)
    wav = _noise(10.0, 6)
    regions = [(0.5, 4.0), (5.0, 9.5)]
    for cfg in (TurnConfig(), UtteranceConfig()):
        segs = extract(wav, 16000, profile, cfg, embedder=emb, regions=regions)
        assert isinstance(segs, list)
    assert isinstance(extract(wav, 16000, profile, embedder=emb, vad=SileroVAD()), list)


def test_demucs_uses_the_single_vocals_model_and_is_repeatable():
    pytest.importorskip("demucs")
    from voicesieve.separate import VocalSeparator

    sep = VocalSeparator("htdemucs_ft", device="cpu")
    assert sep.single_model
    wav = _noise(6.0, 7, sr=44100)
    a, sr = sep.vocals(wav, 44100)
    b, _ = sep.vocals(wav, 44100)
    assert sr == 44100 and a.shape == (2, len(wav))
    assert np.array_equal(a, b)
    assert sep.vocals_mono(wav, 44100, 16000).shape == (16000 * 6,)

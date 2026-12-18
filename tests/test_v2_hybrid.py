"""Reference-free hybrid path checks. No gated model or recordings required."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from research.hybrid_v2 import matching as m
from research.hybrid_v2.assets import allowed, cached, read_rttm, rttm
from research.hybrid_v2.metrics import score
from research.hybrid_v2.predict import run_one
from research.hybrid_v2.segmentation import decode, powerset, Segmenter


CFG = json.loads(Path("configs/hybrid_v2.json").read_text(encoding="utf-8-sig"))
SPEC = dict(tracks=3, capacity=2, step=.1, center=.05, duration=2.)


def example():
    return decode(np.eye(7)[[[1] * 8 + [4] * 4 + [2] * 8]], [0], 2., SPEC)


def test_powerset_and_partial_cell():
    np.testing.assert_array_equal(powerset(3, 2),
                                  [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                                   [1, 1, 0], [1, 0, 1], [0, 1, 1]])
    x = decode(np.eye(7)[[[1, 4, 0]]], [0], .19, SPEC)
    np.testing.assert_allclose(x.edges, [0., .1, .19])
    np.testing.assert_array_equal(x.count, [1, 2])
    np.testing.assert_allclose(x.chunks[0].overlap, [0, 1])
    assert x.chunks[0].end == .19
    assert x.chunks[0].posterior.shape == (2, 3)


def test_mixed_speech_cannot_be_a_speaker_prototype():
    a = example()
    audio = np.r_[np.ones(12800), np.zeros(6400), -np.ones(12800)]
    tracks, samples = m.make_tracks(a, audio, CFG)
    assert len(samples) == 2 and np.all(samples[0] == 1) and np.all(samples[1] == -1)
    _, _, _, links = m.observations(tracks, np.eye(2), a, CFG)
    assert len(links) == 1 and links[0][:2] == (0, 1)


def test_permuted_chunks_are_matched_by_evidence():
    a = decode(np.eye(7)[[[1] * 10 + [2] * 10, [1] * 10 + [2] * 10]], [0., 1.], 3., SPEC)
    tracks, _ = m.make_tracks(a, np.ones(48000), CFG)
    q = np.eye(2)[[0, 1, 1, 0]]
    decisions, k, _ = m.map_tracks(tracks, a, q, np.eye(2), [4, 7], np.ones(2), CFG)
    assert [i for i, _ in decisions] == [0, 1, 1, 0]
    out, _ = m.reconstruct(a, m.aggregate(a, tracks, decisions, k), "masks")
    assert [label for _, _, label in out] == ["G000", "G001", "G000"]


def test_rejection_and_insufficient_profiles():
    act = example()
    tracks, _ = m.make_tracks(act, np.ones(32000), CFG)
    decisions = m.assign(tracks, act, np.eye(2), np.array([[.9], [.7]]), CFG)
    assert [x[0] for x in decisions] == [0, -1]
    decisions = m.assign(tracks, act, np.eye(2), np.array([[.1], [-.3]]), CFG)
    assert all(x < 0 for x, _ in decisions)


def test_unresolved_overlap_only():
    act = decode(np.eye(7)[[[4] * 20]], [0], 2., SPEC)
    tracks, samples = m.make_tracks(act, np.ones(32000), CFG)
    assert len(tracks) == 2 and not samples
    decisions = m.assign(tracks, act, np.empty((0, 2)), np.empty((0, 0)), CFG)
    out, meta = m.reconstruct(act, m.aggregate(act, tracks, decisions, 0), "masks")
    assert not out and meta["missing_activity_s"] == pytest.approx(4.)


@pytest.mark.parametrize("mode", ["masks", "top2", "weighted", "single"])
def test_overlapping_rttm_preserves_speaker_seconds(mode):
    act = example()
    tracks, _ = m.make_tracks(act, np.ones(32000), CFG)
    votes = m.aggregate(act, tracks, [(0, 1.), (1, 1.)], 2, mode == "weighted")
    hyp, _ = m.reconstruct(act, votes, mode)
    ref = [(0., 1.2, "first"), (.8, 2., "second")]
    parsed = read_rttm(rttm(hyp, "example"))
    result = score(ref, parsed, 2., 0)
    assert result["der"] == pytest.approx(1/6 if mode == "single" else 0.)


def test_three_simultaneous_and_empty():
    spec = dict(SPEC, capacity=3)
    act = decode(np.eye(8)[[[7, 7]]], [0.], .2, spec)
    assert len(m.reconstruct(act, np.ones((2, 4)), "masks")[0]) == 3
    empty = decode(np.eye(7)[[[0]]], [0.], 0., SPEC)
    assert m.reconstruct(empty, np.empty((0, 0)), "masks")[0] == []


@pytest.mark.parametrize("architecture", ["A", "B", "vad"])
def test_single_file_deployable_paths(tmp_path, monkeypatch, architecture):
    args = SimpleNamespace(assets=None, config=CFG, cache=tmp_path, encoder="test")
    seg = SimpleNamespace(stamp={}, run=lambda *a: (example(), 0.))
    enc = SimpleNamespace(stamp={}, signals=lambda signals: np.eye(len(signals)),
                          windows=lambda wave, windows: np.eye(len(windows)))
    if architecture == "A":
        from research.hybrid_v2 import benchmark
        monkeypatch.setattr(benchmark, "v1", lambda *args: (
            {"probability": np.ones(63)}, [(0., 1.), (1., 2.)], np.eye(2), None, None, None))
    hyp, diag = run_one(args, enc, seg, np.ones(32000), "demo", architecture)
    assert hyp and diag["n_clusters"] == 2
    if architecture != "vad":
        assert diag["unresolved"] == 0
        assert score([(0., 1.2, "a"), (.8, 2., "b")], hyp, 2., 0.)["der"] == 0.


def test_content_addressed_cache_and_protocol_rejection(tmp_path):
    a = cached(tmp_path, "audio", {"file": "a", "rate": 1}, lambda: {"x": 1})
    b = cached(tmp_path, "audio", {"rate": 1, "file": "a"}, lambda: pytest.fail("cache miss"))
    c = cached(tmp_path, "audio", {"file": "a", "rate": 2}, lambda: {"x": 2})
    assert a["x"] == b["x"] != c["x"]
    with pytest.raises(ValueError):
        allowed("data/DAI-ASR-I18N/input")
    bad = tmp_path / "weights.bin"
    bad.write_bytes(b"not a trusted checkpoint")
    with pytest.raises(ValueError):
        Segmenter(bad)


def test_posterior_decisions_are_not_smoothed_twice():
    from research.hybrid_v2.assets import render
    windows = [(0., 1.), (1., 2.), (2., 3.), (3., 4.)]
    labels = np.array([0, 1, 0, 0])
    assert len(render(windows, labels, {})) == 1
    assert len(render(windows, labels, {"timeline": "raw"})) == 3

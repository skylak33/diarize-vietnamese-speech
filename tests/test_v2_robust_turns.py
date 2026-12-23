from types import SimpleNamespace

import numpy as np
import pytest

from research.hybrid_v2.metrics import score
from research.hybrid_v2.noise_stress import control_clips
from research.hybrid_v2.robust_turns import (
    change_point, confidence, corroborate, floor_intervals, frame_power, recurrent, repair, trim,
)


def observations():
    times = np.arange(10, dtype=float)
    return np.repeat(np.eye(2), 5, axis=0), np.column_stack((times, times + 1))


def posterior(duration, a, b, p):
    edges = np.arange(0, duration + .05, .1)
    return SimpleNamespace(edges=edges, chunks=[], overlap=((edges[:-1] >= a) & (edges[:-1] < b)) * p)


def test_coherent_turn_preserves_silences_and_does_not_overwrite_input():
    x, w = observations()
    wave = np.random.default_rng(42).normal(size=160000)
    hyp = [(0., 3., "speaker"), (4., 9., "speaker")]
    power = frame_power(wave)
    act = posterior(10, 4., 6., .8)
    fixed, trace = repair(hyp, power, x, w, act)
    assert trace["reason"] == "split" and trace["direction_cosine"] == pytest.approx(1)
    assert fixed == [(0., 3., "speaker"), (4., 5., "speaker"), (5., 9., "speaker_next")]
    assert len(hyp) == 2 and score(hyp, fixed, 10., 0.)["speech_f1"] == 1
    assert repair(fixed, power, x, w, act)[0] == fixed
    assert repair(hyp, np.zeros_like(power), x, w, act)[0] == hyp


def test_reject_weak_or_inconsistent_change_and_bad_features():
    x, w = observations()
    assert change_point(x[:7], w[:7])[0] is None
    assert change_point(x * 0, w)[0] is None
    assert change_point(np.ones_like(x), w)[0] is None
    assert change_point(np.tile(np.eye(2), (5, 1)), w)[0] is None
    with pytest.raises(ValueError):
        change_point(x, w[::-1])
    with pytest.raises(ValueError):
        change_point(x[:-1], w)
    with pytest.raises(ValueError):
        change_point(x * np.nan, w)


def test_frame_confidence_integrates_partial_frame_duration():
    act = SimpleNamespace(edges=np.array([0., .4, 1.]), overlap=np.array([0., 1.]))
    assert confidence(act, .3, .7) == pytest.approx(.75)


def test_bridge_needs_two_distinct_turns_without_third_voice():
    act = posterior(6, 2, 4, .9)
    primary = [(0., 3., "a"), (3., 6., "b")]
    out, info = recurrent(primary, [], 6., act)
    assert info["bridges"] == 1
    assert out == [(0., 4., "a"), (2., 6., "b")]
    for h in ([(0., 6., "a")], primary + [(2.5, 3.5, "c")],
              [(0., 2., "a"), (4., 6., "b")], []):
        assert recurrent(h, [], 6., act)[0] == sorted(h)
    assert recurrent(primary, [], 6., posterior(6, 2, 4, .55))[0] == primary


def test_recurrence_restores_distant_pair_and_rejects_weak_singleton():
    primary = [(0., 4., "p"), (4., 8., "q"), (8., 26., "p")]
    local = [(a, b, "x" if s == "p" else "y") for a, b, s in primary]
    act = posterior(26, 19, 20, .95)
    assert recurrent(primary, local + [(2., 3., "y")], 26, act)[0] == primary
    pairs = [(2., 3., "y"), (9., 10., "y"), (19., 20., "y")]
    out, info = recurrent(primary, local + pairs, 26, act)
    assert info["distant"] == 1 and info["accepted"] == 3
    assert out == sorted(primary + [(a, b, "q") for a, b, _ in pairs])


def test_control_clips_are_paired_and_deterministic():
    x = np.random.default_rng(4).normal(scale=.04, size=165000)
    clips = dict(control_clips(x, 12))
    assert len(clips["clean"]) == 160000
    for name, clip in control_clips(x, 12):
        np.testing.assert_array_equal(clips[name], clip)
    for db in (5, 10):
        residual = clips[f"awgn_{db}dB"] - clips["clean"]
        measured = 20 * np.log10(np.linalg.norm(clips["clean"]) / np.linalg.norm(residual))
        assert measured == pytest.approx(db, abs=.0001)


def test_split_requires_second_voice_in_same_chunk_or_close_overlap():
    x, w = observations()
    power = np.ones(400)
    hyp = [(0., 10., "p")]
    act = posterior(10, 8, 9, .99)
    fixed, trace = repair(hyp, power, x, w, act)
    assert fixed == hyp and trace["reason"] == "unconfirmed"
    times = (act.edges[1:] + act.edges[:-1]) / 2
    chunk = SimpleNamespace(start=0., end=10., times=times, offset=0,
                            singles=np.column_stack([times < 5., times >= 5.]).astype(float))
    act.chunks = [chunk]
    assert corroborate(act, 5.) == "solo"
    assert repair(hyp, power, x, w, act)[1]["reason"] == "split"
    chunk.singles[:, 1] = 0
    assert corroborate(act, 5.) is None


def test_duplicate_legacy_tail_is_one_observation():
    x, w = observations()
    assert change_point(np.vstack([x, x[-1]]), np.vstack([w, w[-1]])) == change_point(x, w)


def test_quiet_floor_requires_duration_silero_disagreement_and_stationarity():
    power = np.r_[np.ones(20), np.full(20, 10.)]
    assert floor_intervals(power, [(0., .3, "v")], 1.) == [(.3, .5, "floor")]
    assert not floor_intervals(power, [(0., 1., "v")], 1.)
    assert not floor_intervals(np.zeros(50), [], 1.)
    assert not floor_intervals(np.arange(1, 41), [], 1.)
    assert not floor_intervals(power[:35], [], 1.)
    assert not len(frame_power(np.array([])))
    with pytest.raises(ValueError):
        frame_power(np.array([np.inf]))


def test_floor_does_not_remove_overlaps_or_a_whole_identity():
    hyp = [(0., 2., "a"), (.5, 1., "b")]
    assert trim(hyp, [(0., 1.5, "q")], 2.) == [(.5, 1., "a"), (.5, 1., "b"), (1.5, 2., "a")]
    assert trim(hyp[:1], [(0., 2., "q")], 2.) == hyp[:1]

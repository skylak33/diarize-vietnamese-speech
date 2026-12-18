"""Synthetic checks of the three-stream selector. No audio or checkpoints."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from research.hybrid_v2.selection import LOCAL, SILERO, VAD, choose, distance, heldout_choices, policies


CFG = json.loads(Path("configs/hybrid_adaptive.json").read_text(encoding="utf-8-sig"))
VAD_TURNS = [(0., 2., "A"), (2., 4., "B")]
SILERO_TURNS = [(0., 2., "speaker-91"), (2., 4., "speaker-12")]
LOCAL_TURNS = [(0., 2.4, "y"), (1.6, 4., "x")]


def test_distance_matches_permuted_labels_across_all_turns():
    left = [(0., 2., "a"), (1., 3., "b")]
    right = [(1., 3., "a"), (0., 1., "b"), (1., 2., "b")]
    assert distance(left, right, 4.) == 0.
    extra = right + [(2., 3., "third")]
    # Eight matched speaker-seconds across both sides, one unmatched.
    assert distance(left, extra, 4.) == pytest.approx(1 / 9)
    assert distance(extra, left, 4.) == pytest.approx(1 / 9)
    assert distance(VAD_TURNS, [(0., 4., "one")], 4.) == pytest.approx(.5)


@pytest.mark.parametrize("duration", [0., 4.])
def test_silence_is_finite_and_ties_prefer_vad(duration):
    assert distance([], [], duration) == 0.
    streams = {SILERO: [], VAD: [], LOCAL: []}
    hyp, report = choose(streams, duration, CFG)
    assert hyp == [] and report["selected"] == VAD
    assert report["predicted_overlap_fraction"] == 0.
    json.dumps(report, allow_nan=False)


def test_empty_stream_fallback_and_excess_speech_gate():
    assert distance([], SILERO_TURNS, 4.) == 1.
    streams = {VAD: [], SILERO: [], LOCAL: LOCAL_TURNS[:1]}
    assert choose(streams, 4., CFG, "gate")[0] == streams[LOCAL]
    streams = {VAD: [(0., 5., "a")], SILERO: [(0., 4., "b")], LOCAL: [(0., 4., "c")]}
    assert choose(streams, 5., CFG, "gate")[1]["selected"] == SILERO


def test_sustained_overlap_gate_keeps_local_labels_and_rejects_excess_speakers():
    streams = {VAD: VAD_TURNS, SILERO: SILERO_TURNS, LOCAL: LOCAL_TURNS}
    decisions, trace = policies(streams, 4., CFG)
    assert trace["predicted_overlap_fraction"] == pytest.approx(.2)
    assert decisions["gate"] == LOCAL and decisions["agreement"] == VAD
    hyp, report = choose(streams, 4., CFG, "refine_gate")
    assert hyp == LOCAL_TURNS and report["selected"] == LOCAL
    streams[LOCAL] = [(0., 2.4, "y"), (1.6, 3., "x"), (3., 3.5, "z"), (3.5, 4., "w")]
    assert choose(streams, 4., CFG, "gate")[1]["selected"] == VAD


def test_overlap_too_short_to_switch_stream_can_still_refine_primary():
    streams = {VAD: VAD_TURNS, SILERO: SILERO_TURNS, LOCAL: [(0., 2.2, "y"), (1.8, 4., "x")]}
    assert choose(streams, 4., CFG, "gate")[0] == VAD_TURNS
    hyp, report = choose(streams, 4., CFG, "refine_gate")
    assert hyp == [(0., 2.2, "A"), (1.8, 4., "B")]
    assert report["selected"] == VAD
    assert report["overlap_refine_added_s"] == pytest.approx(.4)


def test_heldout_corpus_cannot_choose_its_own_policy():
    groups = {"a1": "a", "a2": "a", "b1": "b"}
    pool = ["always_vad", "gate"]
    decisions = {k: {"always_vad": VAD, "gate": LOCAL} for k in groups}
    scores = {("a1", VAD): 0., ("a1", LOCAL): 2.,
              ("a2", VAD): 1., ("a2", LOCAL): 1.,
              ("b1", VAD): 3., ("b1", LOCAL): 1.}
    assert heldout_choices(groups, scores, decisions, pool) == {"a": "gate", "b": "always_vad"}
    scores["a1", VAD] = scores["a2", VAD] = 100.
    assert heldout_choices(groups, scores, decisions, pool) == {"a": "gate", "b": "gate"}
    scores["b1", VAD] = scores["b1", LOCAL]
    assert heldout_choices(groups, scores, decisions, pool)["a"] == pool[0]
    with pytest.raises(ValueError):
        heldout_choices({"a1": "a", "a2": "a"}, scores, decisions, pool)


def test_select_one_combines_three_consensus_streams_without_reference(monkeypatch):
    from research.hybrid_v2 import benchmark, predict

    args = SimpleNamespace(assets=object(), encoder="ft10", policy="refine_vad")
    encoder, seg, wave = object(), object(), range(4 * 16000)
    windows, features, labels = [(0., 2.), (2., 4.)], object(), [1, 0]
    v1 = Mock(return_value=(None, windows, features, None, None, None))
    cluster = Mock(return_value=(labels, {}))
    render = Mock(return_value=SILERO_TURNS)
    local_info = {"n_clusters": 2}
    run = Mock(side_effect=[(VAD_TURNS, {}), (LOCAL_TURNS, local_info)])
    monkeypatch.setattr(benchmark, "v1", v1)
    monkeypatch.setattr(predict, "cluster", cluster)
    monkeypatch.setattr(predict, "render", render)
    monkeypatch.setattr(predict, "run_one", run)
    hyp, report = predict.select_one(args, encoder, seg, wave, "synthetic")
    v1.assert_called_once_with(args, {"audio_sha256": "synthetic"}, wave, encoder)
    cluster.assert_called_once_with(features, windows, "consensus", assets=args.assets,
                                    encoder=args.encoder, duration=4.)
    render.assert_called_once_with(windows, labels, {})
    assert run.call_args_list == [call(args, encoder, seg, wave, "synthetic", mode, "consensus")
                                 for mode in ("vad", "B")]
    assert hyp == [(0., 2.4, "A"), (1.6, 4., "B")]
    assert report["selected"] == VAD and report["policy"] == args.policy
    assert report["local_track_info"] == local_info
    assert report["overlap_refine_added_s"] == pytest.approx(.8)

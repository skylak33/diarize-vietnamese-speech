from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from research.hybrid_v2 import robust_turns as rt
from research.hybrid_v2.selection import VAD


def legacy_variants(streams, wave, embeddings, windows, activity, cfg):
    duration = len(wave) / 16000
    decisions, trace = rt.policies(streams, duration, cfg)
    baseline, info = rt.apply_policy(streams, duration, decisions, trace, "refine_agreement")
    selected = decisions["agreement"]
    primary = streams[selected]
    power = rt.frame_power(wave)
    fixed, split = rt.repair(primary, power, embeddings, windows, activity)
    local = streams[rt.LOCAL]
    if selected == rt.LOCAL:
        overlap, details = primary, {"kept_local": True}
    else:
        overlap, details = rt.recurrent(primary, local, duration, activity)
    if fixed is primary:
        noise, joint, combined = baseline, overlap, details
    else:
        noise = fixed
        joint, combined = rt.recurrent(fixed, local, duration, activity)
    quiet = rt.floor_intervals(power, streams[rt.SILERO], duration)
    combined = dict(combined, floor_candidate_s=sum(b - a for a, b, _ in quiet))
    return (dict(v2=baseline, v2_overlap=overlap, v2_noise=rt.trim(noise, quiet, duration),
                 v2_guarded=joint, v2_joint=rt.trim(joint, quiet, duration)),
            dict(selected=info["selected"], split=split, overlap=details, joint=combined))


def setup_stages(monkeypatch, selected, split):
    primary = [(0., 4., "p")]
    streams = {VAD: primary, rt.SILERO: [(1., 4., "sil")], rt.LOCAL: [(0., 4., "local")]}
    if selected == rt.LOCAL:
        streams[rt.LOCAL] = primary
    baseline = [(0., 4., "p"), (1., 2., "old_refinement")]
    quiet = [(0., .5, "floor")]
    calls = []

    def repair(hyp, power, embeddings, windows, activity):
        calls.append("split")
        return ([(0., 2., "p"), (2., 4., "p_next")], {"reason": "split"}) if split else (hyp, {"reason": "unconfirmed"})

    def overlap(hyp, local, duration, activity):
        calls.append("overlap")
        return sorted([*hyp, (2., 3., "added")]), {"accepted": 1}

    def trim(hyp, floor, duration):
        calls.append("floor")
        assert floor == quiet
        return [(max(.5, a), b, s) for a, b, s in hyp if b > .5]

    monkeypatch.setattr(rt, "policies", lambda *a: ({"agreement": selected}, {}))
    monkeypatch.setattr(rt, "apply_policy", lambda *a: (baseline, {"selected": selected}))
    monkeypatch.setattr(rt, "frame_power", lambda wave: np.ones(160))
    monkeypatch.setattr(rt, "repair", repair)
    monkeypatch.setattr(rt, "recurrent", overlap)
    monkeypatch.setattr(rt, "floor_intervals", lambda *a: quiet)
    monkeypatch.setattr(rt, "trim", trim)
    inputs = (streams, np.ones(64000), np.eye(2), np.array([[0., 2.], [2., 4.]]), SimpleNamespace(), {})
    return inputs, primary, baseline, calls


@pytest.mark.parametrize("selected", [VAD, rt.LOCAL])
@pytest.mark.parametrize("split", [False, True])
def test_legacy_predictions_and_trace_are_unchanged(monkeypatch, selected, split):
    args, _, _, _ = setup_stages(monkeypatch, selected, split)
    expected, trace = legacy_variants(*args)
    actual, actual_trace = rt.variants(*args)
    assert tuple(actual) == tuple(expected)
    assert actual == expected
    assert actual_trace == trace
    extended, extended_trace = rt.variants(*args, component_ablation=True)
    assert {name: extended[name] for name in rt.SYSTEMS} == expected
    assert {key: extended_trace[key] for key in trace} == trace
    assert "component_ablation" in extended_trace


@pytest.mark.parametrize("selected", [VAD, rt.LOCAL])
@pytest.mark.parametrize("split", [False, True])
def test_all_eight_arms_use_the_same_primary_and_stage_order(monkeypatch, selected, split):
    args, primary, baseline, _ = setup_stages(monkeypatch, selected, split)
    outputs, _ = rt.variants(*args, component_ablation=True)
    keys = {f"ablation_s{s}_o{o}_f{f}" for s, o, f in product((0, 1), repeat=3)}
    assert set(rt.COMPONENT_SYSTEMS) == keys
    assert set(outputs) == set(rt.SYSTEMS) | keys
    assert outputs["ablation_s0_o0_f0"] == primary
    assert outputs["ablation_s0_o0_f0"] != baseline
    assert outputs["ablation_s1_o1_f1"] == outputs["v2_joint"]
    for s, o, f in product((0, 1), repeat=3):
        expected = [(0., 2., "p"), (2., 4., "p_next")] if s and split else list(primary)
        if o and (selected != rt.LOCAL or (s and split)):
            expected = sorted([*expected, (2., 3., "added")])
        if f:
            expected = [(max(.5, a), b, label) for a, b, label in expected if b > .5]
        assert outputs[f"ablation_s{s}_o{o}_f{f}"] == expected


def test_optional_ablation_does_not_mutate_inputs_or_recompute_split(monkeypatch):
    args, _, _, calls = setup_stages(monkeypatch, VAD, True)
    before = deepcopy(args)
    rt.variants(*args, component_ablation=True)
    assert args[0] == before[0]
    for index in (1, 2, 3):
        np.testing.assert_array_equal(args[index], before[index])
    assert args[5] == before[5]
    assert calls.count("split") == 1


def test_opt_in_and_default_are_repeatable(monkeypatch):
    args, _, _, _ = setup_stages(monkeypatch, rt.LOCAL, True)
    original = rt.variants(*args)
    first = rt.variants(*args, component_ablation=True)
    second = rt.variants(*args, component_ablation=True)
    assert first == second
    assert rt.variants(*args) == original

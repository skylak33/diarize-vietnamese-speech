"""The synthetic remote proposal below tests the cross_check interface in isolation."""
from types import SimpleNamespace

import numpy as np

from research.hybrid_v2.overlap_gating import cross_check
from research.hybrid_v2.robust_turns import recurrent


def observations():
    # A supported turn crossing [1, 3) and a separate, short count peak [5, 5.25).
    prob = np.zeros(28)
    prob[4:12] = .9
    prob[20] = .9
    chunk = SimpleNamespace(offset=0, masks=np.ones((28, 2), bool), weights=np.ones(28))
    return SimpleNamespace(edges=np.arange(29) / 4., overlap=prob, chunks=[chunk])


def test_historical_count_allows_unrelated_proposal():
    base = [(0., 2., "A"), (2., 7., "B")]
    act = observations()
    legacy, trace = recurrent(base, [], 7., act)
    assert trace["bridges"] == 1
    assert legacy == [(0., 3., "A"), (1., 7., "B")]
    # Inject a second proposal, not produced by recurrent. This is not a
    # claim that these intermediate inputs occur in a real replay.
    proposed = legacy + [(5., 5.25, "A")]
    with_count, _ = cross_check(base, proposed, base, [], [], act, 7., [], trace["bridges"])
    without_count, _ = cross_check(base, proposed, base, [], [], act, 7., [], 0)
    for name in ("v3_rescue", "v3_confirmed"):
        assert (5., 5.25, "A") in with_count[name]
        assert without_count[name] == base


def _run(events, quiet=(), *, pair="B", act=None):
    base = [(0., 7., "A")]
    legacy = base + [(1., 3., pair)]
    return cross_check(base, legacy, base, [], quiet, act or observations(),
                       7., [], bridges=1, bridge_events=events)


def _event(a, b, pair=("A", "B")):
    return {"start": a, "end": b, "pair": list(pair)}


def test_missing_remote_and_wrong_pair_veto_both_local_modes():
    for events, reason in [
        ([], "no_bridge"),
        ([_event(3., 4.)], "no_bridge"),
        ([_event(1., 3., ("A", "C"))], "wrong_pair"),
    ]:
        outputs, trace = _run(events)
        assert set(outputs) == {"v3_rescue_local", "v3_confirmed_local"}
        assert all(hyp == [(0., 7., "A")] for hyp in outputs.values())
        assert trace["rescued_s"] == 0.
        assert [x["reason"] for x in trace["decisions"]] == [reason]


def test_local_match_is_unordered_and_clips_at_both_ends():
    events = [_event(.75, 1.125, ("B", "A")), _event(2.875, 3.125)]
    outputs, trace = _run(events)
    assert trace["rescued_s"] == .25
    assert [r["reason"] for r in trace["decisions"]] == ["matched", "no_bridge", "matched"]
    for hyp in outputs.values():
        assert hyp == [(0., 7., "A"), (1., 1.125, "B"), (2.875, 3., "B")]


def test_local_quiet_acoustic_and_identity_veto_remain_in_force():
    act = observations()
    act.overlap[9] = 0.
    act.chunks[0].masks[10, 1] = False
    outputs, _ = _run([_event(1., 3.)], quiet=[(1.25, 2., "floor")], act=act)
    for hyp in outputs.values():
        assert hyp == [(0., 7., "A"), (1., 1.25, "B"), (2., 2.25, "B"), (2.75, 3., "B")]
    base = [(0., 7., "A")]
    outputs, _ = cross_check(base, base + [(1., 3., "B")], base, [(1., 3., "local")],
                             [], act, 7., [dict(local_id="local", global_id="C")],
                             bridge_events=[_event(1., 3.)])
    assert all(hyp == base for hyp in outputs.values())


def test_emitted_spans_exclude_holes_and_remote_proposals():
    base = [(0., 1.875, "A"), (2., 7., "B")]
    act = observations()
    legacy, trace = recurrent(base, [], 7., act, collect_bridges=True)
    assert trace["bridges"] == 1
    assert trace["bridge_events"] == [
        dict(_event(1., 1.875), bridge_index=0),
        dict(_event(2., 3.), bridge_index=0),
    ]
    outputs, info = cross_check(base, legacy + [(5., 5.25, "A")], base, [], [], act,
                                7., [], bridge_events=trace["bridge_events"])
    assert info["rescued_s"] == 1.875
    assert all(hyp == legacy for hyp in outputs.values())


def test_variants_keep_legacy_rttm_and_follow_post_split_pairs(monkeypatch):
    from research.hybrid_v2 import robust_turns as rt
    from research.hybrid_v2.assets import rttm
    from research.hybrid_v2.selection import VAD

    base = [(0., 2., "A"), (2., 7., "B")]
    streams = {VAD: base, rt.SILERO: base, rt.LOCAL: []}
    act = observations()
    args = (streams, np.zeros(7 * 16000), None, None, act, {})
    monkeypatch.setattr(rt, "policies", lambda *a: ({"agreement": VAD}, {}))
    monkeypatch.setattr(rt, "apply_policy", lambda *a: (base, {"selected": VAD}))
    for fixed, pair in ((base, ["A", "B"]), ([(0., 2., "X"), (2., 7., "Y")], ["X", "Y"])):
        monkeypatch.setattr(rt, "repair", lambda *a: (fixed, {}))
        old, before = rt.variants(*args, component_ablation=True, v3_cross_check=True)
        new, after = rt.variants(*args, component_ablation=True, v3_local_bridge=True)
        assert "bridge_events" not in before["joint"]
        assert after["joint"]["bridge_events"][0]["pair"] == pair
        assert set(new) - set(old) == {"v3_rescue_local", "v3_confirmed_local"}
        for name in old:
            assert rttm(old[name], "clip") == rttm(new[name], "clip")
        assert after["v3_local_bridge"]["rescued_s"] == 2.
        assert after["v3_cross_check"] == before["v3_cross_check"]


def test_joint_addition_is_independent_of_rescue_permission():
    base = [(0., 7., "A")]
    joint = base + [(1., 2., "B")]
    legacy = base + [(1., 1.5, "B")]
    outputs, _ = cross_check(base, legacy, joint, [], [], observations(), 7., [],
                             bridges=1, bridge_events=[])
    assert outputs["v3_rescue_local"] == joint
    assert outputs["v3_confirmed_local"] == legacy


def test_replay_pairs_local_modes_with_their_own_controls(tmp_path):
    import json
    from research.hybrid_v2.metrics import score
    from research.hybrid_v2.robust_replay import write_v3_pairs

    systems = ("v3_rescue", "v3_confirmed", "v3_rescue_local", "v3_confirmed_local")
    ref = [(0., 2., "a")]
    rows = []
    for i, corpus in enumerate(["ELAN_review_rev2", "ViMD_noise"] + ["ViYT-Diar"] * 8):
        for name in ("ablation_s1_o0_f1", "ablation_s1_o1_f1", *systems):
            hyp = ref + ([(0., 1., "b")] if name == "v3_rescue" else [])
            rows.append(dict(corpus=corpus, group=str(i), recording=str(i), collar=0.,
                             duration=2., system=name, audio_sha256=str(i), reference_sha256=str(i),
                             **score(ref, hyp, 2., 0.)))
    write_v3_pairs(rows, systems, tmp_path)
    pairs = json.loads((tmp_path / "v3_paired.json").read_text())
    for name in ("v3_rescue", "v3_confirmed"):
        subset = {r["scope"]: r for r in pairs if r["baseline"] == name}
        assert subset["full"]["n_shared"] == 10
        assert subset["without_long_source"]["n_shared"] == 9
        assert subset["human"]["n_groups"] == 9
        for row in subset.values():
            assert row["system"] == name + "_local"
            expected = -.5 if name == "v3_rescue" else 0.
            assert row["delta"] == row["ci_low"] == row["ci_high"] == expected

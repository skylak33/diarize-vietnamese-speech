from types import SimpleNamespace
from pathlib import Path
import json
import unittest

import numpy as np

from research.hybrid_v2.matching import reconstruct
from research.hybrid_v2.metrics import _intervals
from research.hybrid_v2.overlap_refine import _union
from research.hybrid_v2.robust_turns import recurrent, trim, variants
from research.hybrid_v2.overlap_gating import recover


MODES = ("posterior", "joint", "hysteresis")


def activity(duration, local, spans=(), step=.1, *, chunks=True):
    n = round(duration / step)
    edges = np.linspace(0., duration, n + 1)
    times = (edges[:-1] + edges[1:]) / 2
    overlap = np.zeros(n)
    for a, b, value in spans:
        overlap[(times >= a) & (times < b)] = value
    labels = sorted({s for _, _, s in local})
    masks = np.column_stack([
        np.array([any(a <= t < b and s == label for a, b, s in local) for t in times])
        for label in labels
    ]) if labels else np.zeros((n, 0), dtype=bool)
    chunk = SimpleNamespace(
        start=0., end=float(duration), offset=0, times=times, masks=masks,
        weights=np.ones(n), counts=masks.sum(axis=1), overlap=overlap.copy(),
        singles=masks.astype(float) * (masks.sum(axis=1) == 1)[:, None],
        posterior=masks.astype(float), confidence=np.ones(n), speech=masks.any(axis=1),
    )
    return SimpleNamespace(
        edges=edges, times=times, overlap=overlap,
        speech=masks.any(axis=1).astype(float), count=masks.sum(axis=1),
        support=np.ones(n), chunks=[chunk] if chunks else [],
    )


def pair_fixture(extra=((2., 3., "y"), (9., 10., "y")), duration=12.):
    primary = [(0., 4., "p"), (4., 8., "q"), (8., duration, "p")]
    local = [(a, b, "x" if s == "p" else "y") for a, b, s in primary] + list(extra)
    return primary, local


def overlap_seconds(hyp, duration):
    return sum(b - a for a, b, _, q, _ in _intervals([], hyp, duration, 0., None)
               if len(q) >= 2)


def active_at(hyp, t):
    return {s for a, b, s in hyp if a <= t < b}


def test_frame_roundoff_does_not_create_subnanosecond_speaker():
    primary = [(0., 2., "A"), (2., 4., "B")]
    local = [(0., 2., "x"), (.6, .7, "y"), (2., 4., "y")]
    chunk = SimpleNamespace(offset=0, masks=np.array([[1, 0], [1, 1]]), weights=np.ones(2))
    act = SimpleNamespace(edges=[0., np.nextafter(.7, -np.inf), 4.],
                          overlap=[0., 1.], chunks=[chunk])
    for mode in MODES:
        hyp, trace = recover(primary, local, 4., act, mode=mode)
        assert hyp == primary
        assert trace["added_s"] == 0.


class TestLegacyMechanisms(unittest.TestCase):
    def test_repeated_pair_bypasses_zero_overlap_probability(self):
        primary, local = pair_fixture()
        out, trace = recurrent(primary, local, 12., activity(12., local))
        self.assertEqual(trace["accepted"], 2)
        self.assertAlmostEqual(overlap_seconds(out, 12.), 2.)

    def test_bridge_turn_transition_needs_no_local_identity_evidence(self):
        primary = [(0., 3., "a"), (3., 6., "b")]
        act = activity(6., [], [(2., 4., .9)])
        out, trace = recurrent(primary, [], 6., act)
        self.assertEqual(trace["bridges"], 1)
        self.assertEqual(out, [(0., 4., "a"), (2., 6., "b")])

    def test_second_voice_shields_a_quiet_interval_from_floor_trimming(self):
        primary, local = pair_fixture()
        quiet = [(2., 3., "floor")]
        out, _ = recurrent(primary, local, 12., activity(12., local))
        self.assertEqual(active_at(trim(primary, quiet, 12.), 2.5), set())
        self.assertEqual(active_at(trim(out, quiet, 12.), 2.5), {"p", "q"})

    def test_stable_vote_tie_depends_on_label_order(self):
        act = SimpleNamespace(
            count=np.array([2]), speech=np.array([1.]), overlap=np.array([1.]),
            edges=np.array([0., 1.]),
        )
        votes = np.array([[1., .5, .5]])
        original, _ = reconstruct(act, votes, "weighted")
        permuted, _ = reconstruct(act, votes[:, [0, 2, 1]], "weighted")
        renaming = {"G000": "G000", "G001": "G002", "G002": "G001"}
        restored = sorted((a, b, renaming[s]) for a, b, s in permuted)
        self.assertNotEqual(original, restored)
        self.assertEqual({s for _, _, s in original}, {"G000", "G001"})
        self.assertEqual({s for _, _, s in restored}, {"G000", "G002"})


class TestGatedRecovery(unittest.TestCase):
    def test_repeated_false_pairs_cannot_replace_frame_evidence(self):
        primary, local = pair_fixture()
        for mode in MODES:
            with self.subTest(mode=mode):
                out, _ = recover(primary, local, 12., activity(12., local), mode=mode)
                self.assertEqual(out, primary)

    def test_no_bridge_for_sequential_turn_with_false_count_evidence(self):
        primary = [(0., 3., "a"), (3., 6., "b")]
        for mode in MODES:
            with self.subTest(mode=mode):
                out, _ = recover(primary, [], 6., activity(6., [], [(2., 4., .99)]), mode=mode)
                self.assertEqual(out, primary)

    def test_true_two_speaker_overlap_is_recovered(self):
        primary, local = pair_fixture()
        act = activity(12., local, [(2., 3., .95), (9., 10., .95)])
        for mode in MODES:
            with self.subTest(mode=mode):
                out, _ = recover(primary, local, 12., act, mode=mode)
                self.assertAlmostEqual(overlap_seconds(out, 12.), 2.)
                self.assertEqual(active_at(out, 2.5), {"p", "q"})
                self.assertEqual(active_at(out, 9.5), {"p", "q"})

    def test_supported_short_backchannel_is_not_dropped(self):
        primary, local = pair_fixture(extra=((2., 2.1, "y"),))
        act = activity(12., local, [(2., 2.1, .95)])
        for mode in MODES:
            with self.subTest(mode=mode):
                out, _ = recover(primary, local, 12., act, mode=mode)
                self.assertAlmostEqual(overlap_seconds(out, 12.), .1)
                self.assertEqual(active_at(out, 2.05), {"p", "q"})

    def test_cannot_restore_floor_trimmed_speech(self):
        primary, local = pair_fixture()
        quiet = [(2., 3., "floor")]
        act = activity(12., local, [(2., 3., .95), (9., 10., .95)])
        for mode in MODES:
            with self.subTest(mode=mode):
                out, _ = recover(primary, local, 12., act, quiet=quiet, mode=mode)
                self.assertEqual(active_at(out, 2.5), set())
                self.assertEqual(active_at(out, 9.5), {"p", "q"})

    def test_existing_true_overlap_survives_quiet_floor(self):
        primary = [(0., 4., "p"), (2., 3., "q"), (4., 8., "q")]
        quiet = [(2., 3., "floor")]
        expected = trim(primary, quiet, 8.)
        for mode in MODES:
            with self.subTest(mode=mode):
                out, _ = recover(primary, [], 8., activity(8., []), quiet=quiet, mode=mode)
                self.assertEqual(out, expected)
                self.assertEqual(active_at(out, 2.5), {"p", "q"})

    def test_single_speaker_never_gets_unanchored_second_identity(self):
        primary = [(0., 12., "p")]
        local = [(0., 12., "x"), (2., 3., "unknown"), (9., 10., "unknown")]
        act = activity(12., local, [(2., 3., .99), (9., 10., .99)])
        for mode in MODES:
            with self.subTest(mode=mode):
                out, _ = recover(primary, local, 12., act, mode=mode)
                self.assertEqual(out, primary)

    def test_no_fill_of_primary_silence(self):
        primary = [(0., 2., "p"), (3., 4., "p"), (4., 8., "q"), (8., 12., "p")]
        local = [(0., 4., "x"), (4., 8., "y"), (8., 12., "x"), (2., 3., "y")]
        act = activity(12., local, [(2., 3., .99)])
        for mode in MODES:
            with self.subTest(mode=mode):
                out, _ = recover(primary, local, 12., act, mode=mode)
                self.assertEqual(active_at(out, 2.5), set())
                self.assertEqual(out, primary)

    def test_ambiguous_solo_mapping_abstains_instead_of_guessing(self):
        primary = [(0., 4., "p"), (4., 8., "q")]
        local = [(0., 2., "x"), (2., 4., "y"), (4., 6., "x"), (6., 8., "y"),
                 (2.5, 3., "x")]
        act = activity(8., local, [(2.5, 3., .99)])
        for mode in MODES:
            with self.subTest(mode=mode):
                out, _ = recover(primary, local, 8., act, mode=mode)
                self.assertEqual(out, primary)

    def test_joint_modes_do_not_trust_posterior_without_local_pair_masks(self):
        primary, local = pair_fixture()
        act = activity(12., local, [(2., 3., .95), (9., 10., .95)], chunks=False)
        for mode in ("joint", "hysteresis"):
            with self.subTest(mode=mode):
                out, _ = recover(primary, local, 12., act, mode=mode)
                self.assertEqual(out, primary)
        out, _ = recover(primary, local, 12., act, mode="posterior")
        self.assertAlmostEqual(overlap_seconds(out, 12.), 2.)

    def test_joint_modes_reject_contradictory_single_voice_masks(self):
        primary, local = pair_fixture()
        act = activity(12., local, [(2., 3., .95), (9., 10., .95)])
        act.chunks[0].masks[:, 1] = False
        for mode in ("joint", "hysteresis"):
            with self.subTest(mode=mode):
                out, _ = recover(primary, local, 12., act, mode=mode)
                self.assertEqual(out, primary)

    def test_frame_gate_does_not_spread_across_probability_gap(self):
        primary, local = pair_fixture(extra=((2., 3., "y"),))
        act = activity(12., local, [(2., 2.3, .95), (2.7, 3., .95)])
        for mode in MODES:
            with self.subTest(mode=mode):
                out, _ = recover(primary, local, 12., act, mode=mode)
                self.assertEqual(active_at(out, 2.5), {"p"})
                self.assertEqual(active_at(out, 2.1), {"p", "q"})
                self.assertEqual(active_at(out, 2.9), {"p", "q"})
                self.assertAlmostEqual(overlap_seconds(out, 12.), .6)

    def test_hysteresis_requires_high_confidence_seed(self):
        primary, local = pair_fixture()
        act = activity(12., local, [(2., 3., .6), (9., 10., .6)])
        out, _ = recover(primary, local, 12., act, mode="hysteresis")
        self.assertEqual(out, primary)
        out, _ = recover(primary, local, 12., act, mode="joint")
        self.assertAlmostEqual(overlap_seconds(out, 12.), 2.)

    def test_label_renaming_and_chunk_channel_permutation_do_not_change_output(self):
        primary, local = pair_fixture()
        act = activity(12., local, [(2., 3., .95), (9., 10., .95)])
        renamed_primary = [(a, b, {"p": "z", "q": "a"}[s]) for a, b, s in primary]
        renamed_local = [(a, b, {"x": "second", "y": "first"}[s]) for a, b, s in local]
        renamed_act = activity(12., renamed_local, [(2., 3., .95), (9., 10., .95)])
        chunk = renamed_act.chunks[0]
        chunk.masks = chunk.masks[:, ::-1]
        chunk.posterior = chunk.posterior[:, ::-1]
        chunk.singles = chunk.singles[:, ::-1]
        for mode in MODES:
            with self.subTest(mode=mode):
                original, _ = recover(primary, local, 12., act, mode=mode)
                renamed, _ = recover(renamed_primary, renamed_local, 12., renamed_act, mode=mode)
                restored = [(a, b, {"z": "p", "a": "q"}[s]) for a, b, s in renamed]
                self.assertEqual(original, _union(restored))

    def test_long_recording_retains_supported_overlap_without_new_speakers(self):
        primary, local = pair_fixture(duration=1200.)
        act = activity(1200., local, [(2., 3., .95), (9., 10., .95)])
        for mode in MODES:
            with self.subTest(mode=mode):
                out, _ = recover(primary, local, 1200., act, mode=mode)
                self.assertAlmostEqual(overlap_seconds(out, 1200.), 2.)
                self.assertEqual({s for _, _, s in out}, {"p", "q"})
                self.assertEqual(active_at(out, 1000.), {"p"})

    def test_empty_and_silent_predictions_stay_empty(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                out, _ = recover([], [], 3., activity(3., []), mode=mode)
                self.assertEqual(out, [])

    def test_subframe_recording_abstains_without_native_frames(self):
        primary = [(0., .001, "p")]
        act = SimpleNamespace(edges=np.array([0.]), overlap=np.array([]), chunks=[])
        for mode in MODES:
            with self.subTest(mode=mode):
                out, trace = recover(primary, [], .001, act, mode=mode)
                self.assertEqual(out, primary)
                self.assertEqual(trace["reason"], "no_native_frames")
                self.assertAlmostEqual(trace["missing_acoustic_s"], .001)

    def test_float_roundoff_posterior_is_clipped_but_bad_values_rejected(self):
        primary, local = pair_fixture()
        act = activity(12., local, [(2., 3., 1. + 1e-5), (9., 10., 1. + 1e-5)])
        for mode in MODES:
            with self.subTest(mode=mode):
                out, trace = recover(primary, local, 12., act, mode=mode)
                self.assertAlmostEqual(overlap_seconds(out, 12.), 2.)
                self.assertTrue(all(event["posterior_max"] <= 1. for event in trace["events"]))
        for value in (1.01, -.01, np.nan, np.inf):
            with self.subTest(value=value):
                act = activity(12., local, [(2., 3., value)])
                with self.assertRaises(ValueError):
                    recover(primary, local, 12., act, mode="joint")

    def test_inputs_are_not_mutated(self):
        primary, local = pair_fixture()
        act = activity(12., local, [(2., 3., .95), (9., 10., .95)])
        before = (primary.copy(), local.copy(), act.overlap.copy(), act.chunks[0].masks.copy())
        recover(primary, local, 12., act, mode="joint")
        self.assertEqual(primary, before[0])
        self.assertEqual(local, before[1])
        np.testing.assert_array_equal(act.overlap, before[2])
        np.testing.assert_array_equal(act.chunks[0].masks, before[3])


class TestV3OptInCompatibility(unittest.TestCase):
    def test_existing_variants_are_unchanged_when_v3_is_enabled(self):
        primary = [(0., 3., "a"), (3., 6., "b")]
        streams = {name: list(primary) for name in ("V1_consensus", "vad_consensus", "C_consensus")}
        cfg = json.loads((Path(__file__).parents[1] / "configs/hybrid_adaptive.json").read_text())
        args = (streams, np.zeros(96000), np.zeros((0, 2)), np.zeros((0, 2)),
                activity(6., primary), cfg)
        default, default_trace = variants(*args, component_ablation=True)
        explicit, explicit_trace = variants(*args, component_ablation=True, v3=False)
        extended, extended_trace = variants(*args, component_ablation=True, v3=True)
        self.assertEqual(default, explicit)
        self.assertEqual(default_trace, explicit_trace)
        self.assertEqual(set(extended).difference(default), {"v3_" + mode for mode in MODES})
        for name in default:
            self.assertEqual(default[name], extended[name])
        self.assertNotIn("v3", default_trace)
        self.assertIn("v3", extended_trace)

    def test_event_trace_exposes_reason_and_does_not_contain_reference_fields(self):
        primary, local = pair_fixture()
        _, trace = recover(primary, local, 12., activity(12., local), mode="joint")
        self.assertEqual(trace["added_s"], 0.)
        self.assertAlmostEqual(trace["rejected_s"]["low_overlap_posterior"], 2.)
        self.assertEqual(len(trace["events"]), 2)
        self.assertEqual({event["reason"] for event in trace["events"]}, {"low_overlap_posterior"})
        for event in trace["events"]:
            self.assertIn("start", event)
            self.assertIn("end", event)
            self.assertIn("mapped_pair", event)
            self.assertIn("posterior_mean", event)
            self.assertNotIn("reference", event)
            self.assertNotIn("gold", event)


if __name__ == "__main__":
    unittest.main()


def test_rescue_requires_bridge_acoustics_and_compatible_identity():
    from research.hybrid_v2.overlap_gating import cross_check

    base = [(0., 2., "A"), (2., 4., "B")]
    legacy = base + [(1., 2., "B"), (2., 3., "A")]
    local = [(1., 3., "x"), (1., 3., "y")]
    act = activity(4., local, [(1., 2.5, .9)])

    def run(bridges=1, speaker="A", quiet=()):
        anchors = [dict(local_id="x", global_id=speaker)]
        return cross_check(base, legacy, base, local, quiet, act, 4., anchors, bridges)

    for output in run(quiet=[(1.5, 1.8, "floor")])[0].values():
        assert abs(overlap_seconds(output, 4.) - 1.2) < 1e-8
        assert active_at(output, 1.6) == {"A"}
        assert active_at(output, 2.8) == {"B"}
    for predictions, _ in (run(0), run(speaker="C")):
        assert all(output == base for output in predictions.values())
    act.chunks = []
    assert run()[1]["rescued_s"] == 0.


def test_pair_confirmation_protects_base_and_rejects_different_identity():
    from research.hybrid_v2.overlap_gating import cross_check

    base = [(0., 4., "A"), (3., 4., "B")]
    joint = base + [(1., 2., "B")]
    legacy = base + [(1., 1.5, "B"), (1.5, 2., "C")]
    outputs, trace = cross_check(base, legacy, joint, [], [], activity(4., []), 4., [], 0)
    assert outputs["v3_rescue"] == _union(joint)
    assert outputs["v3_confirmed"] == _union(base + [(1., 1.5, "B")])
    assert trace["veto_s"] == .5

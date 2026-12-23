import itertools
import unittest

import numpy as np

from research.hybrid_v2.metrics import _intervals, _jer, _mapping, score
from research.hybrid_v2.summary import _aggregate, _bootstrap, _paired


def row(ref, hyp, duration, *, corpus="corpus", recording="one", group="one", collar=0.):
    return dict(corpus=corpus, recording=recording, group=group, duration=duration,
                collar=collar, seconds=None, peak_ram_mb=None, peak_vram_mb=None,
                **score(ref, hyp, duration, collar))


class StandardJERTests(unittest.TestCase):
    def test_der_and_jer_choose_different_assignments(self):
        ref = [(0., 5., "A"), (5., 21., "B")]
        hyp = [(0., 1., "X"), (5., 11., "X"), (1., 5., "Y"), (11., 21., "Y")]
        scored = [(b-a, r, h) for a, b, r, h, keep in _intervals(ref, hyp, 21., 0., None) if keep]
        self.assertEqual(_mapping(scored), {"X": "A", "Y": "B"})
        result = score(ref, hyp, 21., 0.)
        self.assertAlmostEqual(result["der"], 10 / 21)
        self.assertEqual(result["miss_s"], 0.)
        self.assertEqual(result["fa_s"], 0.)
        self.assertEqual(result["speaker_error_s"], 10.)
        self.assertAlmostEqual(result["jer"], 1 - (4 / 15 + 6 / 17) / 2)
        old_jer = 1 - (1 / 11 + 10 / 20) / 2
        self.assertLess(result["jer"], old_jer)

    def test_legacy_nonjer_snapshot_at_both_collars_and_uem(self):
        ref = [(.5, 3.2, "A"), (2., 4., "B"), (2., 4., "C"), (5., 7., "C")]
        hyp = [(0., 2.8, "one"), (2., 4., "two"), (3.4, 5.7, "three"),
               (5.9, 6.9, "three"), (7., 8., "one")]
        fields = ("ref_s", "der_s", "miss_s", "fa_s", "speaker_error_s", "overlap_error_s",
                  "nonoverlap_error_s", "overlap_ref_s", "nonoverlap_ref_s", "overlap_tp_s",
                  "overlap_fp_s", "overlap_fn_s")
        expected = [
            (0., None, [8.7, 4.6, 2.1, 2.5, 0., 1.8, 2.8, 5.2, 3.5, 1.4, 0., .6]),
            (0., [(0., 2.8), (3.3, 8.)],
             [7.3, 3.7, 1.2, 2.5, 0., .9, 2.8, 3.8, 3.5, 1.4, 0., .1]),
            (.25, None, [6.95, 3.5, 1.5, 2., 0., 1.3, 2.2, 3.95, 3., 1.15, 0., .35]),
            (.25, [(0., 2.8), (3.3, 8.)],
             [6.125, 2.95, .95, 2., 0., .75, 2.2, 3.125, 3., 1.15, 0., .075]),
        ]
        for collar, uem, values in expected:
            result = score(ref, hyp, 8., collar, uem)
            for field, value in zip(fields, values):
                self.assertAlmostEqual(result[field], value, msg=field)
            self.assertAlmostEqual(result["der"], values[1] / values[0])
            self.assertAlmostEqual(result["miss"], values[2] / values[0])
            self.assertAlmostEqual(result["fa"], values[3] / values[0])
            self.assertAlmostEqual(result["speaker_error"], values[4] / values[0])

    def test_hungarian_matches_exhaustive_jaccard_cost(self):
        rng = np.random.default_rng(20261218)
        for nr in range(1, 5):
            for nh in range(1, 5):
                for _ in range(10):
                    matrix = rng.integers(1, 20, size=(nr, nh)).astype(float)
                    scored = [(matrix[i, j], (f"R{i}",), (f"H{j}",))
                              for i in range(nr) for j in range(nh)]
                    losses, count = _jer(scored)
                    union = matrix.sum(1)[:, None] + matrix.sum(0)[None, :] - matrix
                    iou = matrix / union
                    if nr <= nh:
                        gain = max(sum(iou[i, j] for i, j in enumerate(assignment))
                                   for assignment in itertools.permutations(range(nh), nr))
                    else:
                        gain = max(sum(iou[i, j] for j, i in enumerate(assignment))
                                   for assignment in itertools.permutations(range(nr), nh))
                    self.assertEqual(count, nr)
                    self.assertAlmostEqual(losses, nr - gain)

    def test_jer_is_uncollared_and_der_collar_has_total_width(self):
        ref, hyp = [(1., 3., "A")], [(1.1, 3.1, "X")]
        raw, collared = (score(ref, hyp, 4., c) for c in (0., .25))
        self.assertAlmostEqual(raw["jer"], 1 - 1.9 / 2.1)
        self.assertEqual(raw["jer"], collared["jer"])
        self.assertAlmostEqual(raw["der"], .1)
        self.assertEqual(collared["der"], 0.)
        self.assertAlmostEqual(collared["ref_s"], 1.75)
        self.assertAlmostEqual(collared["scored_s"], 3.5)
        self.assertEqual(collared["ref_count"], 1)

    def test_uem_union_clipping_and_speaker_union(self):
        ref = [(-1., 2., "A"), (1., 4., "A"), (5., 6., "outside")]
        hyp = [(0., 4., "X"), (2., 4., "X"), (4., 5., "outside")]
        result = score(ref, hyp, 5., .25, [(0., 1.), (.5, 1.5), (3., 4.)])
        self.assertEqual(result["uem_s"], 2.5)
        self.assertEqual(result["jer"], 0.)
        self.assertEqual(result["ref_count"], 1)
        self.assertEqual(result["hyp_count"], 1)
        self.assertEqual(result["count_accuracy"], 1)
        self.assertEqual(result["count_mae"], 0)

    def test_empty_reference_dscore_convention(self):
        for collar in (0., .25):
            result = score([], [(0., 2., "X")], 3., collar)
            self.assertEqual(result["jer"], 1.)
            self.assertEqual(result["jer_sum"], 0.)
            self.assertEqual(result["jer_n"], 0)
            self.assertIsNone(result["der"])
            self.assertEqual(result["fa_s"], 2.)
            self.assertEqual(result["count_mae"], 1)

    def test_empty_hypothesis_unmatched_references(self):
        result = score([(0., 4., "A"), (1., 2., "B")], [], 4., .25)
        self.assertEqual(result["jer"], 1.)
        self.assertEqual(result["jer_n"], 2)
        self.assertEqual(result["jer_sum"], 2.)
        self.assertEqual(result["der"], 1.)

    def test_empty_annotations_or_empty_uem(self):
        for duration in (0., 3.):
            self.assertEqual(score([], [], duration, .25)["jer"], 0.)
        result = score([(0., 2., "A")], [(0., 2., "X")], 3., .25, [])
        self.assertEqual(result["jer"], 0.)
        self.assertIsNone(result["der"])
        self.assertEqual(result["ref_count"], 0)
        self.assertEqual(result["hyp_count"], 0)

    def test_unmatched_system_speakers_are_not_jaccard_penalty(self):
        result = score([(0., 2., "A")],
                       [(0., 2., "X"), (0., 2., "Y"), (0., 2., "Z")], 2., 0.)
        self.assertEqual(result["jer"], 0.)
        self.assertEqual(result["der"], 2.)
        self.assertEqual(result["count_mae"], 2)
        self.assertEqual(result["count_accuracy"], 0)

    def test_overlap_metrics_use_wall_clock_and_der_uses_speaker_seconds(self):
        ref = [(0., 4., "A"), (1., 3., "B")]
        hyp = [(0., 4., "X"), (2., 4., "Y")]
        result = score(ref, hyp, 4., 0.)
        self.assertEqual(result["ref_s"], 6.)
        self.assertEqual(result["der_s"], 2.)
        self.assertEqual(result["overlap_tp_s"], 1.)
        self.assertEqual(result["overlap_fp_s"], 1.)
        self.assertEqual(result["overlap_fn_s"], 1.)
        self.assertEqual(result["overlap_precision"], .5)
        self.assertEqual(result["overlap_recall"], .5)
        self.assertEqual(result["overlap_f1"], .5)
        self.assertAlmostEqual(result["jer"], 1 / 3)
        self.assertEqual(result["overlap_error_s"] + result["nonoverlap_error_s"], 2.)

    def test_label_permutation_does_not_change_metrics(self):
        ref = [(0., 3., "A"), (2., 5., "B")]
        hyp = [(0., 2., "one"), (2., 5., "two"), (1., 4., "three")]
        renamed = [(a, b, {"one": "z", "two": "x", "three": "y"}[s]) for a, b, s in hyp]
        self.assertEqual(score(ref, hyp, 5., .25), score(ref, renamed, 5., .25))

    def test_pooled_jer_uses_reference_speakers_not_files(self):
        rows = [row([(0., 3., "A")], [(0., 3., "X")], 3.),
                row([(0., 1., "B"), (1., 2., "C")], [], 2., recording="two"),
                row([], [(0., 1., "Y")], 1., recording="empty")]
        result = _aggregate(rows)
        self.assertEqual(result["jer_n"], 3)
        self.assertEqual(result["jer_sum"], 2.)
        self.assertAlmostEqual(result["jer"], 2 / 3)

    def test_all_empty_pooled_jer_convention(self):
        silent = row([], [], 3.)
        false_alarm = row([], [(1., 2., "X")], 3., recording="two")
        self.assertEqual(_aggregate([silent])["jer"], 0.)
        self.assertEqual(_aggregate([silent, false_alarm])["jer"], 1.)

    def test_micro_macro_count_aggregation_are_distinct(self):
        rows = [row([(0., 1., "A")], [], 1., corpus="a", recording="one"),
                row([(0., 1., "A")], [(0., 1., "X")], 1., corpus="a", recording="two"),
                row([(0., 8., "A")], [(0., 8., "X")], 8., corpus="b", recording="three")]
        result = _aggregate(rows)
        self.assertEqual(result["micro_der"], .1)
        self.assertEqual(result["macro_der"], .25)
        self.assertAlmostEqual(result["recording_macro_der"], 1 / 3)
        self.assertAlmostEqual(result["count_accuracy"], 2 / 3)
        self.assertAlmostEqual(result["count_mae"], 1 / 3)

    def test_bootstrap_groups_not_clip_count(self):
        baseline, candidate = {}, {}
        for i in range(14):
            key = "corpus", str(i)
            baseline[key] = row([(0., 1., "A")], [], 1., recording=str(i), group=str(i // 2))
            candidate[key] = row([(0., 1., "A")], [(0., 1., "X")], 1.,
                                 recording=str(i), group=str(i // 2))
        result, details = _paired(baseline, candidate, {})
        self.assertEqual(result["n_shared"], 14)
        self.assertEqual(result["n_groups"], 7)
        self.assertEqual(result["delta"], -1.)
        self.assertIsNone(result["ci_low"])
        self.assertIsNone(result["ci_high"])
        self.assertEqual(len(details), 14)
        groups = {i: [-(i + 1.), 2 * (i + 1.)] for i in range(8)}
        self.assertEqual(_bootstrap(groups), [-.5, -.5])

    def test_invalid_inputs_are_rejected(self):
        for ref, hyp, duration, collar, uem in [
            ([(2., 1., "A")], [], 3., 0., None),
            ([], [(0., float("nan"), "X")], 3., 0., None),
            ([], [], -1., 0., None),
            ([], [], 1., -.25, None),
            ([], [], 1., 0., [(1., 0.)]),
        ]:
            with self.assertRaises(ValueError):
                score(ref, hyp, duration, collar, uem)


if __name__ == "__main__":
    unittest.main()

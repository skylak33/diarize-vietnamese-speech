import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

from research.hybrid_v2.metrics import score
from research.hybrid_v2.robust_replay import write_v3_pairs


class V3ReplayPairsTest(unittest.TestCase):
    def records(self):
        ref = [(0., 4., "a"), (1., 3., "b")]
        rows = []
        for corpus in ("ELAN_review_rev2", "ViYT-Diar"):
            for name in ("ablation_s1_o0_f1", "ablation_s1_o1_f1", "v3_test"):
                hyp = ref if name == "v3_test" else ref[:1]
                rows.append(dict(corpus=corpus, group=corpus, recording=corpus, collar=0.,
                                 duration=4., system=name, audio_sha256=corpus,
                                 reference_sha256=corpus, **score(ref, hyp, 4., 0.)))
        return rows

    def test_matched_controls_and_scopes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_v3_pairs(self.records(), ("v3_test",), out)
            pairs = json.loads((out / "v3_paired.json").read_text())
            self.assertEqual(len(pairs), 6)
            sans = [r for r in pairs if r["scope"] == "without_long_source"]
            self.assertTrue(all(r["n_shared"] == 1 for r in sans))
            self.assertTrue(all(abs(r["delta_micro_der"] + 1/3) < 1e-12 for r in sans))
            self.assertTrue(all(r["candidate_overlap_f1"] == 1 for r in sans))
            details = json.loads((out / "v3_paired_deltas.json").read_text())
            self.assertEqual(len(details), 4)

    def test_incomplete_or_different_reference_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self.records()
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                write_v3_pairs(rows[:-1], ("v3_test",), Path(tmp))
            rows[-1]["reference_sha256"] = "different"
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                write_v3_pairs(rows, ("v3_test",), Path(tmp))

    def test_cross_checks_are_paired_against_unchanged_joint(self):
        rows = self.records()
        candidates = ("v3_joint", "v3_rescue", "v3_confirmed")
        source = [r for r in rows if r["system"] == "v3_test"]
        expanded = [r for r in rows if r["system"] != "v3_test"]
        expanded += [dict(r, system=name) for name in candidates for r in source]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_v3_pairs(expanded, candidates, out)
            pairs = json.loads((out / "v3_paired.json").read_text())
            tests = [r for r in pairs if r["scope"] == "full" and r["baseline"] == "v3_joint"]
            self.assertEqual({r["system"] for r in tests}, set(candidates[1:]))
            self.assertTrue(all(r["delta_micro_der"] == 0 for r in tests))

    def test_single_file_selector_is_opt_in(self):
        from research.hybrid_v2.predict import select_one

        hyp = [(0., 1., "one")]
        with patch("research.hybrid_v2.predict.select_variants",
                   return_value=({"v3_joint": hyp, "v2_joint": hyp}, {})) as run:
            args = SimpleNamespace(policy="v3_joint")
            self.assertEqual(select_one(args, None, None, None, "file"), (hyp, {"policy": "v3_joint"}))
            run.assert_called_once_with(args, None, None, None, "file", v3=True)
            run.reset_mock()
            args.policy = "v2_joint"
            self.assertEqual(select_one(args, None, None, None, "file"), (hyp, {"policy": "v2_joint"}))
            run.assert_called_once_with(args, None, None, None, "file")

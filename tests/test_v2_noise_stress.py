"""Synthetic fixtures only. Keep the two layouts and all corruptions in each source group."""
import json

import pytest

from research.hybrid_v2 import noise_stress as stress
from research.hybrid_v2.adaptive_replay import evaluate


def manifest():
    rows = []
    for condition, seed in stress.CONDITIONS.items():
        for group in range(1, 7):
            for layout in ("partial_overlap", "sequential"):
                source = f"v{group:02d}"
                label = f"{source}_{layout}__{condition}__{seed}"
                rows.append(dict(id=label, key="ViMD_noise__" + label, group=source, layout=layout,
                                 condition=condition, dataset="ViMD_noise", split="noisy", duration=3.,
                                 audio_sha256=f"{len(rows):064x}", reference_sha256="b" * 64))
    return rows


def test_stress_grid_excludes_development_noise():
    rows = manifest()
    extra = dict(rows[0], key="ViMD_noise__v01_partial_overlap__awgn_10dB__42")
    cases = stress.select_cases([extra, *reversed(rows)])
    assert cases == rows and len(cases) == 120
    assert {row["group"] for row in cases} == {"v01", "v02", "v03", "v04", "v05", "v06"}
    assert {r["condition"] for r in cases} == {"clean"} | {
        f"{kind}_{level}dB" for kind in ("awgn", "pink", "brown") for level in (5, 10, 20)}


@pytest.mark.parametrize("change", ["duplicate", "missing", "hash", "group", "layout", "reused_wave"])
def test_stress_rejects_bad_pairing(change):
    rows = manifest()
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows.append(rows[0])
    elif change == "reused_wave":
        rows[1]["audio_sha256"] = rows[0]["audio_sha256"]
    else:
        rows[1]["reference_sha256" if change == "hash" else change] = "wrong"
    with pytest.raises(ValueError):
        stress.select_cases(rows)


def test_pooled_variants_do_not_inflate_group_count(tmp_path):
    results = []
    ref = [(0., 1., "a"), (1., 3., "b")]
    for case in manifest():
        for collar in stress.COLLARS:
            for name in stress.SYSTEMS:
                hyp = [(0., 3., "x")] if name == "v2" else ref
                score = evaluate(case, ref, hyp, collar, name)
                results.append(dict(score, condition=case["condition"]))
    stress.summarize(results, tmp_path)
    pairs = json.loads((tmp_path / "paired.json").read_text())
    assert len(pairs) == len(stress.COLLARS) * (len(stress.CONDITIONS) + 2) * (len(stress.SYSTEMS) - 1)
    for pair in pairs:
        assert pair["n_groups"] == 6 and pair["ci_low"] is None and pair["ci_high"] is None
        assert pair["improved"] == {"ALL": 120, "NOISY": 108}.get(pair["condition"], 12)
    with pytest.raises(ValueError, match="Incomplete"):
        stress.summarize(results[:-1], tmp_path)
    with pytest.raises(ValueError, match="Duplicate"):
        stress.summarize(results + results[:1], tmp_path)



def test_control_counts_separate_candidate_and_actual_output():
    base = dict(corpus="control", recording="one", split_decision="split")
    untouched = stress.control_counts([dict(base, output_speakers=1)])
    changed = stress.control_counts([dict(base, output_speakers=2)])
    assert untouched["split_candidates_accepted"] == changed["split_candidates_accepted"] == 1
    assert untouched["false_split_recordings"] == 0
    assert changed["false_split_recordings"] == 1
    assert untouched["splits"] == 1
    assert "not_output_splits" in untouched["splits_semantics"]
    assert stress.control_counts([dict(base, output_speakers=0)])["no_speaker_recordings"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        stress.control_counts([dict(base, output_speakers=1)] * 2)
    with pytest.raises(ValueError, match="speaker count"):
        stress.control_counts([dict(base, output_speakers=float("nan"))])


def test_control_output_count_clips_to_scored_duration():
    hyp = [(-2., -1., "before"), (0., 3., "a"), (5., 8., "a"),
           (9., 12., "b"), (10., 11., "after")]
    assert stress.output_speaker_count(hyp, 10.) == 2
    assert stress.output_speaker_count([], 10.) == 0
    for bad in ([(0., float("nan"), "a")], [(1., 1., "a")]):
        with pytest.raises(ValueError, match="interval"):
            stress.output_speaker_count(bad, 10.)
    with pytest.raises(ValueError, match="duration"):
        stress.output_speaker_count([], float("inf"))

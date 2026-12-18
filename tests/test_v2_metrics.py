"""Synthetic fixtures only. No weights, audio, external programs or network."""

import json

import pytest
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate

from research.hybrid_v2.metrics import score
from research.hybrid_v2.summary import _bootstrap, summarize


def _annotation(segments):
    result = Annotation()
    for track, (a, b, label) in enumerate(segments):
        result[Segment(a, b), track] = label
    return result


@pytest.mark.parametrize("collar", [0., .25])
@pytest.mark.parametrize("uem", [[(0., 8.)], [(0., 2.8), (3.3, 8.)]])
def test_der_and_jer_parity(collar, uem):
    ref = [(.5, 3.2, "A"), (2., 4., "B"), (2., 4., "C"), (5., 7., "C")]
    hyp = [(0., 2.8, "one"), (2., 4., "two"), (3.4, 5.7, "three"),
           (5.9, 6.9, "three"), (7., 8., "one")]
    ours = score(ref, hyp, 8., collar, uem=uem)
    args = _annotation(ref), _annotation(hyp)
    timeline = Timeline([Segment(a, b) for a, b in uem])
    der = DiarizationErrorRate(collar=collar, skip_overlap=False)
    jer = JaccardErrorRate(collar=collar, skip_overlap=False)
    detail = der(*args, uem=timeline, detailed=True)
    assert ours["der"] == pytest.approx(detail["diarization error rate"])
    assert ours["jer"] == pytest.approx(jer(*args, uem=timeline))
    for k, expected in (("miss_s", "missed detection"), ("fa_s", "false alarm"),
                        ("speaker_error_s", "confusion"), ("ref_s", "total")):
        assert ours[k] == pytest.approx(detail[expected])
    assert ours["der_s"] == pytest.approx(ours["overlap_error_s"] + ours["nonoverlap_error_s"])
    assert ours["ref_s"] == pytest.approx(ours["overlap_ref_s"] + ours["nonoverlap_ref_s"])


def test_dropped_overlap_same_binary_speech():
    ref = [(0., 4., "A"), (1., 3., "B")]
    predicted = [(0., 4., "x")]
    m = score(ref, predicted, 4., 0.)
    assert m["ref_s"] == 6.
    assert m["miss_s"] == 2.
    assert m["der"] == 2 / 6
    assert m["overlap_der"] == .5
    assert m["nonoverlap_der"] == 0.
    assert m["speech_fn_s"] == 0.
    assert m["overlap_fn_s"] == 2.
    assert m["overlap_precision"] is None
    assert m["overlap_f1"] == 0.
    assert m["count_mae"] == 1
    assert m["jer"] == .5
    assert score(ref, ref, 4., 0.)["der"] == 0.


def test_same_speaker_union_and_reference_collar():
    ref = [(0., 2., "A"), (1., 3., "B")]
    hyp = [(0., 2., "1"), (1., 2., "1"), (1., 3., "2")]
    m = score(ref, hyp, 3., .25)
    assert m["ref_s"] == 3.
    assert m["overlap_tp_s"] == .75
    assert m["speech_tp_s"] == 2.25
    assert m["covered_s"] == 3.
    assert m["der"] == 0.
    assert m["turn_mae_s"] == 0.


def test_global_mapping_kept_for_region_metrics():
    ref = [(0., 5., "A"), (5., 7., "B"), (5., 7., "C")]
    hyp = [(0., 7., "x"), (5., 7., "y")]
    m = score(ref, hyp, 7., 0.)
    assert m["overlap_der"] == .5
    assert m["speaker_error_s"] == 2.
    assert m["overlap_f1"] == 1.


def test_silence_clip_and_uem():
    m = score([], [(-1., 3., "A"), (1.2, 1.8, "B")], 3., 0.,
              uem=[(0., 1.), (2., 4.), (2., 2.7)])
    assert m["uem_s"] == 2.
    assert m["fa_s"] == m["speech_fp_s"] == 2.
    assert m["hyp_count"] == 1
    assert m["speech_runs"] == 2
    assert m["der"] is None
    assert m["boundary_mae_s"] is None
    assert score([], [], 0., 0.)["scored_s"] == 0.
    assert score([], [], 3., 0., [])["scored_s"] == 0.
    with pytest.raises(ValueError):
        score([], [], 3., 0., [(1., 0.)])
    with pytest.raises(ValueError):
        score([], [(0., float("nan"), "A")], 3., 0.)


def test_adjacent_rttm_decimal_times_do_not_create_silence():
    m = score([(.7, 1., "A")], [(.7, .7 + .1, "X"), (.8, 1., "Y")], 1., 0.)
    assert m["speech_runs"] == 1
    assert m["turns"] == 1
    assert m["speech_fn_s"] == 0.


def test_boundary_distances_and_clipped_run():
    m = score([(1., 2., "A"), (2., 3., "B")],
              [(.8, 2.1, "X"), (2.1, 3.4, "Y")], 3.2, .25)
    assert m["boundary_mae_s"] == pytest.approx(.2)
    assert m["turn_mae_s"] == pytest.approx(.1)
    assert m["covered_s"] == pytest.approx(2.4)
    assert m["ref_covered_s"] == 2.


def test_pooled_file_corpus_and_group_pairing(tmp_path):
    rows = []
    for i in range(10):
        duration = 1. if i < 8 else 6.
        ref = [(0., duration, "a")]
        for system in ("A0", "B5"):
            hyp = ref if (i < 8 or system == "B5") else []
            rows.append(dict(corpus="one" if i < 8 else "two", recording=str(i),
                             group=str(i), duration=duration, collar=0., system=system,
                             seconds=.5, peak_ram_mb=50., peak_vram_mb=None,
                             **score(ref, hyp, duration, 0.)))
    agg = summarize(rows, tmp_path)
    pooled = next(r for r in agg if r["system"] == "A0" and r["corpus"] == "ALL")
    assert pooled["micro_der"] == .6
    assert pooled["macro_der"] == .5
    assert pooled["recording_macro_der"] == .2
    assert pooled["rtf"] == 5 / 20
    assert pooled["peak_vram_mb"] is None
    pairs = json.loads((tmp_path / "paired.json").read_text())
    overall = next(r for r in pairs if r["corpus"] == "ALL")
    assert overall["delta"] == -.6
    assert overall["improved"] == 2
    assert overall["tied"] == 8
    assert overall["ci_low"] <= -.6 <= overall["ci_high"]
    assert next(r for r in pairs if r["corpus"] == "two")["ci_low"] is None
    for name in ("der.png", "overlap.png", "per_recording.csv", "aggregate.csv", "paired_deltas.csv"):
        assert (tmp_path / name).stat().st_size
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(rows + [rows[0]], tmp_path)
    with pytest.raises(ValueError, match="protocol"):
        summarize([rows[0], {**rows[1], "ref_s": 9.}], tmp_path)


def test_bootstrap_seed_and_minimum_groups():
    groups = {i: (i * .5, i + 1.) for i in range(10)}
    assert _bootstrap(groups) == _bootstrap(groups)
    assert _bootstrap({1: [1., 1.]}) == (None, None)

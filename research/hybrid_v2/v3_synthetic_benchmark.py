"""Deterministic stage-level fixtures; not audio inference or independent validation."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from importlib.metadata import version
import platform
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .metrics import rates, score
from .overlap_refine import _union
from .robust_turns import floor_intervals, recurrent, repair, trim


@dataclass
class Fixture:
    name: str
    duration: float
    reference: list
    primary: list
    local: list
    mask_segments: list
    posterior_spans: list
    silero: list
    noise_floor: bool = False
    collapsed: bool = False
    note: str = ""


def _fixture(name, primary, local, reference=None, *, spans=(), masks=None,
             silero=None, duration=12., noise_floor=False, collapsed=False, note=""):
    return Fixture(name, duration, list(primary if reference is None else reference),
                   list(primary), list(local), list(local if masks is None else masks),
                   list(spans), list(primary if silero is None else silero),
                   noise_floor, collapsed, note)


def fixtures():
    p = [(0., 6., "A"), (6., 12., "B")]
    local = [(0., 6., "X"), (2., 3., "Y"), (4., 5., "Y"), (6., 12., "Y")]
    solo = [(0., 6., "X"), (6., 12., "Y")]
    true = p + [(2., 3., "B"), (4., 5., "B")]
    quiet_ref = [(0., 2., "A"), (3., 4., "A"), (5., 6., "A"), (6., 12., "B")]
    one = [(0., 12., "A")]
    yield _fixture("repeated_without_acoustic_evidence", p, local, masks=solo,
                   note="Reconstructed local RTTM contains repeated pairs but frame evidence is single-speaker.")
    yield _fixture("sequential_false_count_bridge", p, [], spans=[(5., 7., .95)], masks=solo,
                   note="Sequential A to B with false count posterior; no mapped local pair.")
    yield _fixture("count_mask_disagreement", p, local, spans=[(2., 3., .95), (4., 5., .95)], masks=solo,
                   note="High count posterior conflicts with hard local pair evidence.")
    yield _fixture("coherent_false_positive", p, local, spans=[(2., 3., .95), (4., 5., .95)],
                   note="Both posterior and hard masks are confidently wrong; gating alone cannot detect this.")
    yield _fixture("true_recurrent_overlap", p, local, true, spans=[(2., 3., .95), (4., 5., .95)])
    yield _fixture("short_backchannel", p, [(0., 6., "X"), (2., 2.15, "Y"), (6., 12., "Y")],
                   p + [(2., 2.15, "B")], spans=[(2., 2.15, .95)],
                   note="150 ms genuine second voice; tests explicit minimum-duration tradeoffs.")
    yield _fixture("weak_true_overlap", p, local, true, spans=[(2., 3., .65), (4., 5., .65)],
                   note="Genuine overlap with moderate synthetic posterior; hysteresis may abstain.")
    yield _fixture("noise_floor_shielding", p, local, quiet_ref,
                   spans=[(2., 3., .95), (4., 5., .95)], silero=quiet_ref, noise_floor=True,
                   note="O can shield false primary speech from legacy F; V3 quiet veto must not do so.")
    yield _fixture("existing_overlap_at_floor", true, local, true,
                   spans=[(2., 3., .95), (4., 5., .95)], silero=quiet_ref, noise_floor=True,
                   note="Already emitted two-speaker activity remains protected by legacy F.")
    yield _fixture("unknown_local_identity", p,
                   [(0., 6., "X"), (2., 3., "Z"), (4., 5., "Z"), (6., 12., "Y")],
                   spans=[(2., 3., .95), (4., 5., .95)],
                   note="Z lacks any exclusive anchor; no third global ID is permitted.")
    yield _fixture("true_unanchored_secondary", one, [(0., 12., "X"), (2., 3., "Z")],
                   one + [(2., 3., "B")], spans=[(2., 3., .95)],
                   note="Genuine secondary voice has no solo anchor; conservative mapping must abstain.")
    yield _fixture("one_speaker_false_count", one, [(0., 12., "X")],
                   spans=[(5., 7., .95)], note="False count must not invent another global speaker.")
    yield _fixture("silence", [], [], duration=4.)
    yield _fixture("guarded_chronological_split", one, solo, p, masks=solo,
                   noise_floor=True, collapsed=True,
                   note="Synthetic ECAPA vectors and solo masks corroborate S at six seconds; no model inference.")
    long_p = [(0., 300., "A"), (300., 600., "B")]
    yield _fixture("long_true_overlap", long_p,
                   [(0., 300., "X"), (297., 299., "Y"), (300., 600., "Y")],
                   long_p + [(297., 299., "B")], duration=600., spans=[(297., 299., .95)],
                   note="Ten-minute synthetic timeline, not a long-audio benchmark.")


def synthetic_inputs(case):
    dt = .025
    n = round(case.duration / dt)
    edges = np.linspace(0., case.duration, n + 1)
    times = (edges[:-1] + edges[1:]) / 2
    labels = sorted({s for _, _, s in case.mask_segments})
    masks = np.zeros((n, len(labels)), dtype=bool)
    for a, b, label in case.mask_segments:
        masks[(times >= a) & (times < b), labels.index(label)] = True
    q = np.zeros(n)
    for a, b, probability in case.posterior_spans:
        q[(times >= a) & (times < b)] = probability
    singles = masks * (masks.sum(1) == 1)[:, None] * .99
    chunk = SimpleNamespace(start=0., end=case.duration, offset=0, times=times,
                            masks=masks, singles=singles, weights=np.ones(n),
                            posterior=masks.astype(float), confidence=np.ones(n),
                            speech=masks.any(1).astype(float), overlap=q.copy(),
                            counts=masks.sum(1))
    activity = SimpleNamespace(times=times, edges=edges, chunks=[chunk],
                               speech=masks.any(1).astype(float), overlap=q,
                               count=masks.sum(1), support=np.ones(n))
    power = np.ones(n) if case.noise_floor else np.zeros(n)
    starts = np.arange(int(case.duration), dtype=float)
    windows = np.column_stack((starts, starts + 1.))
    x = np.tile([1., 0.], (len(starts), 1))
    if case.collapsed:
        x[starts >= case.duration / 2] = [0., 1.]
    return activity, power, x, windows


def run_fixture(case):
    from .overlap_gating import recover

    activity, power, x, windows = synthetic_inputs(case)
    fixed, split = repair(case.primary, power, x, windows, activity)
    quiet = floor_intervals(power, case.silero, case.duration)
    legacy, legacy_trace = recurrent(fixed, case.local, case.duration, activity)
    predictions = {
        "000": list(case.primary),
        "101": trim(fixed, quiet, case.duration),
        "111": trim(legacy, quiet, case.duration),
    }
    traces = {"split": split, "quiet": quiet, "legacy_overlap": legacy_trace}
    for mode in ("posterior", "joint", "hysteresis"):
        hyp, trace = recover(fixed, case.local, case.duration, activity, quiet=quiet, mode=mode)
        predictions["v3_" + mode] = hyp
        traces["v3_" + mode] = trace
    return {k: _union(v) for k, v in predictions.items()}, traces


def _rttm(rows, name):
    return "".join(f"SPEAKER {name} 1 {a:.6f} {b-a:.6f} <NA> <NA> {s} <NA> <NA>\n"
                   for a, b, s in sorted(rows))


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def aggregate(rows):
    keys = [k for k in rows[0] if k.endswith("_s") and not k.endswith("_mae_s")
            and isinstance(rows[0][k], (float, int))]
    keys += ["jer_sum", "jer_n", "boundary_n", "turn_n"]
    sums = {k: sum(row[k] for row in rows) for k in keys}
    pooled = rates(sums)
    ders = [r["der"] for r in rows if r["der"] is not None]
    return dict(n_recordings=len(rows), micro_der=pooled.pop("der"),
                recording_macro_der=sum(ders) / len(ders) if ders else None,
                count_accuracy=sum(r["count_accuracy"] for r in rows) / len(rows),
                count_mae=sum(r["count_mae"] for r in rows) / len(rows),
                **pooled, **sums)


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "reference").mkdir()
    all_rows, all_traces, manifest = [], {}, []
    for case in fixtures():
        predictions, trace = run_fixture(case)
        all_traces[case.name] = trace
        reference = _rttm(case.reference, case.name)
        (output / "reference" / (case.name + ".rttm")).write_text(reference, encoding="utf-8")
        manifest.append(dict(recording=case.name, duration=case.duration, source_group=case.name,
                             reference_sha256=hashlib.sha256(reference.encode()).hexdigest(),
                             reference_source="hand-constructed synthetic fixture", note=case.note))
        for system, hypothesis in predictions.items():
            target = output / "rttm" / system
            target.mkdir(parents=True, exist_ok=True)
            (target / (case.name + ".rttm")).write_text(_rttm(hypothesis, case.name), encoding="utf-8")
            for collar in (0., .25):
                all_rows.append(dict(recording=case.name, system=system, collar=collar,
                                     **score(case.reference, hypothesis, case.duration, collar)))
    summary = []
    for scope in ("all", "without_long_fixture"):
        for system in sorted({r["system"] for r in all_rows}):
            for collar in (0., .25):
                rows = [r for r in all_rows if r["system"] == system and r["collar"] == collar
                        and (scope == "all" or r["recording"] != "long_true_overlap")]
                summary.append(dict(scope=scope, system=system, collar=collar, **aggregate(rows)))
    baseline = {(r["recording"], r["collar"]): r for r in all_rows if r["system"] == "101"}
    paired = []
    for row in all_rows:
        if row["system"] == "101":
            continue
        base = baseline[row["recording"], row["collar"]]
        paired.append(dict(recording=row["recording"], system=row["system"], baseline="101",
                           collar=row["collar"], delta_der=None if row["der"] is None or base["der"] is None
                           else row["der"] - base["der"],
                           delta_fa_s=row["fa_s"]-base["fa_s"],
                           delta_miss_s=row["miss_s"]-base["miss_s"],
                           delta_overlap_fp_s=row["overlap_fp_s"]-base["overlap_fp_s"]))
    for name, value in (("manifest", manifest), ("per_recording", all_rows),
                        ("aggregate", summary), ("trace", all_traces), ("paired_deltas", paired)):
        _write(output / (name + ".json"), value)
    worst = sorted((r for r in paired if r["delta_der"] is not None and r["delta_der"] > 0),
                   key=lambda r: r["delta_der"], reverse=True)
    _write(output / "worst_regressions.json", worst)
    _write(output / "protocol.json", dict(
        evidence_level="synthetic stage-level regression test, not model accuracy",
        python=platform.python_version(), numpy=version("numpy"), scipy=version("scipy"),
        source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                       for name in ("metrics.py", "robust_turns.py", "overlap_gating.py", "v3_synthetic_benchmark.py")},
        entrypoint="python -m research.hybrid_v2.v3_synthetic_benchmark --output NEW_DIRECTORY",
        selection="Fixed supplied primary; no adaptive selector or learned models run",
        components="Real S, recurrent O, F and opt-in V3 run on synthetic predicted intermediates",
        reference_usage="Reference enters scoring only; inference functions do not receive it",
        collars=[0., .25], collar_semantics="total width; 0.25 means +/- 0.125 seconds",
        uem="full synthetic timeline", model_inference=False, dai_used=False,
        independent_holdout=False, bootstrap="Not reported: fixtures are designed counterexamples, not a sampled population",
        rates="fractions, not percentages; undefined denominators are null"))
    print("SYNTHETIC STAGE-LEVEL FIXTURES ONLY; no model inference, no independent holdout")
    print("Printed aggregates exclude the long synthetic fixture; both scopes are saved")
    for row in summary:
        if row["collar"] == 0 and row["scope"] == "without_long_fixture":
            print(row["system"], "DER", round(100 * row["micro_der"], 6),
                  "overlap FP seconds", round(row["overlap_fp_s"], 6),
                  "overlap FN seconds", round(row["overlap_fn_s"], 6))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()

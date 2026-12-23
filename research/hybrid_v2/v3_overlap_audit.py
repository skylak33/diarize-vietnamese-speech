"""Attribute true and false overlap changes on the common uncollared UEM."""
import argparse
from collections import Counter
import math
from types import SimpleNamespace

from .adaptive_replay import inputs, load_hyp, LONG_SOURCE
from .assets import allowed, checked, read_rttm
from .comparison_config import PROJECT, read_json, settings
from .metrics import _intervals
from .summary import _write, _aggregate

FIELDS = ("tp_lost_s", "tp_gained_s", "fp_removed_s", "fp_added_s")
LEGACY = "ablation_s1_o1_f1"
JOINT = "v3_joint"
HUMAN = {"ViYT-Diar", "ViNatural_manual_EAF", LONG_SOURCE}


def overlap_changes(reference, before, after, duration, uem=None):
    """Split real time at every boundary, counting each simultaneous region once."""
    tagged = [(a, b, marker + label) for marker, hyp in (("-", before), ("+", after))
              for a, b, label in hyp]
    totals = Counter()
    for a, b, ref, hyp, _ in _intervals(reference, tagged, duration, 0., uem):
        n = sum(label.startswith("-") for label in hyp)
        old, new = n >= 2, len(hyp) - n >= 2
        if new == old:
            continue
        if len(ref) >= 2:
            field = "tp_lost_s" if old else "tp_gained_s"
        else:
            field = "fp_removed_s" if old else "fp_added_s"
        totals[field] += b - a
    return {field: totals[field] for field in FIELDS}


def audit(folder, rows):
    scores = {}
    for item in read_json(folder / "per_recording.json"):
        if item["collar"] != 0:
            continue
        key = item["recording"], item["system"]
        if key in scores:
            raise ValueError(f"Duplicate score for {key}")
        scores[key] = item
    methods = sorted({s for _, s in scores if s.startswith("v3_")})
    methods += ["ablation_s1_o0_f1", LEGACY]
    if JOINT not in methods:
        raise ValueError("Missing V3 Joint")
    keys = {r["key"] for r in rows}
    if len(keys) != len(rows) or not keys or any(
        {k for k, s in scores if s == name} != keys for name in methods
    ):
        raise ValueError("Incomplete paired set")
    pairs = [(LEGACY, s) for s in methods if s.startswith("v3_")]
    pairs += [(JOINT, s) for s in methods if s.startswith("v3_") and s != JOINT]
    from .overlap_gating import BRIDGE_COMPARISONS
    pairs.extend((old, new) for old, new in BRIDGE_COMPARISONS if new in methods)
    details = []
    for row in rows:
        key = row["key"]
        ref = read_rttm(checked(row, "reference").read_text(encoding="utf-8-sig"))
        hypotheses = {}
        for name in methods:
            saved = scores[key, name]
            if any(saved[k] != row[k] for k in ("audio_sha256", "reference_sha256", "duration")):
                raise ValueError(f"Manifest mismatch for {key}")
            hypotheses[name] = load_hyp(folder / "rttm" / name, key)
        for base, name in pairs:
            changes = overlap_changes(ref, hypotheses[base], hypotheses[name],
                                      row["duration"], row.get("uem"))
            left, right = scores[key, base], scores[key, name]
            for field, gain, loss in (("overlap_tp_s", "tp_gained_s", "tp_lost_s"),
                                      ("overlap_fp_s", "fp_added_s", "fp_removed_s")):
                if not math.isclose(right[field] - left[field], changes[gain] - changes[loss],
                                    abs_tol=1e-8):
                    raise ValueError(f"RTTM and score disagree for {key}: {field}")
            delta = None if not left["ref_s"] else 100 * (right["der"] - left["der"])
            details.append(dict(baseline=base, system=name, recording=key, corpus=row["dataset"],
                                delta_der_pp=delta, baseline_der=left["der"],
                                candidate_der=right["der"], **changes))
    summary, effects = [], []
    scopes = {
        "full": rows,
        "without_long_source": [r for r in rows if r["dataset"] != LONG_SOURCE],
        "human": [r for r in rows if r["dataset"] in HUMAN],
        "human_without_long_source": [r for r in rows if r["dataset"] in HUMAN - {LONG_SOURCE}],
    }
    for scope, selected in scopes.items():
        subset = [r["key"] for r in selected]
        if not subset:
            continue
        for name in methods:
            stats = _aggregate([scores[key, name] for key in subset])
            summary.append(dict(scope=scope, system=name, collar=0., **stats))
        for base, name in pairs:
            records = [r for r in details if (r["baseline"], r["system"]) == (base, name)
                       and r["recording"] in subset]
            totals = {field: math.fsum(r[field] for r in records) for field in FIELDS}
            effects.append(dict(scope=scope, baseline=base, system=name, n=len(records), **totals))
    regressions = [r for r in details if r["delta_der_pp"] is not None and r["delta_der_pp"] > 1e-8]
    regressions.sort(key=lambda r: (r["baseline"], r["system"], -r["delta_der_pp"]))
    return dict(no_collar=summary, overlap_changes=effects, per_file_changes=details,
                regressions=regressions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=allowed, required=True)
    parser.add_argument("--encoder", choices=("ft10", "ft8"), default="ft10")
    parser.add_argument("--output", type=allowed, required=True)
    args = parser.parse_args()
    cfg = settings()
    source = SimpleNamespace(assets=allowed(cfg["assets"]), root=allowed(cfg["root"]),
                             config=read_json(PROJECT / "configs/hybrid_adaptive.json"))
    _, rows, _ = inputs(source, args.encoder)
    result = audit(args.replay / args.encoder, rows)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, table in result.items():
        _write(args.output, name, table)
    for row in result["overlap_changes"]:
        if row["baseline"] == LEGACY and row["system"] == JOINT:
            print(row)


if __name__ == "__main__":
    main()

"""Replay V2 and optional component ablations from cached features without new inference."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from utils.provenance import sha256
from .adaptive_replay import PROFILES, LONG_SOURCE, evaluate, inputs, load_hyp
from .assets import allowed, checked, read_rttm, rttm, waveform
from .comparison_config import PROJECT, read_json, settings
from .robust_turns import COMPONENT_SYSTEMS, SYSTEMS, variants
from .segmentation import decode
from .selection import ORDER
from .summary import _aggregate, _paired, _write
from .weight_pilot import cache_index


def cached_activity(cache, meta, row):
    stamp = dict(meta["segmentation"], audio=row["audio_sha256"])
    payload = json.dumps(stamp, sort_keys=True, allow_nan=False)
    key = hashlib.sha256(payload.encode()).hexdigest()
    path = cache / "segmentation" / (key + ".npz")
    with np.load(path, allow_pickle=False) as data:
        if str(data["provenance"]) != payload:
            raise ValueError("Mismatched segmentation cache")
        act = decode(data["probs"], data["starts"], row["duration"], stamp)
    return act, key


def replay(root, rows, locations, label="ft10", *, component_ablation=False):
    meta = read_json(root / PROFILES[label][0] / "run.json")
    config = read_json(PROJECT / "configs/hybrid_adaptive.json")
    cache = root / "cache"
    index = cache_index(cache / "neural_vad", meta, rows)
    saved = root / "interaction" / label / "rttm/refine_agreement"
    for row in rows:
        key = row["key"]
        streams = {name: load_hyp(locations[name], key) for name in ORDER}
        act, stamp = cached_activity(cache, meta, row)
        path = index[row["audio_sha256"]]
        with np.load(path, allow_pickle=False) as data:
            windows = json.loads(str(data["provenance"]))["vad_windows"]
            embeddings = data["x"]
        wave = waveform(row)
        start = perf_counter()
        predictions, trace = variants(streams, wave, embeddings, windows, act, config,
                                      component_ablation=component_ablation)
        elapsed = perf_counter() - start
        # The baseline has to match down to the original RTTM rounding.
        if rttm(predictions["v2"], key) != (saved / (key + ".rttm")).read_text(encoding="utf-8-sig"):
            raise ValueError(f"V2 replay differs from saved prediction for {key}")
        yield key, predictions, dict(trace, shared_postprocess_s=elapsed,
                                     segmentation_key=stamp, embedding_key=path.stem)


def write_component_pairs(scores, out):
    pairs, deltas = [], []
    scopes = [("full", c) for c in sorted({r["corpus"] for r in scores})]
    scopes += [("full", "ALL"), ("without_long_source", "ALL"), ("collapse_clean_donors", "ALL")]
    fields = ("micro_der", "miss", "fa", "speaker_error", "overlap_der",
              "nonoverlap_der", "overlap_precision", "overlap_recall")
    for scope, corpus in scopes:
        for collar in sorted({r["collar"] for r in scores}):
            pool = {s: {} for s in COMPONENT_SYSTEMS}
            scope_keys = set()
            for row in scores:
                system = row["system"]
                if row["collar"] != collar:
                    continue
                if corpus != "ALL" and row["corpus"] != corpus:
                    continue
                if scope == "without_long_source" and row["corpus"] == LONG_SOURCE:
                    continue
                key = row["corpus"], row["recording"]
                scope_keys.add(key)
                if system not in pool:
                    continue
                item = dict(row, group="all_clean_donors") if (
                    scope == "collapse_clean_donors" and row["corpus"] == "synthetic_clean"
                ) else row
                if key in pool[system]:
                    raise ValueError(f"Duplicate component score: {system}, {key}")
                pool[system][key] = item
            if not scope_keys:
                continue
            keys = pool[COMPONENT_SYSTEMS[0]].keys()
            if keys != scope_keys or any(bucket.keys() != keys for bucket in pool.values()):
                raise ValueError("Incomplete matched component profile")
            anchor = pool[COMPONENT_SYSTEMS[0]]
            for bucket in pool.values():
                if any(bucket[k][field] != anchor[k][field] for k in keys
                       for field in ("audio_sha256", "reference_sha256")):
                    raise ValueError("Mismatched component inputs or references")
            aggregates = {s: _aggregate(list(rows.values())) for s, rows in pool.items()}
            for bits, baseline in zip(product((0, 1), repeat=3), COMPONENT_SYSTEMS):
                for i, factor in enumerate(("s", "o", "f")):
                    if bits[i]:
                        continue
                    changed = tuple(1 if j == i else val for j, val in enumerate(bits))
                    system = "ablation_s{}_o{}_f{}".format(*changed)
                    labels = dict(scope=scope, corpus=corpus, collar=collar,
                                  baseline=baseline, system=system, factor=factor)
                    pair, details = _paired(pool[baseline], pool[system], labels)
                    if pair is None:
                        continue
                    for field in fields:
                        a, b = aggregates[baseline][field], aggregates[system][field]
                        pair["baseline_" + field] = a
                        pair["candidate_" + field] = b
                        pair["delta_" + field] = None if a is None or b is None else b-a
                    pair["ci_interpretation"] = "exploratory micro-DER interval; no multiplicity correction"
                    pairs.append(pair)
                    if corpus == "ALL" and scope == "full":
                        deltas.extend(details)
    _write(out, "component_pairs", pairs)
    _write(out, "component_paired_deltas", deltas)


def run(args, label):
    from .comparison import summarize, validate_hyp
    from .summary import _plot

    component_ablation = getattr(args, "component_ablation", False)
    systems = SYSTEMS + COMPONENT_SYSTEMS if component_ablation else SYSTEMS
    meta, rows, locations = inputs(args, label)
    if component_ablation and 0 not in meta["config"]["collars"]:
        raise ValueError("Component ablation requires a zero-collar score")
    out = args.output / label
    out.mkdir(exist_ok=False)
    names = dict(v2="V2 · " + label.upper(), v2_overlap="V2 · Перекрытия",
                 v2_noise="V2 · Защита от шума", v2_guarded="V2 · Без отсечения фона",
                 v2_joint="V2 · Шум и перекрытия")
    if component_ablation:
        names.update({s: "Контроль · " + s.removeprefix("ablation_") for s in COMPONENT_SYSTEMS})
    for system in systems:
        (out / "rttm" / system).mkdir(parents=True)
    by_id = {r["key"]: r for r in rows}
    trace = []
    for key, predictions, detail in replay(args.root, rows, locations, label,
                                             component_ablation=component_ablation):
        if component_ablation and predictions["ablation_s1_o1_f1"] != predictions["v2_joint"]:
            raise ValueError(f"Full ablation does not match v2_joint for {key}")
        for system in systems:
            hyp = validate_hyp(predictions[system], by_id[key]["duration"])
            (out / "rttm" / system / (key + ".rttm")).write_text(rttm(hyp, key), encoding="utf-8")
        trace.append(dict(recording=key, **detail))
    (out / "trace.json").write_text(json.dumps(trace, indent=2, allow_nan=False), encoding="utf-8")
    # Read historical scores and reference annotations only after predictions are complete.
    prior = {(r["recording"], r["collar"]): r
             for r in read_json(args.root / "interaction" / label / "per_recording.json")
             if r["system"] == "refine_agreement"}
    scores = []
    for row in rows:
        key = row["key"]
        reference = read_rttm(checked(row, "reference").read_text(encoding="utf-8-sig"))
        for system in systems:
            hyp = load_hyp(out / "rttm" / system, key)
            for c in meta["config"]["collars"]:
                prev = prior[key, c] if system == "v2" else None
                scores.append(dict(evaluate(row, reference, hyp, c, system, prev),
                                   audio_sha256=row["audio_sha256"], reference_sha256=row["reference_sha256"]))
    overall = summarize(scores, systems, out, "full", names=names)
    aggregates = read_json(out / "aggregate.json")
    _plot(aggregates, out)
    subset, differences = [], []
    for c in meta["config"]["collars"]:
        pool = {s: {(r["corpus"], r["recording"]): r for r in scores if
                    r["system"] == s and r["collar"] == c and r["corpus"] != LONG_SOURCE} for s in systems}
        for system, bucket in pool.items():
            subset.append(dict(system=system, collar=c, **_aggregate(list(bucket.values()))))
            if system != "v2":
                pair, _ = _paired(pool["v2"], bucket, dict(collar=c, baseline="v2", system=system))
                differences.append(pair)
    # Synthetic mixtures reuse donors. Collapse them as one resampling unit.
    sensitivity = []
    for c in meta["config"]["collars"]:
        pool = {s: {(r["corpus"], r["recording"]):
                    dict(r, group="all_clean_donors") if r["corpus"] == "synthetic_clean" else r
                    for r in scores if r["system"] == s and r["collar"] == c} for s in systems}
        for system in systems[1:]:
            pair, _ = _paired(pool["v2"], pool[system], dict(collar=c, baseline="v2", system=system))
            sensitivity.append(pair)
    _write(out, "paired_collapse_clean", sensitivity)
    _write(out, "without_long_source", subset)
    _write(out, "paired_without_long_source", differences)
    if component_ablation:
        write_component_pairs(scores, out)
    print(label, [(r["system"], round(100*r["micro_der"], 4)) for r in overall], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=allowed, required=True)
    parser.add_argument("--component-ablation", action="store_true",
                        help="report eight matched split, overlap and floor combinations")
    args = parser.parse_args()
    cfg = settings()
    args.assets, args.root = allowed(cfg["assets"]), allowed(cfg["root"])
    args.config = read_json(PROJECT / "configs/hybrid_adaptive.json")
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(config=args.config, primary="v2_joint", baseline="v2",
                    hashes={p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")})
    if args.component_ablation:
        protocol["component_ablation"] = dict(
            systems=list(COMPONENT_SYSTEMS), baseline="ablation_s0_o0_f0",
            source="selected primary before historical V2 overlap refinement",
            operation_order=["guarded_split", "recurrent_overlap", "floor_trim"],
            interpretation="exploratory matched conditional effects",
        )
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    for label in ("ft10", "ft8"):
        run(args, label)


if __name__ == "__main__":
    main()

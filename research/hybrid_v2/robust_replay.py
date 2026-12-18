"""Replay five paired decisions from cached V2 features with no model downloads."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from utils.provenance import sha256
from .adaptive_replay import PROFILES, LONG_SOURCE, evaluate, inputs, load_hyp
from .assets import allowed, checked, read_rttm, rttm, waveform
from .comparison_config import PROJECT, read_json, settings
from .robust_turns import SYSTEMS, variants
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


def replay(root, rows, locations, label="ft10"):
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
        predictions, trace = variants(streams, wave, embeddings, windows, act, config)
        elapsed = perf_counter() - start
        # The baseline has to match down to the original RTTM rounding.
        if rttm(predictions["v2"], key) != (saved / (key + ".rttm")).read_text(encoding="utf-8-sig"):
            raise ValueError(f"V2 replay differs from saved prediction for {key}")
        yield key, predictions, dict(trace, shared_postprocess_s=elapsed,
                                     segmentation_key=stamp, embedding_key=path.stem)


def run(args, label):
    from .comparison import summarize, validate_hyp
    from .summary import _plot

    meta, rows, locations = inputs(args, label)
    out = args.output / label
    out.mkdir(exist_ok=False)
    names = dict(v2="V2 · " + label.upper(), v2_overlap="V2 · Перекрытия",
                 v2_noise="V2 · Защита от шума", v2_guarded="V2 · Без отсечения фона",
                 v2_joint="V2 · Шум и перекрытия")
    for system in SYSTEMS:
        (out / "rttm" / system).mkdir(parents=True)
    by_id = {r["key"]: r for r in rows}
    trace = []
    for key, predictions, detail in replay(args.root, rows, locations, label):
        for system in SYSTEMS:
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
        for system in SYSTEMS:
            hyp = load_hyp(out / "rttm" / system, key)
            for c in meta["config"]["collars"]:
                prev = prior[key, c] if system == "v2" else None
                scores.append(dict(evaluate(row, reference, hyp, c, system, prev),
                                   audio_sha256=row["audio_sha256"], reference_sha256=row["reference_sha256"]))
    overall = summarize(scores, SYSTEMS, out, "full", names=names)
    aggregates = read_json(out / "aggregate.json")
    _plot(aggregates, out)
    subset, differences = [], []
    for c in meta["config"]["collars"]:
        pool = {s: {(r["corpus"], r["recording"]): r for r in scores if
                    r["system"] == s and r["collar"] == c and r["corpus"] != LONG_SOURCE} for s in SYSTEMS}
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
                    for r in scores if r["system"] == s and r["collar"] == c} for s in SYSTEMS}
        for system in SYSTEMS[1:]:
            pair, _ = _paired(pool["v2"], pool[system], dict(collar=c, baseline="v2", system=system))
            sensitivity.append(pair)
    _write(out, "paired_collapse_clean", sensitivity)
    _write(out, "without_long_source", subset)
    _write(out, "paired_without_long_source", differences)
    print(label, [(r["system"], round(100*r["micro_der"], 4)) for r in overall], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=allowed, required=True)
    args = parser.parse_args()
    cfg = settings()
    args.assets, args.root = allowed(cfg["assets"]), allowed(cfg["root"])
    args.config = read_json(PROJECT / "configs/hybrid_adaptive.json")
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(config=args.config, primary="v2_joint", baseline="v2",
                    hashes={p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")})
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    for label in ("ft10", "ft8"):
        run(args, label)


if __name__ == "__main__":
    main()

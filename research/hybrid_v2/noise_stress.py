"""Paired ViMD robustness check on six sources, two layouts and ten conditions.

Only audio and its digest reach the selector. Freeze all predictions before
opening reference RTTMs. Noise variants are repeated observations, not new voices.
"""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from .comparison_config import PROJECT, read_json, settings
from .summary import _aggregate, _paired, _write
from .robust_turns import SYSTEMS


COLLARS = (0., .25)
CONDITIONS = {"clean": 42, **{f"{kind}_{level}dB": 2026
                              for kind in ("awgn", "pink", "brown") for level in (5, 10, 20)}}


def select_cases(manifest):
    expected = {}
    for condition, seed in CONDITIONS.items():
        for i in range(1, 7):
            group = f"v{i:02d}"
            for layout in ("partial_overlap", "sequential"):
                key = f"ViMD_noise__{group}_{layout}__{condition}__{seed}"
                expected[key] = (group, layout, condition)
    found, audio = {}, set()
    for row in manifest:
        key = row["key"]
        if key not in expected:
            continue
        if (row["dataset"] != "ViMD_noise" or row["id"] != key.removeprefix("ViMD_noise__")
                or (row["group"], row["layout"], row["condition"]) != expected[key]
                or row["split"] != "noisy" or row.get("uem") is not None
                or not np.isfinite(row["duration"]) or row["duration"] <= 0):
            raise ValueError(f"Inconsistent ViMD metadata for {key}")
        if key in found or row["audio_sha256"] in audio:
            raise ValueError(f"Duplicate ViMD input {key}")
        if not all(re.fullmatch("[0-9a-f]{64}", row[f + "_sha256"]) for f in ("audio", "reference")):
            raise ValueError(f"Invalid digest for {key}")
        found[key] = row
        audio.add(row["audio_sha256"])
    if found.keys() != expected.keys():
        raise ValueError(f"Incomplete stress profile, got {len(found)} of {len(expected)} cases")
    return [found[key] for key in expected]


def summarize(results, output):
    aggregate, paired, deltas = [], [], []
    for collar in COLLARS:
        scored = [x for x in results if x["collar"] == collar]
        for condition in ("ALL", "NOISY", *CONDITIONS):
            data = {s: {} for s in SYSTEMS}
            for item in scored:
                kind = item["condition"]
                if condition in ("ALL", kind) or (condition == "NOISY" and kind != "clean"):
                    key = item["corpus"], item["recording"]
                    bucket = data[item["system"]]
                    if key in bucket:
                        raise ValueError("Duplicate score")
                    bucket[key] = item
            expected = {"ALL": 120, "NOISY": 108}.get(condition, 12)
            labels = dict(condition=condition, collar=collar)
            for name, bucket in data.items():
                if len(bucket) != expected or bucket.keys() != data["v2"].keys():
                    raise ValueError(f"Incomplete paired scores for {condition} / {name}")
                aggregate.append(dict(**labels, system=name, **_aggregate(list(bucket.values()))))
                if name != "v2":
                    pair, detail = _paired(data["v2"], bucket, dict(**labels, baseline="v2", system=name))
                    paired.append(pair)
                    if condition == "ALL":
                        deltas.extend(dict(row, condition=bucket[row["source_corpus"], row["recording"]]["condition"])
                                      for row in detail)
    for name, rows in (("aggregate", aggregate), ("paired", paired), ("paired_deltas", deltas),
                       ("per_recording", results)):
        _write(output, name, rows)


def evaluate_saved(cases, output):
    from .adaptive_replay import evaluate, load_hyp
    from .assets import checked, read_rttm

    references, results = {}, []
    for row in cases:
        key = row["key"]
        text = checked(row, "reference").read_text(encoding="utf-8-sig")
        if any(line.split()[1] != row["id"] for line in text.splitlines() if line.strip()):
            raise ValueError(f"Mismatched reference URI for {key}")
        ref = read_rttm(text)
        if not ref or references.setdefault((row["group"], row["layout"]), ref) != ref:
            raise ValueError(f"Inconsistent reference across conditions for {key}")
        for system in SYSTEMS:
            hyp = load_hyp(output / "rttm" / system, key)
            for collar in COLLARS:
                result = evaluate(row, ref, hyp, collar, system)
                results.append(dict(result, condition=row["condition"], layout=row["layout"],
                                    audio_sha256=row["audio_sha256"], reference_sha256=row["reference_sha256"]))
    summarize(results, output)


def single_cases(manifest):
    """Fixed synthetic indices outside the first 20 V2 examples. Verify K after inference."""
    wanted = {f"holdout_{i:06d}" for i in range(21, 151, 5)}
    rows = [r for r in manifest if r["dataset"] == "synthetic_clean" and r["id"] in wanted]
    if (len(rows) != len(wanted) or {r["id"] for r in rows} != wanted
            or len({r["audio_sha256"] for r in rows}) != len(wanted)
            or any(r["duration"] < 10 or r.get("uem") is not None
                   or r["key"] != "synthetic_clean__" + r["id"] for r in rows)):
        raise ValueError("Invalid single-speaker control profile")
    return sorted(rows, key=lambda r: r["id"])


def control_clips(wave, seed):
    """Paired first ten seconds of clean and noisy speech, in memory at 16 kHz."""
    clip = np.asarray(wave[:160000], dtype=np.float32)
    if clip.shape != (160000,) or not np.isfinite(clip).all() or not np.any(clip):
        raise ValueError("Expected ten seconds of non-silent audio")
    noise = np.random.default_rng(seed).standard_normal(len(clip))
    scale = np.linalg.norm(clip) / np.linalg.norm(noise)
    yield "clean", clip
    for db in (5, 10):
        mixed = clip + noise * (scale * 10 ** (-db / 20))
        yield f"awgn_{db}dB", (mixed / max(1., np.abs(mixed).max())).astype(np.float32)


def output_speaker_count(hyp, duration):
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid control duration")
    speakers = set()
    for start, end, speaker in hyp:
        if not np.isfinite(start) or not np.isfinite(end) or end <= start:
            raise ValueError("Invalid control prediction interval")
        if max(0., start) < min(duration, end):
            speakers.add(speaker)
    return len(speakers)


def control_counts(rows):
    seen = set()
    candidates = false_splits = missing = 0
    for row in rows:
        key = (row["corpus"], row["recording"])
        if key in seen:
            raise ValueError("Duplicate control recording within system/condition/collar")
        seen.add(key)
        count = row["output_speakers"]
        if not isinstance(count, (int, np.integer)) or count < 0:
            raise ValueError("Invalid output speaker count")
        candidates += int(row["split_decision"] == "split")
        false_splits += int(count > 1)
        missing += int(count == 0)
    return dict(control_recordings=len(seen), splits=candidates,
                splits_semantics="accepted_candidate_shared_across_systems_not_output_splits",
                split_candidates_accepted=candidates,
                false_split_recordings=false_splits, no_speaker_recordings=missing)


def single_control(cases, args, encoder, segmenter):
    from hashlib import sha256
    from .assets import checked, waveform, read_rttm, rttm
    from .adaptive_replay import evaluate, load_hyp
    from .comparison import validate_hyp
    from .predict import select_variants

    jobs = []
    for row in cases:
        for condition, clip in control_clips(waveform(row), int(row["audio_sha256"][:16], 16)):
            digest = sha256(clip.astype("<f4").tobytes()).hexdigest()
            key = row["key"] + "__" + condition
            hyps, info = select_variants(args, encoder, segmenter, clip, digest)
            for name in SYSTEMS:
                path = args.output / "rttm" / name / (key + ".rttm")
                path.write_text(rttm(validate_hyp(hyps[name], 10.), key), encoding="utf-8")
            jobs.append((dict(row, key=key, duration=10.), condition, digest, info["split"]["reason"]))
    results = []
    for row, condition, digest, decision in jobs:
        ref = read_rttm(checked(row, "reference").read_text(encoding="utf-8-sig"))
        if len({s for a, b, s in ref if a < 10 and b > 0}) != 1:
            raise ValueError("Not a single-speaker control")
        for system in SYSTEMS:
            hyp = load_hyp(args.output / "rttm" / system, row["key"])
            for collar in dict.fromkeys(COLLARS):
                results.append(dict(evaluate(row, ref, hyp, collar, system), condition=condition,
                                    clip_sha256=digest, split_decision=decision,
                                    output_speakers=output_speaker_count(hyp, row["duration"])))
    _write(args.output, "per_recording", results)
    aggregate = []
    for condition in ("clean", "awgn_5dB", "awgn_10dB"):
        for collar in dict.fromkeys(COLLARS):
            for system in SYSTEMS:
                group = [r for r in results if r["condition"] == condition and r["collar"] == collar
                         and r["system"] == system]
                aggregate.append(dict(condition=condition, collar=collar, system=system,
                                      **control_counts(group), **_aggregate(group)))
    _write(args.output, "aggregate", aggregate)


def main():
    import torch
    from utils.provenance import sha256
    from .adaptive_replay import PROFILES
    from .assets import MANIFESTS, Encoder, allowed, rttm, waveform
    from .comparison import validate_hyp
    from .predict import select_variants
    from .segmentation import Segmenter

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=allowed)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--single-control", action="store_true")
    args = parser.parse_args()
    cfg = settings()
    args.config = read_json(PROJECT / "configs/hybrid_v2.json")
    args.encoder = PROFILES["ft10"][2]
    args.assets, args.weights = allowed(cfg["assets"]), allowed(cfg["weights"])
    args.cache = args.output / "cache"
    args.batch = 32 if args.device == "cuda" else 4
    torch.set_num_threads(2)
    torch.manual_seed(args.config["seed"])
    np.random.seed(args.config["seed"])
    manifest = args.assets / MANIFESTS / "inputs.json"
    cases = (single_cases if args.single_control else select_cases)(read_json(manifest))
    args.output.mkdir(parents=True, exist_ok=False)
    for name in SYSTEMS:
        (args.output / "rttm" / name).mkdir(parents=True)
    encoder = Encoder(args)
    segmenter = Segmenter(allowed(cfg["segmentation"]), args.device, args.batch, args.config["step_fraction"])
    fields = ("key", "audio_sha256", "reference_sha256", "group", "layout", "condition", "duration")
    run = dict(config=args.config, adaptive=read_json(PROJECT / "configs/hybrid_adaptive.json"),
               encoder=encoder.stamp, segmentation=segmenter.stamp, systems=SYSTEMS,
               collars=COLLARS, manifest_sha256=sha256(manifest), single_control=args.single_control,
               conditions=["clean", "awgn_5dB", "awgn_10dB"] if args.single_control else CONDITIONS,
               source={p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
               recordings=[{f: r[f] for f in fields if f in r} for r in cases])
    (args.output / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    if args.single_control:
        return single_control(cases, args, encoder, segmenter)
    with (args.output / "trace.jsonl").open("x", encoding="utf-8") as trace:
        for i, row in enumerate(cases, start=1):
            wave = waveform(row)
            start = perf_counter()
            hyps, info = select_variants(args, encoder, segmenter, wave, row["audio_sha256"])
            seconds = perf_counter() - start
            if set(hyps) != set(SYSTEMS):
                raise ValueError("Incomplete set of hypotheses")
            for name, hyp in hyps.items():
                text = rttm(validate_hyp(hyp, row["duration"]), row["key"])
                (args.output / "rttm" / name / (row["key"] + ".rttm")).write_text(text, encoding="utf-8")
            entry = dict(recording=row["key"], shared_inference_s=seconds, diagnostics=info)
            trace.write(json.dumps(entry, allow_nan=False, default=lambda x: x.tolist()) + "\n")
            trace.flush()
            if i % 12 == 0:
                print(i, "of", len(cases), row["condition"], flush=True)
    evaluate_saved(cases, args.output)


if __name__ == "__main__":
    main()

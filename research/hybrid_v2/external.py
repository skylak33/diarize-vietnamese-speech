"""Re-score archived full systems against matching V2 subsets. No inference."""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path

from utils.provenance import sha256
from .assets import allowed, checked, read_rttm, records
from .metrics import score
from .summary import summarize


@lru_cache(maxsize=32)
def _load(path):
    return json.loads(allowed(path).read_text(encoding="utf-8-sig"))


def _check(ok, context):
    if not ok:
        raise ValueError(f"Archive mismatch: {context}")


def _manual(row, controls):
    """Match provisional human controls by WAV, EAF, UEM and archived RTTM hashes."""
    key = row["id"]
    root = controls or allowed(row["cache"]).parents[3] / "diarization_improvement_lab_20261204/overlap_detection"
    item, = (r for r in _load(root / "controls.json") if r["recording_id"] == key)
    source = root / "manual_rescore"
    hashes = _load(source / "score_provenance.json")["inputs"][key]
    _check(item["audio_sha256"] == hashes["audio_path"] == row["audio_sha256"], key)
    _check(item["reference_eaf_sha256"] == row["eaf_sha256"] == sha256(checked(row, "eaf")), key)
    _check(item["uem"] == row["uem"] and item["duration"] == row["duration"], key)
    with (source / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        old = {(r["system"], float(r["collar"])): r for r in csv.DictReader(stream)
               if r["recording_id"] == key and r["skip_overlap"] == "False"}
    for kind, name, model, version in (
        ("pyannote", "Community-1", "pyannote/speaker-diarization-community-1", "4.2.0"),
        ("nemo", "Nemotron-3 offline Q8", "nvidia/Nemotron-3-Diarization", "0.3.1"),
    ):
        path = allowed(item[kind + "_rttm"])
        _check(sha256(path) == hashes[kind + "_rttm"], key)
        setup = _load(path.parents[1] / "run.json")[kind]
        _check(setup["completed"] and setup["model"].split("@")[0] == model, name)
        _check(setup.get("installed_version", setup.get("version")) == version, name)
        if kind == "nemo":
            _check("--offline" in setup["args"], name)
        yield name, path, setup["model"], version, {c: old[kind, c] for c in (0, .25)}


def _sommelier(row):
    """Shared WAV manifest and original score parity. No historical per-RTTM hashes."""
    key = row["id"]
    root = allowed(row["audio"]).parents[2]
    plan = _load(root / "fd/oriA-corpus-plan.json")
    _check(row["revision"] == plan["revision"] and key in plan["recordings"], key)
    _check(plan["files"][f"fd/oriA/{key}.wav"]["sha256"] == row["audio_sha256"], key)
    for folder, name, model, version in (
        ("pyannote-3.1", "pyannote 3.1", "pyannote/speaker-diarization-3.1", "3.3.2"),
        ("nemo-sortformer-v21", "Sortformer v2.1", "nvidia/diar_streaming_sortformer_4spk-v2.1", "2.7.3"),
    ):
        source = root / "external-baselines" / folder
        setup = _load(source / "setup.json")
        status = _load(source / "run-status.json")
        _check(status["done"] == status["expected"] == len(plan["recordings"]) and not status["failures"], name)
        _check(setup["model"] == model and setup["package_version"] == version, name)
        _check(setup["channels"] == "stereo mean" and setup["sample_rate"] == 16000, name)
        identity = model + ("@" + setup["model_revision"] if "model_revision" in setup else "")
        old = {c: _load(source / f"der-{tag}.json")[key]
               for c, tag in ((0, "no-collar"), (.25, "collar-0.25s"))}
        yield name, source / "hypothesis" / f"{key}.rttm", identity, version, old


def _journal(directory, systems):
    root = allowed(directory)
    if root.name == "journal.jsonl":
        root = root.parent
    meta = _load(root / "run.json")
    result = {}
    with (root / "journal.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)
            if entry["system"] in systems:
                key = (entry["recording"], entry["system"], entry["collar"])
                _check(key not in result, key)
                result[key] = entry
    return meta, result


def compare(args):
    audit, history = _journal(args.audit, {"A0"})
    systems = ["A0"]
    if args.neural:
        neural, other = _journal(args.neural, {"B3", "B5"})
        _check(neural["encoder"] == audit["encoder"], "encoder")
        _check(neural["recordings"] == audit["recordings"], "paired inputs")
        history.update(other)
        systems.extend(["B3", "B5"])
    meta = {r["key"]: r for r in audit["recordings"]}
    summaries = {}
    # Never pool disjoint evaluations across model generations.
    for dataset, source in (("ViNatural_manual_EAF", _manual), ("vi-sommelier-v0-oriA", _sommelier)):
        results = []
        for row in records(args.assets, audit["config"]):
            if row["dataset"] != dataset:
                continue
            key, duration = row["key"], row["duration"]
            _check(all(row[k] == v for k, v in meta[key].items()), key)
            checked(row, "audio")
            ref = read_rttm(checked(row, "reference").read_text(encoding="utf-8-sig"))
            for system in systems:
                results.extend(history[key, system, c] for c in (0, .25))
            archived = source(row, args.controls) if source is _manual else source(row)
            for name, path, model, package, old in archived:
                text = allowed(path).read_text(encoding="utf-8-sig")
                _check(all(line.split()[1] == row["id"] for line in text.splitlines() if line.strip()), key)
                hyp = read_rttm(text)
                _check(all(b <= duration + .011 for _, b, _ in hyp), key)
                for c in (0, .25):
                    values = score(ref, hyp, duration, c, row.get("uem"))
                    for now, before in (("ref_s", "duration"), ("miss_s", "miss_seconds"),
                                        ("fa_s", "false_alarm_seconds"), ("speaker_error_s", "speaker_error_seconds")):
                        delta = values[now] - float(old[c][before])
                        _check(abs(delta) < 1e-5, (key, name, c, now, delta))
                    results.append(dict(recording=key, corpus=dataset, split=row["split"],
                                        group=dataset + "/" + row["group"], system=name, collar=c,
                                        duration=duration, model=model, package=package,
                                        audio_sha256=row["audio_sha256"], rttm_sha256=sha256(path),
                                        historical_rttm_digest=source is _manual,
                                        seconds=None, peak_ram_mb=None, peak_vram_mb=None, **values))
        summaries[dataset] = results
    args.output.mkdir(parents=True, exist_ok=False)
    for dataset, results in summaries.items():
        for r in summarize(results, args.output / dataset):
            if r["corpus"] == dataset:
                print(dataset, r["n"], r["system"], r["collar"], f'{100*r["micro_der"]:.4f}%')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("assets", "audit", "neural", "controls", "output"):
        parser.add_argument("--" + arg, type=Path, required=arg in {"assets", "audit", "output"})
    compare(parser.parse_args())

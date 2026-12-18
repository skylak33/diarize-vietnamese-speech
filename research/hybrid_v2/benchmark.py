"""Offline benchmark. Keep the reference text outside every deployable inference call."""
import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

from experiments.ecapa_encoder_benchmark import get_windows
from utils.provenance import sha256
from . import legacy, metrics
from .backends import cluster
from .assets import Encoder, WEIGHTS, cached, checked, read_rttm, records, rttm, waveform


def v1(args, row, wave, encoder):
    from silero_vad import __file__ as silero_path

    def detect():
        raw, vad, prob = legacy.detect(wave)
        windows = legacy.windows(vad)
        return dict(raw=np.asarray(raw).reshape(-1, 2), vad=np.asarray(vad).reshape(-1, 2),
                    probability=prob, windows=np.asarray(windows).reshape(-1, 2))

    key = dict(audio=row["audio_sha256"], version=version("silero-vad"),
               silero=sha256(Path(silero_path).parent / "data/silero_vad.jit"),
               code=sha256(Path(legacy.__file__)), vad=sha256(Path("diarize/vad.py")),
               sr=16000, loader=encoder.stamp["loader"], torch=str(torch.__version__))
    timing = cached(args.cache, "silero", key, detect)
    windows = list(map(tuple, timing["windows"]))
    emb = cached(args.cache, "ecapa_v1", {**encoder.stamp, "timing": key},
                 lambda: dict(x=encoder.windows(wave, windows)))
    start = perf_counter()
    labels, _ = cluster(emb["x"], windows)
    base = legacy.reconstruct(windows, labels)
    elapsed = perf_counter() - start + float(timing["elapsed"]) + float(emb["elapsed"])
    return timing, windows, emb["x"], labels, base, elapsed


def audit(row, timing, windows, labels, base, elapsed):
    checked(row, "cache")
    old = get_windows(row)
    same = len(old) == len(windows) and np.allclose(old, windows, atol=1e-7, rtol=0)
    stages = legacy.stages(timing["raw"].tolist(), timing["vad"].tolist(), timing["probability"],
                           windows, labels, row["duration"])
    assert stages["A0"] == base
    for name, result in stages.items():
        diag = dict(archived_windows_match=bool(same), archived_n=len(old), n_windows=len(windows))
        yield name, result, elapsed if name == "A0" else None, diag


def history(args):
    with (args.assets / "consensus_diarization_20261210/full/per_recording.csv").open(
            encoding="utf-8-sig", newline="") as stream:
        return {r["key"]: float(r["DER"]) / 100 for r in csv.DictReader(stream)
                if r["mode"] == "fixed_ahc" and r["model"] == args.encoder and r["DER"]}


def measure(args, row, systems, archive):
    ref = read_rttm(checked(row, "reference").read_text(encoding="utf-8-sig"))
    key, duration = row["key"], row["duration"]
    for system, hyp, seconds, diag in systems:
        folder = args.output / "rttm" / system
        folder.mkdir(parents=True, exist_ok=True)
        text = rttm(hyp, key)
        (folder / (key + ".rttm")).write_text(text, encoding="utf-8")
        saved = read_rttm(text)
        if len(saved) != len(hyp):
            raise ValueError(f"{key} lost RTTM intervals in {system}")
        mem = psutil.Process().memory_info()
        for collar in args.config["collars"]:
            stats = metrics.score(ref, saved, duration, collar, row.get("uem"))
            if system == "A0" and collar == .25 and key in archive:
                stats.update(archive_der=archive[key], archive_delta=stats["der"] - archive[key])
            yield dict(recording=key, corpus=row["dataset"], split=row["split"],
                       group=row["dataset"] + "/" + row["group"], system=system,
                       collar=collar, duration=duration, seconds=seconds,
                       peak_ram_mb=getattr(mem, "peak_wset", mem.rss) / 2**20,
                       peak_vram_mb=torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else None,
                       **stats, **diag)


def options():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "weights", "output", "cache"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/hybrid_v2.json"))
    p.add_argument("--encoder", choices=list(WEIGHTS), default=next(iter(WEIGHTS)))
    p.add_argument("--segmentation", type=Path)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--phase", choices=["audit", "neural"], default="audit")
    p.add_argument("--oracle", action="store_true", help="Separate diagnostic pass after all inference")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.phase == "neural" and not args.segmentation:
        p.error("Neural phase requires --segmentation")
    if args.batch < 1:
        p.error("Batch size must be positive")
    args.config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    return args


def main():
    args = options()
    torch.set_num_threads(2)
    torch.manual_seed(args.config["seed"])
    np.random.seed(args.config["seed"])
    args.output.mkdir(parents=True, exist_ok=False)
    rows = records(args.assets, args.config)[:args.limit]
    archive = history(args)
    encoder = Encoder(args)
    metadata = dict(oracle=args.oracle, config=args.config, encoder=encoder.stamp, phase=args.phase,
                    recordings=[{k: row[k] for k in ("key", "audio_sha256", "reference_sha256",
                                                      "split", "dataset", "duration")} for row in rows])
    if args.phase == "neural":
        from .hybrid import Hybrid
        engine = Hybrid(args, encoder)
        metadata["segmentation"] = engine.segmenter.stamp
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Starting {args.phase}, {len(rows)} recordings", flush=True)
    results = []
    with (args.output / "journal.jsonl").open("x", encoding="utf-8") as log:
        for i, row in enumerate(rows):
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            wave = waveform(row)
            values = v1(args, row, wave, encoder)
            timing, windows, x, labels, base, elapsed = values
            if args.phase == "audit":
                systems = audit(row, timing, windows, labels, base, elapsed)
            else:
                systems = engine.run(wave, row["audio_sha256"], values)
            for record in measure(args, row, systems, archive):
                results.append(record)
                log.write(json.dumps(record, allow_nan=False, default=lambda v: v.item()) + "\n")
            if args.phase == "neural" and args.oracle:
                from .oracle import systems as diagnostics
                ref = read_rttm(checked(row, "reference").read_text(encoding="utf-8-sig"))
                oracle = diagnostics(ref, row["duration"], windows, x, labels, base, *engine.probe)
                probes = ((key, hyp, None, {"oracle": True}) for key, hyp in oracle.items())
                for record in measure(args, row, probes, archive):
                    results.append(record)
                    log.write(json.dumps(record, allow_nan=False, default=lambda v: v.item()) + "\n")
            log.flush()
            if i < 3 or (i + 1) % 10 == 0:
                print(i + 1, row["dataset"], len(windows), flush=True)
    from .summary import summarize
    summarize([r for r in results if not r.get("oracle")], args.output)
    if args.oracle and args.phase == "neural":
        controls = [r for r in results if r.get("oracle") or r["system"] in {"A0", "B5"}]
        summarize(controls, args.output / "oracle")


if __name__ == "__main__":
    main()

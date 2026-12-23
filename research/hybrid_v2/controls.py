"""Paired representation controls and source-sensitivity analysis using frozen decisions."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .assets import Encoder, records, render, waveform, WEIGHTS
from .backends import cluster
from .benchmark import measure, v1
from .summary import _paired, _write, summarize


def control_rows(args, row, wave, encoder):
    timing, w, x, _, _, _ = v1(args, row, wave, encoder)
    for name in ("consensus", "nme", "vbx"):
        start = perf_counter()
        labels, diag = cluster(x, w, name, assets=args.assets, encoder=args.encoder, duration=row["duration"])
        result = render(w, labels, diag)
        yield "V1_" + name, result, None, dict(diag, backend_replay_seconds=perf_counter() - start)


def sensitivity(rows):
    pairs = [("A0", n) for n in ("B1", "B3", "B5", "C_consensus", "C_moe")]
    pairs += [("V1_" + n, "C_" + n) for n in ("consensus", "nme", "vbx", "moe")]
    pairs += [("C_nme", "D_nme_" + m) for m in ("affinity", "hard", "soft", "weighted")]
    pairs += [("B4", "B5"), ("B2", "B3"), ("B3", "B5"), ("C_moe", "C_consensus")]
    for subset in ("all", "without_long_ELAN", "collapse_clean", "ViYT-Diar"):
        for collar in (0, .25):
            by_system = {}
            for r in rows:
                if r["collar"] != collar:
                    continue
                if subset == "without_long_ELAN" and r["corpus"] == "ELAN_review_rev2":
                    continue
                if subset == "ViYT-Diar" and r["corpus"] != subset:
                    continue
                if subset == "collapse_clean" and r["corpus"] == "synthetic_clean":
                    r = dict(r, group="all_clean_donors")
                by_system.setdefault(r["system"], {})[r["corpus"], r["recording"]] = r
            for base, system in pairs:
                a, b = by_system[base], by_system[system]
                if a.keys() != b.keys():
                    raise ValueError("Non-identical recording sets")
                result, _ = _paired(a, b, dict(corpus=subset, baseline=base, system=system, collar=collar))
                yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "weights", "cache", "output", "neural"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    meta = json.loads((args.neural / "run.json").read_text(encoding="utf-8"))
    args.config = meta["config"]
    args.device, args.batch = meta["encoder"]["device"], meta["encoder"]["batch"]
    args.encoder, = [name for name, digest in WEIGHTS.items() if digest == meta["encoder"]["weights"]]
    torch.set_num_threads(2)
    torch.manual_seed(args.config["seed"])
    np.random.seed(args.config["seed"])
    encoder = Encoder(args)
    if encoder.stamp != meta["encoder"]:
        raise ValueError("Changed encoder")
    targets = {r["key"]: r for r in meta["recordings"]}
    results = json.loads((args.neural / "per_recording.json").read_text(encoding="utf-8"))
    for row in records(args.assets, args.config):
        if row["key"] not in targets:
            continue
        if not all(row[k] == v for k, v in targets[row["key"]].items()):
            raise ValueError("Changed input")
        baseline = control_rows(args, row, waveform(row), encoder)
        results.extend(measure(args, row, baseline, {}))
    _write(args.output, "sensitivity", list(sensitivity(results)))
    selected = {"A0", "B5", "C_moe", "C_nme", "C_consensus", "C_vbx"}
    summarize([r for r in results if r["system"] in selected or r["system"].startswith("V1_")], args.output)


if __name__ == "__main__":
    main()

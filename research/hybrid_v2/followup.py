"""Exploratory VAD-only replacement, retaining each frozen V1 backend."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .assets import Encoder, records, waveform, WEIGHTS
from .benchmark import measure
from .predict import run_one
from .segmentation import Segmenter
from .summary import summarize, _paired, _write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "weights", "cache", "controls", "segmentation", "neural", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    meta = json.loads((args.neural / "run.json").read_text(encoding="utf-8"))
    args.config = meta["config"]
    args.device, args.batch = meta["encoder"]["device"], meta["encoder"]["batch"]
    args.encoder, = [name for name, digest in WEIGHTS.items() if digest == meta["encoder"]["weights"]]
    torch.set_num_threads(2)
    torch.manual_seed(args.config["seed"])
    np.random.seed(args.config["seed"])
    seg = Segmenter(args.segmentation, args.device, args.batch, args.config["step_fraction"])
    enc = Encoder(args)
    if enc.stamp != meta["encoder"] or seg.stamp != meta["segmentation"]:
        raise ValueError("Model or frontend mismatch")
    control = json.loads((args.controls / "per_recording.json").read_text(encoding="utf-8"))
    rows = [r for r in control if r["system"].startswith("V1_") or r["system"] == "A0"]
    args.output.mkdir(parents=True, exist_ok=False)
    methods = ["consensus", "nme", "moe", "vbx"]
    for row in records(args.assets, args.config):
        wave = waveform(row)
        for method in methods:
            hyp, info = run_one(args, enc, seg, wave, row["audio_sha256"], "vad", method)
            rows.extend(measure(args, row, [("vad_" + method, hyp, None, info)], {}))
    summarize(rows, args.output)
    pairs = []
    for method in methods:
        for collar in args.config["collars"]:
            def subset(which):
                return {(r["corpus"], r["recording"]): r for r in rows
                        if r["collar"] == collar and r["system"] == which + method}
            labels = dict(corpus="ALL", baseline="V1_" + method, system="vad_" + method, collar=collar)
            original, candidate = subset("V1_"), subset("vad_")
            if original.keys() != candidate.keys():
                raise ValueError("Recording selection differs")
            pairs.append(_paired(original, candidate, labels)[0])
    _write(args.output, "within_backend", pairs)


if __name__ == "__main__":
    main()

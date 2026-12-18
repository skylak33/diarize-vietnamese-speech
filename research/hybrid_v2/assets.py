"""Read the allowed, archived ECAPA diagnostic manifests. No directory discovery."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch

from diarize.vad import load_audio
from experiments.ecapa_encoder_benchmark import batches, load_strict
from utils.provenance import sha256

SOURCE = "38505da55dde50278c762e3e8ceb32d0f5d6c71253000f042e87fde6153b514a"
WEIGHTS = {
    "old_fine_tuned_encoder_0010": "5b637fedf16c425786957886d7831e1045433177e8526a55409d37ce02ea8bd5",
    "old_fine_tuned_encoder_0008": "80bcb8e65cc3a91f693b228925e26b25eed611f7082f5dfa0e9f1e1e6378dc7e",
}
MANIFESTS = "ecapa_pretrained_benchmark_20261206"


def allowed(path):
    if re.search(r"(?i)(?:^|[^a-z])(?:dai(?:s)?(?:[^a-z]|$)|final[_-]benchmark|nir[_-]frozen)", str(path)):
        raise ValueError("Source outside V2 development protocol")
    return Path(path)


def records(assets, config):
    root = allowed(assets) / MANIFESTS
    rows = []
    for name in ("inputs.json", "manual_inputs.json"):
        rows.extend(json.loads((root / name).read_text(encoding="utf-8-sig")))
    # Fixed disjoint source selection. Avoid duplicated ViYT clips with alternate references.
    selected = []
    shows = set()
    for r in sorted(rows, key=lambda x: x["key"]):
        c = r["dataset"]
        if c not in config["profiles"]["primary"]:
            continue
        if c == "vi-sommelier-v0-oriA":
            if r["split"] != "validation" or r["group"] in shows or len(shows) >= 12:
                continue
            shows.add(r["group"])
        elif c == "synthetic_clean":
            if int(r["id"].split("_")[-1]) > 20:
                continue
        elif c == "ViMD_noise":
            if not r["key"].endswith("__awgn_10dB__42"):
                continue
        elif c == "ELAN_review_rev2":
            if r["id"] != "vi_000002":
                continue
        elif c not in {"ViYT-Diar", "ViNatural_manual_EAF"}:
            raise ValueError("Unexpected corpus")
        for field in ("audio", "reference", "cache"):
            allowed(r[field])
        if not re.fullmatch(r"[\w.-]+", r["key"]):
            raise ValueError("Unsafe recording key")
        selected.append(r)
    if not selected or len({r["audio_sha256"] for r in selected}) != len(selected):
        raise ValueError("Empty profile or repeated audio checksum")
    return selected


def read_rttm(text):
    rows = []
    uris = set()
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 8 or fields[0] != "SPEAKER":
            raise ValueError("Expected a speaker RTTM")
        uris.add(fields[1])
        start, length = map(float, fields[3:5])
        if not np.isfinite(start + length) or length <= 0 or start < 0:
            raise ValueError("Invalid RTTM interval")
        rows.append((start, start + length, fields[7]))
    if len(uris) > 1:
        raise ValueError("One recording expected")
    return rows


def rttm(rows, uri):
    lines = []
    for a, b, label in sorted(rows):
        if not label or any(c.isspace() for c in label):
            raise ValueError("Invalid speaker label")
        if round(b - a, 9) > 0:
            lines.append(f"SPEAKER {uri} 1 {a:.9f} {b-a:.9f} <NA> <NA> {label} <NA> <NA>\n")
    return "".join(lines)


def checked(row, field):
    p = allowed(row[field])
    if sha256(p) != row[field + "_sha256"]:
        raise ValueError(f"{field} digest mismatch in {row['key']}")
    return p


def waveform(row):
    x, rate = load_audio(str(checked(row, "audio")))
    if rate != 16000 or abs(len(x) / rate - row["duration"]) > .002:
        raise ValueError("Duration or sampling rate changed")
    return x


class Encoder:
    def __init__(self, args):
        src = allowed(args.assets) / "ecapa_threshold_sweep_20261209" / args.encoder / "historical_encoder.py"
        weights = allowed(args.weights) / (args.encoder + ".model")
        if sha256(src) != SOURCE or sha256(weights) != WEIGHTS[args.encoder]:
            raise ValueError("Not the archived BN-first ECAPA")
        net, info = load_strict(weights, src)
        if (info["tensors"], info["dimension"], info["channels"]) != (234, 192, 1024):
            raise ValueError("Unexpected encoder architecture")
        self.device, self.batch = args.device, args.batch
        self.net = net.to(self.device).eval()
        self.stamp = dict(weights=WEIGHTS[args.encoder], encoder=SOURCE, sr=16000,
                          padding="wrap8000", normalized=True, batch=args.batch, device=args.device,
                          torch=str(torch.__version__), extractor=sha256(Path("experiments/ecapa_encoder_benchmark.py")),
                          loader=sha256(Path("diarize/vad.py")))

    def windows(self, wave, bounds):
        return next(batches(self.net, [(wave, bounds)], self.batch, self.device))

    def signals(self, signals):
        if not signals:
            return np.empty((0, 192), np.float32)
        jobs = [(s, [(0, len(s) / 16000)]) for s in signals]
        return np.concatenate(list(batches(self.net, jobs, self.batch, self.device)))


def cached(folder, name, metadata, compute):
    """No pickle or in-place cache updates. Include original measurement on hits."""
    import os
    from time import perf_counter

    contents = json.dumps(metadata, sort_keys=True, allow_nan=False)
    key = hashlib.sha256(contents.encode()).hexdigest()
    folder = folder / name
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (key + ".npz")
    if not path.exists():
        start = perf_counter()
        values = compute()
        if metadata.get("device") == "cuda":
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, provenance=contents, elapsed=elapsed, **values)
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
    with np.load(path, allow_pickle=False) as data:
        if str(data["provenance"]) != contents:
            raise ValueError("Cache metadata mismatch")
        return {key: data[key] for key in data.files if key != "provenance"}


def render(windows, labels, diagnostics):
    """Render V1 windows exactly once, including VBx's own posterior filter."""
    from . import legacy
    from experiments.ecapa_backend import timeline_stages

    if not len(windows):
        return []
    stages = timeline_stages(windows, labels, diagnostics.get("timeline", "current"))
    return legacy._rttm(*stages["final"])

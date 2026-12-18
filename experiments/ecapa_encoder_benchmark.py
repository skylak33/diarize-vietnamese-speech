"""GPU extraction for bit-pinned upstream and project ECAPA checkpoints."""
import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import normalize

from diarize.vad import load_audio
from models.ecapa_tdnn import ECAPA_TDNN
from utils.provenance import environment, sha256


def encoder_state(path):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    raw = raw.get("state_dict", raw)
    state, discarded = {}, {}
    for key, tensor in raw.items():
        name = key.removeprefix("module.").removeprefix("speaker_encoder.").removeprefix("module.")
        if name.startswith("speaker_loss."):
            discarded[key] = list(tensor.shape)
        elif name in state:
            raise ValueError(f"Duplicate encoder key: {name}")
        else:
            state[name] = tensor
    return state, discarded


def load_strict(weight, upstream_source=None):
    state, discarded = encoder_state(weight)
    width = state["conv1.weight"].shape[0]
    cls = ECAPA_TDNN
    if upstream_source is not None:
        spec = importlib.util.spec_from_file_location("pinned_ecapa_model", upstream_source)
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        cls = upstream.ECAPA_TDNN
    encoder = cls(C=width)
    encoder.load_state_dict(state, strict=True)
    encoder.eval()
    return encoder, dict(tensors=len(state), classifier_excluded=discarded, channels=width,
                         dimension=encoder.fc6.out_features, checkpoint_sha256=sha256(weight))


def batches(encoder, jobs, batch_size, device):
    output = [None] * sum(len(windows) for _, windows in jobs)
    by_length = defaultdict(list)
    index = 0
    for audio, windows in jobs:
        for start, end in windows:
            start, end = round(start * 16000), round(end * 16000)
            signal = audio[start:end]
            if not len(signal):
                raise ValueError("Empty embedding window")
            if len(signal) < 8000:
                signal = np.pad(signal, (0, 8000-len(signal)), "wrap")
            by_length[len(signal)].append((index, signal))
            index += 1
    with torch.inference_mode():
        for group in by_length.values():
            for offset in range(0, len(group), batch_size):
                indexes, signals = zip(*group[offset:offset+batch_size])
                x = torch.from_numpy(np.stack(signals)).to(device)
                vectors = normalize(encoder(x, aug=False), dim=1).cpu().numpy()
                if not np.isfinite(vectors).all() or not (np.linalg.norm(vectors,axis=1) > 0).all():
                    raise ValueError("Non-finite or zero encoder output")
                for i, vector in zip(indexes,vectors):
                    output[i] = vector
    offset = 0
    for _, windows in jobs:
        n = len(windows)
        yield np.asarray(output[offset:offset+n], dtype=np.float32).reshape(n,encoder.fc6.out_features)
        offset += n


def get_windows(record):
    with np.load(record["cache"], allow_pickle=False) as data:
        if "windows" in data:
            return data["windows"].reshape(-1, 2)
        return np.column_stack((data["window_starts"],data["window_ends"]))


def dump(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def run(args):
    torch.set_num_threads(3)
    records = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = [row for row in records if row["split"] in args.split]
    if not records:
        raise ValueError("Empty selection")
    if any(row["split"] == "manual" for row in records) and not (args.output/"frozen.json").is_file():
        raise ValueError("Manual inputs require a frozen configuration")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    specs = {"ours": (Path("exps/exp1/model/model_0034.model"), None),
             "upstream": (args.output/"upstream/pretrain.model",args.output/"upstream/model.py")}
    path, source = specs[args.encoder]
    model, identity = load_strict(path, source)
    model = model.to(args.device)
    output = args.output/"cache"/args.encoder
    output.mkdir(parents=True, exist_ok=True)
    provenance = dict(identity=identity, adapter_sha256=sha256(Path(__file__)),
                      model_sha256=sha256(source if source else Path("models/ecapa_tdnn.py")),
                      batch=args.batch, device=args.device, seed=42, packages=environment()["packages"])
    stamp = output/"encoder.json"
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) != provenance:
        raise ValueError("Existing encoder cache has different provenance")
    if not stamp.exists():
        dump(stamp, provenance)
    # Warm up both architectures on identical lengths before measuring allocations and latency.
    next(batches(model,[(np.random.default_rng(42).standard_normal(24000).astype("float32"), [(0,1.5)])],
                 args.batch,args.device))
    if args.device == "cuda":
        torch.cuda.synchronize()
    records = [row for row in records if not (output/(row["key"]+".npz")).is_file()]
    for pos in range(0,len(records),args.chunk):
        block=records[pos:pos+args.chunk]
        jobs=[]
        for row in block:
            if sha256(row["cache"]) != row["cache_sha256"] or sha256(row["audio"]) != row["audio_sha256"]:
                raise ValueError(f"{row['key']}: source SHA256 mismatch")
            waveform, sr=load_audio(row["audio"])
            if sr != 16000 or abs(len(waveform)/sr-row["duration"]) > .002:
                raise ValueError(f"{row['key']}: preprocessing duration mismatch")
            jobs.append((waveform,get_windows(row)))
        if args.device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        vectors=list(batches(model,jobs,args.batch,args.device))
        elapsed=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated() if args.device=="cuda" else 0
        total=sum(len(windows) for _,windows in jobs)
        for row,(_,windows),emb in zip(block,jobs,vectors):
            destination=output/(row["key"]+".npz")
            temporary=destination.with_suffix(".tmp.npz")
            np.savez(temporary,windows=windows,embeddings=emb,seconds=elapsed*len(windows)/max(1,total),
                     peak_vram_bytes=peak,input_sha256=row["cache_sha256"],
                     audio_sha256=row["audio_sha256"],encoder_sha256=identity["checkpoint_sha256"])
            temporary.replace(destination)
        print(f"{args.encoder} {min(pos+args.chunk,len(records))}/{len(records)} peak={peak}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--encoder",choices=("ours","upstream"),required=True)
    parser.add_argument("--split",nargs="+",required=True)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--batch",type=int,default=32)
    parser.add_argument("--chunk",type=int,default=24)
    run(parser.parse_args())


if __name__=="__main__":
    main()

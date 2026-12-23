"""Small paired CPU comparison on frozen neural VAD embeddings, without neural inference."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from diarize.consensus import consensus_labels, expert_candidates
from utils.provenance import sha256 as file_digest
from . import frozen, matching
from .adaptive_replay import PROFILES, VAD, evaluate, inputs, load_hyp, options, verified
from .assets import checked, read_rttm, render, rttm
from .selection import distance
from .summary import _write, summarize
from .weighting import adaptive_consensus


def sample(rows, quotas):
    """Fixed hash order, with at most one variant from each source."""
    selected = []
    for corpus, size in quotas.items():
        seen = set()
        for row in sorted(rows, key=lambda x: x["audio_sha256"]):
            if row["dataset"] == corpus and row["group"] not in seen:
                selected.append(row)
                seen.add(row["group"])
                if len(seen) == size:
                    break
        if len(seen) != size:
            raise ValueError(f"Not enough distinct sources in {corpus}")
    return selected


def cache_index(folder, meta, rows):
    target = {r["audio_sha256"] for r in rows}
    expected = dict(meta["encoder"], config=meta["config"], segmentation=meta["segmentation"],
                    extract=file_digest(matching.__file__))
    matches = {}
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            text = str(data["provenance"])
        stamp = json.loads(text)
        key = stamp["audio"]
        if key not in target or any(stamp.get(k) != v for k, v in expected.items()):
            continue
        if key in matches or sha256(text.encode()).hexdigest() != path.stem:
            raise ValueError("Ambiguous VAD cache or invalid provenance digest")
        matches[key] = path
    if matches.keys() != target:
        raise ValueError("Incomplete compatible VAD cache")
    return matches


def paired_labels(x, windows, duration, assets, encoder):
    """Compute expert partitions once. Only the voting weights differ."""
    if len(x) != len(windows) or not np.isfinite(x).all():
        raise ValueError("Incompatible VAD windows and embeddings")
    if not len(x):
        return np.empty(0, int), np.empty(0, int), {"anchors": 0}
    infer, plda, options_vbx, threshold = frozen._params(assets, encoder)
    spans, order = frozen._sequence(np.asarray(windows, dtype=float), options_vbx, {})
    x = x[order]
    labels, _, _ = expert_candidates(spans, x, duration, infer, plda, options_vbx, threshold)
    cfg = frozen._manifest(assets, frozen.CONSENSUS)["consensus"]["cosine_ahc"]
    if cfg != {"weights": [1., 1., 1.], "cosine_weight": .25}:
        raise ValueError("Unexpected archived consensus")
    fixed = consensus_labels(labels, embeddings=x, **cfg)
    dynamic, detail = adaptive_consensus(x, labels)
    inverse = np.argsort(order)
    return fixed[inverse], dynamic[inverse], detail


def main():
    args = options(__doc__)
    label = args.config["primary_encoder"]
    meta, rows, locations = inputs(args, label)
    rows = sample(rows, args.config["weight_pilot"])
    cache = cache_index(args.root / "cache" / "neural_vad", meta, rows)
    out = args.output / "rttm"
    out.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.json").write_text(json.dumps(args.config, indent=2), encoding="utf-8")
    traces, predictions = [], {}
    for row in rows:
        key, duration = row["key"], row["duration"]
        path = cache[row["audio_sha256"]]
        with np.load(path, allow_pickle=False) as data:
            x = data["x"]
            windows = list(map(tuple, json.loads(str(data["provenance"]))["vad_windows"]))
        start = perf_counter()
        fixed, dynamic, trace = paired_labels(x, windows, duration, args.assets, PROFILES[label][2])
        elapsed = perf_counter() - start
        hyp = {}
        for name, y in (("fixed_consensus", fixed), ("dynamic_consensus", dynamic)):
            text = rttm(render(windows, y, {}), key)
            hyp[name] = read_rttm(text)
            (out / name).mkdir(exist_ok=True)
            (out / name / (key + ".rttm")).write_text(text, encoding="utf-8")
        baseline = hyp["fixed_consensus"]
        if distance(baseline, load_hyp(locations[VAD], key), duration) > 1e-8:
            raise ValueError("Frozen Consensus timeline differs from archive")
        predictions[key] = hyp
        traces.append(dict(recording=key, corpus=row["dataset"], n=len(x), cache_sha256=file_digest(path),
                           paired_seconds=elapsed, disagreement=distance(baseline, hyp["dynamic_consensus"], duration),
                           **trace))

    collars = meta["config"]["collars"]
    prior = verified(args.root, label, rows, collars, [VAD])
    scores = []
    for row in rows:
        key = row["key"]
        ref = read_rttm(checked(row, "reference").read_text(encoding="utf-8-sig"))
        for c in collars:
            for name, hyp in predictions[key].items():
                check = prior[key, VAD, c] if name == "fixed_consensus" else None
                scores.append(evaluate(row, ref, hyp, c, name, check))
    _write(args.output, "weights", traces)
    summary = summarize(scores, args.output)
    for result in summary:
        if result["corpus"] == "ALL":
            print(result["system"], result["n"], result["collar"], result["micro_der"])


if __name__ == "__main__":
    main()

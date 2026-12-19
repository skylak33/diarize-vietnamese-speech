"""Reference-free inference for a single local recording with frozen Old FT weights."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import torch

from diarize.vad import load_audio
from utils.provenance import sha256
from . import legacy, matching
from .assets import allowed, cached, Encoder, render, rttm, WEIGHTS
from .backends import cluster
from .segmentation import Segmenter


def run_one(args, encoder, segmenter, wave, identity, architecture="B", backend="ahc",
            overlap="masks", constraint="none", observations=None):
    """B does not evaluate Silero. A uses the original observation stream for profiles."""
    cfg = args.config
    duration = len(wave) / 16000
    act, _ = segmenter.run(wave, identity, args.cache)
    stamp = dict(encoder.stamp, audio=identity, segmentation=segmenter.stamp,
                 extract=sha256(Path(matching.__file__)), config=cfg)
    params = dict(assets=args.assets, encoder=args.encoder, duration=duration)
    if architecture == "vad":
        speech = [(act.edges[i], act.edges[j]) for i, j in matching.runs(act.speech >= .5)]
        windows = legacy.windows(speech)
        emb = cached(args.cache, "neural_vad", dict(stamp, vad_windows=windows),
                     lambda: dict(x=encoder.windows(wave, windows)))
        if observations is not None:
            observations.update(activity=act, embeddings=emb["x"], windows=windows)
        y, info = cluster(emb["x"], windows, backend, **params)
        return render(windows, y, info), info

    tracks, signals = matching.make_tracks(act, wave, cfg)
    local = cached(args.cache, "tracks", stamp, lambda: dict(x=encoder.signals(signals)))
    q, w, quality, links = matching.observations(tracks, local["x"], act, cfg)
    if architecture == "A":
        from .benchmark import v1
        timing, spans, profiles, _, _, _ = v1(args, {"audio_sha256": identity}, wave, encoder)
        y, info = cluster(profiles, spans, backend, **params)
        quality = np.maximum(.01, legacy._window_means(spans, timing["probability"]))
    elif architecture == "B":
        profiles = q
        y, info = cluster(q, w, backend, links, constraint, **params)
    else:
        raise ValueError(architecture)
    decisions, k, diag = matching.map_tracks(tracks, act, q, profiles, y, quality, cfg, locked=architecture == "B")
    votes = matching.aggregate(act, tracks, decisions, k, weighted=overlap == "weighted")
    hyp, loss = matching.reconstruct(act, votes, overlap)
    assignments = []
    for t, (label, confidence) in zip(tracks, decisions, strict=True):
        assignments.append(dict(chunk=t.chunk, active_bounds=t.interval, quality=t.quality,
                                assignment=None if label < 0 else f"G{label:03d}", confidence=confidence,
                                active=[(act.edges[t.start + a], act.edges[t.start + b])
                                        for a, b in matching.runs(t.mask)]))
    return hyp, dict(**info, **diag, **loss, assignments=assignments)


def _streams(args, encoder, seg, wave, identity, observations=None):
    """Select using only three predicted timelines for one waveform."""
    from .selection import SILERO, VAD, LOCAL
    from .benchmark import v1

    cfg = json.loads(Path("configs/hybrid_adaptive.json").read_text(encoding="utf-8-sig"))
    _, windows, x, _, _, _ = v1(args, {"audio_sha256": identity}, wave, encoder)
    labels, info = cluster(x, windows, "consensus", assets=args.assets, encoder=args.encoder,
                           duration=len(wave)/16000)
    extra = {} if observations is None else {"observations": observations}
    vad, _ = run_one(args, encoder, seg, wave, identity, "vad", "consensus", **extra)
    local, local_info = run_one(args, encoder, seg, wave, identity, "B", "consensus")
    streams = {SILERO: render(windows, labels, info), VAD: vad, LOCAL: local}
    return streams, cfg, local_info


def select_variants(args, encoder, seg, wave, identity, *, v3=False):
    from .robust_turns import variants

    observations = {}
    streams, cfg, _ = _streams(args, encoder, seg, wave, identity, observations)
    options = {"v3": True} if v3 else {}
    return variants(streams, wave, cfg=cfg, **observations, **options)


def select_one(args, encoder, seg, wave, identity):
    from .selection import choose
    from .overlap_gating import V3_SYSTEMS

    if args.policy in V3_SYSTEMS:
        outputs, trace = select_variants(args, encoder, seg, wave, identity, v3=True)
        return outputs[args.policy], dict(trace, policy=args.policy)
    if args.policy in ("v2_overlap", "v2_noise", "v2_joint"):
        outputs, trace = select_variants(args, encoder, seg, wave, identity)
        return outputs[args.policy], dict(trace, policy=args.policy)
    streams, cfg, local_info = _streams(args, encoder, seg, wave, identity)
    hyp, report = choose(streams, len(wave)/16000, cfg, args.policy)
    return hyp, dict(report, local_track_info=local_info)


def load_encoder(args):
    if args.assets is not None:
        return Encoder(args)
    # Reconstitute the pinned Python source in a private temporary directory.
    revision = "f2a05eaec73dd536c5b2228dc82f3c7d0a649baf"
    src = subprocess.check_output(["git", "show", revision + ":models/ecapa_tdnn.py"])
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "ecapa_threshold_sweep_20261209" / args.encoder / "historical_encoder.py"
        path.parent.mkdir(parents=True)
        path.write_bytes(src)
        return Encoder(argparse.Namespace(**{**vars(args), "assets": Path(temp)}))


def main():
    from .overlap_gating import V3_SYSTEMS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    for name in ("segmentation", "weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("results/pyannote_hybrid_frontend/cache"))
    parser.add_argument("--config", type=Path, default=Path("configs/hybrid_v2.json"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--encoder", choices=list(WEIGHTS), default=next(iter(WEIGHTS)))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--architecture", choices=["A", "B", "vad", "select"], default="B")
    parser.add_argument("--backend", default=None)
    parser.add_argument("--policy", choices=["gate", "refine_gate", "refine_vad", "agreement", "refine_agreement",
                                             "v2_overlap", "v2_noise", "v2_joint", *V3_SYSTEMS],
                        default=None)
    parser.add_argument("--overlap", choices=["single", "top2", "masks", "weighted"], default="masks")
    parser.add_argument("--constraint", choices=["none", "hard", "soft", "weighted", "affinity"], default="none")
    args = parser.parse_args()
    args.config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if args.constraint != "none" and args.architecture != "B":
        parser.error("Cannot-links require B")
    if args.policy is not None and args.architecture != "select":
        parser.error("--policy requires --architecture select")
    if args.policy is None:
        args.policy = "refine_gate"
    if args.backend is None:
        args.backend = "consensus" if args.architecture == "select" else "ahc"
    if args.architecture == "select" and (args.backend != "consensus" or args.overlap != "masks"):
        parser.error("The three-way selector requires frozen consensus and local masks")
    if args.backend not in [*args.config["backends"], "adaptive_consensus"] or args.batch < 1:
        parser.error("Check backend and batch size")
    if args.assets is None and args.backend not in {"ahc", "legacy", "robust", "nme"}:
        parser.error("This frozen backend needs --assets")
    torch.set_num_threads(2)
    torch.manual_seed(args.config["seed"])
    np.random.seed(args.config["seed"])
    wave, _ = load_audio(str(allowed(args.audio)))
    seg = Segmenter(args.segmentation, args.device, args.batch, args.config["step_fraction"])
    encoder, identity = load_encoder(args), sha256(args.audio)
    if args.architecture == "select":
        hyp, report = select_one(args, encoder, seg, wave, identity)
    else:
        hyp, report = run_one(args, encoder, seg, wave, identity,
                              args.architecture, args.backend, args.overlap, args.constraint)
    args.output.mkdir(parents=True, exist_ok=False)
    uri = re.sub(r"\s+", "_", args.audio.stem)
    (args.output / "prediction.rttm").write_text(rttm(hyp, uri), encoding="utf-8")
    (args.output / "mapping.json").write_text(json.dumps(report, indent=2, allow_nan=False,
                                                        default=lambda x: x.item()), encoding="utf-8")


if __name__ == "__main__":
    main()

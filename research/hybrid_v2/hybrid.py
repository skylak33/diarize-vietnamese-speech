"""Two hybrid paths. No references, gold counts or oracle calls are accepted here."""
from pathlib import Path
from time import perf_counter

import numpy as np

from utils.provenance import sha256
from . import legacy, matching
from .assets import cached, render
from .backends import cluster
from .segmentation import Segmenter


class Hybrid:
    def __init__(self, args, encoder):
        self.args = args
        self.cfg = args.config
        self.encoder = encoder
        self.segmenter = Segmenter(args.segmentation, args.device, args.batch, self.cfg["step_fraction"])

    def run(self, wave, identity, v1):
        """Generate deployable outputs. Store the ingredients for a separate offline oracle."""
        timing, windows, x, labels, base, v1_time = v1
        self.probe = None
        duration = len(wave) / 16000
        yield "A0", base, v1_time, {}
        yield "B0", base, v1_time, {}
        act, seg_time = self.segmenter.run(wave, identity, self.args.cache)
        stamp = dict(self.encoder.stamp, audio=identity, segmentation=self.segmenter.stamp,
                     extract=sha256(Path(matching.__file__)), config=self.cfg)
        speech = [(act.edges[i], act.edges[j]) for i, j in matching.runs(act.speech >= .5)]
        b1 = legacy.windows(speech)
        stamp_vad = dict(stamp, vad_windows=b1)
        emb = cached(self.args.cache, "neural_vad", stamp_vad,
                     lambda: dict(x=self.encoder.windows(wave, b1)))
        start = perf_counter()
        b1_labels, _ = cluster(emb["x"], b1)
        b1_hyp = legacy.reconstruct(b1, b1_labels) if b1 else []
        yield "B1", b1_hyp, seg_time + float(emb["elapsed"]) + perf_counter() - start, {}

        start = perf_counter()
        tracks, signals = matching.make_tracks(act, wave, self.cfg)
        prep = perf_counter() - start
        local = cached(self.args.cache, "tracks", stamp,
                       lambda: dict(x=self.encoder.signals(signals)))
        start = perf_counter()
        q, w, quality, links = matching.observations(tracks, local["x"], act, self.cfg)
        shared = seg_time + float(local["elapsed"]) + prep + perf_counter() - start
        params = dict(assets=self.args.assets, encoder=self.args.encoder, duration=duration)
        d = dict(seg_seconds=seg_time, local_seconds=float(local["elapsed"]), chunk_count=len(act.chunks),
                 uncovered_frames=int((act.support == 0).sum()))
        # V1 MoE is a transfer control on the conventional sequence, not a local-mask model.
        if "moe" in self.cfg["backends"] and len(windows):
            start = perf_counter()
            moe, info = cluster(x, windows, "moe", **params)
            hyp = render(windows, moe, info)
            yield "V1_moe", hyp, v1_time + perf_counter() - start, info

        def variants():
            yield "A", "ahc", "none"
            for method in self.cfg["backends"]:
                yield "B", method, "none"
                if method in ("ahc", "nme"):
                    for mode in self.cfg["constraint_modes"]:
                        if mode != "affinity" or method == "nme":
                            yield "B", method, mode

        for arch, method, mode in variants():
            start = perf_counter()
            if arch == "A":
                profiles, y, reliability = x, labels, legacy._window_means(windows, timing["probability"])
                reliability = np.maximum(.01, reliability)
                cost, info = shared + v1_time, {}
                variants_to_score = {"B2": "single", "B3": "masks", "A_O1": "top2", "A_O3": "weighted"}
            else:
                profiles, reliability = q, quality
                y, info = cluster(q, w, method, links, mode, **params)
                cost = shared
                if mode != "none":
                    variants_to_score = {f"D_{method}_{mode}": "masks"}
                elif method == "ahc":
                    variants_to_score = {"B4": "single", "B5": "masks", "B_O1": "top2", "B_O3": "weighted"}
                else:
                    variants_to_score = {f"C_{method}": "masks"}
            decisions, k, diag = matching.map_tracks(
                tracks, act, q, profiles, y, reliability, self.cfg, locked=arch == "B")
            cost += perf_counter() - start
            votes = {}
            for system, reconstruction in variants_to_score.items():
                weighted = reconstruction == "weighted"
                if weighted not in votes:
                    start = perf_counter()
                    scores = matching.aggregate(act, tracks, decisions, k, weighted)
                    votes[weighted] = (scores, perf_counter() - start)
                scores, agg_time = votes[weighted]
                start = perf_counter()
                hyp, loss = matching.reconstruct(act, scores, reconstruction)
                elapsed = cost + agg_time + perf_counter() - start
                if system == "B5":
                    self.probe = (act.times, act.edges, [(t.start, t.end, t.mask) for t in tracks], scores)
                yield system, hyp, elapsed, {**info, **diag, **loss, **d}

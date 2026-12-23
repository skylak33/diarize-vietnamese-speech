"""Transfer of archived V1 PLDA, consensus and selector parameters to V2 rows."""
from functools import lru_cache
import json

import numpy as np

from diarize.consensus import consensus_labels, expert_candidates
from diarize.hybrid_ahc_vbx import candidates, select
from diarize.vbx_v2 import VBxOptions, VBxTrack
from experiments.ecapa_backend import load_compatible_plda
from utils.provenance import sha256

# Pin the development manifests as well as the hashes they give for weights.
# joblib must never run on a user-supplied, unverified pickle.
CONSENSUS = "consensus_diarization_20261210"
HYBRID = "hybrid_ahc_vbx_20261209"
VBX = "vbx_v2_20261209"
MANIFESTS = {
    CONSENSUS: "965f1f2dd19ea7d97806031e2d14a3d15c82117bbaeb01b2fa8a954bbe74d0cf",
    HYBRID: "666b2051a98fd6ba4a75fcb85903abee6850303b658ac6698a9815bb5b2b95fb",
    VBX: "06b66911c46aa521866fd4375ef8fb1e6614656318595cf9abfffb115738cd86",
}


@lru_cache(maxsize=8)
def _manifest(root, name):
    path = root / name / "frozen.json"
    if sha256(path) != MANIFESTS[name]:
        raise ValueError(f"{name}: unexpected development manifest")
    return json.loads(path.read_text(encoding="utf-8-sig"))


@lru_cache(maxsize=8)
def _selector(root, name):
    import joblib

    info = _manifest(root, name)
    path = root / name / ("selectors.joblib" if name == CONSENSUS else "selector.joblib")
    if info["vb_v2_frozen_sha256"] != MANIFESTS[VBX] or sha256(path) != info["selector_sha256"]:
        raise ValueError(f"{name}: frozen model hash mismatch")
    return joblib.load(path)


@lru_cache(maxsize=8)
def _params(root, encoder):
    models = {r["model"]: r for r in _manifest(root, VBX)["models"]}
    entry = models[encoder]
    plda_file = root / VBX / "plda" / entry["recipe"] / (encoder + ".npz")
    if sha256(plda_file) != entry["plda_sha256"]:
        raise ValueError("Unexpected PLDA parameters")
    path = root / "ecapa_threshold_sweep_20261209" / encoder / "manifest.json"
    meta = json.loads(path.read_text(encoding="utf-8-sig"))
    infer, plda = load_compatible_plda(plda_file, meta["embedding_settings"])
    return infer, plda, VBxOptions(**entry["options"]), meta["threshold"]


def _sequence(w, options, trace):
    # Constant transition VBx has no simultaneous-state semantics. Keep all
    # observations, use stable input order at ties, and expose this approximation.
    center = w.mean(axis=1)
    order = np.argsort(center, kind="stable")
    spans = w[order]
    trace["sequence_reordered"] = int(np.sum(order != np.arange(len(order))))
    trace["sequence_ties"] = int(len(center) - len(np.unique(center)))
    if trace["sequence_ties"]:
        if options.gap_policy != "constant":
            raise ValueError("Elapsed-time VBx is incompatible with simultaneous rows")
        for i in range(1, len(spans)):
            delta = spans[i].mean() - spans[i - 1].mean()
            if delta <= 0:
                spans[i] += 1e-9 - delta
    return spans, order


def predict(x, w, method, root, encoder, duration, trace):
    infer, plda, options, threshold = _params(root, encoder)
    spans, order = _sequence(w, options, trace)
    duration = float(w[:, 1].max() if duration is None else duration)
    x = x[order]
    if method == "vbx":
        y, detail = VBxTrack(spans, x, plda, infer, threshold).run(options)
        trace["vbx_entropy"] = float(detail["posterior_entropy"])
    elif method == "regression":
        pair = candidates(spans, x, duration, infer, plda, options, threshold)
        decision, details = select(_selector(root, HYBRID), pair.features, "regression")
        trace.update(decision=decision, predicted_gain=details["confidence"])
        y = pair.vbx if decision == "vbx_v2" else pair.ahc
    else:
        labels, posterior, features = expert_candidates(spans, x, duration, infer, plda, options, threshold)
        config = _manifest(root, CONSENSUS)
        if method == "adaptive_consensus":
            from .weighting import adaptive_consensus
            y, detail = adaptive_consensus(x, labels)
            trace.update(detail)
        elif method == "consensus":
            y = consensus_labels(labels, embeddings=x, **config["consensus"]["cosine_ahc"])
        else:
            from experiments.run_consensus import route

            bundle = _selector(root, CONSENSUS)
            y, decision, details = route(bundle, encoder, "catboost", labels, posterior, features, x)
            trace.update(decision=decision, predicted_vbx_gain=details["predicted_gain"]["frozen"],
                         predicted_nme_gain=details["predicted_gain"]["nme_sc"])
            for name in ("vad_regions", "speech_seconds", "ahc_short_cluster_fraction",
                         "ahc_switches_per_speech_second", "posterior_entropy", "ar_agreement"):
                trace["feature_" + name] = float(features[name])
    if method == "vbx" or trace.get("decision") in {"frozen", "vbx_v2"}:
        trace["timeline"] = "raw" if options.postprocess == "posterior" else options.postprocess
    result = np.empty(len(y), dtype=int)
    result[order] = y
    return result

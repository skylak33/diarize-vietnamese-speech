"""Opt-in adapters for the original ECAPA Benchmark backends.

Input rows are reference-blind observations. Links address *input* rows, including
non-anchors. Backends return labels, never a flattened single-speaker timeline.
"""
from pathlib import Path

import numpy as np

from diarize.cluster import cluster_embeddings
from experiments.ecapa_backend import infer_backend


def _links(n, links):
    edges = {}
    for i, j, confidence in links:
        if not all(isinstance(t, (int, np.integer)) and 0 <= t < n for t in (i, j)):
            raise ValueError("Invalid cannot-link endpoint")
        if i == j:
            raise ValueError("Inconsistent self cannot-link")
        if not 0 <= confidence <= 1:
            raise ValueError("Cannot-link confidence must be in [0, 1]")
        key = (min(i, j), max(i, j))
        edges[key] = max(edges.get(key, 0.), float(confidence))
    return edges


def cluster(x, windows, method="ahc", links=(), mode="none", assets=None,
            encoder="old_fine_tuned_encoder_0010", k=None, *, duration=None):
    """Return labels aligned with x and a flat diagnostic dictionary.

    k explicitly requests an oracle AHC cut. Pass the full recording duration
    for selectors that use the ratio of speech to total time.
    """
    x = np.asarray(x)
    w = np.asarray(windows, dtype=float).reshape(-1, 2)
    if len(x) != len(w) or not np.isfinite(w).all() or np.any(w[:, 0] >= w[:, 1]):
        raise ValueError("Provide one finite increasing interval per observation")
    if len(x) and (x.ndim != 2 or not np.isfinite(x).all()
                   or np.any(np.linalg.norm(x, axis=1) == 0)):
        raise ValueError("Expected finite nonzero embedding rows")
    if method not in {"ahc", "nme", "legacy", "robust", "vbx", "consensus", "moe", "regression", "adaptive_consensus"}:
        raise ValueError(f"Unknown backend {method}")
    if mode not in {"none", "hard", "soft", "weighted", "affinity"}:
        raise ValueError(f"Unknown constraint mode {mode}")
    if mode != "none" and (method not in {"ahc", "nme"} or (mode == "affinity" and method != "nme")):
        raise ValueError("Constraints require AHC or NME. Affinity is NME-only.")
    if k is not None and (method != "ahc" or mode != "none" or not 1 <= k <= len(x)):
        raise ValueError("Oracle K requires feasible, unconstrained AHC")
    edges = _links(len(x), links)
    trace = dict(backend=method, constraint_mode=mode, n_links=len(edges), infeasible_k=0)
    if not len(x):
        y = np.empty(0, dtype=int)
    elif edges and mode != "none":
        from .constraints import constrained
        y = constrained(x, w, method, edges, mode, trace)
    elif method in {"ahc", "legacy", "robust"}:
        estimator = {"legacy": "adaptive_ahc", "robust": "adaptive_ahc_robust"}.get(method)
        y = cluster_embeddings(x, n_speakers=k, threshold=.65, count_estimator=estimator)
    elif method == "nme":
        y = infer_backend("nme_sc", w, x, .65)
    else:
        if assets is None:
            raise ValueError("Provide the frozen ECAPA Benchmark results directory")
        from .frozen import predict
        y = predict(x, w, method, Path(assets), encoder, duration, trace)
    trace.update(n_clusters=len(np.unique(y)),
                 violations=sum(int(y[i] == y[j]) for i, j in edges),
                 violation_mass=sum(c for (i, j), c in edges.items() if y[i] == y[j]))
    if mode == "hard" and trace["violations"]:
        raise RuntimeError("Hard cannot-link violated")
    return np.asarray(y, dtype=int), trace

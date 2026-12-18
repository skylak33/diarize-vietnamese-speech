"""Reference-free weighting of AHC, VBx and NME partitions of the same observations."""
from itertools import combinations

import numpy as np
from sklearn.metrics import adjusted_rand_score, silhouette_score

from diarize.consensus import MAX_ANCHORS, MAX_EXPERT_STATES, consensus_labels


EXPERTS = ("ahc", "vbx", "nme")
COSINE_WEIGHT = .25
PRIOR = .25


def adaptive_consensus(x, labels):
    """Return original consensus AHC labels and effective affinity weights.

    Evaluate each expert on the same uniformly spaced rows used by consensus.
    A positive mean silhouette supplies geometric evidence, discounted by the
    fraction of singleton clusters. Peer agreement can at most double this
    evidence. The equal additive prior gives every expert a vote even when a
    rare speaker is absent from the sample. No target count or reference enters.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Expected finite embedding rows")
    norms = np.linalg.norm(x, axis=1)
    if np.any(norms <= 1e-12):
        raise ValueError("Zero embedding has no cosine direction")
    partitions = tuple(np.asarray(z) for z in labels)
    if len(partitions) != len(EXPERTS):
        raise ValueError("Expected AHC, VBx and NME labels, in that order")
    for z in partitions:
        if z.shape != (len(x),) or z.dtype.kind not in "iufUS" or (
                z.dtype.kind == "f" and not np.isfinite(z).all()):
            raise ValueError("Expected one finite label per embedding row")
        if len(np.unique(z)) > MAX_EXPERT_STATES:
            raise ValueError("Unsupported expert state count")

    idx = np.linspace(0, len(x) - 1, min(len(x), MAX_ANCHORS), dtype=int)
    anchors = x[idx] / norms[idx, None]
    distance = np.clip(1 - anchors @ anchors.T, 0., 2.)
    distance[distance < 1e-12] = 0.  # Roundoff on duplicates can inflate silhouette.
    np.fill_diagonal(distance, 0.)
    sample = [z[idx] for z in partitions]
    agreement = np.zeros(len(EXPERTS))
    if len(idx) > 1:
        for i, j in combinations(range(len(EXPERTS)), 2):
            ari = max(0., adjusted_rand_score(sample[i], sample[j]))
            agreement[[i, j]] += ari / (len(EXPERTS) - 1)

    trace = dict(anchors=len(idx), w_cosine=COSINE_WEIGHT)
    support = np.full(len(EXPERTS), PRIOR)
    for i, (name, z) in enumerate(zip(EXPERTS, sample, strict=True)):
        _, sizes = np.unique(z, return_counts=True)
        singleton = float(np.mean(sizes == 1)) if len(sizes) else 0.
        silhouette = 0.
        if 1 < len(sizes) < len(idx):
            silhouette = float(silhouette_score(distance, z, metric="precomputed"))
        support[i] += max(0., silhouette) * (1 - singleton) * (1 + agreement[i])
        trace["silhouette_" + name] = silhouette
        trace["singleton_" + name] = singleton
        trace["agreement_" + name] = float(agreement[i])

    weights = (1 - COSINE_WEIGHT) * support / support.sum()
    trace.update({"w_" + name: float(w) for name, w in zip(EXPERTS, weights, strict=True)})
    y = consensus_labels(partitions, support, embeddings=x, cosine_weight=COSINE_WEIGHT)
    return y, trace

"""Opt-in cannot-link experiment on the frozen Consensus average-linkage stage.

Links use matching.observations row numbers. Nothing here changes the expert
partitions, primary stream, speaker matching, or acoustic overlap checks.
"""
import numpy as np
from sklearn.cluster import AgglomerativeClustering

from diarize.consensus import MAX_ANCHORS, agreement_vectors, consensus_labels
from .backends import _links


def _fit(distance, cutoff):
    model = AgglomerativeClustering(metric="precomputed", linkage="average",
                                    n_clusters=None, distance_threshold=cutoff).fit(distance)
    if model.n_clusters_ > 10:
        model = AgglomerativeClustering(metric="precomputed", linkage="average",
                                        n_clusters=10, compute_distances=True).fit(distance)
    return model


def _first_merges(model, anchors, conflicts):
    """Trace the first accepted common ancestor of each conflicting pair."""
    nodes = [{int(i)} for i in anchors]
    remaining = set(conflicts)
    events = []
    for step, (a, b) in enumerate(model.children_[:len(anchors) - model.n_clusters_]):
        left, right = nodes[a], nodes[b]
        nodes.append(left | right)
        crossed = {(i, j) for i, j in remaining if i in nodes[-1] and j in nodes[-1]}
        if crossed:
            events.append(dict(step=step + 1, left=sorted(left), right=sorted(right),
                               distance=float(model.distances_[step]), pairs=sorted(crossed)))
            remaining -= crossed
    if remaining:
        raise RuntimeError("Baseline conflicts do not match the anchor tree")
    return events


def anchor_veto(labels, embeddings, order, links, *, weights, cosine_weight, cutoff=.55):
    """Return original labels, constrained labels and diagnostics in input row order.

    labels and embeddings are already in expert time order. order[t] gives the
    corresponding original observation. Only anchor pairs have an AHC merge.
    """
    order = np.asarray(order)
    n = len(embeddings)
    if (order.dtype.kind not in "iu" or not np.array_equal(np.sort(order), np.arange(n))
            or any(len(z) != n for z in labels) or not 0 < cutoff <= 1):
        raise ValueError("Invalid Consensus sequence or cutoff")
    edges = _links(n, links)
    options = dict(weights=weights, cosine_weight=cosine_weight, embeddings=embeddings)
    original = np.empty(n, dtype=int)
    original[order] = consensus_labels(labels, cutoff=cutoff, **options)
    pos = np.linspace(0, n - 1, min(n, MAX_ANCHORS), dtype=int)
    anchors = order[pos]
    index = {int(i): t for t, i in enumerate(anchors)}
    active = [(i, j) for i, j in edges if i in index and j in index]
    conflicts = [(i, j) for i, j in active if original[i] == original[j]]
    report = dict(links=len(edges), anchor_links=len(active), conflicts=conflicts,
                  merges=[], status="unchanged")
    if not conflicts:
        return original, original.copy(), report

    x = agreement_vectors(labels, **options)
    distance = 1 - np.clip(x[pos] @ x[pos].T, 0, 1)
    np.fill_diagonal(distance, 0.)
    baseline = _fit(distance, cutoff)
    if not np.array_equal(baseline.labels_, original[anchors]):
        raise RuntimeError("Frozen Consensus anchor reconstruction failed")
    report["merges"] = _first_merges(baseline, anchors, conflicts)
    # One forbidden edge keeps the average above 1 even after averaging
    # over all possible cross pairs. Every legal distance stays unchanged.
    for i, j in active:
        a, b = index[i], index[j]
        distance[a, b] = distance[b, a] = float(len(pos)**2 + 1)
    y = _fit(distance, cutoff).labels_
    if any(y[index[i]] == y[index[j]] for i, j in active):
        # The frozen 10-cluster cap would force an illegal merge.
        report["status"] = "abstain_at_cap"
        return original, original.copy(), report

    result = np.empty_like(original)
    if n > len(pos):
        states = np.unique(y)
        prototypes = np.stack([x[pos[y == s]].mean(axis=0) for s in states])
        for start in range(0, n, 512):
            block = slice(start, start + 512)
            result[order[block]] = states[(x[block] @ prototypes.T).argmax(axis=1)]
    result[anchors] = y
    report["status"] = "veto"
    return original, result, report

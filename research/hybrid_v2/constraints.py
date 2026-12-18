"""Experimental cannot-link treatments. Constraints apply to observation rows.

Unlike the soft objectives, a hard mode either satisfies every edge or fails.
"""
from collections import defaultdict

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.preprocessing import normalize

from diarize.cluster import cluster_ahc, cluster_nme_sc
from experiments.ecapa_backend import NME_MAX_ANCHORS, infer_backend


CUT = .65
PENALTY = CUT / 2
MAX_K = 10


def _penalty(mode, confidence):
    if mode == "hard":
        return np.inf
    return PENALTY * (confidence if mode == "weighted" else 1.)


def _ahc(x, edges, mode):
    """Average cosine linkage plus maximum pair penalty across each cut."""
    distance = cdist(x, x, metric="cosine")
    np.fill_diagonal(distance, np.inf)
    penalty = np.zeros_like(distance)
    for (i, j), confidence in edges.items():
        penalty[i, j] = penalty[j, i] = _penalty(mode, confidence)
    costs = distance + penalty
    ids = np.arange(len(x))
    size = np.ones(len(x), dtype=int)
    for k in range(len(x), 1, -1):
        a, b = np.unravel_index(costs.argmin(), costs.shape)
        if costs[a, b] >= CUT and k <= MAX_K:
            break
        if not np.isfinite(costs[a, b]):
            # A greedy dead end is not a proof of graph uncolorability.
            raise ValueError("Hard AHC blocked before reaching the speaker cap")
        ids[ids == b] = a
        mean = (distance[a] * size[a] + distance[b] * size[b]) / (size[a] + size[b])
        size[a] += size[b]
        distance[a] = distance[:, a] = mean
        distance[b] = distance[:, b] = np.inf
        # Max preserves *any* forbidden edge after a merge, even into a large cluster.
        penalty[a] = penalty[:, a] = np.maximum(penalty[a], penalty[b])
        costs[a] = costs[:, a] = distance[a] + penalty[a]
        costs[b] = costs[:, b] = np.inf
    return np.unique(ids, return_inverse=True)[1]


def _affinity(x, edges, trace):
    """Demote linked pairs before top-p pruning. This is not a hard constraint.

    The original NME gate and small-sample fallback see unmodified observations.
    A positive diagonal shift makes the altered cosine matrix factorizable.
    Self-loops are discarded by NME, so the common scale preserves row ranks.
    """
    idx = np.linspace(0, len(x) - 1, min(len(x), NME_MAX_ANCHORS), dtype=int)
    anchors = normalize(x[idx])
    local = {i: k for k, i in enumerate(idx)}
    pairs = [(local[i], local[j]) for i, j in edges if i in local and j in local]
    trace["affinity_pairs"] = 0
    if len(idx) < 8 or not pairs or len(set(cluster_ahc(anchors, threshold=CUT))) == 1:
        return infer_backend("nme_sc", None, x, CUT)
    gram = anchors.astype(float) @ anchors.T.astype(float)
    for i, j in pairs:
        gram[i, j] = gram[j, i] = -2.
    trace["affinity_pairs"] = len(pairs)
    # Strict diagonal dominance keeps Cholesky stable even with duplicate rows.
    np.fill_diagonal(gram, 2 * len(anchors) + 1.)
    sampled = cluster_nme_sc(np.linalg.cholesky(gram))
    y = sampled[np.argmax(x @ anchors.T, axis=1)]
    y[idx] = sampled
    return y


def _components(neighbors):
    unseen = set(neighbors)
    while unseen:
        stack = [min(unseen)]
        seen = set()
        while stack:
            node = stack.pop()
            if node in unseen:
                unseen.remove(node)
                seen.add(node)
                stack.extend(neighbors[node])
        yield sorted(seen, key=lambda i: (-len(neighbors[i]), i))


def _assign(nodes, neighbors, unary, *, feasibility=False):
    """Exact minimum-cost coloring on one local component, or None if infeasible."""
    best = None
    optimum = np.inf
    assignment = {}
    visited = 0

    def search(depth, cost):
        nonlocal visited, optimum, best
        visited += 1
        # Each component usually contains only the two or three tracks of one
        # chunk. Never silently treat a search budget as an infeasible K.
        if visited > 100_000:
            raise ValueError("Constraint search budget exceeded")
        if depth == len(nodes):
            optimum, best = cost, assignment.copy()
            return
        i = nodes[depth]
        colors = np.argsort(unary[i], kind="stable")
        # In a pure feasibility search, unused colors are interchangeable.
        if feasibility:
            colors = colors[:len(set(assignment.values())) + 1]
        for k in colors:
            new = cost + unary[i, k]
            for j, penalty in neighbors[i].items():
                if assignment.get(j) == k:
                    new += penalty
            if new < optimum:
                assignment[i] = k
                search(depth + 1, new)
                del assignment[i]

    if len(nodes) > 64:
        raise ValueError("Expected sparse, chunk-local constraints")
    search(0, 0.)
    return best


def _required_colors(n, edges):
    """Minimum feasible K, reported as MAX_K + 1 for graphs exceeding the cap."""
    neighbors = defaultdict(dict)
    for i, j in edges:
        neighbors[i][j] = neighbors[j][i] = np.inf
    unary = np.zeros((n, MAX_K))
    k = 2
    for nodes in _components(neighbors):
        while _assign(nodes, neighbors, unary[:, :k], feasibility=True) is None:
            k += 1
            if k > MAX_K:
                return k
    return k


def _project(x, base, edges, mode, trace):
    """Minimum-cost projection of the NME partition, not a new eigensolver.

    Each move costs the positive cosine margin lost against the frozen cluster
    centroids, plus a small tie cost. Violated edges incur pair penalties. Only
    hard infeasibility permits extra labels, each with a fixed move cost > 2.
    """
    _, initial = np.unique(base, return_inverse=True)
    y = initial.copy()
    k = len(set(y))
    vectors = normalize(x)
    means = normalize(np.stack([vectors[initial == a].mean(axis=0) for a in range(k)]))
    similarity = vectors @ means.T
    chosen = similarity[np.arange(len(y)), y, None]
    unary = np.maximum(0., chosen - similarity) + 1e-6
    unary[np.arange(len(y)), y] = 0.
    neighbors = defaultdict(dict)
    for (i, j), c in edges.items():
        neighbors[i][j] = neighbors[j][i] = _penalty(mode, c)
    if mode == "hard":
        unary = np.pad(unary, ((0, 0), (0, trace["infeasible_k"])), constant_values=2.01)
    for nodes in _components(neighbors):
        solution = _assign(nodes, neighbors, unary)
        for i, label in solution.items():
            y[i] = label
    trace["moved_rows"] = int(np.sum(initial != y))
    return y


def constrained(x, w, method, edges, mode, trace):
    required = _required_colors(len(x), edges)
    if required > MAX_K and mode == "hard":
        raise ValueError("Hard constraints infeasible at the speaker cap")
    backend = "fixed_ahc" if method == "ahc" else "nme_sc"
    base = infer_backend(backend, w, x, CUT)
    k = len(set(base))
    trace.update(initial_k=k, required_k=required, infeasible_k=max(0, required-k))
    if mode == "affinity":
        return _affinity(x, edges, trace)
    if method == "ahc":
        if all(base[i] != base[j] for i, j in edges):
            return base
        return _ahc(x, edges, mode)
    return _project(x, base, edges, mode, trace)

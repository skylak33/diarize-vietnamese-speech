"""Synthetic tests for the opt-in ECAPA Benchmark adapters and cannot-links."""
from itertools import combinations
import json

import numpy as np
import pytest
from sklearn.preprocessing import normalize

from diarize.cluster import cluster_embeddings
from diarize.vbx_v2 import VBxOptions
from experiments.ecapa_backend import infer_backend
from research.hybrid_v2.backends import cluster
from research.hybrid_v2.frozen import _manifest, _sequence, CONSENSUS


def windows(x):
    return [(i / 2, i / 2 + 1.5) for i in range(len(x))]


def features(n=20):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(3, 32))[np.arange(n) % 3] + .1 * rng.normal(size=(n, 32))
    return normalize(x).astype(np.float32)


@pytest.mark.parametrize("method,estimator", [
    ("ahc", None), ("robust", "adaptive_ahc_robust"), ("legacy", "adaptive_ahc"), ("nme", None),
])
def test_unconstrained_matches_ecapa_benchmark(method, estimator):
    x = features()
    w = windows(x)
    expected = (infer_backend("nme_sc", w, x, .65) if method == "nme"
                else cluster_embeddings(x, threshold=.65, count_estimator=estimator))
    y, trace = cluster(x, w, method, links=[(0, 3, 1.)])
    np.testing.assert_array_equal(y, expected)
    assert trace["violations"] == int(y[0] == y[3])
    json.dumps(trace, allow_nan=False)
    if method in {"ahc", "nme"}:
        np.testing.assert_array_equal(cluster(x, w, method, mode="hard")[0], expected)


def test_oracle_count_is_separate():
    x = features()
    y, _ = cluster(x, windows(x), k=4)
    assert len(set(y)) == 4
    for args in ({"k": 21}, {"k": 2, "mode": "soft"}, {"k": 2, "method": "nme"}):
        with pytest.raises(ValueError, match="Oracle K"):
            cluster(x, windows(x), **args)


@pytest.mark.parametrize("method", ["ahc", "nme"])
def test_hard_clique_and_component_require_three_labels(method):
    x = np.ones((7, 3))
    links = [(0, 5, .8), (6, 4, .9), (4, 3, .7), (3, 6, 1.)]
    y, trace = cluster(x, windows(x), method, links, "hard")
    assert trace["required_k"] == 3 and trace["infeasible_k"] == 2
    assert trace["initial_k"] == 1 and trace["violations"] == 0
    assert all(y[i] != y[j] for i, j, _ in links)
    assert len(set(y)) == 3


def test_ahc_soft_and_weighted_have_different_costs():
    # Distance .5 is below the .65 cut, but above it with a .325 penalty.
    x = np.array([[1., 0.], [.5, np.sqrt(.75)]])
    links = [(0, 1, .1), (1, 0, .2)]
    y, d = cluster(x, windows(x), links=links, mode="soft")
    assert d["n_links"] == 1 and y[0] != y[1]
    y, d = cluster(x, windows(x), links=links, mode="weighted")
    assert y[0] == y[1] and d["violation_mass"] == pytest.approx(.2)


def test_nme_affinity_is_not_a_cannot_link():
    x = features(24)
    _, trace = cluster(x, windows(x), "nme", [(0, 3, .9)], "affinity")
    assert trace["affinity_pairs"] == 1
    # Short-input AHC fallback has no affinity graph to perturb.
    x = np.ones((4, 2))
    link = [(1, 2, .9)]
    assert cluster(x, windows(x), "nme", link, "affinity")[1]["violations"] == 1
    assert cluster(x, windows(x), "nme", link, "hard")[1]["violations"] == 0


def test_nme_hard_includes_non_anchor_rows():
    x = np.ones((200, 3))
    missed = sorted(set(range(len(x))) - set(np.linspace(0, len(x)-1, 192, dtype=int)))
    y, _ = cluster(x, windows(x), "nme", [(missed[0], missed[1], .75)], "hard")
    assert y[missed[0]] != y[missed[1]]


@pytest.mark.parametrize("link", [(0, 0, .5), (0, 4, .5), (-1, 1, .5), (0, 1, np.nan)])
def test_bad_links_rejected(link):
    x = features(4)
    with pytest.raises(ValueError, match="cannot-link|Cannot-link"):
        cluster(x, windows(x), links=[link], mode="hard")


def test_hard_infeasibility_at_cap_is_explicit():
    x = features(11)
    links = [(i, j, 1.) for i, j in combinations(range(len(x)), 2)]
    with pytest.raises(ValueError, match="speaker cap"):
        cluster(x, windows(x), "nme", links, "hard")


def test_empty_and_singleton():
    assert not len(cluster([], [])[0])
    assert cluster([[1.]], [(0., 1.)])[0].tolist() == [0]


def test_constant_loop_tie_break_does_not_discard_tracks():
    w = np.array([[0., 6.], [1., 2.], [2., 4.], [2., 4.]])
    trace = {}
    spans, order = _sequence(w, VBxOptions(), trace)
    assert order.tolist() == [1, 0, 2, 3]
    assert np.all(np.diff(spans.mean(axis=1)) > 0) and trace["sequence_ties"] == 2
    np.testing.assert_allclose(spans, w[order], atol=1e-8, rtol=0.)
    with pytest.raises(ValueError, match="Elapsed-time"):
        _sequence(w, VBxOptions(gap_policy="elapsed"), {})


def test_unpinned_manifest_rejected_before_loading_weights(tmp_path):
    folder = tmp_path / CONSENSUS
    folder.mkdir()
    (folder / "frozen.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected development manifest"):
        _manifest(tmp_path, CONSENSUS)

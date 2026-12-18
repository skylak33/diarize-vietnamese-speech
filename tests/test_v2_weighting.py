"""Synthetic tests for the adaptive consensus rule. No models or data required."""
import json

import numpy as np
import pytest

from diarize.consensus import MAX_ANCHORS, consensus_labels
from research.hybrid_v2.weighting import adaptive_consensus


def same_partition(a, b):
    return np.array_equal(a[:, None] == a, b[:, None] == b)


def test_weighted_expert_against_two_collapsed_partitions():
    z = np.repeat([0, 1], 6)
    x = np.eye(2)[z]
    one = np.zeros(len(z), dtype=int)
    equal = consensus_labels([one, one, z], [1, 1, 1], embeddings=x, cosine_weight=.25)
    y, trace = adaptive_consensus(x, (one, one, z))
    assert len(set(equal)) == 1 and same_partition(z, y)
    assert trace["w_nme"] == pytest.approx(.75 * 1.25 / 1.75)
    assert trace["w_ahc"] == trace["w_vbx"]
    assert trace["w_cosine"] == .25
    assert sum(v for k, v in trace.items() if k.startswith("w_")) == pytest.approx(1.)
    json.dumps(trace, allow_nan=False)


def test_degraded_partition_is_downweighted_under_permuted_ids():
    z = np.repeat([0, 1], 6)
    fragmented = np.arange(len(z))
    x = np.eye(2)[z]
    y, trace = adaptive_consensus(x, (z, 10 - z, fragmented))
    y2, trace2 = adaptive_consensus(3 * x, (1 - z, z, fragmented[::-1]))
    assert trace["singleton_nme"] == 1.
    assert trace["w_nme"] < trace["w_ahc"] == trace["w_vbx"]
    assert trace == pytest.approx(trace2)
    assert same_partition(y, y2) and same_partition(y, z)


def test_mixed_labels_have_negative_silhouette_despite_majority_agreement():
    z = np.repeat([0, 1], 6)
    mixed = np.arange(len(z)) % 2
    _, trace = adaptive_consensus(np.eye(2)[z], [mixed, z, mixed])
    assert trace["silhouette_nme"] < 0
    assert trace["w_vbx"] > trace["w_ahc"] == trace["w_nme"]


@pytest.mark.parametrize("n", [0, 1, 2, 16, 410])
def test_duplicate_embeddings_give_equal_prior_and_bounded_anchors(n):
    x = np.tile([1., 1., 1.], (n, 1))
    partitions = [np.arange(n) % k for k in (1, 2, 3)]
    y, trace = adaptive_consensus(x, partitions)
    assert len(y) == n and trace["anchors"] == min(n, MAX_ANCHORS)
    assert trace["w_ahc"] == trace["w_vbx"] == trace["w_nme"] == .25
    expected = consensus_labels(partitions, [1] * 3, embeddings=x, cosine_weight=.25)
    np.testing.assert_array_equal(y, expected)


def test_identical_experts_recover_uniform_consensus_on_a_long_sequence():
    rng = np.random.default_rng(42)
    z = np.arange(600) % 4
    x = np.eye(4)[z] + .02 * rng.normal(size=(len(z), 4))
    y, trace = adaptive_consensus(x, (z, z, z))
    assert same_partition(z, y)
    assert trace["w_vbx"] == pytest.approx(.25)
    assert trace["agreement_nme"] == pytest.approx(1.)


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError, match="embedding"):
        adaptive_consensus([[0., 0.]], [[0]] * 3)
    with pytest.raises(ValueError, match="AHC"):
        adaptive_consensus(np.eye(2), [[0, 1]] * 2)
    with pytest.raises(ValueError, match="label"):
        adaptive_consensus(np.eye(2), [[0]] * 3)
    with pytest.raises(ValueError, match="label"):
        adaptive_consensus(np.eye(2), [[0, np.nan]] * 3)
    with pytest.raises(ValueError, match="state count"):
        adaptive_consensus(np.eye(17), [np.arange(17)] * 3)

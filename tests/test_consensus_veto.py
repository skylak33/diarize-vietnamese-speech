"""Only the explicit experiment may use cannot-links in Consensus."""
import numpy as np
import pytest

from diarize.consensus import MAX_ANCHORS, consensus_labels
from research.hybrid_v2.consensus_veto import anchor_veto


def run(x, links, order=None):
    labels = [np.zeros(len(x), dtype=int)] * 3
    if order is None:
        order = np.arange(len(x))
    return anchor_veto(labels, x, order, links, weights=[1., 1., 1.], cosine_weight=.25)


def test_no_links_and_singletons_are_exact():
    for n in (0, 1, 5, MAX_ANCHORS + 3):
        x = np.ones((n, 2))
        old, new, info = run(x, [])
        np.testing.assert_array_equal(old, np.zeros(n))
        np.testing.assert_array_equal(new, old)
        assert info["status"] == "unchanged"


def test_veto_propagates_through_group_merge_in_original_row_order():
    x = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    order = np.array([3, 0, 1, 2])
    old, new, info = run(x, [(3, 1, .7)], order)
    assert old[3] == old[1] and new[3] != new[1]
    assert new[3] == new[0] and new[1] == new[2]
    event, = info["merges"]
    assert {tuple(event["left"]), tuple(event["right"])} == {(0, 3), (1, 2)}
    assert event["step"] == 3 and event["distance"] == pytest.approx(.125)
    assert event["pairs"] == [(1, 3)]
    assert info["status"] == "veto"


def test_previously_separate_is_unchanged():
    z = [np.array([0, 0, 1, 1])] * 3
    x = np.eye(4)
    cfg = dict(weights=[1., 1., 1.], cosine_weight=.25)
    old, new, report = anchor_veto(z, x, np.arange(4), [(0, 3, 1.)], **cfg)
    np.testing.assert_array_equal(old, consensus_labels(z, embeddings=x, **cfg))
    np.testing.assert_array_equal(new, old)
    assert report["conflicts"] == [] and report["anchor_links"] == 1


def test_nonanchor_is_not_an_ahc_merge():
    n = MAX_ANCHORS + 1
    x = np.ones((n, 2))
    skip, = set(range(n)) - set(np.linspace(0, n-1, MAX_ANCHORS, dtype=int))
    old, new, info = run(x, [(0, skip, .6)])
    assert info["anchor_links"] == 0
    np.testing.assert_array_equal(new, old)
    _, new, info = run(x, [(0, n-1, .6)])
    assert info["status"] == "veto" and new[0] != new[-1]
    assert new[skip] in {new[0], new[-1]}


def test_infeasible_at_cap_preserves_old_partition_and_reports_it():
    links = [(i, j, 1.) for i in range(11) for j in range(i)]
    old, new, info = run(np.ones((11, 2)), links)
    assert info["status"] == "abstain_at_cap"
    np.testing.assert_array_equal(new, old)


def test_reject_inconsistent_edges_or_sequence():
    with pytest.raises(ValueError):
        run(np.eye(2), [(1, 1, .8)])
    with pytest.raises(ValueError):
        run(np.eye(2), [(0, 1, .8)], np.array([1, 1]))

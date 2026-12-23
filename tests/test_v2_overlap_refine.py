"""Synthetic tests for hypothesis-only overlap transfer."""
import json

import pytest

from research.hybrid_v2.overlap_refine import refine


def test_speaker_change_inside_overlap_and_permutation():
    main = [(0., 2., "A"), (2., 4., "B")]
    other = [(0., 2.4, "y"), (1.6, 4., "x")]
    hyp, diag = refine(main, other, 4.)
    assert hyp == [(0., 2.4, "A"), (1.6, 4., "B")]
    assert diag["overlap_refine_accepted"] == 1
    assert diag["overlap_refine_added_s"] == pytest.approx(.8)
    assert refine(main[::-1], other[::-1], 4.) == (hyp, diag)
    assert refine(hyp, other, 4.)[0] == hyp
    json.dumps(diag, allow_nan=False)


def test_no_bridge_across_silence():
    main = [(0., 2., "A"), (2.1, 4., "B")]
    other = [(0., 2.6, "x"), (1.5, 4., "y")]
    hyp, diag = refine(main, other, 4.)
    assert hyp == [(0., 2., "A"), (1.5, 2., "B"), (2.1, 2.6, "A"), (2.1, 4., "B")]
    assert diag["overlap_refine_added_s"] == pytest.approx(1.)


def test_no_overlap_only_identity_or_primary_replacement():
    main = [(0., 4., "A")]
    other = [(0., 4., "new"), (1., 2.5, "other")]
    hyp, diag = refine(main, other, 4.)
    assert hyp == main and diag["overlap_refine_mapped"] == 1
    original = [(0., 2., "A"), (2., 3., "C"), (3., 5., "B")]
    assert refine(original, [(0., 3., "x"), (2., 5., "y")], 5.)[0] == original


def test_short_and_distant_evidence_are_rejected():
    main = [(0., 2., "A"), (2., 4., "B")]
    hyp, diag = refine(main, [(0., 2.1, "x"), (1.9, 4., "y")], 4.)
    assert hyp == main and diag["overlap_refine_short"] == 1
    main = [(0., 10., "A"), (10., 12., "B")]
    hyp, diag = refine(main, [(0., 10., "x"), (1., 2., "y"), (10., 12., "y")], 12.)
    assert hyp == main and diag["overlap_refine_no_context"] == 1


def test_ambiguous_split_and_duplicates():
    main = [(0., 4., "A"), (4., 8., "B")]
    other = [(0., 2., "x"), (2., 4.5, "z"), (3.5, 8., "y")]
    hyp, diag = refine(main, other, 8.)
    assert hyp == main and diag["overlap_refine_mapped"] == 1
    assert refine(main, other + other, 8.) == (hyp, diag)


def test_empty_and_invalid_input():
    assert refine([], [], 0.)[0] == []
    assert refine([], [(0., 1., "x")], 1.)[0] == []
    with pytest.raises(ValueError):
        refine([], [], -1.)
    with pytest.raises(ValueError):
        refine([(1., 0., "A")], [], 1.)

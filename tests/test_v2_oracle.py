"""Reference-only interventions on a synthetic, overlapping speaker timeline."""

import numpy as np
import pytest

from research.hybrid_v2.metrics import score
from research.hybrid_v2.oracle import systems


def _case(scores, tracks=()):
    ref = [(0., 3., "alice"), (2., 5., "bob")]
    base = [(1., 2., "A"), (4., 5., "B")]
    return systems(ref, 6., [(0., 2.), (3., 5.)], np.eye(2), [0, 1], base,
                   np.arange(.5, 6.), np.arange(7.), tracks, scores)


def test_reference_vad_and_v1_diagnostics():
    outputs = _case(np.empty((6, 0)))
    assert outputs["E_vad"] == [(0., 3., "A"), (3., 5., "B")]
    for name in ("E_k", "E_cluster"):
        assert [(a, b) for a, b, _ in outputs[name]] == [(0., 2.), (3., 5.)]
        assert len({s for _, _, s in outputs[name]}) == 2
    for name in ("E_activity", "E_mapping", "E_overlap"):
        assert outputs[name] == []


def test_local_mask_mapping_including_unresolved():
    tracks = [(0, 4, [1, 1, 1, 0]), (1, 4, [1, 1, 0]),
              (2, 5, [1, 1, 1]), (4, 6, [0, 1])]
    hyp = _case(np.ones((6, 2)), tracks)["E_mapping"]
    assert hyp == [(0., 3., "SPEAKER_00"), (2., 5., "SPEAKER_01"), (5., 6., "UNRESOLVED_3")]
    assert score([(0., 3., "X"), (2., 5., "Y")], hyp, 6., 0.)["fa_s"] == 1.


def test_oracle_activity_keeps_speech_errors_and_osd_needs_second_vote():
    votes = np.array([[0., 0.], [1., .2], [1., 0.], [0., 1.], [0., 1.], [.7, .3]])
    ref = [(0., 3., "X"), (2., 5., "Y")]
    frozen = votes.copy()
    hyp = _case(votes)
    np.testing.assert_array_equal(frozen, votes)
    reconstruction = score(ref, hyp["E_activity"], 6., 0.)
    assert reconstruction["speech_fn_s"] == reconstruction["speech_fp_s"] == 1.
    assert reconstruction["speaker_error_s"] == 0.
    assert reconstruction["overlap_f1"] == 1.
    assert score(ref, hyp["E_overlap"], 6., 0.)["overlap_f1"] == 0.
    votes[2, 1] = .2
    assert score(ref, _case(votes)["E_overlap"], 6., 0.)["overlap_f1"] == 1.


def test_zero_duration_and_invalid_shapes():
    result = systems([], 0., [], np.empty((0, 2)), [], [], [], [0.], [], np.empty((0, 0)))
    assert len(result) == 6 and not any(result.values())
    with pytest.raises(ValueError, match="geometry"):
        _case(np.ones((5, 1)))
    with pytest.raises(ValueError, match="mask"):
        _case(np.ones((6, 1)), [(0, 3, [0, 1])])

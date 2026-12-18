"""V2 frontend timing checks against the untouched V1 implementation."""
import numpy as np
import pytest
import torch

from diarize import pipeline, vad
from research.hybrid_v2 import legacy


def test_probe_matches_silero_postprocessing_and_keeps_raw_tail(monkeypatch):
    # A subthreshold interruption is suppressed by Silero's hangover.
    values = [.1] * 4 + [.8] * 10 + [.2] * 2 + [.8] * 12

    class Model:
        def reset_states(self):
            self.scores = iter(values)

        def __call__(self, x, sr):
            return torch.tensor(next(self.scores))

    monkeypatch.setattr(vad, "_load_silero_model", Model)
    audio = np.zeros(512 * len(values) - 7, np.float32)
    raw, processed, scores = legacy.detect(audio)
    assert processed == vad.get_speech_segments_from_audio(audio, 16000)
    assert raw == [(4 * .032, 14 * .032), (16 * .032, len(audio) / 16000)]
    assert len(processed) == 1
    np.testing.assert_allclose(scores, values)


def test_empty_and_invalid_input():
    raw, processed, scores = legacy.detect([])
    assert not raw and not processed and scores.size == 0
    assert not any(legacy.stages(raw, processed, scores, [], [], 0).values())
    with pytest.raises(ValueError):
        legacy.detect(np.array([[np.inf]]))
    with pytest.raises(ValueError):
        legacy.vote([(0, 1)], [0], 1, confidence=[np.nan])


def test_live_v1_windowing_and_rttm_parity(monkeypatch):
    # Includes rejected, exact minimum, exact window, terminal anchor and a real pause.
    segments = [(0., .4), (.5, 1.), (1.1, 2.6), (2.7, 5.2), (5.4, 7.65074)]
    audio = np.zeros(8 * 16000, np.float32)
    monkeypatch.setattr(pipeline, "load_audio", lambda *_: (audio, 16000))
    monkeypatch.setattr(pipeline, "get_speech_segments", lambda *a, **k: segments)
    monkeypatch.setattr(pipeline, "extract_embedding",
                        lambda encoder, x, s, e: np.array([s, e], dtype=np.float32))
    spans, _ = pipeline.extract_embeddings_for_segments(None, audio, segments)
    assert spans == legacy.windows(segments)
    assert spans[0] == (.5, 1.) and spans[-1][1] <= segments[-1][1]
    labels = np.arange(len(spans)) % 3
    monkeypatch.setattr(pipeline, "cluster_embeddings", lambda *a, **k: labels)
    text = pipeline.diarize("probe.wav", "unused", encoder=object())
    expected = []
    for line in text.splitlines():
        p = line.split()
        expected.append((float(p[3]), float(p[3]) + float(p[4]), p[7]))
    assert legacy.reconstruct(np.asarray(spans), labels) == expected
    stages = legacy.stages(segments, segments, np.ones(250), spans, labels, 8)
    assert stages["A0"] == expected
    assert stages["coverage"] == [(a, b, "speech") for a, b in segments[1:-1]] + [
        (5.4, spans[-1][1], "speech")]
    # Partition, smoothing and merging cannot extend support in these inputs.
    support = [(a, b) for a, b, _ in stages["coverage"]]
    for name in ("initial", "reconstructed", "smoothed", "merged", "A4"):
        assert legacy._union([(a, b) for a, b, _ in stages[name]]) == support


def test_smoothing_can_vote_across_pauses_but_merge_preserves_silence():
    spans = [(0., 1.), (1.1, 2.), (2.1, 3.), (6., 7.)]
    stages = legacy.stages(spans, spans, np.ones(220), spans, [0, 1, 0, 0], 7)
    assert stages["A0"][1] == (1.1, 2., "SPEAKER_00")
    assert stages["A3"][1] == (1.1, 2., "SPEAKER_01")
    for mode in ("A0", "A2", "A3", "A4", "A5", "bridge"):
        assert [(a, b) for a, b, _ in stages[mode]] == spans


@pytest.mark.parametrize("mode", ["uniform", "triangular", "gaussian"])
def test_partial_frames_uncovered_end_and_zero_confidence(mode):
    spans = [(.003, .005), (.007, .01), (.01, .032), (.04, .12)]
    votes = legacy.vote(spans, [0, 0, 1, 2], .105, mode=mode, confidence=[1, 1, 0, .3])
    assert votes == [(.003, .005, "SPEAKER_00"), (.007, .01, "SPEAKER_00"),
                     (.04, .105, "SPEAKER_02")]
    assert legacy.vote(spans, [0, 0, 1, 2], .1, mode=mode, mask=[]) == []


def test_competing_votes_and_speech_mask():
    spans = [(0., 1.), (.5, 1.5)]
    assert legacy.vote(spans, [8, 2], 1.5, mode="uniform") == [
        (0., 1., "SPEAKER_08"), (1., 1.5, "SPEAKER_02")]
    assert legacy.vote(spans, [8, 2], 1.5, mode="uniform", confidence=[.3, .9]) == [
        (0., .5, "SPEAKER_08"), (.5, 1.5, "SPEAKER_02")]
    assert legacy.vote(spans, [8, 2], 1.5, mask=[(.4, .9)]) == [
        (.4, .75, "SPEAKER_08"), (.75, .9, "SPEAKER_02")]


def test_merge_and_intersection_preserve_multiple_speakers_and_require_evidence():
    tracks = [(0., .5, "a"), (.5, .8, "a"), (.4, 1., "b"), (.85, 1., "a"), (2., 3., "a")]
    support = [(0., 3., "a")]
    separated = [(0., .8, "a"), (.4, 1., "b"), (.85, 1., "a"), (2., 3., "a")]
    assert legacy.merge(tracks) == separated
    assert legacy.merge(tracks, max_gap=.1, probability=np.ones(100)) == separated
    assert legacy.merge(tracks, max_gap=.1, support=support, probability=np.zeros(100)) == separated
    joined = legacy.merge(tracks, max_gap=.1, support=support, probability=np.ones(100))
    assert joined == [(0., 1., "a"), (.4, 1., "b"), (2., 3., "a")]
    assert legacy.hard_mask(joined, [(.3, .5), (.7, .8)]) == [
        (.3, .5, "a"), (.4, .5, "b"), (.7, .8, "a"), (.7, .8, "b")]


def test_v1_evaluator_accounts_for_coincident_tracks():
    from eval.der import evaluate_annotations

    reference = {"probe": [(0., 1., "A"), (0., 1., "B")]}
    perfect = evaluate_annotations(reference, reference, collar=0, skip_overlap=False)["probe"]
    missed = evaluate_annotations(reference, {"probe": [(0., 1., "X")]}, collar=0,
                                  skip_overlap=False)["probe"]
    assert perfect["DER"] == 0
    assert missed["duration"] == 2 and missed["miss_seconds"] == 1
    assert missed["DER"] == 50

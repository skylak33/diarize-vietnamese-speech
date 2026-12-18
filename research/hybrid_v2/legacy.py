"""V1 timing probes and opt-in frame voting. All times are seconds, intervals half-open."""

from bisect import bisect_right
from collections import defaultdict

import numpy as np

from diarize import vad as silero
from diarize.pipeline import SAMPLE_RATE, segments_to_rttm
from experiments.ecapa_backend import timeline_stages

SILERO_STEP = 512 / SAMPLE_RATE


def detect(audio):
    """Tap the exact Silero calls used for V1 timestamping, without a second inference."""
    import torch
    from silero_vad import get_speech_timestamps

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("Expected finite mono 16 kHz audio")
    if not len(audio):
        return [], [], np.empty(0, dtype=np.float32)

    model = silero._load_silero_model()
    scores = []

    class Probe:
        def reset_states(self):
            model.reset_states()

        def __call__(self, chunk, sr):
            if len(chunk) != 512 or sr != SAMPLE_RATE:
                raise RuntimeError("Unexpected Silero frame geometry")
            probability = model(chunk, sr)
            scores.append(probability.item())
            return probability

    stamps = get_speech_timestamps(
        torch.from_numpy(audio), Probe(), sampling_rate=SAMPLE_RATE,
        threshold=silero.THRESHOLD, min_speech_duration_ms=silero.MIN_SPEECH_MS,
        min_silence_duration_ms=silero.MIN_SILENCE_MS, speech_pad_ms=silero.SPEECH_PAD_MS,
        return_seconds=True,
    )
    probability = np.asarray(scores, dtype=np.float32)
    edges = np.flatnonzero(np.diff(probability >= silero.THRESHOLD, prepend=False, append=False))
    raw = [(i * SILERO_STEP, min(j * SILERO_STEP, len(audio) / SAMPLE_RATE))
           for i, j in edges.reshape(-1, 2).tolist()]
    return raw, [(s["start"], s["end"]) for s in stamps], probability


def windows(vad):
    """V1 extract_embeddings_for_segments geometry, including integer truncation."""
    out = []
    width, step = 24000, 12000
    for start, end in vad:
        a, b = int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)
        if b - a < 8000:
            continue
        if b - a <= width:
            out.append((float(start), float(end)))
            continue
        for pos in range(a, b - width + 1, step):
            out.append((pos / SAMPLE_RATE, (pos + width) / SAMPLE_RATE))
        if out[-1][1] < end:
            out.append(((b - width) / SAMPLE_RATE, b / SAMPLE_RATE))
    return out


def _pairs(intervals):
    return [(float(a), float(b)) for a, b in intervals]


def _tracks(spans, labels):
    return [(a, b, f"SPEAKER_{int(label):02d}") for (a, b), label in
            zip(_pairs(spans), labels, strict=True) if b > a]


def _rttm(spans, labels):
    # The V1 benchmark rounds start and duration independently.
    out = []
    for line in segments_to_rttm(spans, labels).splitlines():
        fields = line.split()
        start, length = float(fields[3]), float(fields[4])
        if length > 0:
            out.append((start, start + length, fields[7]))
    return out


def reconstruct(windows, labels):
    """A0 including the V1 RTTM round trip, without changing production code."""
    return _rttm(*timeline_stages(_pairs(windows), labels, "current")["final"])


def _union(spans):
    result = []
    for a, b in sorted(_pairs(spans)):
        if b <= a:
            continue
        if result and result[-1][1] >= a:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return result


def hard_mask(tracks, mask):
    """Exact intersection per speaker. A missing track stays unassigned."""
    mask = _union(mask)
    ends = [b for _, b in mask]
    result = []
    for a, b, label in tracks:
        index = bisect_right(ends, a)
        while index < len(mask) and mask[index][0] < b:
            start, end = mask[index]
            left, right = max(a, start), min(b, end)
            if right - left > 1e-10:
                result.append((left, right, label))
            index += 1
    return sorted(result)


def merge(tracks, *, support=(), probability=(), max_gap=0.0, threshold=0.5):
    """Coalesce per speaker. Positive gaps require both same-label support and VAD evidence."""
    if max_gap < 0 or not 0 <= threshold <= 1:
        raise ValueError("Invalid gap or probability threshold")
    probability = np.asarray(probability)
    by_label, evidence = defaultdict(list), defaultdict(list)
    for a, b, label in tracks:
        by_label[label].append((a, b))
    for a, b, label in support:
        evidence[label].append((a, b))

    result = []
    for label, intervals in by_label.items():
        valid = _union(evidence[label])
        rights = [end for _, end in valid]
        joined = []
        for a, b in _union(intervals):
            if joined and a - joined[-1][1] <= max_gap:
                end = joined[-1][1]
                j = bisect_right(rights, end)
                first, stop = int(end / SILERO_STEP), int(np.ceil(a / SILERO_STEP))
                if (j < len(valid) and valid[j][0] <= end and valid[j][1] >= a
                        and 0 <= first < stop <= len(probability)
                        and np.all(probability[first:stop] >= threshold)):
                    joined[-1] = (joined[-1][0], b)
                    continue
            joined.append((a, b))
        result.extend((a, b, label) for a, b in joined)
    return sorted(result)


def vote(windows, labels, duration, *, mode="triangular", confidence=None, mask=None, step=.01):
    """Single-label frame votes, split at window edges. Uncovered frames remain silent.

    Confidence is a per-window multiplier. Ties use first window occurrence of each
    speaker, independent of the integer cluster names. Memory is linear in frames.
    """
    if mode not in ("uniform", "triangular", "gaussian") or step <= 0 or duration < 0:
        raise ValueError("Invalid voting method, step or duration")
    n = len(windows)
    weights = np.ones(n) if confidence is None else np.asarray(confidence, dtype=float)
    if (len(labels) != n or weights.shape != (n,) or not np.isfinite(weights).all()
            or np.any((weights < 0) | (weights > 1))):
        raise ValueError("Expected one label and confidence in [0, 1] per window")
    if not n or not duration:
        return []
    spans = np.asarray(windows, dtype=float)
    if not np.isfinite(spans).all() or np.any(spans[:, 0] >= spans[:, 1]):
        raise ValueError("Invalid embedding window")
    # Keep partial first/last frames without extending coverage into pauses.
    grid = np.round(np.arange(0, duration, step), 12)
    edges = np.unique(np.r_[grid[grid < duration], spans.clip(0, duration).ravel(), duration])
    centers = (edges[:-1] + edges[1:]) / 2
    bounds = np.searchsorted(edges, spans.clip(0, duration))
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[int(label)].append(i)
    winner = np.full(len(centers), -1)
    best = np.zeros(len(centers))
    score = np.zeros_like(best)
    for label, indexes in groups.items():
        for i in indexes:
            a, b = spans[i]
            sl = slice(*bounds[i])
            distance = np.abs(2 * centers[sl] - a - b) / (b - a)
            if mode == "triangular":
                weight = np.maximum(0., 1 - distance)
            elif mode == "gaussian":
                weight = np.exp(-2 * distance ** 2)
            else:
                weight = 1.
            score[sl] += weights[i] * weight
        for i in indexes:
            sl = slice(*bounds[i])
            better = score[sl] > best[sl]
            winner[sl][better] = label
            best[sl][better] = score[sl][better]
            score[sl] = 0.
    cuts = np.flatnonzero(np.diff(winner, prepend=-1, append=-1))
    result = [(float(edges[i]), float(edges[j]), f"SPEAKER_{winner[i]:02d}")
              for i, j in zip(cuts[:-1], cuts[1:]) if winner[i] != -1 and edges[j] - edges[i] > 1e-10]
    return result if mask is None else hard_mask(result, mask)


def _window_means(spans, probability):
    if not spans:
        return np.empty(0)
    # Integrate piecewise constant Silero probabilities through fractional bins.
    area = np.r_[0., np.cumsum(probability, dtype=float)] * SILERO_STEP
    t = np.arange(len(area)) * SILERO_STEP
    starts, ends = np.asarray(spans).T
    return np.clip((np.interp(ends, t, area) - np.interp(starts, t, area)) / (ends - starts), 0, 1)


def _speech_aware(spans, labels, vad):
    # V1 smoothing votes may cross gaps even though its merge never fills them.
    cuts = [i for i in range(1, len(spans)) if spans[i][0] > spans[i - 1][1]]
    out = []
    for left, right in zip([0] + cuts, cuts + [len(spans)]):
        block = timeline_stages(spans[left:right], labels[left:right], "current")
        out.extend(_rttm(*block["final"]))
    return hard_mask(out, vad)


def stages(raw, vad, probability, windows, labels, duration):
    """Export V1 support probes and paired temporal ablations for one frozen partition."""
    spans = _pairs(windows)
    timeline = timeline_stages(spans, labels, "current")
    baseline = _rttm(*timeline["final"])
    triangular = vote(spans, labels, duration)
    masked = hard_mask(triangular, raw)
    return {
        "A1": [(a, b, "speech") for a, b in _union(raw)],
        "vad": [(a, b, "speech") for a, b in _union(vad)],
        "coverage": [(a, b, "speech") for a, b in _union(spans)],
        "initial": merge(_tracks(spans, labels)),
        "reconstructed": _tracks(*timeline["reconstructed"]),
        "smoothed": _tracks(*timeline["smoothed"]),
        "merged": _tracks(*timeline["final"]),
        "A0": baseline,
        "A2": hard_mask(baseline, vad),
        "A3": _speech_aware(spans, labels, vad),
        "A4": triangular,
        "A5": masked,
        "uniform": vote(spans, labels, duration, mode="uniform"),
        "gaussian": vote(spans, labels, duration, mode="gaussian"),
        "confidence": vote(spans, labels, duration, confidence=_window_means(spans, probability)),
        "masked": hard_mask(triangular, vad),
        "no_merge": _tracks(*timeline["smoothed"]),
        "bridge": merge(masked, support=triangular, probability=probability,
                        max_gap=.1, threshold=.35),
    }

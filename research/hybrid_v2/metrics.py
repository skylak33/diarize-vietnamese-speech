"""Exact interval scoring with separate DER and Jaccard-optimal JER assignments.

Rates are fractions. Undefined ratios are None except dscore's JER empty-input
convention: silence versus silence is zero, reference silence versus speech is one.
UEM defaults to the full waveform. DER and binary detection exclude reference
collars of total width 'collar' (half on each side). JER uses uncollared UEM, like
dscore, but exact intervals rather than a sampled frame grid. Counts, coverage and
boundary geometry also describe the uncollared output. Repeated segments of one
speaker count once; different speakers may be active simultaneously.
"""

from collections import Counter, defaultdict
from math import isclose, isfinite

import numpy as np
from scipy.optimize import linear_sum_assignment


def _intervals(reference, hypothesis, duration, collar, uem):
    """Sweep half-open intervals, maintaining a multiset for each annotation."""
    # RTTM decimal start + duration can differ from the adjacent onset by
    # machine epsilon. Quantize event keys to ns before counting boundaries.
    def stamp(t):
        return round(float(t), 9)

    duration = stamp(duration)
    events = defaultdict(list)
    events[0.0], events[duration] = [], []
    if uem is not None:
        for start, end in uem:
            start, end = stamp(start), stamp(end)
            if not (isfinite(start) and isfinite(end) and start < end):
                raise ValueError("Invalid UEM interval")
            if start < duration and end > 0:
                events[max(0., start)].append((3, "", 1))
                events[min(end, duration)].append((3, "", -1))
    for side, segments in enumerate((reference, hypothesis)):
        for start, end, speaker in segments:
            start, end = stamp(start), stamp(end)
            if not (isfinite(start) and isfinite(end) and start < end):
                raise ValueError("Invalid annotation interval")
            if side == 0 and collar:
                for t in (start, end):
                    left, right = max(0., stamp(t - collar / 2)), min(duration, stamp(t + collar / 2))
                    if left < right:
                        events[left].append((2, "", 1))
                        events[right].append((2, "", -1))
            if start < duration and end > 0:
                events[max(0., start)].append((side, str(speaker), 1))
                events[min(end, duration)].append((side, str(speaker), -1))

    active = [Counter() for _ in range(4)]
    previous = 0.
    for t in sorted(events):
        if previous < t and (uem is None or active[3]):
            yield previous, t, tuple(active[0]), tuple(active[1]), not active[2]
        for side, label, delta in events[t]:
            active[side][label] += delta
            if not active[side][label]:
                del active[side][label]
        previous = t


def _boundaries(intervals, index):
    """Speech onsets, offsets and internal changes of the active speaker set."""
    starts, ends, turns = [], [], []
    previous = set()
    end = 0.
    for interval in intervals:
        if previous and interval[0] > end:
            ends.append(end)
            previous = set()
        end = interval[1]
        active = set(interval[index])
        if active and not previous:
            starts.append(interval[0])
        elif previous and not active:
            ends.append(interval[0])
        elif active != previous:
            turns.append(interval[0])
        previous = active
    if previous:
        ends.append(intervals[-1][1])
    return starts, ends, turns


def _boundary_errors(ref, hyp):
    """Symmetric nearest-edge distances, only between edges of like kind."""
    if not ref or not hyp:
        return []
    distances = []
    for source, target in ((ref, hyp), (hyp, ref)):
        target = np.asarray(target)
        right = target.searchsorted(source)
        before = target[np.maximum(0, right - 1)]
        after = target[np.minimum(len(target) - 1, right)]
        distances.extend(np.minimum(np.abs(before - source), np.abs(after - source)).tolist())
    return distances


def _speaker_statistics(scored):
    ref, hyp, coactivity = Counter(), Counter(), Counter()
    for length, r, h in scored:
        for i in r:
            ref[i] += length
            for j in h:
                coactivity[i, j] += length
        for j in h:
            hyp[j] += length

    rows, cols = sorted(ref), sorted(hyp)
    ri, hi = {s: i for i, s in enumerate(rows)}, {s: i for i, s in enumerate(cols)}
    intersections = np.zeros((len(rows), len(cols)))
    for (i, j), length in coactivity.items():
        intersections[ri[i], hi[j]] = length
    return rows, cols, ref, hyp, intersections


def _mapping(scored):
    """DER assignment maximizing coactivity on the DER scoring support."""
    rows, cols, _, _, intersections = _speaker_statistics(scored)
    return {cols[j]: rows[i] for i, j in zip(*linear_sum_assignment(-intersections))
            if intersections[i, j] > 0.}


def _jer(scored):
    """Jaccard-optimal loss sum and reference-speaker count, without a collar."""
    rows, cols, ref, hyp, intersections = _speaker_statistics(scored)
    if not rows or not cols:
        return float(len(rows)), len(rows)
    unions = (np.array([ref[s] for s in rows])[:, None]
              + np.array([hyp[s] for s in cols])[None, :] - intersections)
    costs = 1. - np.divide(intersections, unions, out=np.zeros_like(intersections),
                           where=unions > 0.)
    losses = np.ones(len(rows))
    i, j = linear_sum_assignment(costs)
    losses[i] = costs[i, j]
    return float(np.clip(losses, 0., 1.).sum()), len(rows)


def ratio(num, den):
    return num / den if den else None


def rates(stats):
    """Compute recording or pooled rates from additive sufficient statistics."""
    out = {k: ratio(stats[k + "_s"], stats["ref_s"])
           for k in ("der", "miss", "fa", "speaker_error")}
    out["jer"] = (stats["jer_sum"] / stats["jer_n"] if stats["jer_n"]
                  else float(stats["covered_s"] > 0.))
    for kind in ("overlap", "nonoverlap"):
        out[kind + "_der"] = ratio(stats[kind + "_error_s"], stats[kind + "_ref_s"])
    for kind in ("speech", "overlap"):
        tp, fp, fn = (stats[f"{kind}_{k}_s"] for k in ("tp", "fp", "fn"))
        out[kind + "_precision"] = ratio(tp, tp + fp)
        out[kind + "_recall"] = ratio(tp, tp + fn)
        out[kind + "_f1"] = ratio(2 * tp, 2 * tp + fp + fn)
    for kind in ("boundary", "turn"):
        out[kind + "_mae_s"] = ratio(stats[kind + "_error_sum_s"], stats[kind + "_n"])
    if out["der"] is not None and not isclose(
        out["der"], out["miss"] + out["fa"] + out["speaker_error"], abs_tol=1e-10
    ):
        raise ArithmeticError("DER decomposition failed")
    return out


def score(ref, hyp, duration, collar, uem=None):
    """Score (start, end, speaker) triples on [0, duration), in seconds.

    Optional UEM is a union of (start, end) intervals clipped to the recording.
    JER, boundary and count statistics use the UEM without reference collars.
    JER uses its own Jaccard-cost assignment; DER retains a coactivity assignment.
    Nonoverlap includes silence, so all false alarms enter exactly one region.
    Each region keeps the global mapping. Binary misses are wall-clock seconds,
    whereas DER component numerators and denominators are speaker-seconds.
    """
    if not (isfinite(duration) and duration >= 0 and isfinite(collar) and collar >= 0):
        raise ValueError("Invalid duration or collar")
    intervals = list(_intervals(ref, hyp, float(duration), float(collar), uem))
    scored = [(b - a, r, h) for a, b, r, h, keep in intervals if keep]
    mapping = _mapping(scored)
    jer_sum, jer_n = _jer([(b - a, r, h) for a, b, r, h, _ in intervals])
    nr = len({s for _, _, r, _, _ in intervals for s in r})
    nh = len({s for _, _, _, h, _ in intervals for s in h})
    stats = dict(ref_count=nr, hyp_count=nh, count_accuracy=int(nr == nh),
                 count_mae=abs(nr - nh), jer_sum=jer_sum, jer_n=jer_n,
                 mapped_count=len(mapping), scored_s=sum(length for length, _, _ in scored),
                 uem_s=sum(b - a for a, b, _, _, _ in intervals),
                 covered_s=sum(b - a for a, b, _, h, _ in intervals if h),
                 ref_covered_s=sum(b - a for a, b, r, _, _ in intervals if r))
    r0, r1, rc = _boundaries(intervals, 2)
    h0, h1, hc = _boundaries(intervals, 3)
    speech = _boundary_errors(r0, h0) + _boundary_errors(r1, h1)
    turns = _boundary_errors(rc, hc)
    stats.update(speech_runs=len(h0), ref_speech_runs=len(r0),
                 turns=len(hc), ref_turns=len(rc), turn_n=len(turns),
                 turn_error_sum_s=sum(turns), boundary_n=len(speech),
                 boundary_error_sum_s=sum(speech))
    for key in ("ref", "der", "miss", "fa", "speaker_error", "overlap_error",
                "nonoverlap_error", "overlap_ref", "nonoverlap_ref", "speech_tp",
                "speech_fp", "speech_fn", "overlap_tp", "overlap_fp", "overlap_fn"):
        stats[key + "_s"] = 0.
    for length, r, h in scored:
        a, b = len(r), len(h)
        correct = sum(mapping.get(s) in r for s in h)
        error = length * (max(a, b) - correct)
        stats["der_s"] += error
        stats["ref_s"] += length * a
        stats["miss_s"] += length * max(a - b, 0)
        stats["fa_s"] += length * max(b - a, 0)
        stats["speaker_error_s"] += length * (min(a, b) - correct)
        region = "overlap" if a >= 2 else "nonoverlap"
        stats[region + "_error_s"] += error
        stats[region + "_ref_s"] += length * a
        for threshold, kind in ((1, "speech"), (2, "overlap")):
            if max(a, b) >= threshold:
                flag = "fn" if b < threshold else "fp" if a < threshold else "tp"
                stats[f"{kind}_{flag}_s"] += length
    return {**stats, **rates(stats)}

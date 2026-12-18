"""Reference-free selection across complete diarizations with arbitrary speaker IDs."""
from collections import Counter
import math
import numpy as np
from scipy.optimize import linear_sum_assignment

from .metrics import _intervals

SILERO, VAD, LOCAL = "V1_consensus", "vad_consensus", "C_consensus"
ORDER = VAD, SILERO, LOCAL


def _describe(hyp, duration, min_pair):
    speech = paired = short = 0.
    starts = {}
    totals = Counter()
    for a, b, _, active, _ in _intervals([], hyp, duration, 0., None):
        if active:
            speech += b - a
        if len(active) >= 2:
            paired += b - a
        for label in set(starts).difference(active):
            length = a - starts.pop(label)
            if length < min_pair:
                short += length
        for label in active:
            starts.setdefault(label, a)
            totals[label] += b - a
    short += sum(duration - start for start in starts.values() if duration - start < min_pair)
    return dict(speech=speech, overlap=paired, count=len(totals), short=short / max(speech, 1e-9))


def distance(first, second, duration):
    """Symmetric difference in speaker activity after maximum coactivity matching."""
    cells = list(_intervals(first, second, duration, 0., None))
    left = {s: i for i, s in enumerate(sorted({s for _, _, p, _, _ in cells for s in p}))}
    right = {s: i for i, s in enumerate(sorted({s for _, _, _, q, _ in cells for s in q}))}
    intersections = np.zeros((len(left), len(right)))
    mass = 0.
    for a, b, p, q, _ in cells:
        mass += (b-a) * (len(p) + len(q))
        for s in p:
            for t in q:
                intersections[left[s], right[t]] += b-a
    if not mass:
        return 0.
    hit = intersections[linear_sum_assignment(-intersections)].sum()
    return float(np.clip(1. - 2 * hit / mass, 0., 1.))


def policies(hypotheses, duration, cfg):
    """Return all policy decisions before any scoring. No labels shared across systems."""
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("Invalid recording duration")
    info = {name: _describe(hypotheses[name], duration, cfg["min_pair_s"]) for name in ORDER}
    v, s, b = [info[name] for name in ORDER]
    fraction = b["overlap"] / max(1e-9, b["speech"])
    sustained = b["overlap"] >= cfg["min_pair_s"] and fraction >= cfg["min_overlap_fraction"]
    distances = {name: 0. for name in ORDER}
    for i, first in enumerate(ORDER):
        for other in ORDER[i+1:]:
            d = distance(hypotheses[first], hypotheses[other], duration)
            distances[first] += d / 2
            distances[other] += d / 2
    median_count = int(np.median([item["count"] for item in info.values()]))
    risk = {name: distances[name] + cfg["speaker_cost"] * abs(row["count"] - median_count)
            + row["short"] for name, row in info.items()}
    best = min(ORDER, key=risk.get)
    agreement = best if risk[best] + cfg["switch_margin"] < risk[VAD] else VAD
    # Prefer the dual-speaker hypothesis only with sustained overlap and no count explosion.
    if sustained and 2 <= b["count"] <= max(2, median_count + 1):
        gate = LOCAL
    elif (s["speech"] and v["speech"] > (1 + cfg["excess_speech"]) * s["speech"]
          and s["count"] <= max(1, median_count) and risk[SILERO] <= risk[VAD] + cfg["switch_margin"]):
        gate = SILERO
    else:
        gate = agreement if agreement != LOCAL else VAD
    if not info[gate]["speech"]:
        gate = max(ORDER, key=lambda n: info[n]["speech"])
    trace = dict(predicted_overlap_fraction=fraction)
    for name in ORDER:
        trace[name + "_risk"] = risk[name]
        trace.update({name + "_" + k: v for k, v in info[name].items()})
    return dict(always_vad=VAD, always_silero=SILERO, always_local=LOCAL,
                gate=gate, agreement=agreement), trace


def choose(hypotheses, duration, cfg, policy="refine_gate"):
    decisions, trace = policies(hypotheses, duration, cfg)
    return apply_policy(hypotheses, duration, decisions, trace, policy)


def apply_policy(hypotheses, duration, decisions, trace, policy):
    from .overlap_refine import refine

    trace = dict(trace)
    refinements = {"refine_gate": "gate", "refine_vad": "always_vad", "refine_agreement": "agreement"}
    key = refinements.get(policy, policy)
    selected = decisions[key]
    out = hypotheses[selected]
    if policy in refinements and selected != LOCAL:
        out, detail = refine(out, hypotheses[LOCAL], duration)
        trace.update(detail)
    return out, dict(trace, selected=selected, policy=policy)


def heldout_choices(groups, scores, decisions, pool):
    """Choose one policy per held-out corpus. Scores are additive error seconds."""
    result = {}
    for corpus in sorted(set(groups.values())):
        train = [k for k in sorted(groups) if groups[k] != corpus]
        if not train:
            raise ValueError("Need at least two corpora")
        costs = {p: math.fsum(scores[k, decisions[k][p]] for k in train) for p in pool}
        result[corpus] = min(pool, key=costs.get)
    return result

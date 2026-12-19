"""Opt-in, reference-blind second-speaker recovery from local acoustic evidence.

The global overlap posterior and native joint-class votes establish simultaneity,
not identity. Identity comes separately from reciprocal exclusive-speech anchors.
No inference in this module reads reference activity or a reference speaker count.
"""
from collections import Counter
from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np

from .metrics import _intervals
from .overlap_refine import EPS, _alignment, _union

ONSET_MODE = "native_onset"
ONSET_SYSTEM = "v3_" + ONSET_MODE
V3_MODES = ("posterior", "joint", "hysteresis")
V3_SYSTEMS = tuple("v3_" + mode for mode in V3_MODES)


@dataclass(frozen=True)
class GatingConfig:
    posterior: float = .5
    joint_fraction: float = .5
    onset: float = .8
    min_duration_s: float = 0.

    def __post_init__(self):
        if not (0 <= self.posterior <= self.onset <= 1):
            raise ValueError("Require 0 <= posterior <= onset <= 1")
        if not 0 <= self.joint_fraction < 1:
            raise ValueError("Require 0 <= joint_fraction < 1")
        if not isfinite(self.min_duration_s) or self.min_duration_s < 0:
            raise ValueError("Invalid minimum overlap duration")


def native_pair_support(activity):
    n = len(activity.overlap)
    mass = np.zeros(n, dtype=float)
    joint = np.zeros(n, dtype=float)
    for chunk in getattr(activity, "chunks", ()):
        offset = int(chunk.offset)
        masks = np.asarray(chunk.masks)
        weights = np.asarray(chunk.weights, dtype=float)
        if (offset != chunk.offset or offset < 0 or masks.ndim != 2
                or weights.shape != (len(masks),) or offset + len(masks) > n
                or not np.isfinite(weights).all() or np.any(weights < 0)
                or not np.isin(masks, (False, True)).all()):
            raise ValueError("Invalid native joint-mask geometry")
        block = slice(offset, offset + len(masks))
        mass[block] += weights
        joint[block] += weights * (masks.sum(axis=1) >= 2)
    return np.divide(joint, mass, out=np.zeros(n), where=mass > 0), mass


def _activity(activity, duration):
    edges = np.asarray(activity.edges, dtype=float)
    posterior = np.asarray(activity.overlap, dtype=float)
    if (posterior.ndim != 1 or edges.shape != (len(posterior) + 1,)
            or not np.isfinite(edges).all() or not np.isfinite(posterior).all()
            or np.any(posterior < -2e-5) or np.any(posterior > 1 + 2e-5)
            or (len(posterior) and np.any(np.diff(edges) <= 0))
            or not len(edges) or abs(edges[0]) > EPS
            or (len(posterior) and abs(edges[-1] - duration) > EPS)):
        raise ValueError("Overlap posterior must cover the recording on its native frame grid")
    return edges, np.clip(posterior, 0., 1.)


def _anchor_report(cells, mapping):
    primary, local, common = Counter(), Counter(), Counter()
    for a, b, p, q, _ in cells:
        if len(p) == 1:
            primary[p[0]] += b-a
        if len(q) == 1:
            local[q[0]] += b-a
        if len(p) == len(q) == 1:
            common[p[0], q[0]] += b-a
    return [dict(local_id=y, global_id=x, solo_s=float(common[x, y]),
                 primary_purity=float(common[x, y] / primary[x]),
                 local_purity=float(common[x, y] / local[y]))
            for y, x in sorted(mapping.items())]


def _coalesce_events(parts):
    result = []
    for row in parts:
        signature = tuple((k, row[k]) for k in ("primary", "local_pair", "mapped_pair", "added_id", "reason"))
        length = row["end"] - row["start"]
        if result and result[-1]["_signature"] == signature and abs(result[-1]["end"] - row["start"]) <= EPS:
            out = result[-1]
            out["end"] = row["end"]
            out["_q_sum"] += length * row["posterior"]
            out["_j_sum"] += length * row["joint_fraction"]
            out["posterior_min"] = min(out["posterior_min"], row["posterior"])
            out["posterior_max"] = max(out["posterior_max"], row["posterior"])
        else:
            result.append(dict(start=row["start"], end=row["end"], primary=list(row["primary"]),
                               local_pair=list(row["local_pair"]), mapped_pair=list(row["mapped_pair"]),
                               added_id=row["added_id"], reason=row["reason"],
                               posterior_min=row["posterior"], posterior_max=row["posterior"],
                               _q_sum=length * row["posterior"], _j_sum=length * row["joint_fraction"],
                               _signature=signature))
    for row in result:
        length = row["end"] - row["start"]
        row["posterior_mean"] = row.pop("_q_sum") / length
        row["joint_fraction_mean"] = row.pop("_j_sum") / length
        row.pop("_signature")
    return result


def _refine_onset(parts, i, j):
    """Move only a disputed prefix of one Joint run to its first unanimous frame.

    The native masks vote for the count, never for a cross-window column ID.
    No anchor means no timing correction, including for very short replies.
    Keep the run intact across a primary switch if the mapped pair is stable.
    """
    # Joint and total sum the very same weights in the same order when all
    # positive-weight chunks have a joint mask, giving a fraction of exactly 1.
    anchor = next((k for k in range(i, j) if parts[k]["joint_fraction"] == 1.), None)
    first = i if anchor is None else anchor
    for k in range(i, first):
        parts[k]["reason"] = "disputed_onset"
    return dict(start=parts[i]["start"], end=parts[j - 1]["end"],
                first_unanimous=None if anchor is None else parts[anchor]["start"],
                refined_start=parts[first]["start"], pair=list(parts[i]["mapped_pair"]),
                primary_change=any(parts[k]["primary"] != parts[i]["primary"]
                                   for k in range(i + 1, j)))


def recover(primary, local, duration, activity, *, quiet=(), mode="joint", config=None):
    """Start from V2 101; add only supported second identities, never bridge.

    ``primary`` is repaired, pre-floor arm100, not an already-trimmed RTTM101.
    Existing primary overlaps are preserved. Quiet intervals veto new labels,
    even when the legacy floor safeguard retained a whole speaker. The strict
    modes need native chunk masks; missing masks cause abstention, not fallback.
    Hysteresis is offline seeded low-band connectivity and never fills a gap.
    """
    from .robust_turns import trim

    if not isfinite(duration) or duration < 0 or mode not in (*V3_MODES, ONSET_MODE):
        raise ValueError("Invalid duration or V3 mode")
    cfg = GatingConfig() if config is None else GatingConfig(**config) if isinstance(config, dict) else config
    if not isinstance(cfg, GatingConfig):
        raise TypeError("config must be GatingConfig or a mapping")
    primary, local, quiet = list(primary), list(local), list(quiet)
    edges, posterior = _activity(activity, duration)
    # Match the nanosecond clock of _intervals and the RTTM serializer.
    # Otherwise one ULP at the end of a mask can invent a zero-length turn.
    edges = np.round(edges, 9)
    joint, support = native_pair_support(activity)
    alignment_cells = list(_intervals(primary, local, duration, 0., None))
    mapping, _ = _alignment(alignment_cells)
    baseline = list(trim(primary, quiet, duration))
    if not len(posterior):
        return _union(baseline), dict(
            mode=mode, config=asdict(cfg), baseline="ablation_s1_o0_f1",
            mapping=_anchor_report(alignment_cells, mapping), candidate_s=0., added_s=0.,
            rejected_s={}, added=[], events=[], missing_acoustic_s=float(duration),
            reason="no_native_frames")
    quiet_cells = list(_intervals([], quiet, duration, 0., None))
    quiet_edges = np.asarray(sorted({x for a, b, _, q, _ in quiet_cells if q for x in (a, b)}), dtype=float)
    quiet_mask = [(a, b) for a, b, _, q, _ in quiet_cells if q]
    quiet_stops = np.asarray([b for _, b in quiet_mask], dtype=float)
    parts = []
    for a, b, p, q, _ in _intervals(baseline, local, duration, 0., None):
        if len(q) != 2:
            continue
        mapped = tuple(sorted({mapping[y] for y in q if y in mapping}))
        reason = None
        if len(p) != 1:
            reason = "primary_not_single"
        elif any(y not in mapping for y in q) or len(mapped) != 2:
            reason = "unmapped_or_ambiguous_pair"
        elif p[0] not in mapped:
            reason = "primary_pair_mismatch"
        extra = next((y for y in mapped if p and y != p[0]), None) if reason is None else None
        frame_start, frame_end = np.searchsorted(edges, a, side="right"), np.searchsorted(edges, b)
        quiet_start, quiet_end = np.searchsorted(quiet_edges, a, side="right"), np.searchsorted(quiet_edges, b)
        cuts = np.r_[a, edges[frame_start:frame_end], quiet_edges[quiet_start:quiet_end], b]
        cuts = np.unique(cuts)
        for left, right in zip(cuts[:-1], cuts[1:]):
            i = min(len(posterior) - 1, max(0, int(np.searchsorted(edges, left, side="right")) - 1))
            why = reason
            q2 = float(posterior[i])
            fraction = float(joint[i])
            if why is None:
                quiet_index = int(np.searchsorted(quiet_stops, left, side="right"))
                if quiet_index < len(quiet_mask) and quiet_mask[quiet_index][0] < right:
                    why = "quiet_veto"
                elif q2 < cfg.posterior:
                    why = "low_overlap_posterior"
                elif mode != "posterior" and support[i] <= 0:
                    why = "missing_native_pair_evidence"
                elif mode != "posterior" and fraction <= cfg.joint_fraction:
                    why = "no_native_pair_majority"
                else:
                    why = "candidate"
            parts.append(dict(start=float(left), end=float(right), primary=tuple(p), local_pair=tuple(q),
                              mapped_pair=mapped, added_id=extra, reason=why, posterior=q2,
                              joint_fraction=fraction))
    onset_runs = []
    i = 0
    while i < len(parts):
        if parts[i]["reason"] != "candidate":
            i += 1
            continue
        j = i + 1
        while (j < len(parts) and parts[j]["reason"] == "candidate"
               and parts[j]["mapped_pair"] == parts[i]["mapped_pair"]
               and abs(parts[j]["start"] - parts[j-1]["end"]) <= EPS):
            j += 1
        length = parts[j-1]["end"] - parts[i]["start"]
        seeded = mode != "hysteresis" or any(row["posterior"] >= cfg.onset for row in parts[i:j])
        reason = "accepted" if seeded and length + EPS >= cfg.min_duration_s else "no_onset" if not seeded else "short_run"
        for row in parts[i:j]:
            row["reason"] = reason
        if mode == ONSET_MODE and reason == "accepted":
            onset_runs.append(_refine_onset(parts, i, j))
        i = j
    added = [(r["start"], r["end"], r["added_id"]) for r in parts if r["reason"] == "accepted"]
    rejected = Counter()
    for row in parts:
        if row["reason"] != "accepted":
            rejected[row["reason"]] += row["end"] - row["start"]
    trace = dict(mode=mode, config=asdict(cfg), baseline="ablation_s1_o0_f1", mapping=_anchor_report(alignment_cells, mapping),
                 candidate_s=float(sum(r["end"] - r["start"] for r in parts)),
                 added_s=float(sum(b-a for a, b, _ in added)), rejected_s=dict(rejected),
                 added=[dict(start=float(a), end=float(b), speaker=s) for a, b, s in _union(added)],
                 events=_coalesce_events(parts),
                 evidence_semantics="global simultaneity posterior plus native joint-count votes; identity from separate solo anchors")
    if mode == ONSET_MODE:
        trace["onset_runs"] = onset_runs
    return _union(baseline + added), trace


CROSS_CHECKS = ("v3_rescue", "v3_confirmed")
LOCAL_CHECKS = ("v3_rescue_local", "v3_confirmed_local")
BRIDGE_COMPARISONS = tuple(zip(CROSS_CHECKS, LOCAL_CHECKS, strict=True))


def cross_check(base, legacy, joint, local, quiet, activity, duration, anchors, bridges=0,
                *, bridge_events=None):
    """Two diagnostics with the same acoustic thresholds as Joint.

    Rescue only when the V2 turn crossing supplies a missing identity and
    no known local identity conflicts. Confirmed additionally requires V2
    to support the same pair on every addition. Neither changes base (101).

    None selects the historical recording-wide count. Any event sequence
    selects the local experiment. An empty sequence permits no recovery.
    """
    cfg = GatingConfig()
    edges, probability = _activity(activity, duration)
    edges = np.round(edges, 9)
    votes, mass = native_pair_support(activity)
    active = (probability >= cfg.posterior) & (mass > 0) & (votes > cfg.joint_fraction)
    runs = np.flatnonzero(np.diff(active, prepend=False, append=False)).reshape(-1, 2)
    evidence = [(edges[i], edges[j], "voice") for i, j in runs if edges[i] < edges[j]]
    tagged = [(a, b, tag + s) for tag, spans in (("l", legacy), ("j", joint), ("q", local))
              for a, b, s in spans]
    tagged.extend((a, b, "floor") for a, b, _ in quiet)
    mapping = {row["local_id"]: row["global_id"] for row in anchors}
    # Tag event indices, never concatenate speaker IDs to encode a pair.
    # The interval sweep below cuts candidates at every bridge boundary.
    pairs = {}
    if bridge_events is not None:
        for i, event in enumerate(bridge_events):
            label = f"b{i}"
            pairs[label] = frozenset(event["pair"])
            if len(pairs[label]) != 2 or len(event["pair"]) != 2:
                raise ValueError("A bridge must identify two distinct speakers")
            tagged.append((event["start"], event["end"], label))
    decisions = []
    rescued, confirmed = [], []
    veto_s = 0.
    for a, b, primary, labels, _ in _intervals(base, tagged + evidence, duration, 0., None):
        if len(primary) != 1 or "floor" in labels:
            continue
        v2 = {s[1:] for s in labels if s.startswith("l")}
        v3 = {s[1:] for s in labels if s.startswith("j")}
        if len(v3) == 2 and primary[0] in v3:
            if v2 == v3:
                confirmed.append((a, b, next(iter(v3 - set(primary)))))
            else:
                veto_s += b - a
            continue
        if bridge_events is None and not bridges:
            continue
        if "voice" not in labels or len(v2) != 2 or primary[0] not in v2:
            continue
        local_ids = {s[1:] for s in labels if s.startswith("q")}
        known = {mapping[y] for y in local_ids if y in mapping}
        if len(local_ids) > 2 or len(known) >= 2 or not known <= v2:
            continue
        extra = next(iter(v2 - set(primary)))
        if bridge_events is not None:
            current = [tag for tag in labels if tag in pairs]
            matching = [int(tag[1:]) for tag in current if pairs[tag] == v2]
            reason = "matched" if matching else ("wrong_pair" if current else "no_bridge")
            decisions.append(dict(start=a, end=b, pair=sorted(v2), added_id=extra,
                                  event_indices=matching, reason=reason))
            if not matching:
                continue
        rescued.append((a, b, extra))
    trace = dict(rescued_s=sum(b-a for a, b, _ in rescued), veto_s=veto_s,
                 rescued=_union(rescued))
    if bridge_events is not None:
        trace["decisions"] = decisions
    rescue, confirm = LOCAL_CHECKS if bridge_events is not None else CROSS_CHECKS
    return {rescue: _union(joint + rescued), confirm: _union(base + confirmed + rescued)}, trace

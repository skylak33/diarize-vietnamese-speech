"""Reference-blind refinement of a collapsed partition and recurring speaker pairs."""
from collections import Counter

import numpy as np

from .metrics import _intervals
from .overlap_refine import EPS, MIN_OVERLAP, _alignment, _nearby, _union
from .selection import LOCAL, SILERO, apply_policy, policies


SYSTEMS = ("v2", "v2_overlap", "v2_noise", "v2_guarded", "v2_joint")
COMPONENT_SYSTEMS = tuple(f"ablation_s{s}_o{o}_f{f}"
                          for s in (0, 1) for o in (0, 1) for f in (0, 1))


def _cos(a, b):
    return float((a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def change_point(embeddings, windows):
    """Fit one chronological break. Check its direction on the two interleaved grids."""
    x = np.asarray(embeddings, dtype=float)
    n = len(x)
    w = np.asarray(windows, dtype=float)
    if n != len(w) or not np.isfinite(x).all() or not np.isfinite(w).all():
        raise ValueError("Invalid ECAPA observations")
    if n and w.shape == (n, 2):
        # A VAD tail may duplicate the preceding window after sample rounding.
        keep = np.r_[True, np.any(np.diff(w, axis=0) != 0, axis=1)]
        x, w = x[keep], w[keep]
        n = len(w)
    if n < 8:
        return None, {"reason": "few_windows"}
    if (x.ndim != 2 or w.shape != (n, 2) or np.any(w[:, 0] >= w[:, 1])
            or np.any(np.diff(w.mean(axis=1)) <= 0)):
        raise ValueError("Expected ordered speech windows")
    norms = np.linalg.norm(x, axis=1)
    if np.any(norms < 1e-8):
        return None, {"reason": "zero_norm"}
    x = x / norms[:, None]
    centered = x - x.mean(axis=0)
    total = np.sum(centered ** 2)
    if total < 1e-10:
        return None, {"reason": "constant"}
    # Between-cluster sum of squares divided by total, via centered prefix sums.
    cuts = np.arange(3, n - 2)
    prefix = centered.cumsum(axis=0)[cuts - 1]
    fraction = n * np.sum(prefix ** 2, axis=1) / (cuts * (n - cuts) * total)
    peak = int(fraction.argmax())
    cut = int(cuts[peak])
    left, right = x[:cut], x[cut:]
    directions = []
    for phase in (0, 1):
        a, b = x[phase::2], (cut + 1 - phase) // 2
        directions.append(a[:b].mean(axis=0) - a[b:].mean(axis=0))
    agreement = _cos(*directions)
    separation = 1 - _cos(left.mean(axis=0), right.mean(axis=0))
    trace = dict(between_fraction=float(fraction[peak]), separation=separation,
                 direction_cosine=agreement, cut=cut)
    if fraction[peak] < .25 or separation < .25 or agreement < .60:
        return None, dict(trace, reason="unstable")
    # Avoid a transition well inside a turn if the nearest VAD gap lies within half a window.
    boundary = float(w[cut-1:cut+1].mean())
    gaps = np.flatnonzero(w[1:, 0] - w[:-1, 1] > .1)
    if len(gaps):
        mid = (w[gaps, 1] + w[gaps + 1, 0]) / 2
        closest = float(mid[np.argmin(abs(mid - boundary))])
        if abs(closest - boundary) <= .75:
            boundary = closest
    return boundary, dict(trace, reason="split", time_s=boundary)


def corroborate(act, boundary):
    """Require local count evidence near the candidate, independent of global IDs."""
    region = (act.edges[:-1] < boundary + 1.5) & (act.edges[1:] > boundary - 1.5)
    active = region & (act.overlap >= .5)
    for i, j in np.flatnonzero(np.diff(active, prepend=False, append=False)).reshape(-1, 2):
        if act.edges[j] - act.edges[i] >= MIN_OVERLAP:
            return "overlap"
    for chunk in act.chunks:
        if not chunk.start <= boundary < chunk.end:
            continue
        dt = np.diff(act.edges[chunk.offset:chunk.offset + len(chunk.times) + 1])
        # Each side must have its own unambiguous local speaker in the same chunk.
        weight = (chunk.singles >= .7) * dt[:, None]
        before = weight[chunk.times < boundary].sum(axis=0)
        after = weight[chunk.times >= boundary].sum(axis=0)
        if any(i != j for i in np.flatnonzero(before >= .5) for j in np.flatnonzero(after >= .5)):
            return "solo"
    return None


def frame_power(wave):
    """Return one variance per complete 25 ms frame, without copying a long waveform."""
    audio = np.asarray(wave)
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("Expected finite mono samples")
    frames = audio[:len(audio) // 400 * 400].reshape(-1, 400)
    return frames.var(axis=1, dtype=np.float64)


def floor_intervals(power, silero, duration):
    """Quiet stretches at a stable floor, vetoed by the independent Silero stream."""
    if len(power) < 40:
        return []
    low, floor, high = np.quantile(power, [.02, .10, .90])
    # Reject silence, an unstable floor (>1 dB spread), and high dynamic range.
    if floor < 1e-12 or low * 10**.1 < floor or high > 100 * floor:
        return []
    quiet = power <= 2 * floor
    edges = np.flatnonzero(np.diff(quiet, prepend=False, append=False)).reshape(-1, 2)
    spans = [(i / 40., j / 40., "quiet") for i, j in edges if j-i >= 4]
    return [(a, b, "floor") for a, b, q, speech, _ in _intervals(spans, silero, duration, 0., None)
            if q and not speech and b-a >= .1 - EPS]


def trim(hyp, quiet, duration):
    """Suppress only single-speaker activity. Never erase a speaker entirely."""
    if not quiet:
        return hyp
    result = [(a, b, s) for a, b, speakers, q, _ in _intervals(hyp, quiet, duration, 0., None)
              if not q or len(speakers) >= 2 for s in speakers]
    if {s for _, _, s in result} != {s for _, _, s in hyp}:
        return hyp
    return _union(result)


def repair(primary, power, embeddings, windows, activity):
    """Conservative one-to-two split under low waveform dynamic range. No gap filling."""
    labels = {s for _, _, s in primary}
    if len(labels) != 1:
        return primary, {"reason": "not_single"}
    if not len(power):
        return primary, {"reason": "short"}
    floor, high = np.quantile(power, [.1, .9])
    # Dynamic range is a proxy for a raised noise floor, not a calibrated SNR.
    if high < 1e-12 or floor < .01 * high:
        return primary, {"reason": "no_floor"}
    boundary, trace = change_point(embeddings, windows)
    trace["range_db"] = float(10 * np.log10(high / floor))
    if boundary is None:
        return primary, trace
    trace["support"] = corroborate(activity, boundary)
    if not trace["support"]:
        return primary, dict(trace, reason="unconfirmed")
    output = []
    for a, b, label in primary:
        if a < boundary:
            output.append((a, min(boundary, b), label))
        if b > boundary:
            output.append((max(a, boundary), b, label + "_next"))
    if len({s for _, _, s in output}) != 2:
        return primary, dict(trace, reason="empty_side")
    return output, trace


def confidence(act, a, b):
    """Mean posterior over the actual intersection with native segmentation frames."""
    i = max(0, int(np.searchsorted(act.edges, a, side="right")) - 1)
    j = min(len(act.overlap), int(np.searchsorted(act.edges, b)))
    if j <= i:
        return 0.
    spans = np.minimum(act.edges[i+1:j+1], b) - np.maximum(act.edges[i:j], a)
    return float(spans @ act.overlap[i:j] / (b - a))


def recurrent(primary, local, duration, act, *, collect_bridges=False):
    """Transfer repeated aligned pairs and bridge well-supported turn crossings."""
    cells = list(_intervals(primary, local, duration, 0., None))
    mapping, index = _alignment(cells)
    events = []
    for a, b, p, q, _ in cells:
        if len(p) != 1 or len(q) != 2 or any(s not in mapping for s in q):
            continue
        pair = frozenset(mapping[s] for s in q)
        if p[0] not in pair:
            continue
        if not events or events[-1][0] != pair or events[-1][1][-1][1] != a:
            events.append((pair, []))
        extra, = pair - set(p)
        events[-1][1].append((a, b, extra))

    eligible = []
    for pair, spans in events:
        a, b = spans[0][0], spans[-1][1]
        if b - a + EPS >= MIN_OVERLAP:
            near = all(_nearby(index[label], a, b) for label in pair)
            eligible.append((pair, spans, near, confidence(act, a, b)))
    support = Counter(pair for pair, _, near, _ in eligible if near)
    output = list(primary)
    accepted = remote = 0
    for pair, spans, near, prob in eligible:
        repeated = support[pair] >= 2
        if (near and (repeated or prob >= .8)) or (repeated and prob >= .8):
            output.extend(spans)
            accepted += 1
            remote += int(not near)

    # Count evidence can survive even if local identities were merged. Only use
    # a pair independently identified immediately before and after the crossing.
    bridges = 0
    bridge_events = []
    if len({s for _, _, s in primary}) > 1:
        changes = np.diff(np.asarray(act.overlap) >= .5, prepend=False, append=False)
        for i, j in np.flatnonzero(changes).reshape(-1, 2):
            a, b = float(act.edges[i]), float(act.edges[j])
            if b - a < .5 or confidence(act, a, b) < .75:
                continue
            left, right = Counter(), Counter()
            inside = []
            for start, end, p, _, _ in cells:
                if not p or end <= a - 1. or start >= b + 1.:
                    continue
                if len(p) == 1:
                    left[p[0]] += max(0., min(a, end) - max(a-1., start))
                    right[p[0]] += max(0., min(b+1., end) - max(b, start))
                if start < b and end > a:
                    inside.append((max(a, start), min(b, end), p))
            if not left or not right:
                continue
            x, y = max(left, key=left.get), max(right, key=right.get)
            if x == y or min(left[x], right[y]) < .5:
                continue
            if (any(len(p) != 1 or p[0] not in (x, y) for _, _, p in inside)
                    or sum(t-s for s, t, _ in inside) < .8 * (b-a)):
                continue
            # Do not introduce a third speaker or replace a mapped pair.
            if any(start < b and end > a and s not in (x, y) for start, end, s in output):
                continue
            output.extend((s, t, y if p[0] == x else x) for s, t, p in inside)
            if collect_bridges:
                # The count peak [a, b) can include gaps with no primary label.
                # Trace only emitted pieces on the same ns clock as _intervals.
                spans = [(round(s, 9), round(t, 9), "bridge") for s, t, _ in inside
                         if round(s, 9) < round(t, 9)]
                for start, end, _ in _union(spans):
                    bridge_events.append(dict(bridge_index=bridges, start=start, end=end,
                                              pair=sorted((x, y))))
            bridges += 1
    trace = dict(eligible=len(eligible), accepted=accepted, distant=remote, bridges=bridges)
    if collect_bridges:
        trace["bridge_events"] = bridge_events
    return _union(output), trace


def variants(streams, wave, embeddings, windows, activity, cfg, *, component_ablation=False,
             v3=False, v3_cross_check=False, v3_local_bridge=False, v3_native_onset=False):
    """Legacy outputs plus optional same-primary split/overlap/floor factorial arms."""
    duration = len(wave) / 16000
    decisions, trace = policies(streams, duration, cfg)
    baseline, info = apply_policy(streams, duration, decisions, trace, "refine_agreement")
    selected = decisions["agreement"]
    primary = streams[selected]
    power = frame_power(wave)
    fixed, split = repair(primary, power, embeddings, windows, activity)
    local = streams[LOCAL]
    v3_cross_check = v3_cross_check or v3_local_bridge
    trace_options = {"collect_bridges": True} if v3_local_bridge else {}
    if selected == LOCAL:
        overlap, details = primary, {"kept_local": True}
    else:
        overlap, details = recurrent(primary, local, duration, activity,
                                     **(trace_options if fixed is primary else {}))
    if fixed is primary:
        noise, joint, combined = baseline, overlap, details
    else:
        noise = fixed
        joint, combined = recurrent(fixed, local, duration, activity, **trace_options)
    quiet = floor_intervals(power, streams[SILERO], duration)
    combined = dict(combined, floor_candidate_s=sum(b-a for a, b, _ in quiet))
    outputs = dict(v2=baseline, v2_overlap=overlap, v2_noise=trim(noise, quiet, duration),
                   v2_guarded=joint, v2_joint=trim(joint, quiet, duration))
    report = dict(selected=info["selected"], split=split, overlap=details, joint=combined)
    if component_ablation:
        stages = {(0, 0): primary, (1, 0): fixed, (0, 1): overlap, (1, 1): joint}
        arms = {}
        for s in (0, 1):
            for o in (0, 1):
                for f in (0, 1):
                    name = f"ablation_s{s}_o{o}_f{f}"
                    hyp = stages[s, o]
                    if f:
                        hyp = outputs["v2_joint"] if (s, o) == (1, 1) else trim(hyp, quiet, duration)
                    outputs[name] = list(hyp)
                    arms[name] = dict(split=bool(s), recurrent_overlap=bool(o), floor_trim=bool(f))
        report["component_ablation"] = dict(
            baseline="ablation_s0_o0_f0", primary_selected=selected,
            stage_order=["guarded_split", "recurrent_overlap", "floor_trim"],
            historical_v2="v2", full_joint="ablation_s1_o1_f1", arms=arms,
        )
    if v3 or v3_cross_check or v3_native_onset:
        from .overlap_gating import V3_MODES, ONSET_MODE, recover

        report["v3"] = {}
        modes = (*V3_MODES, ONSET_MODE) if v3_native_onset else V3_MODES
        for mode in modes:
            name = "v3_" + mode
            outputs[name], report["v3"][name] = recover(
                fixed, local, duration, activity, quiet=quiet, mode=mode)
        if v3_cross_check:
            from .overlap_gating import cross_check

            common = (trim(fixed, quiet, duration), outputs["v2_joint"], outputs["v3_joint"],
                      local, quiet, activity, duration, report["v3"]["v3_joint"]["mapping"])
            additions, report["v3_cross_check"] = cross_check(*common, combined.get("bridges", 0))
            outputs.update(additions)
            if v3_local_bridge:
                # Use only the recurrence that produced arm 111, after any split.
                additions, report["v3_local_bridge"] = cross_check(
                    *common, bridge_events=combined.get("bridge_events", ()))
                outputs.update(additions)
    return outputs, report

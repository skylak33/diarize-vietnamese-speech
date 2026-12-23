"""Conservative transfer of overlapping activity between two aligned hypotheses."""
from bisect import bisect_right
from collections import Counter, defaultdict
from math import isfinite

from .metrics import _intervals


# Fixed in seconds, independent of the scoring collar or the evaluation corpus.
MIN_SOLO = .5
MIN_PURITY = .60
MIN_OVERLAP = .25
NEIGHBORHOOD = 5.
MIN_NEARBY = .15
EPS = 1e-9


def _alignment(cells):
    """Strict reciprocal majorities ensure a partial one-to-one mapping."""
    left, right, shared = Counter(), Counter(), Counter()
    evidence = defaultdict(list)
    for a, b, p, q, _ in cells:
        if len(p) == 1:
            left[p[0]] += b - a
        if len(q) == 1:
            right[q[0]] += b - a
        if len(p) == len(q) == 1:
            pair = p[0], q[0]
            shared[pair] += b - a
            evidence[pair].append((a, b))
    mapping = {y: x for (x, y), seconds in shared.items()
               if seconds + EPS >= max(MIN_SOLO, MIN_PURITY * max(left[x], right[y]))}
    index = {}
    for y, x in mapping.items():
        spans = evidence[x, y]
        index[x] = ([b for _, b in spans], spans)
    return mapping, index


def _nearby(index, start, end):
    """Agreed exclusive seconds before and after a contiguous overlap event."""
    stops, spans = index
    left, right = start - NEIGHBORHOOD, end + NEIGHBORHOOD
    support = 0.
    for i in range(bisect_right(stops, left), len(spans)):
        a, b = spans[i]
        if a >= right:
            break
        # The overlap itself contains no agreed solo evidence by construction.
        support += min(b, right) - max(a, left)
        if support + EPS >= MIN_NEARBY:
            return True
    return False


def _union(tracks):
    """Coalesce adjacent same-speaker activity without closing positive gaps."""
    out = []
    for a, b, label in sorted(tracks, key=lambda row: (row[2], row[0])):
        if out and out[-1][2] == label and a <= out[-1][1]:
            out[-1] = out[-1][0], max(out[-1][1], b), label
        else:
            out.append((a, b, label))
    return sorted(out)


def refine(primary, alternative, duration):
    """Return enriched primary RTTM triples and diagnostics, using only two predictions.

    Never fill a primary silence or alter its active label. Leave existing
    simultaneous primary labels and unsupported alternative identities alone.
    """
    if not isfinite(duration) or duration < 0:
        raise ValueError("Invalid duration")
    # Use only the half-open interval sweep, with no collars or exclusion zones.
    cells = list(_intervals(primary, alternative, duration, 0., None))
    mapping, index = _alignment(cells)
    events = []
    output = []
    pair_s = 0.
    for a, b, p, q, _ in cells:
        output.extend((a, b, label) for label in p)
        if len(q) != 2:
            continue
        pair_s += b - a
        if len(p) != 1 or any(label not in mapping for label in q):
            continue
        pair = frozenset(mapping[label] for label in q)
        if p[0] not in pair:
            continue
        extra, = pair - {p[0]}
        if not events or events[-1][0] != pair or events[-1][1][-1][1] != a:
            events.append((pair, []))
        events[-1][1].append((a, b, extra))

    added_s = 0.
    accepted = short = 0
    for pair, spans in events:
        start, end = spans[0][0], spans[-1][1]
        if end - start + EPS < MIN_OVERLAP:
            short += 1
        elif all(_nearby(index[label], start, end) for label in pair):
            output.extend(spans)
            added_s += end - start
            accepted += 1
    trace = dict(overlap_refine_mapped=len(mapping), overlap_refine_pair_s=pair_s,
                 overlap_refine_candidates=len(events), overlap_refine_short=short,
                 overlap_refine_no_context=len(events) - short - accepted,
                 overlap_refine_accepted=accepted, overlap_refine_added_s=added_s)
    return _union(output), trace

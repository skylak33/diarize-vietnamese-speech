"""Reference-only Stage E interventions. Never call these from hybrid inference.

These probes change different assumptions and are neither additive effects nor
guaranteed improvements. No reference speaker names are written to predictions.
"""

import numpy as np

from experiments.ecapa_backend import assign_reference
from .backends import cluster
from .legacy import hard_mask, merge, reconstruct


def _vad(ref, base, duration):
    """Project nearest A0 segment labels onto true speech, breaking gaps at midpoints."""
    if not base:
        return []
    base = sorted(base)
    cuts = [0.] + [(a[1] + b[0]) / 2 for a, b in zip(base, base[1:])] + [duration]
    nearest = [(a, b, row[2]) for a, b, row in zip(cuts, cuts[1:], base) if a < b]
    return merge(hard_mask(nearest, [(a, b) for a, b, _ in ref]))


def _runs(edges, mask, label):
    indices = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return [(float(edges[a]), float(edges[b]), label) for a, b in indices.reshape(-1, 2)]


def _decode(edges, active):
    return sorted(row for i in range(active.shape[1])
                  for row in _runs(edges, active[:, i], f"SPEAKER_{i:02d}"))


def _mapping(edges, local, truth):
    """One identity per whole local mask, chosen by coactive seconds."""
    mapped = np.zeros_like(truth)
    extra = []
    lengths = np.diff(edges)
    for i, (start, end, mask) in enumerate(local):
        mask = np.asarray(mask, dtype=bool)
        if not (0 <= start <= end <= len(truth)) or mask.shape != (end - start,):
            raise ValueError("Invalid local mask geometry")
        sl = slice(start, end)
        contact = (mask * lengths[sl]) @ truth[sl]
        if contact.any():
            mapped[sl, contact.argmax()] |= mask
        else:
            extra.extend(_runs(edges[start:end + 1], mask, f"UNRESOLVED_{i}"))
    return sorted(_decode(edges, mapped) + extra)


def _overlap(edges, scores, truth):
    """Oracle binary OSD with the top two distinct positive B votes, when available."""
    active = np.zeros(scores.shape, dtype=bool)
    if scores.shape[1]:
        supported = np.flatnonzero(np.any(scores > 0, axis=1))
        active[supported, scores[supported].argmax(axis=1)] = True
        overlap = np.flatnonzero(truth.sum(axis=1) >= 2)
        second = scores[overlap].copy()
        second[active[overlap]] = 0
        take = second.max(axis=1) > 0
        active[overlap[take], second[take].argmax(axis=1)] = True
    return _decode(edges, active)


def systems(ref, duration, windows, x, labels, base, times, edges, local, hyp_scores):
    """Return six diagnostics using *only* precomputed inference observations and labels.

    Reference is sampled at neural cell centres for the three neural probes.
    E_activity preserves B's binary support (any positive vote), including false
    alarms. On that support only, it supplies the true active set when nonempty.
    E_cluster uses the historical off-speech bucket for unlabelled V1 windows.
    """
    times, edges, scores = map(np.asarray, (times, edges, hyp_scores))
    if (times.ndim != 1 or edges.shape != (len(times) + 1,) or scores.ndim != 2
            or len(scores) != len(times) or not np.isfinite(scores).all() or (scores < 0).any()
            or not np.all((edges[:-1] <= times) & (times < edges[1:]))):
        raise ValueError("Invalid frame geometry or vote scores")
    ref = [(max(0., a), min(duration, b), s) for a, b, s in ref if a < duration and b > 0]
    speakers = sorted({s for _, _, s in ref})
    k = min(len(speakers), len(windows))
    cut = cluster(x, windows, k=k)[0] if k else labels
    truth = np.zeros((len(times), len(speakers)), dtype=bool)
    for a, b, s in ref:
        i, j = times.searchsorted([a, b])
        truth[i:j, speakers.index(s)] = True
    covered = np.any(scores > 0, axis=1)
    activity = _decode(edges, truth & covered[:, None])
    activity += _runs(edges, covered & ~truth.any(axis=1), "UNRESOLVED_FA")
    return {
        "E_vad": _vad(ref, base, duration),
        "E_k": reconstruct(windows, cut) if len(windows) else [],
        "E_cluster": reconstruct(windows, assign_reference(windows, ref)) if len(windows) else [],
        "E_mapping": _mapping(edges, local, truth),
        "E_overlap": _overlap(edges, scores, truth),
        "E_activity": sorted(activity),
    }

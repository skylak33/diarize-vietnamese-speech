"""Reference-blind local speech extraction and global assignment."""
from dataclasses import dataclass
from itertools import combinations, groupby

import numpy as np
from scipy.optimize import linear_sum_assignment

from .segmentation import SR


@dataclass
class Track:
    chunk: int
    start: int
    mask: np.ndarray
    confidence: np.ndarray
    quality: float
    interval: tuple
    vector: int = -1

    @property
    def end(self):
        return self.start + len(self.mask)


def runs(mask):
    return np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2)


def make_tracks(activity, audio, cfg):
    tracks, signals = [], []
    for i, block in enumerate(activity.chunks):
        for j in np.flatnonzero(block.masks.any(0)):
            mask = block.masks[:, j]
            active = np.flatnonzero(mask) + block.offset
            bounds = activity.edges[active[0]], activity.edges[active[-1] + 1]
            single = mask & (block.counts == 1) & (block.singles[:, j] >= cfg["min_single_probability"])
            # No shared mixed embedding. Join only exclusive, sufficiently certain speech.
            parts = [audio[round(activity.edges[block.offset + a] * SR):
                           round(activity.edges[block.offset + b] * SR)] for a, b in runs(single)]
            n = sum(map(len, parts))
            track = Track(i, block.offset, mask, block.posterior[:, j], 0., bounds)
            if n >= round(SR * cfg["min_clean"]):
                # Bucket lengths for efficient ECAPA batching. No repeated or synthetic audio.
                size = min(round(SR * cfg["max_clean"]), n // 8000 * 8000)
                offset = (n - size) // 2
                track.quality = float(block.singles[single, j].mean() * size / (SR * cfg["max_clean"]))
                track.vector = len(signals)
                signals.append(np.concatenate(parts)[offset:offset + size])
            tracks.append(track)
    return tracks, signals


def observations(tracks, x, activity, cfg):
    valid = sorted((t for t in tracks if t.vector >= 0), key=lambda t: t.interval)
    order = [t.vector for t in valid]
    x = x[order]
    for i, t in enumerate(valid):
        t.vector = i
    links = []
    for _, group in groupby(tracks, lambda t: t.chunk):
        for t, u in combinations((v for v in group if v.vector >= 0), 2):
            both = t.mask & u.mask
            seconds = np.diff(activity.edges[t.start:t.end+1])[both].sum()
            if seconds >= cfg["min_link"]:
                conf = np.minimum(t.confidence[both], u.confidence[both]).mean()
                links.append((t.vector, u.vector, float(conf * np.sqrt(t.quality * u.quality))))
    return x, [t.interval for t in valid], np.array([t.quality for t in valid]), links


def profile_scores(x, labels, quality, query, multi=True):
    """Cosine to quality-weighted profiles and optional second, diverse exemplars."""
    scores = []
    for label in np.unique(labels):
        pick = labels == label
        group = x[pick]
        mean = np.average(group, axis=0, weights=quality[pick])
        center = mean / max(1e-8, np.linalg.norm(mean))
        sim = query @ center
        if multi and len(group) >= 3:
            far = np.argmax((1 - group @ center) * quality[pick])
            sim = .75 * sim + .25 * np.maximum(sim, query @ group[far])
        scores.append(sim)
    return np.column_stack(scores) if scores else np.empty((len(query), 0))


def assign(tracks, activity, query, scores, cfg, fixed=None):
    """Chunk-wise assignment. Dummy columns make rejection preferable to a bad match.

    A uses a rectangular assignment. B preserves observed cluster IDs, including
    genuine cannot-link failures. Only missing observations need matching in B.
    """
    k = scores.shape[1]
    memory = np.zeros((len(activity.times), k), np.float32)
    result = []
    reject = cfg["reject_similarity"]
    for _, group in groupby(tracks, lambda t: t.chunk):
        chunk = list(group)
        reserved = set()
        decisions = [(-1, 0.)] * len(chunk)
        merit = np.full((len(chunk), k + len(chunk)), reject, dtype=float)
        for i, t in enumerate(chunk):
            if fixed is not None and t.vector >= 0:
                ident = int(fixed[t.vector])
                reserved.add(ident)
                decisions[i] = ident, float(np.clip(scores[t.vector, ident], 0., 1.))
                merit[i, :k] = -1
                continue
            seen = memory[t.start:t.end]
            known = np.any(seen > 0, axis=1)
            shared = t.mask & known
            # Temporal evidence must be supported by active frames from a previous chunk.
            temporal = np.zeros(k)
            if shared.sum() >= 3:
                temporal = (seen[shared] > 0).mean(0)
            if t.vector >= 0:
                weight = cfg["temporal_weight"] if temporal.any() else 0.
                merit[i, :k] = (1 - weight) * scores[t.vector] + weight * temporal
            else:
                # Reject ambiguous overlap-only tracks with indistinguishable histories.
                if k and temporal.max() >= .65 and (k == 1 or np.diff(np.sort(temporal)[-2:])[0] > .15):
                    merit[i, :k] = temporal
                else:
                    merit[i, :k] = -1
        if reserved:
            merit[:, list(reserved)] = -1
        ii, jj = linear_sum_assignment(-merit)
        for i, j in zip(ii, jj):
            if j < k and merit[i, j] > reject:
                decisions[i] = int(j), float(min(1., merit[i, j]))
        for t, (label, confidence) in zip(chunk, decisions):
            if label >= 0:
                memory[t.start:t.end, label][t.mask] += confidence
        result.extend(decisions)
    return result


def map_tracks(tracks, activity, x, profiles, labels, quality, cfg, locked=False):
    _, dense = np.unique(labels, return_inverse=True)
    scores = profile_scores(profiles, dense, quality, x, cfg.get("multi", True))
    decisions = assign(tracks, activity, x, scores, cfg, dense if locked else None)
    matched = [s for lab, s in decisions if lab >= 0]
    unembedded = sum(t.vector < 0 for t in tracks)
    unknown = sum(lab < 0 for lab, _ in decisions)
    diagnostic = dict(tracks=len(tracks), unembedded=unembedded, unresolved=unknown,
                      rejected_embedded=sum(t.vector >= 0 and y < 0 for t, (y, _) in zip(tracks, decisions)),
                      mapping_confidence=float(np.mean(matched)) if matched else None,
                      global_profiles=scores.shape[1], mapped_profiles=len({y for y, _ in decisions if y >= 0}))
    return decisions, scores.shape[1], diagnostic


def aggregate(activity, tracks, decisions, k, weighted=False):
    votes = np.zeros((len(activity.times), k))
    for t, (label, confidence) in zip(tracks, decisions, strict=True):
        if label < 0:
            continue
        chunk = activity.chunks[t.chunk]
        support = chunk.weights * t.mask
        if weighted:
            support *= t.confidence * (.5 + .5 * t.quality) * (.5 + .5 * confidence)
        votes[t.start:t.end, label] += support
    return votes / np.maximum(activity.support[:, None], 1e-9)


def activity_rttm(edges, active):
    return sorted((float(edges[i]), float(edges[j]), f"G{k:03d}")
                  for k in range(active.shape[1]) for i, j in runs(active[:, k]))


def reconstruct(activity, votes, mode):
    """Output speaker sets independently on each frame. Never invent absent identities."""
    if mode not in ("single", "top2", "masks", "weighted"):
        raise ValueError(mode)
    active = np.zeros_like(votes, dtype=bool)
    # O1 uses a binary OSD decision. O2 uses modal neural count and direct mask votes.
    count = activity.count.copy()
    if mode == "top2":
        count = (activity.speech >= .5).astype(int) + (activity.overlap >= .5)
    if mode == "single":
        count = np.minimum(count, 1)
    if votes.shape[1]:
        ids = np.argsort(-votes, axis=1, kind="stable")
        for rank in range(min(votes.shape[1], int(count.max(initial=0)))):
            y = ids[:, rank]
            i = np.arange(len(y))
            threshold = .12 if mode == "weighted" and rank else 0.
            active[i, y] = (rank < count) & (votes[i, y] > threshold)
    dt = np.diff(activity.edges)
    diag = dict(missing_activity_s=float(dt @ np.maximum(count - active.sum(1), 0)),
                uncovered_s=float(dt @ ((count > 0) & ~active.any(1))))
    return activity_rttm(activity.edges, active), diag

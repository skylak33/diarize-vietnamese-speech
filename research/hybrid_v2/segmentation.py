"""Independent local PyanNet inference. Speaker columns have chunk-local meaning only."""
from dataclasses import dataclass
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from utils.provenance import sha256
from .assets import allowed, cached

SEGMENTATION = "da85c29829d4002daedd676e012936488234d9255e65e86dfab9bec6b1729298"
COMMUNITY = "7ad24338d844fb95985486eb1a464e32d229f6d7a03c9abe60f978bacf3f816e"
SR = 16000


def powerset(n, capacity):
    groups = [c for m in range(capacity + 1) for c in combinations(range(n), m)]
    table = np.zeros((len(groups), n), np.float32)
    for i, group in enumerate(groups):
        table[i, list(group)] = 1
    return table


@dataclass
class Chunk:
    start: float
    end: float
    offset: int
    times: np.ndarray
    masks: np.ndarray
    posterior: np.ndarray
    singles: np.ndarray
    confidence: np.ndarray
    speech: np.ndarray
    overlap: np.ndarray
    counts: np.ndarray
    weights: np.ndarray


@dataclass
class Activity:
    times: np.ndarray
    edges: np.ndarray
    chunks: list[Chunk]
    speech: np.ndarray
    overlap: np.ndarray
    count: np.ndarray
    support: np.ndarray


def decode(probs, starts, duration, spec):
    """Align the chunk stride to integer native frame hops, without interpolating IDs."""
    n = spec["tracks"]
    table = powerset(n, spec["capacity"])
    if probs.ndim != 3 or probs.shape[2] != len(table) or len(probs) != len(starts):
        raise ValueError("Unexpected powerset dimensions")
    if not np.isfinite(probs).all() or np.any(probs < 0) or not np.allclose(probs.sum(2), 1, atol=1e-5):
        raise ValueError("Invalid posteriors")
    size = table.sum(1).astype(int)
    step = spec["step"]
    first = spec["center"]
    times = np.arange(first, duration, step)
    edges = np.r_[0., (times[1:] + times[:-1]) / 2, duration] if len(times) else np.array([0.])
    chunks = []
    total = np.zeros(len(times))
    count_p = np.zeros((len(times), spec["capacity"] + 1))
    count_map = np.eye(count_p.shape[1])[size]
    for start, p in zip(starts, probs, strict=True):
        offset = round(start / step)
        if abs(start - offset * step) > 1e-6:
            raise ValueError("Misaligned frame grids")
        block = slice(offset, offset + len(p))
        w = np.hamming(len(p))[:len(times[block])]
        p = p[:len(w)]
        if not len(w):
            continue
        masks = table[p.argmax(1)].astype(bool)
        counts = p @ count_map
        count_p[block] += w[:, None] * counts
        total[block] += w
        chunks.append(Chunk(float(start), min(float(start + spec["duration"]), duration),
                            offset, times[block], masks, p @ table, p[:, 1:n+1], p.max(1),
                            1 - counts[:, 0], counts[:, 2:].sum(1), masks.sum(1), w))
    count_p /= np.maximum(total[:, None], 1e-12)
    return Activity(times, edges, chunks, count_p[:, 1:].sum(1), count_p[:, 2:].sum(1),
                    count_p.argmax(1), total)


class Segmenter:
    def __init__(self, path, device="cpu", batch=16, step_fraction=.25):
        path = allowed(path)
        digest = sha256(path)
        # Model.from_pretrained may deserialize a Lightning object. Trust only pinned weights.
        if digest not in (SEGMENTATION, COMMUNITY):
            raise ValueError("Expected the pinned local segmentation checkpoint")
        from pyannote.audio import Model

        self.net = Model.from_pretrained(str(path), map_location=torch.device("cpu")).eval().to(device)
        self.device = device
        spec, rf = self.net.specifications, self.net.receptive_field
        if self.net.hparams.sample_rate != SR or not spec.powerset or not 0 < step_fraction <= .5:
            raise ValueError("Unsupported sample rate, model type or stride")
        self.batch = batch
        self.width = round(spec.duration * SR)
        self.hop = max(1, round(spec.duration * step_fraction / rf.step)) * round(rf.step * SR)
        self.stamp = dict(checkpoint=digest, model=version("pyannote.audio"), torch=str(torch.__version__),
                          sr=SR, duration=spec.duration, center=rf.start + rf.duration / 2, step=rf.step,
                          receptive_field=rf.duration, tracks=len(spec.classes), capacity=spec.powerset_max_classes,
                          hop_samples=self.hop, batch=batch, device=device, adapter=sha256(Path(__file__)),
                          loader=sha256(Path("diarize/vad.py")), padding="right-zero")

    @torch.inference_mode()
    def infer(self, wave):
        starts = np.arange(0, max(0, len(wave) - self.width) + self.hop, self.hop)
        batches = []
        for pos in range(0, len(starts), self.batch):
            block = starts[pos:pos + self.batch]
            x = np.zeros((len(block), 1, self.width), np.float32)
            for i, left in enumerate(block):
                part = wave[left:left + self.width]
                x[i, 0, :len(part)] = part
            scores = self.net(torch.from_numpy(x).to(self.device))
            batches.append(torch.softmax(scores, dim=-1).cpu().numpy())
        return dict(probs=np.concatenate(batches), starts=starts / SR)

    def run(self, wave, identity, folder):
        data = cached(folder, "segmentation", dict(self.stamp, audio=identity), lambda: self.infer(wave))
        return decode(data["probs"], data["starts"], len(wave) / SR, self.stamp), float(data["elapsed"])

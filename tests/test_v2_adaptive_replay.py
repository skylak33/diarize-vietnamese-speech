"""Synthetic tests of saved-hypothesis evaluation and cache-only experiments."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from research.hybrid_v2 import adaptive_replay as replay, weight_pilot as pilot
from research.hybrid_v2.assets import rttm
from research.hybrid_v2.backends import cluster
from research.hybrid_v2.selection import LOCAL, VAD, SILERO, choose


CONFIG = json.loads(Path("configs/hybrid_adaptive.json").read_text(encoding="utf-8-sig"))


def test_agreement_refinement_uses_winning_partition_and_stays_reference_free():
    vad = [(0., 1.6, "early")]
    silero = [(0., 2., "A"), (2., 4., "B")]
    local = [(0., 2.2, "s1"), (1.8, 4., "s2")]
    streams = {VAD: vad, SILERO: silero, LOCAL: local}
    original, _ = choose(streams, 4., CONFIG, "agreement")
    hyp, trace = choose(streams, 4., CONFIG, "refine_agreement")
    assert original == silero
    assert trace["selected"] == SILERO
    assert hyp == [(0., 2.2, "A"), (1.8, 4., "B")]
    assert choose(streams, 4., CONFIG, "refine_vad")[0] == vad
    assert choose(streams, 4., CONFIG, "refine_agreement") == (hyp, trace)


def test_pilot_hash_order_and_one_variant_per_source():
    rows = [dict(group=g, audio_sha256=h, dataset=c)
            for c, g, h in [("a", "1", "f"), ("a", "1", "a"), ("a", "2", "d"), ("b", "1", "c")]]
    quotas = {"a": 2, "b": 1}
    selected = pilot.sample(rows, quotas)
    assert selected == pilot.sample(rows[::-1], quotas)
    assert [r["audio_sha256"] for r in selected] == ["a", "d", "c"]
    with pytest.raises(ValueError, match="distinct sources"):
        pilot.sample(rows, {"a": 3})


def test_pilot_rejects_mismatched_metadata_or_cache_digest(tmp_path):
    meta = dict(encoder={"weights": "v1"}, config={"seed": 42}, segmentation={"step": .1})
    stamp = dict(meta["encoder"], audio="a", config=meta["config"], segmentation=meta["segmentation"],
                 extract=pilot.file_digest(pilot.matching.__file__))
    text = json.dumps(stamp, sort_keys=True)
    file = tmp_path / (sha256(text.encode()).hexdigest() + ".npz")
    np.savez(file, provenance=text, x=np.eye(2))
    rows = [{"audio_sha256": "a"}]
    assert pilot.cache_index(tmp_path, meta, rows) == {"a": file}
    with pytest.raises(ValueError, match="Incomplete"):
        pilot.cache_index(tmp_path, dict(meta, encoder={"weights": "v2"}), rows)
    file.rename(tmp_path / "wrong.npz")
    with pytest.raises(ValueError, match="digest"):
        pilot.cache_index(tmp_path, meta, rows)


def test_offline_pilot_and_single_recording_route_preserve_input_order(monkeypatch, tmp_path):
    x = np.eye(2)[[0, 1, 0, 1]]
    windows = [(2., 3.), (0., 1.), (1., 2.), (3., 4.)]
    cfg = {"consensus": {"cosine_ahc": {"weights": [1., 1., 1.], "cosine_weight": .25}}}

    def experts(spans, embeddings, *args):
        np.testing.assert_array_equal(spans[:, 0], np.arange(4))
        labels = np.argmax(embeddings, axis=1)
        return (labels, labels, labels), None, {}

    monkeypatch.setattr(pilot.frozen, "_params", lambda *a: (None, None, None, .65))
    monkeypatch.setattr(pilot.frozen, "_manifest", lambda *a: cfg)
    monkeypatch.setattr(pilot.frozen, "expert_candidates", experts)
    monkeypatch.setattr(pilot, "expert_candidates", experts)
    old, new, info = pilot.paired_labels(x, windows, 4., tmp_path, "dummy")
    y, trace = cluster(x, windows, "adaptive_consensus", assets=tmp_path, duration=4.)
    assert trace["w_vbx"] == info["w_vbx"] == pytest.approx(.25)
    np.testing.assert_array_equal(old, new)
    np.testing.assert_array_equal(y, new)
    assert y[0] == y[2] != y[1] == y[3]


def test_archive_checks_require_correct_recording_and_both_collars(tmp_path):
    data = [(0., 1., "a")]
    (tmp_path / "k.rttm").write_text(rttm(data, "other"), encoding="utf-8")
    with pytest.raises(ValueError, match="identifier"):
        replay.load_hyp(tmp_path, "k")
    source = tmp_path / "verified" / "ft10"
    source.mkdir(parents=True)
    prior = dict(system=VAD, recording="k", collar=0.)
    path = source / "per_recording.json"
    path.write_text(json.dumps([prior]), encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete"):
        replay.verified(tmp_path, "ft10", [{"key": "k"}], [0., .25], [VAD])
    path.write_text(json.dumps([prior, prior]), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        replay.verified(tmp_path, "ft10", [{"key": "k"}], [0.], [VAD])


def test_scorer_checks_component_parity_even_with_equal_der():
    row = dict(key="k", dataset="test", group="src", duration=4., split="test", uem=[(1., 3.)])
    ref = [(0., 2., "a")]
    hyp = [(1., 3., "speaker")]
    prior = replay.evaluate(row, ref, hyp, 0., VAD)
    assert prior["uem_s"] == 2. and prior["fa_s"] == 1.
    replay.evaluate(row, ref, hyp, 0., VAD, prior)
    with pytest.raises(ValueError, match="Parity"):
        replay.evaluate(row, ref, hyp, 0., VAD, dict(prior, fa_s=0., miss_s=1.))


def test_supplement_cannot_replace_primary_protocol(monkeypatch, tmp_path):
    import sys

    arguments = ["replay", "--root", "run", "--output", "results", "--assets", "assets"]
    monkeypatch.setattr(sys, "argv", [*arguments, "--interaction"])
    cfg = replay.options("test", allow_interaction=True).config
    assert cfg["fixed_primary"] == CONFIG["fixed_primary"] == "refine_gate"
    assert cfg["post_hoc"] == ["refine_agreement"]
    assert cfg["sensitivity"] == CONFIG["sensitivity"]
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [*arguments, "--config", str(path)])
    with pytest.raises(SystemExit):
        replay.options("test", allow_interaction=True)


def test_cli_rejects_policy_without_selector(monkeypatch):
    import sys
    from research.hybrid_v2.predict import main

    monkeypatch.setattr(sys, "argv", ["predict", "test.wav", "--weights", "weights",
                                     "--segmentation", "seg", "--output", "out",
                                     "--architecture", "vad", "--policy", "refine_agreement"])
    with pytest.raises(SystemExit):
        main()

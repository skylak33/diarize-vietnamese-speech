"""Synthetic exercise of the desktop worker, with no external models or audio corpora."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.hybrid_v2 import comparison as compare
from research.hybrid_v2 import comparison_config as config
from research.hybrid_v2 import modern_runtime


def record(i):
    return dict(key=f"sample_{i}", dataset="synthetic_clean", group=str(i),
                audio=f"{i}.wav", audio_sha256=f"{i:064x}", reference="unused",
                reference_sha256="b" * 64, split="test", duration=3., uem=[(0., 2.5)])


def test_quick_profile_is_stable_and_ignores_long_recording():
    rows = [dict(record(k), dataset=c, duration=k + 1.) for c in config.COUNTS for k in (3, 1, 2)]
    quick = config.select_rows(rows, "quick")
    assert len(quick) == 5 and all(r["duration"] == 2 for r in quick)
    assert quick == config.select_rows(list(reversed(rows)), "quick")
    assert len(config.select_rows(rows, "manual")) == 6
    assert {q["dataset"] for q in config.select_rows(rows, "example")} == {"synthetic_clean"}


def test_only_model_inputs_reach_adapter():
    payload = compare.job(record(1))
    assert set(payload) == {"key", "audio_sha256", "audio", "duration"}
    assert "reference" not in payload and "uem" not in payload


def test_wav_boundary_clips_without_changing_evaluation():
    from research.hybrid_v2.metrics import score
    ref = [(0., 1., "one"), (1., 3., "two")]
    hyp = [(0., 3.2, "p"), (2., 3.1, "q")]
    audit = []
    clipped = compare.validate_hyp(hyp, 3., audit=lambda n, t: audit.append((n, t)))
    assert audit[0] == pytest.approx((2, .2))
    assert clipped == [(0., 3., "p"), (2., 3., "q")]
    for collar in (0., .25):
        assert score(ref, clipped, 3., collar) == score(ref, hyp, 3., collar)
    for item in ((1., 0., "s"), (0., float("inf"), "s"), (0., 2., "a b"), (3., 4., "s")):
        with pytest.raises(ValueError):
            compare.validate_hyp([item], 3.)


def fake_adapter(monkeypatch, fn):
    monkeypatch.setattr(compare, "adapter", lambda name: SimpleNamespace(probe=lambda *a: "", generate=fn))
    monkeypatch.setattr(compare, "model_stamp", lambda system, cfg, device: [system, device, cfg.get("revision")])


def test_resume_caches_only_finished_predictions(monkeypatch, tmp_path):
    called = []

    def generate(_, jobs, __, device):
        called.append(len(jobs))
        for item in jobs:
            yield item["key"], [(0., 2., "s")]

    fake_adapter(monkeypatch, generate)
    rows = [record(1), record(2)]
    cfg = {"output": str(tmp_path)}
    def predict(device="cpu", mode="compare"):
        return compare.predictions("community", rows, cfg, mode, device, tmp_path)

    stream = predict()
    assert next(stream)[2] == "live"
    stream.close()
    assert [r[2] for r in predict()] == ["cache", "live"]
    assert [r[2] for r in predict()] == ["cache", "cache"]
    assert [r[2] for r in predict("cuda")] == ["live", "live"]
    assert [r[2] for r in predict(mode="fresh")] == ["live", "live"]
    cfg["revision"] = "new"
    assert [r[2] for r in predict()] == ["live", "live"]
    assert called == [2, 1, 2, 2, 2]


def test_stale_tampered_and_repeated_predictions_rejected(tmp_path, monkeypatch):
    cfg = dict(output=str(tmp_path))
    row = record(1)
    path = tmp_path / "bad.json"
    cfg_data = dict(duration=3., audio_sha256=row["audio_sha256"], hyp=[], digest="incorrect",
                    signature="expected")
    config.dump(path, cfg_data)
    with pytest.raises(ValueError, match="кэша"):
        compare.read_cached(path, "expected", row)
    for replies in ([], [("unknown", [])], [(row["key"], [])] * 2):
        fake_adapter(monkeypatch, lambda *args: iter(replies))
        with pytest.raises(ValueError):
            list(compare.predictions("stream", [row], cfg, "fresh", "cpu", tmp_path))


def test_paired_coverage_requires_identical_files(tmp_path):
    from research.hybrid_v2.adaptive_replay import evaluate
    ref = [(0., 2., "a")]
    rows = []
    for system in ("community", "v2"):
        for collar in (0., .25):
            for i in range(2):
                result = evaluate(record(i), ref, ref, collar, system)
                rows.append(dict(result, audio_sha256=str(i), reference_sha256="1"))
    systems = ["v2", "community"]
    with pytest.raises(ValueError):
        compare.summarize(rows[:-1], systems, tmp_path, "quick")
    with pytest.raises(ValueError):
        compare.summarize(rows + [rows[0]], systems, tmp_path, "quick")
    with pytest.raises(ValueError):
        compare.summarize(rows[:-1] + [dict(rows[-1], reference_sha256="2")], systems, tmp_path, "quick")
    summary = compare.summarize(rows, systems, tmp_path, "quick")
    assert [s["micro_der"] for s in summary] == [0., 0.]
    assert (tmp_path / "report.html").is_file()
    assert config.read_json(tmp_path / "paired.json")[0]["n_shared"] == 2


def test_worker_stops_before_next_prediction(tmp_path, monkeypatch):
    fake_adapter(monkeypatch, lambda *a: pytest.fail("No model should be started"))
    (tmp_path / "stop.request").touch()
    with pytest.raises(compare.Stopped):
        list(compare.predictions("community", [record(1)], {"output": str(tmp_path)},
                                 "compare", "cpu", tmp_path))


def test_long_and_short_nemotron_presets_are_distinct(monkeypatch):
    import numpy as np
    monkeypatch.setattr(modern_runtime, "_samples", lambda r: np.zeros(48000, np.float32))
    modes = []

    def check(cmd, **kwargs):
        output = Path(cmd[cmd.index("--output-dir") + 1])
        (output / "clip0.rttm").write_text("", encoding="utf-8")
        modes.append("--offline" if "--offline" in cmd else cmd[cmd.index("--preset")+1])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(modern_runtime.subprocess, "run", check)
    for stream in (False, True):
        assert list(modern_runtime._nemotron([record(1)], modern_runtime.defaults(),
                                            "cuda", streaming=stream)) == [("sample_1", [])]
    assert modes == ["--offline", "v3-streaming"]


def test_gather_offline_uses_actual_saved_community_label(monkeypatch, tmp_path):
    from research.hybrid_v2 import external
    from utils.provenance import sha256
    folder = tmp_path / "external" / config.NATURAL
    folder.mkdir(parents=True)
    file = folder / "test.rttm"
    file.write_text("SPEAKER t 1 0 1 <NA> <NA> one <NA> <NA>\n", encoding="utf8")
    row = dict(record(1), dataset=config.NATURAL)
    monkeypatch.setattr(external, "_manual", lambda *a: iter([("Community-1", file)]))
    rows = [dict(recording=row["key"], system="Community-1", collar=c, audio_sha256=row["audio_sha256"],
                 rttm_sha256=sha256(file)) for c in (0., .25)]
    (folder / "per_recording.json").write_text(json.dumps(rows), encoding="utf8")
    assert list(compare.archived_external("community", [row], tmp_path))[0][1] == [(0., 1., "one")]
    with pytest.raises(ValueError):
        list(compare.archived_external("stream", [row], tmp_path))
    with pytest.raises(ValueError):
        list(compare.archived_external("community", [record(1)], tmp_path))

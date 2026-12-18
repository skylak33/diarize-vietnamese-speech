"""Synthetic tests for the two local full-system workers. No model loads."""
import io
import json
from pathlib import Path
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from research.hybrid_v2 import modern_runtime as runtime


def test_isolated_worker_environment(monkeypatch):
    for name in ("PYTHONPATH", "PYTHONHOME", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "VIRTUAL_ENV"):
        monkeypatch.setenv(name, "placeholder")
    env = runtime._env()
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["PYANNOTE_METRICS_ENABLED"] == "0"
    assert not set(env).intersection({"PYTHONPATH", "PYTHONHOME", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
                                      "VIRTUAL_ENV"})


def test_absent_or_changed_model_cannot_run(tmp_path):
    settings = {"nemotron_model": str(tmp_path / "weights"), "nemotron_exe": str(tmp_path / "cli.exe")}
    assert runtime.probe("nemotron", settings)
    for path in settings.values():
        Path(path).touch()
    assert runtime.probe("nemotron", settings) == ""
    with pytest.raises(ValueError, match="artifact"):
        list(runtime.generate("nemotron", [dict(key="fake")], settings, "cpu"))
    with pytest.raises(ValueError, match="Unknown"):
        runtime.probe("other", settings)
    with pytest.raises(ValueError, match="cpu"):
        list(runtime.generate("community", [], {}, "unknown"))


def stamps():
    return [dict(key=f"key{i}", duration=1., audio="unused", audio_sha256="unused") for i in range(5)]


def samples(_):
    return np.linspace(-.9, .9, 16000, dtype=np.float32)


@pytest.mark.parametrize("device,backend", [("cpu", "cpu"), ("cuda", "vulkan:0")])
def test_local_gguf_batches_match_keys_and_erase_temporary_wavs(monkeypatch, device, backend):
    monkeypatch.setattr(runtime, "_samples", samples)
    paths = []
    cfg = runtime.defaults()

    def fake(cmd, **kwargs):
        assert cmd[cmd.index("--model") + 1] == cfg["nemotron_model"]
        assert "--offline" in cmd and cmd[cmd.index("--device") + 1] == backend
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        source = Path(cmd[2])
        paths.append(source)
        target = Path(cmd[cmd.index("--output-dir") + 1])
        for wav in source.glob("*.wav"):
            with wave.open(str(wav), "rb") as audio:
                assert audio.getnchannels() == 1
                assert audio.getframerate() == 16000
                assert audio.getsampwidth() == 2
            (target / (wav.stem + ".rttm")).write_text(
                f"SPEAKER {wav.stem} 1 0.000 0.750 <NA> <NA> A <NA> <NA>\n", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runtime.subprocess, "run", fake)
    results = list(runtime._nemotron(stamps(), cfg, device))
    assert results == [(r["key"], [(0., .75, "A")]) for r in stamps()]
    assert len(paths) == 2 and not any(p.exists() for p in paths)


def test_community_worker_handles_logs_and_arbitrary_speaker_ids(monkeypatch):
    jobs = stamps()[:2]
    monkeypatch.setattr(runtime, "_samples", samples)
    payload = json.dumps("SPEAKER input 1 0 1 <NA> <NA> S01 <NA> <NA>\n").encode()
    log = (b"logs\n" * 10000 + runtime.MARK + b"READY\n" + b"first run\n"
           + runtime.MARK + payload + b"\n" + runtime.MARK + b'""\n')

    class FakeWorker:
        def __init__(self, cmd, **kwargs):
            assert "-I" in cmd and "-u" in cmd and "-B" in cmd
            assert cmd[-1] == "cuda"
            assert "PYTHONPATH" not in kwargs["env"]
            self.stdout = io.BytesIO(log)
            self.stdin = io.BytesIO()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            assert self.stdin.closed

        def wait(self, timeout):
            assert timeout > 0

    monkeypatch.setattr(runtime.subprocess, "Popen", FakeWorker)
    assert list(runtime._community(jobs, runtime.defaults(), "cuda")) == [
        ("key0", [(0., 1., "S01")]), ("key1", [])
    ]


def test_worker_failures_are_reported():
    with pytest.raises(RuntimeError, match="Worker failed"):
        runtime._read_result(SimpleNamespace(stdout=io.BytesIO(b"Worker failed\n")))

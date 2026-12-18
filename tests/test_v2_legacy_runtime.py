"""Synthetic tests of the two historical external runtimes, without model inference."""
import io
import json
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from research.hybrid_v2 import legacy_runtime as runtime


@pytest.mark.parametrize("system", ["pyannote31", "sortformer"])
def test_probe_validates_all_model_paths_without_importing_packages(tmp_path, system):
    config = {"legacy_models": str(tmp_path), system + "_python": sys.executable}
    assert runtime.probe(system, {})
    assert runtime.probe(system, config)
    for filename, digest in runtime._FILES[system].values():
        assert len(digest) == 64
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert runtime.probe(system, config) == ""
    with pytest.raises(ValueError):
        runtime._verify(path, digest)


def test_mount_is_not_shell_interpolation():
    assert runtime._mount(r"D:\A & B\тест 1.wav") == "/mnt/d/A & B/тест 1.wav"
    with pytest.raises(ValueError):
        runtime._mount(r"\\server\share\audio.wav")
    with pytest.raises(ValueError):
        runtime._allowed(r"D:\final_benchmark\prediction.wav")


def test_tracks_clip_preserves_overlap_and_rejects_bad_records():
    assert runtime._clip([("-1", "3", "a"), ("2", "7", "b"), ("9", "10", "x")], 4.) == [
        (0., 3., "a"), (2., 4., "b")]
    for item in ((1, 0, "x"), (0, 1, "bad label"), (0, float("nan"), "x")):
        with pytest.raises(ValueError):
            runtime._clip([item], 2.)


def test_unrelated_logs_are_not_predictions_and_worker_errors_surface():
    proc = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(
        b"driver log\nV2_PREDICTION {\"error\": \"incorrect weights\"}\n"))
    with pytest.raises(RuntimeError, match="incorrect weights"):
        runtime._exchange(proc, {"audio": "пример.wav"})
    assert json.loads(proc.stdin.getvalue()) == {"audio": "пример.wav"}


def test_only_audio_information_is_forwarded_to_worker(monkeypatch, tmp_path):
    messages = []
    proc = SimpleNamespace(stdin=io.BytesIO(), wait=lambda timeout: 0)

    class Process:
        def __enter__(self):
            return proc

        def __exit__(self, *exc):
            pass

    def reply(process, message):
        messages.append(message)
        return {"ready": True} if len(messages) == 1 else {"tracks": [[0., 1., "one"]]}

    monkeypatch.setattr(runtime, "_environment", lambda *a: (["python"], "/weights", str))
    monkeypatch.setattr(runtime.subprocess, "Popen", lambda *a, **k: Process())
    monkeypatch.setattr(runtime, "_exchange", reply)
    jobs = [{"key": k, "audio": str(tmp_path / "test.wav"), "audio_sha256": "abc", "duration": 1.,
             "reference": "never sent", "num_speakers": 3} for k in ("first", "second")]
    generator = runtime.generate("sortformer", jobs, {}, "cpu")
    assert next(generator) == ("first", [(0., 1., "one")])
    assert len(messages) == 2 and set(messages[-1]) == {"audio", "audio_sha256", "duration"}
    generator.close()
    assert proc.stdin.closed and len(messages) == 2


def test_sortformer_uses_mono_16k_and_no_speaker_hints(tmp_path):
    import hashlib
    import soundfile as sf

    wave = np.zeros((8000, 2), dtype=np.float32)
    wave[:, 0] = .5
    path = tmp_path / "example.wav"
    sf.write(path, wave, 8000)
    item = dict(audio=str(path), duration=1., audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def diarize(audio, batch_size, sample_rate, num_workers, verbose):
        assert len(audio) == 1 and len(audio[0]) == sample_rate == 16000
        assert np.mean(audio[0]) == pytest.approx(.25, abs=.001)
        return [["0.1 1.04 speaker_1"]]

    model = SimpleNamespace(diarize=diarize)
    assert runtime._predict("sortformer", model, item) == [(.1, 1., "speaker_1")]
    with pytest.raises(ValueError):
        runtime._predict("sortformer", model, dict(item, audio_sha256="changed"))

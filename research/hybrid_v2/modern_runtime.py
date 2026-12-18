"""Reference-blind, offline adapters for the two pinned ViNatural control systems."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


COMMUNITY_REV = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"
NEMOTRON_REV = "f667ed73aee57d40cc39428eb768b4fd87a0a29e"
COMMUNITY_FILES = {
    "config.yaml": "5ce2bfa9a938dc132cec1172592d65173cbb8f444ea1e4133f10f9391de155be",
    "embedding/pytorch_model.bin": "6f10ff60898a1d185fa22e1d11e0bfa8a92efec811f11bca48cb8cafebefd929",
    "segmentation/pytorch_model.bin": "7ad24338d844fb95985486eb1a464e32d229f6d7a03c9abe60f978bacf3f816e",
    "plda/plda.npz": "9b77bcd840692710dd3496f62ecfeed8d8e5f002fd991b785079b244eab7d255",
    "plda/xvec_transform.npz": "325f1ce8e48f7e55e9c8aa47e05d2766b7c48c4b25b8de8dd751e7a4cc5fbe8f",
}
GGUF = "08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1"
EXE = "f2b71b531a9b639ebb80e7e6009769bd363baf0a2905c16afd5019cd3a5d3c29"
MARK = b"V2_COMMUNITY_RESULT "
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def defaults():
    home = Path.home()
    local = home / "AppData/Local"
    tools = local / "ViNatural-Diar-30/tools"
    return {
        "community_python": str(tools / "pyannote-community-1/Scripts/python.exe"),
        "community_model": str(home / ".cache/huggingface/hub" /
                               "models--pyannote--speaker-diarization-community-1/snapshots" / COMMUNITY_REV),
        "nemotron_exe": str(tools / "nemo-speech-0.3.1-vulkan" /
                            "nemo-speech-0.3.1-windows-x86_64-vulkan/bin/nemo-speech.exe"),
        "nemotron_model": str(local / "NeMoSpeech/models/nvidia/Nemotron-3-Diarization" /
                              NEMOTRON_REV / "Nemotron-3-Diarization.q8_0.gguf"),
    }


def _files(system, cfg):
    if system == "community":
        model = Path(cfg["community_model"])
        return [(Path(cfg["community_python"]), None)] + [(model / k, v) for k, v in COMMUNITY_FILES.items()]
    if system in ("nemotron", "stream"):
        return [(Path(cfg["nemotron_exe"]), EXE), (Path(cfg["nemotron_model"]), GGUF)]
    raise ValueError(f"Unknown control {system}")


def probe(system, settings):
    for path, _ in _files(system, {**defaults(), **settings}):
        if not path.is_absolute() or not path.is_file():
            return f"Не найден файл {path}"
    return ""


def _env():
    env = {k: v for k, v in os.environ.items()
           if k.upper() not in {"PYTHONPATH", "PYTHONHOME", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
                                "VIRTUAL_ENV", "PYTHONSTARTUP"}}
    return dict(env, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                PYANNOTE_METRICS_ENABLED="0", TRANSFORMERS_OFFLINE="1")


def _samples(job):
    import numpy as np
    from diarize.vad import load_audio
    from .assets import allowed
    from utils.provenance import sha256

    wav = allowed(job["audio"])
    if not wav.is_absolute() or sha256(wav) != job["audio_sha256"]:
        raise ValueError("Unexpected audio identity")
    samples, sr = load_audio(str(wav))
    if (sr != 16000 or abs(len(samples) / sr - job["duration"]) > .002
            or samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all()):
        raise ValueError("Invalid 16 kHz mono input")
    return samples


def _worker(model, device):
    # Runs under the dedicated pyannote environment. No file names or references on stdin.
    import io
    from importlib.metadata import version
    import torch
    from pyannote.audio import Pipeline

    if version("pyannote.audio") != "4.2.0":
        raise RuntimeError("Community-1 requires pyannote.audio 4.2.0 for the archived protocol")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the Community-1 environment")
    torch.manual_seed(42)
    pipeline = Pipeline.from_pretrained(model)
    pipeline.to(torch.device(device))
    sys.stdout.buffer.write(b"\n" + MARK + b"READY\n")
    sys.stdout.buffer.flush()
    source = sys.stdin.buffer
    while line := source.readline():
        n = int(line)
        audio = bytearray(source.read(n))
        if len(audio) != n:
            raise EOFError("Truncated input")
        wave = torch.frombuffer(audio, dtype=torch.float32).unsqueeze(0)
        annotation = pipeline({"waveform": wave, "sample_rate": 16000}).speaker_diarization
        annotation.uri = "input"
        dest = io.StringIO()
        annotation.write_rttm(dest)
        sys.stdout.buffer.write(b"\n" + MARK + json.dumps(dest.getvalue()).encode("ascii") + b"\n")
        sys.stdout.buffer.flush()


def _read_result(child):
    tail = b""
    for line in child.stdout:
        if line.startswith(MARK):
            return line[len(MARK):].strip()
        tail = (tail + line)[-1500:]
    raise RuntimeError("Community-1: " + tail.decode("utf-8", "replace").strip())


def _community(jobs, cfg, device):
    from .assets import read_rttm

    cmd = [cfg["community_python"], "-I", "-B", "-u", str(Path(__file__).resolve()),
           cfg["community_model"], device]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, env=_env(), creationflags=HIDDEN) as child:
        try:
            # Drain startup logs before writing large buffers to the Windows pipe.
            if _read_result(child) != b"READY":
                raise RuntimeError("Community-1 worker failed to initialize")
            for job in jobs:
                data = _samples(job).astype("<f4", copy=False).tobytes()
                try:
                    child.stdin.write(str(len(data)).encode("ascii") + b"\n")
                    child.stdin.write(data)
                    child.stdin.flush()
                except BrokenPipeError:
                    pass  # Read the interpreter error below.
                yield job["key"], read_rttm(json.loads(_read_result(child)))
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def _nemotron(jobs, cfg, device, streaming=False):
    import soundfile as sf
    from .assets import read_rttm

    # Short batches share the loaded weights. Only unlabelled, canonical WAVs go to the CLI.
    backend = "vulkan:0" if device == "cuda" else "cpu"
    for first in range(0, len(jobs), 4):
        batch = jobs[first:first+4]
        with tempfile.TemporaryDirectory(prefix="v2-nemo-") as work:
            source, out = Path(work) / "in", Path(work) / "out"
            source.mkdir()
            out.mkdir()
            for i, job in enumerate(batch):
                sf.write(source / f"clip{i}.wav", _samples(job), 16000, subtype="PCM_16")
            mode = ["--preset", "v3-streaming"] if streaming else ["--offline"]
            cmd = [cfg["nemotron_exe"], "diarize", str(source), "--model", cfg["nemotron_model"],
                   "--device", backend, *mode, "--format", "rttm",
                   "--output-dir", str(out), "--concurrency", "1"]
            status = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    env=_env(), creationflags=HIDDEN, stdin=subprocess.DEVNULL)
            if status.returncode:
                raise RuntimeError(f"Nemotron-3 ({status.returncode}): " +
                                   status.stdout[-1500:].decode("utf-8", "replace"))
            for i, job in enumerate(batch):
                text = (out / f"clip{i}.rttm").read_text(encoding="utf-8-sig")
                hyp = read_rttm(text)
                if any(line.split()[1] != f"clip{i}" for line in text.splitlines()
                       if line.strip() and not line.lstrip().startswith("#")):
                    raise ValueError("Nemotron RTTM identifier mismatch")
                yield job["key"], hyp


def generate(system, jobs, settings, device):
    if device not in {"cpu", "cuda"}:
        raise ValueError("Expected cpu or cuda")
    if not jobs:
        return
    cfg = {**defaults(), **settings}
    problem = probe(system, cfg)
    if problem:
        raise FileNotFoundError(problem)
    for path, expected in _files(system, cfg):
        if expected is not None:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Unexpected {system} artifact: {path.name}")
    if system == "community":
        yield from _community(jobs, cfg, device)
    else:
        yield from _nemotron(jobs, cfg, device, streaming=system == "stream")


if __name__ == "__main__":
    _worker(*sys.argv[1:])

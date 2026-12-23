"""Offline adapters for the frozen pyannote 3.1 and NeMo Sortformer 2.1 baselines.

Each generator starts one isolated process per model. The same file is the
worker entry point in a native or WSL Python environment. Only one recording
is sent at a time, so cancelling a run never enqueues the remaining corpus.
"""
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
import sys
import tempfile

_PREFIX = b"V2_PREDICTION "
_VERSIONS = {"pyannote31": ("pyannote.audio", "3.3.2"), "sortformer": ("nemo_toolkit", "2.7.3")}
_FILES = {
    "pyannote31": {
        "config": ("speaker-diarization-3.1/config.yaml",
                   "04ad9cd59a93c3a7c754200ecc9e1c4ba87bf1657ef8a4debf7555e711daeeda"),
        "embedding": ("wespeaker-voxceleb-resnet34-LM/pytorch_model.bin",
                      "366edf44f4c80889a3eb7a9d7bdf02c4aede3127f7dd15e274dcdb826b143c56"),
        "segmentation": ("segmentation-3.0/pytorch_model.bin",
                         "da85c29829d4002daedd676e012936488234d9255e65e86dfab9bec6b1729298"),
    },
    "sortformer": {
        "model": ("diar_streaming_sortformer_4spk-v2.1/diar_streaming_sortformer_4spk-v2.1.nemo",
                  "8abd32832159c6ac1148c926b7276f35ba34582c444e559dce1f1253fea42ef8"),
    },
}


def _allowed(path):
    if re.search(r"(?i)(?:^|[^a-z])(?:dais?(?:[^a-z]|$)|final[_-]benchmark|nir[_-]frozen)", str(path)):
        raise ValueError("Путь вне разрешённого профиля V2.")
    return path


def _mount(path):
    p = PureWindowsPath(path)
    if not p.is_absolute() or not re.fullmatch("[a-zA-Z]:", p.drive):
        raise ValueError("Для WSL нужен абсолютный путь на локальном диске Windows.")
    return "/mnt/" + p.drive[0].lower() + "/" + "/".join(p.parts[1:])


def _environment(system, settings):
    if system not in _FILES:
        raise ValueError("Неизвестный вариант внешней системы.")
    interpreter = settings.get(system + "_python")
    if not interpreter or not settings.get("legacy_models"):
        raise ValueError(f"Укажите legacy_models и {system}_python.")
    models = Path(_allowed(settings["legacy_models"])).resolve()
    for filename, _ in _FILES[system].values():
        if not (models / filename).is_file():
            raise ValueError(f"Отсутствует локальная модель {filename}.")
    interpreter = str(_allowed(interpreter))
    wsl = os.name == "nt" and interpreter.startswith("/")
    command = []
    if wsl:
        executable = shutil.which("wsl.exe")
        if not executable:
            raise ValueError("Не найден WSL.")
        command = [executable, "-d", settings.get("wsl_distro") or "Ubuntu", "--exec"]
        mounted = re.fullmatch(r"/mnt/([a-z])/(.+)", interpreter)
        if mounted:
            # Windows cannot follow the Linux symlink bin/python -> /usr/bin/python3.
            path = Path(mounted[1] + ":/" + mounted[2])
            if not path.parent.is_dir() or not any(p.name == path.name for p in path.parent.iterdir()):
                raise ValueError(f"Не найден интерпретатор {system} в WSL.")
    elif not Path(interpreter).is_absolute() or not Path(interpreter).is_file():
        raise ValueError(f"Не найден локальный интерпретатор {system}.")
    convert = _mount if wsl else str
    command.extend([interpreter, "-I", "-B", "-u", convert(Path(__file__).resolve()), "--worker"])
    return command, convert(models), convert


def probe(system: str, settings: dict) -> str:
    """Cheap filesystem check. Validate package versions and hashes in the worker."""
    try:
        _environment(system, settings)
    except (ValueError, OSError) as exc:
        return str(exc)
    return ""


def _exchange(proc, request):
    try:
        proc.stdin.write(json.dumps(request, allow_nan=False).encode("ascii") + b"\n")
        proc.stdin.flush()
    except BrokenPipeError:
        pass
    for line in proc.stdout:
        if line.startswith(_PREFIX):
            reply = json.loads(line[len(_PREFIX):])
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply
    raise RuntimeError("Процесс модели завершился без ответа. Проверьте окружение и наличие памяти.")


def generate(system: str, jobs: list[dict], settings: dict, device: str):
    """Yield (recording key, speaker intervals), never passing references to the worker."""
    if device not in ("cpu", "cuda"):
        raise ValueError("Устройство должно быть cpu или cuda.")
    if not jobs:
        return
    command, root, convert = _environment(system, settings)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, creationflags=flags) as proc:
        try:
            _exchange(proc, dict(system=system, models=root, device=device))
            for job in jobs:
                audio = _allowed(Path(_allowed(job["audio"])).resolve())
                payload = dict(audio=convert(audio), duration=float(job["duration"]),
                               audio_sha256=job["audio_sha256"])
                result = _exchange(proc, payload)
                yield job["key"], [tuple(item) for item in result["tracks"]]
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()


def _verify(path, expected):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Контрольная сумма {Path(path).name} не совпадает.")


def _load(system, models, device):
    from importlib.metadata import version

    package, expected = _VERSIONS[system]
    if version(package) != expected:
        raise ValueError(f"Для {system} требуется {package} {expected}.")
    files = {}
    for key, (filename, digest) in _FILES[system].items():
        path = _allowed(Path(models) / filename)
        _verify(path, digest)
        files[key] = path

    # These pinned historical checkpoints contain Lightning configuration.
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"В окружении {system} недоступна CUDA. Выберите CPU.")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    if system == "pyannote31":
        import yaml
        from pyannote.audio import Pipeline

        with tempfile.TemporaryDirectory(prefix="pyannote-") as directory:
            # 3.3.2 dispatches paths containing 'wespeaker' to its ONNX loader.
            # Give the PyTorch checkpoint an unambiguous pyannote path.
            local = Path(directory)
            weights = local / "embedding.bin"
            shutil.copyfile(files["embedding"], weights)
            config = yaml.safe_load(files["config"].read_bytes())
            params = config["pipeline"]["params"]
            params.update(embedding=str(weights), segmentation=str(files["segmentation"]))
            path = local / "config.yaml"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            model = Pipeline.from_pretrained(str(path))
            model.to(torch.device(device))
        return model
    from nemo.collections.asr.models import SortformerEncLabelModel

    model = SortformerEncLabelModel.restore_from(str(files["model"]), map_location=device,
                                                strict=True).eval()
    stream = model.sortformer_modules
    stream.chunk_len, stream.chunk_right_context, stream.fifo_len = 340, 40, 40
    stream.spkcache_update_period, stream.spkcache_len = 300, 188
    stream._check_streaming_parameters()
    return model


def _clip(tracks, duration):
    result = []
    for a, b, label in tracks:
        start, end = float(a), float(b)
        if (not math.isfinite(start + end) or start >= end or not label
                or any(c.isspace() for c in label)):
            raise ValueError("Некорректный интервал внешней системы.")
        if end > 0 and start < duration:
            result.append((max(0., start), min(duration, end), label))
    return sorted(result)


def _predict(system, model, item):
    import numpy as np
    import soundfile as sf
    import torch

    path = _allowed(item["audio"])
    _verify(path, item["audio_sha256"])
    wave, sr = sf.read(path, dtype="float32")
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        wave = resample_poly(wave, 16000, sr).astype("float32")
    if (not len(wave) or not np.isfinite(wave).all()
            or abs(len(wave) / 16000 - item["duration"]) > .002):
        raise ValueError("Изменились длительность или содержимое записи.")

    with torch.inference_mode():
        if system == "pyannote31":
            annotation = model(dict(waveform=torch.from_numpy(wave)[None], sample_rate=16000, uri="audio"))
            tracks = [(s.start, s.end, str(label)) for s, _, label in annotation.itertracks(yield_label=True)]
        else:
            stream, = model.diarize(audio=[wave], batch_size=1, sample_rate=16000,
                                    num_workers=0, verbose=False)
            tracks = [line.split() for line in stream]
    return _clip(tracks, item["duration"])


def _send(data):
    message = json.dumps(data, allow_nan=False).encode("ascii")
    sys.stdout.buffer.write(b"\n" + _PREFIX + message + b"\n")
    sys.stdout.buffer.flush()


def _worker():
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_DATASETS_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", PYANNOTE_METRICS_ENABLED="0", WANDB_MODE="disabled",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="3", OMP_NUM_THREADS="3")
    try:
        request = json.loads(sys.stdin.buffer.readline())
        system = request["system"]
        model = _load(system, request["models"], request["device"])
        _send({"ready": True})
        for line in sys.stdin.buffer:
            _send(dict(tracks=_predict(system, model, json.loads(line))))
    except Exception as exc:
        _send({"error": f"{type(exc).__name__} {str(exc)[:400]}"})
        raise SystemExit(1)


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _worker()

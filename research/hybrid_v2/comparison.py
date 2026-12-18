"""Compare complete systems on a fixed, paired V2 development manifest."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
import uuid

from utils.provenance import sha256
from .comparison_config import (COUNTS, LEGACY, MODERN, MODES, NAMES, NATURAL, OURS,
                                PROJECT, PROFILES, SETTINGS, SOMMELIER,
                                dump, read_json, select_rows, settings)


class Stopped(Exception):
    pass


def emit(event, **fields):
    print("V2_EVENT " + json.dumps(dict(event=event, **fields), ensure_ascii=False), flush=True)


def check_stop(out):
    if (out / "stop.request").is_file():
        raise Stopped


def plan(cfg, profile, systems):
    from .adaptive_replay import inputs
    from .assets import allowed
    args = SimpleNamespace(assets=allowed(cfg["assets"]), root=allowed(cfg["root"]),
                           config=read_json(PROJECT / "configs/hybrid_adaptive.json"))
    meta, rows, paths = inputs(args, "ft10")
    if Counter(x["dataset"] for x in rows) != COUNTS:
        raise ValueError("Состав исходной выборки V2 изменился")
    if "ft8" in systems:
        extra, _, _ = inputs(args, "ft8")
        if meta["recordings"] != extra["recordings"]:
            raise ValueError("Разные входные записи у энкодеров")
    return select_rows(rows, profile), paths


def job(row):
    """This is the entire per-recording payload crossing the inference boundary."""
    return {k: row[k] for k in ("key", "audio", "duration", "audio_sha256")}


def check_inputs(rows, out):
    from .assets import checked
    import soundfile as sf
    for i, row in enumerate(rows, 1):
        check_stop(out)
        audio = checked(row, "audio")
        checked(row, "reference")
        info = sf.info(str(audio))
        if not math.isclose(info.duration, row["duration"], abs_tol=.002):
            raise ValueError(f"Длительность WAV изменилась, {row['key']}")
        if i % 10 == 0 or i == len(rows):
            emit("check", done=i, total=len(rows))


def validate_hyp(hyp, duration, *, audit=None):
    from .assets import rttm, read_rttm
    hyp = list(hyp)
    if any(not (0 <= a < b and math.isfinite(b)) or not isinstance(s, str) or not s
           or any(t.isspace() for t in s) for a, b, s in hyp):
        raise ValueError("Некорректная метка или интервал прогноза")
    # Keep only the real WAV support, exactly as in the common scorer.
    overflow = [b - duration for a, b, _ in hyp if b > duration + 1e-8]
    if overflow and audit:
        audit(len(overflow), max(overflow))
    if hyp and all(a >= duration for a, _, _ in hyp):
        raise ValueError("Весь прогноз находится за пределами записи")
    hyp = [(a, min(b, duration), s) for a, b, s in hyp if a < duration]
    if len(read_rttm(rttm(hyp, "track"))) != len(hyp):
        raise ValueError("Потеря интервалов при сохранении RTTM")
    return hyp


def adapter(system):
    if system in MODERN:
        from . import modern_runtime
        return modern_runtime
    if system in LEGACY:
        from . import legacy_runtime
        return legacy_runtime
    raise ValueError(system)


def generate_v2(system, jobs, cfg, device, folder):
    import numpy as np
    import torch
    from diarize.vad import load_audio
    from .adaptive_replay import PROFILES as ENCODERS
    from .assets import Encoder
    from .predict import run_one, select_one
    from .segmentation import Segmenter
    opts = SimpleNamespace(config=read_json(PROJECT / "configs/hybrid_v2.json"),
                           encoder=ENCODERS["ft8" if system == "ft8" else "ft10"][2],
                           assets=Path(cfg["assets"]), weights=Path(cfg["weights"]),
                           cache=folder, batch=32 if device == "cuda" else 4,
                           device=device, policy="v2_joint" if system == "v2_joint" else "refine_agreement")
    torch.set_num_threads(2)
    torch.manual_seed(opts.config["seed"])
    np.random.seed(opts.config["seed"])
    enc = Encoder(opts)
    seg = Segmenter(Path(cfg["segmentation"]), device, opts.batch, opts.config["step_fraction"])
    for item in jobs:
        x, _ = load_audio(item["audio"])
        identity = item["audio_sha256"]
        if system in ("v2", "ft8", "v2_joint"):
            hyp, _ = select_one(opts, enc, seg, x, identity)
        elif system == "silero":
            from .benchmark import v1
            from .backends import cluster
            from .assets import render
            _, w, emb, _, _, _ = v1(opts, item, x, enc)
            y, info = cluster(emb, w, "consensus", assets=opts.assets, encoder=opts.encoder,
                              duration=len(x)/16000)
            hyp = render(w, y, info)
        else:
            hyp, _ = run_one(opts, enc, seg, x, identity, "vad" if system == "vad" else "B", "consensus")
        yield item["key"], hyp


def model_stamp(system, cfg, device):
    """Separate cached hypotheses by adapter, model files and execution device."""
    from diarize import vad
    module = adapter(system)
    keys = {"community": ["community_python", "community_model"],
            "nemotron": ["nemotron_model", "nemotron_exe"],
            "sortformer": ["sortformer_python", "legacy_models", "wsl_distro"],
            "pyannote31": ["pyannote31_python", "legacy_models"]}["nemotron" if system == "stream" else system]
    models = {}
    for key in keys:
        value = cfg.get(key, "")
        if not value:
            continue
        path = Path(value)
        if key == "wsl_distro" or value.startswith("/mnt/"):
            models[key] = value
        elif path.is_file():
            models[key] = sha256(path)
        elif path.is_dir():
            # Hash the adapter's allowlist only. Never scan an arbitrary user directory.
            names = (module.COMMUNITY_FILES if key == "community_model" else
                     [entry[0] for entry in module._FILES[system].values()])
            models[key] = {str(Path(name)): sha256(path / name) for name in sorted(names)}
    return dict(system=system, device="vulkan:0" if system in ("nemotron", "stream") and device == "cuda" else device,
                loader=sha256(vad.__file__), adapter=sha256(module.__file__), models=models)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_cached(path, signature, row):
    cached = read_json(path)
    if (cached.get("signature") != signature or cached.get("audio_sha256") != row["audio_sha256"]
            or cached.get("duration") != row["duration"]
            or cached.get("digest") != digest(cached.get("hyp"))):
        raise ValueError(f"Нарушена целостность кэша {path.name}")
    return validate_hyp(cached["hyp"], row["duration"])


def predictions(system, rows, cfg, mode, device, out):
    """Cache completed predictions independently of references, scores and profile size."""
    if system in OURS:
        for key, hyp in generate_v2(system, list(map(job, rows)), cfg, device, out / "features" / system):
            yield key, hyp, "live"
        return
    module = adapter(system)
    error = module.probe(system, cfg)
    if error:
        raise RuntimeError(error)
    stamp = model_stamp(system, cfg, device)
    dump(out / (system + "_runtime.json"), stamp)
    signature = digest(stamp)
    store = Path(cfg["output"]) / "cache" / system / signature
    store.mkdir(exist_ok=True, parents=True)
    missing = {}
    for row in rows:
        check_stop(out)
        path = store / (row["audio_sha256"] + ".json")
        if mode == "compare" and path.is_file():
            yield row["key"], read_cached(path, signature, row), "cache"
        else:
            missing[row["key"]] = row
    if not missing:
        return
    stream = module.generate(system, list(map(job, missing.values())), cfg, device)
    try:
        for key, hyp in stream:
            if key not in missing:
                raise ValueError("Неожиданный ключ или повторный прогноз")
            row = missing.pop(key)

            def boundary(n, excess):
                with (out / "boundaries.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(dict(system=system, recording=key, clipped=n, excess_s=excess)) + "\n")

            hyp = validate_hyp(hyp, row["duration"], audit=boundary)
            path = store / (row["audio_sha256"] + ".json")
            if mode == "compare":
                dump(path, dict(signature=signature, audio_sha256=row["audio_sha256"],
                                duration=row["duration"], hyp=hyp, digest=digest(hyp)))
            yield key, hyp, "live"
            check_stop(out)
    finally:
        if hasattr(stream, "close"):
            stream.close()
    if missing:
        raise ValueError(f"{NAMES[system]} пропустила {len(missing)} записей")


def archived_v2(system, rows, root, paths):
    from .adaptive_replay import load_hyp
    from .selection import VAD, LOCAL, SILERO
    if system == "v2_joint":
        from .robust_replay import replay
        for key, predictions, _ in replay(root, rows, paths):
            yield key, predictions[system], "v2_feature_replay", None
        return
    names = {"vad": (VAD, "always_vad"), "local": (LOCAL, "always_local"),
             "silero": (SILERO, "always_silero")}
    folder = root / "interaction" / ("ft8" if system == "ft8" else "ft10")
    source, method = names.get(system, (None, "refine_agreement"))
    directory = paths[source] if source else folder / "rttm" / method
    saved = {(x["recording"], x["collar"]): x for x in read_json(folder / "per_recording.json")
             if x["system"] == method}
    for row in rows:
        key = row["key"]
        yield key, load_hyp(directory, key), "v2_archive", {c: saved[key, c] for c in (0, .25)}


def archived_external(system, rows, root):
    """Only historical subsets with a verified paired V2 rescore may use this path."""
    from .external import _manual, _sommelier
    from .assets import read_rttm, allowed
    corpus = NATURAL if system in MODERN else SOMMELIER
    if system == "stream":
        raise ValueError("Для потокового Nemotron выберите режим с моделями")
    if any(r["dataset"] != corpus for r in rows):
        raise ValueError(f"{NAMES[system]} доступна в архиве только для {corpus}. Выберите режим с моделями.")
    label = "Community-1" if system == "community" else NAMES[system]
    history = read_json(root / "external" / corpus / "per_recording.json")
    scores = {(x["recording"], x["collar"]): x for x in history if x["system"] == label}
    for row in rows:
        key = row["key"]
        candidates = _manual(row, None) if corpus == NATURAL else _sommelier(row)
        candidate = next((v for v in candidates if v[0] == label), None)
        if candidate is None:
            raise ValueError(f"{label} отсутствует в архиве")
        name, path, *_ = candidate
        if any((key, c) not in scores for c in (0, .25)):
            raise ValueError(f"В архиве {label} нет полной пары оценок")
        prior = {c: scores[key, c] for c in (0, .25)}
        fingerprint = sha256(allowed(path))
        if any(v["audio_sha256"] != row["audio_sha256"] or v["rttm_sha256"] != fingerprint
               for v in prior.values()):
            raise ValueError(f"{name} · неверный SHA-256 исходных данных")
        hyp = read_rttm(path.read_text(encoding="utf-8-sig"))
        yield key, hyp, "external_archive", prior


def collect(system, rows, cfg, paths, mode, device, out):
    from .assets import read_rttm, checked, rttm
    from .adaptive_replay import evaluate
    root = Path(cfg["root"])
    directory = out / "rttm" / system
    directory.mkdir(parents=True, exist_ok=False)
    if system in OURS and mode != "fresh":
        stream = archived_v2(system, rows, root, paths)
    elif mode == "archive":
        stream = archived_external(system, rows, root)
    else:
        stream = ((k, h, tag, None) for k, h, tag in predictions(system, rows, cfg, mode, device, out))
    remaining = {r["key"]: r for r in rows}
    scores = []
    last = time.perf_counter()
    with (out / (system + ".jsonl")).open("x", encoding="utf-8") as journal:
        for i, (key, hyp, origin, priors) in enumerate(stream, 1):
            elapsed = time.perf_counter() - last
            row = remaining.pop(key)
            text = rttm(validate_hyp(hyp, row["duration"]), key)
            (directory / (key + ".rttm")).write_text(text, encoding="utf-8")
            saved = read_rttm(text)
            reference = read_rttm(checked(row, "reference").read_text(encoding="utf-8-sig"))
            for collar in (0., .25):
                value = evaluate(row, reference, saved, collar, system, priors[collar] if priors else None)
                # Runtime is only comparable for a full recomputation, without any cached systems.
                # Keep batch arrival intervals separate from per-recording runtimes.
                if mode == "fresh":
                    value["wait_s"] = elapsed
                value.update(origin=origin, audio_sha256=row["audio_sha256"],
                             reference_sha256=row["reference_sha256"])
                journal.write(json.dumps(value, allow_nan=False) + "\n")
                scores.append(value)
            journal.flush()
            emit("progress", system=system, done=i, total=len(rows), source=origin)
            check_stop(out)
            last = time.perf_counter()
    if remaining:
        raise ValueError(f"{NAMES[system]} · прогнозы получены не для всех записей")
    return scores


def summarize(rows, systems, out, profile, names=None):
    from .summary import _aggregate, _paired, _write
    from .comparison_report import write_report
    from collections import defaultdict

    subsets = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = row["corpus"], row["recording"]
        for corpus in (row["corpus"], "ALL"):
            files = subsets[corpus, row["collar"]][row["system"]]
            if key in files:
                raise ValueError("Повтор записи в итогах")
            files[key] = row
    if (not rows or set(c for _, c in subsets) != {0, .25}
            or any((c, col) not in subsets for c, _ in subsets for col in (0, .25))
            or set(subsets["ALL", 0]["v2"]) != set(subsets["ALL", .25]["v2"])):
        raise ValueError("Неполный набор оценок")
    aggregate, paired, deltas = [], [], []
    for (corpus, collar), data in sorted(subsets.items()):
        baseline = data["v2"]
        if set(data) != set(systems) or not baseline:
            raise ValueError("Неполный набор систем")
        for system in systems:
            files = data[system]
            if (files.keys() != baseline.keys() or any(
                    files[k][field] != baseline[k][field] for k in files
                    for field in ("audio_sha256", "reference_sha256"))):
                raise ValueError("Несовпадающие записи или эталоны")
            values = _aggregate(list(files.values()))
            if corpus == "ALL" and all("wait_s" in item for item in files.values()):
                values["seconds"] = sum(item["wait_s"] for item in files.values())
                values["rtf"] = values["seconds"] / values["duration"]
            aggregate.append(dict(corpus=corpus, collar=collar, system=system, **values))
            if system != "v2":
                pair, detail = _paired(baseline, files, dict(corpus=corpus, collar=collar,
                                                            baseline="v2", system=system))
                if pair:
                    paired.append(pair)
                    if corpus == "ALL":
                        deltas.extend(detail)
    for name, table in (("aggregate", aggregate), ("paired", paired),
                        ("paired_deltas", deltas), ("per_recording", rows)):
        _write(out, name, table)
    write_report(out, aggregate, paired, names or {s: NAMES[s] for s in systems}, PROFILES[profile])
    return [r for r in aggregate if r["corpus"] == "ALL" and r["collar"] == .25]


def run(cfg, profile, systems, mode, device, out):
    from .assets import allowed
    for field, value in cfg.items():
        if field not in ("python_paths", "wsl_distro") and value:
            allowed(value)
    systems = list(dict.fromkeys(["v2", *systems]))
    if (profile not in PROFILES or mode not in MODES or device not in ("cpu", "cuda")
            or any(s not in NAMES for s in systems)):
        raise ValueError("Неверные параметры сравнения")
    for value in (cfg["output"], out):
        allowed(Path(value).resolve())
    out.mkdir(parents=True, exist_ok=False)
    status = dict(profile=profile, systems=systems, mode=mode, device=device, started=time.time())
    dump(out / "status.json", dict(status, state="running"))
    emit("start", output=str(out))
    try:
        emit("info", text="Проверка аудио, эталонов и состава выборки")
        rows, paths = plan(cfg, profile, systems)
        if "nemotron" in systems and any(r["duration"] >= 400 for r in rows):
            raise ValueError("Для длинных записей выберите Nemotron-3 streaming вместо offline")
        check_inputs(rows, out)
        # No reference path, transcript or label is passed to the inference adapters.
        fields = ("key", "audio_sha256", "reference_sha256", "dataset", "split", "duration", "group", "uem")
        dump(out / "manifest.json", dict(**status, collars=[0, .25], skip_overlap=False,
                                        sample=[{k: row.get(k) for k in fields} for row in rows],
                                        metric=sha256(Path(__file__).with_name("metrics.py"))))
        scores, timings = [], {}
        for system in systems:
            check_stop(out)
            emit("progress", system=system, done=0, total=len(rows), source="start")
            start = time.perf_counter()
            result = collect(system, rows, cfg, paths, mode, device, out)
            timings[system] = dict(elapsed=time.perf_counter()-start,
                                   sources=dict(Counter(r["origin"] for r in result if r["collar"] == .25)))
            scores.extend(result)
            dump(out / "timings.json", timings)
        emit("info", text="Парные интервалы и сводные таблицы")
        summaries = summarize(scores, systems, out, profile)
        dump(out / "status.json", dict(status, state="complete", finished=time.time()))
        emit("complete", rows=[(r["system"], r["micro_der"]) for r in summaries])
    except Stopped:
        dump(out / "status.json", dict(status, state="stopped", finished=time.time()))
        emit("stopped")
    except Exception as exc:
        dump(out / "status.json", dict(status, state="error", error=str(exc), finished=time.time()))
        (out / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=SETTINGS)
    parser.add_argument("--profile", choices=PROFILES, default="natural")
    parser.add_argument("--systems", choices=NAMES, nargs="+", default=["community", "nemotron"])
    parser.add_argument("--mode", choices=MODES, default="archive")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.config != SETTINGS and not args.config.is_file():
        parser.error("Не найден файл настроек")
    cfg = settings(args.config)
    name = time.strftime("%Y%m%d-%H%M%S-") + args.profile + "-" + uuid.uuid4().hex[:6]
    out = args.out or Path(cfg["output"]) / "runs" / name
    try:
        run(cfg, args.profile, args.systems, args.mode, args.device, out)
    except Exception as exc:
        emit("error", text=str(exc) or type(exc).__name__)
        sys.exit(1)


if __name__ == "__main__":
    main()

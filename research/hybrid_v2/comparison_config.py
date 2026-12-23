"""Lightweight configuration shared by the Windows application and its worker."""
import json
import os
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
SETTINGS = PROJECT / "results" / "diarization_benchmark.json"
NAMES = {
    "v2": "V2 · Old FT 10",
    "v2_joint": "V2 · Шум и перекрытия",
    "community": "pyannote Community-1",
    "stream": "Nemotron-3 streaming Q8",
    "nemotron": "Nemotron-3 offline Q8",
    "pyannote31": "pyannote 3.1",
    "sortformer": "Sortformer v2.1",
    "ft8": "V2 · Old FT 8",
    "vad": "VAD + Consensus · FT 10",
    "local": "Маски + Consensus · FT 10",
    "silero": "Silero + Consensus · FT 10",
}
MODERN = ("community", "nemotron", "stream")
LEGACY = ("pyannote31", "sortformer")
OURS = ("v2", "v2_joint", "ft8", "vad", "local", "silero")
NATURAL = "ViNatural_manual_EAF"
SOMMELIER = "vi-sommelier-v0-oriA"
COUNTS = {"ViYT-Diar": 100, NATURAL: 5, "ELAN_review_rev2": 1,
          "ViMD_noise": 12, "synthetic_clean": 20, SOMMELIER: 12}
PROFILES = {
    "full": "Все 150 записей · 6 корпусов",
    "short": "Без длинной записи ELAN · 149",
    "quick": "Быстрая проверка · 5 коротких записей",
    "example": "Один пример · 30 с синтетической речи",
    "manual": "Ручная разметка · ViNatural и ELAN · 6",
    "natural": "ViNatural · 5",
    "viyt": "ViYT-Diar · 100",
    "elan": "ELAN · 1 длинная запись",
    "vimd": "ViMD с шумом · 12",
    "synthetic": "Чистая синтетика · 20",
    "sommelier": "vi-sommelier · 12",
}
CORPORA = {
    "natural": (NATURAL,), "viyt": ("ViYT-Diar",), "elan": ("ELAN_review_rev2",),
    "vimd": ("ViMD_noise",), "synthetic": ("synthetic_clean",), "sommelier": (SOMMELIER,),
    "manual": (NATURAL, "ELAN_review_rev2"),
}
MODES = {"compare": "V2 из архива + модели с кэшем", "archive": "Только готовые результаты",
         "fresh": "Новый запуск всех выбранных систем"}


def select_rows(rows, profile):
    """Fixed subsets. Quick is the shortest clip per corpus except the long ELAN source."""
    if profile == "full":
        return list(rows)
    if profile == "short":
        return [r for r in rows if r["dataset"] != "ELAN_review_rev2"]
    if profile in ("quick", "example"):
        corpora = ("synthetic_clean",) if profile == "example" else [
            c for c in COUNTS if c != "ELAN_review_rev2"]
        return [min((r for r in rows if r["dataset"] == c),
                    key=lambda r: (r["duration"], r["key"])) for c in corpora]
    return [r for r in rows if r["dataset"] in CORPORA[profile]]


def settings(path=SETTINGS):
    runtime = Path(os.environ.get("V2_OUTPUT", PROJECT / "results" / "pyannote_hybrid_frontend"))
    docs = Path.home() / "Documents"
    values = dict(root=str(runtime), output=str(runtime / "comparisons"),
                  assets=os.environ.get("V2_ASSETS", str(docs / "diarize-ecapa-pretrained-benchmark/results")),
                  weights=os.environ.get("V2_WEIGHTS", ""), segmentation=os.environ.get("V2_SEGMENTATION", ""),
                  wsl_distro="Ubuntu", legacy_models="", pyannote31_python="", sortformer_python="")
    from .modern_runtime import defaults
    values.update(defaults())
    if path.is_file():
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(cfg, dict) or not all(isinstance(t, str) for t in cfg.values()):
            raise ValueError("Ожидался JSON с путями к локальным файлам")
        values.update(cfg)
    return values


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path, values):
    """Publish a complete file even if the worker is interrupted."""
    tmp = path.with_suffix("." + str(os.getpid()) + ".part")
    tmp.write_text(json.dumps(values, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)

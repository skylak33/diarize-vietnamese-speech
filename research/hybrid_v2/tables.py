"""Assemble the diagnostic report from saved numbers only, without inference or audio."""
import argparse
import csv
import json
from pathlib import Path

from .summary import _bootstrap, _write, summarize


ARCHIVE = {"V1_vbx": ("frozen", "C_vbx"), "V1_moe": ("catboost", "C_moe"),
           "V1_nme": ("nme_sc", "C_nme"), "V1_consensus": ("cosine_ahc", "C_consensus"),
           "A0": ("fixed_ahc", "B5")}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def compare(rows, old):
    """Use the V1 archive directly at collar 0.25, including its posterior-only timeline."""
    pairs, differences = [], []
    for name, (mode, candidate) in ARCHIVE.items():
        subset = [r for r in rows if r["system"] == candidate and r["collar"] == .25
                  and (mode, r["recording"]) in old]
        groups = {}
        ref = prior = current = 0.
        for r in subset:
            q = old[mode, r["recording"]]
            if abs(r["ref_s"] - float(q["duration"])) > 1e-5 or q["dataset"] != r["corpus"]:
                raise ValueError("Archived scoring support changed")
            # Express the old rate on the common denominator (archive rounding <10 microseconds).
            baseline = float(q["DER"]) / 100
            seconds = r["ref_s"]
            error = baseline * seconds
            ref += seconds
            prior += error
            current += r["der_s"]
            group = groups.setdefault(r["group"], [0., 0.])
            group[0] += r["der_s"] - error
            group[1] += seconds
            differences.append(dict(recording=r["recording"], corpus=r["corpus"], group=r["group"],
                                    baseline=name, system=candidate, v1_der=baseline, v2_der=r["der"],
                                    delta=r["der"] - baseline))
        if not ref:
            raise ValueError("No matching archive rows")
        lower, upper = _bootstrap(groups)
        pairs.append(dict(baseline=name, system=candidate, n=len(subset), groups=len(groups),
                          v1_der=prior / ref, v2_der=current / ref, delta=(current-prior) / ref,
                          ci_low=lower, ci_high=upper))
    return pairs, differences


def build(root, assets, output, folder, suffix):
    meta = load(root / folder / "run.json")
    encoder = "old_fine_tuned_encoder_00" + ("08" if suffix else "10")
    with (assets / "consensus_diarization_20261210/full/per_recording.csv").open(
            encoding="utf-8-sig", newline="") as stream:
        old = {(r["mode"], r["key"]): r for r in csv.DictReader(stream)
               if r["model"] == encoder and r["mode"] in {m for m, _ in ARCHIVE.values()}}
    # Exclude first-pass V1 VBx and MoE timelines, and their VAD-only counterparts.
    # B never calls V1 smoothing. AHC, NME and consensus retain the original renderer.
    rows = [r for r in load(root / folder / "per_recording.json") if r["system"] != "V1_moe"]
    for source, systems in (("controls", {"V1_consensus", "V1_nme"}),
                            ("vad_controls", {"vad_consensus", "vad_nme"})):
        rows.extend(r for r in load(root / (source + suffix) / "per_recording.json")
                    if r["system"] in systems)
    keys = {x["key"] for x in meta["recordings"]}
    if any({r["recording"] for r in rows if r["system"] == s and r["collar"] == c} != keys
           for s in {r["system"] for r in rows} for c in (0, .25)):
        raise ValueError("Incomplete paired series")
    for r in rows:
        mode = ARCHIVE.get(r["system"], (None,))[0]
        key = mode, r["recording"]
        if key in old and r["collar"] == .25 and abs(float(old[key]["DER"]) / 100 - r["der"]) > 1e-6:
            raise ValueError("Failed archived V1 parity")
    pairs, deltas = compare(rows, old)
    summarize(rows, output)
    _write(output, "archived_controls", pairs)
    _write(output, "archived_deltas", deltas)
    print(encoder, len(rows), "rows", len(keys), "recordings", pairs[0]["n"], "matched")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "assets", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for folder, suffix, label in (("neural", "", "ft10"), ("old_ft8", "8", "ft8")):
        build(args.root, args.assets, args.output / label, folder, suffix)


if __name__ == "__main__":
    main()

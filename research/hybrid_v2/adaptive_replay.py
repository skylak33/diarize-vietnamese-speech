"""Replay complete predictions on the frozen V2 development profile, without audio."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from .assets import WEIGHTS, allowed, checked, read_rttm, records, rttm
from .metrics import score
from .selection import ORDER, LOCAL, SILERO, VAD, policies, apply_policy, heldout_choices
from .summary import _aggregate, _paired, _write, summarize
from .tables import load


PROFILES = {
    "ft10": ("neural", "", "old_fine_tuned_encoder_0010"),
    "ft8": ("old_ft8", "8", "old_fine_tuned_encoder_0008"),
}
LONG_SOURCE = "ELAN_review_rev2"


def options(description, *, allow_interaction=False):
    parser = argparse.ArgumentParser(description=description)
    for name in ("root", "assets", "output"):
        parser.add_argument("--" + name, type=allowed, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/hybrid_adaptive.json"))
    if allow_interaction:
        parser.add_argument("--interaction", action="store_true",
                            help="Also evaluate post-hoc agreement plus overlap transfer")
    args = parser.parse_args()
    args.config = load(args.config)
    if (args.config.get("fixed_primary") != "refine_gate" or args.config.get("baseline") != VAD
            or "post_hoc" in args.config):
        parser.error("Use the primary protocol as input. Request the supplemental analysis separately.")
    if getattr(args, "interaction", False):
        args.config["post_hoc"] = ["refine_agreement"]
    return args


def inputs(args, label):
    folder, suffix, encoder = PROFILES[label]
    meta = load(args.root / folder / "run.json")
    rows = records(args.assets, meta["config"])
    fields = ("key", "audio_sha256", "reference_sha256", "split", "dataset", "duration")
    if ([{k: r[k] for k in fields} for r in rows] != meta["recordings"]
            or len({r["key"] for r in rows}) != len(rows)
            or meta["encoder"]["weights"] != WEIGHTS[encoder]
            or set(meta["config"]["collars"]) != {args.config["primary_collar"],
                                                    args.config["secondary_collar"]}):
        raise ValueError("Mismatched V2 source, encoder or protocol")
    locations = {LOCAL: folder, SILERO: "controls" + suffix, VAD: "vad_controls" + suffix}
    return meta, rows, {name: args.root / part / "rttm" / name for name, part in locations.items()}


def load_hyp(folder, key):
    text = (folder / (key + ".rttm")).read_text(encoding="utf-8-sig")
    hyp = read_rttm(text)
    if any(line.split()[1] != key for line in text.splitlines()
           if line.strip() and not line.lstrip().startswith("#")):
        raise ValueError("RTTM recording identifier mismatch")
    return hyp


def verified(root, label, rows, collars, systems):
    expected = {(r["key"], system, c) for r in rows for c in collars for system in systems}
    scores = {}
    for entry in load(root / "verified" / label / "per_recording.json"):
        key = entry["recording"], entry["system"], entry["collar"]
        if key in expected:
            if key in scores:
                raise ValueError("Duplicate archived prediction")
            scores[key] = entry
    if scores.keys() != expected:
        raise ValueError("Incomplete archived series")
    return scores


def evaluate(row, reference, hyp, collar, name, prior=None):
    stats = score(reference, hyp, row["duration"], collar, row.get("uem"))
    group = row["dataset"] + "/" + row["group"]
    if prior is not None:
        fields = ("der_s", "miss_s", "fa_s", "speaker_error_s", "ref_s", "uem_s",
                  "scored_s", "hyp_count", "ref_count", "overlap_ref_s")
        if (prior["corpus"] != row["dataset"] or prior["group"] != group
                or any(not math.isclose(stats[k], prior[k], abs_tol=1e-6) for k in fields)):
            raise ValueError(f"Parity failure for {name} at collar {collar}")
    return dict(recording=row["key"], corpus=row["dataset"], split=row["split"],
                group=group, system=name, collar=collar, duration=row["duration"],
                seconds=None, peak_ram_mb=None, peak_vram_mb=None, **stats)


def subset_stats(output, results, candidates, collars):
    rows, comparisons = [], []
    for c in collars:
        subset = [r for r in results if r["collar"] == c and r["corpus"] != LONG_SOURCE]
        systems = {}
        for r in subset:
            systems.setdefault(r["system"], {})[r["corpus"], r["recording"]] = r
        for name, data in systems.items():
            rows.append(dict(collar=c, system=name, **_aggregate(list(data.values()))))
        for name in candidates:
            pair, _ = _paired(systems["always_vad"], systems[name],
                              dict(collar=c, baseline="always_vad", system=name))
            comparisons.append(pair)
    _write(output, "without_long_source", rows)
    _write(output, "paired_without_long_source", comparisons)


def run(args, label):
    cfg = args.config
    meta, rows, locations = inputs(args, label)
    collars = meta["config"]["collars"]
    directory = args.output / label
    supplemental = cfg.get("post_hoc", [])
    saved = [cfg["fixed_primary"], *supplemental]
    for name in saved:
        (directory / "rttm" / name).mkdir(parents=True, exist_ok=False)
    groups = {r["key"]: r["dataset"] for r in rows}
    traces, decisions, streams = {}, {}, {}
    # Emit the primary prediction for every file before opening any scores or references.
    for row in rows:
        key, duration = row["key"], row["duration"]
        hyps = {name: load_hyp(locations[name], key) for name in ORDER}
        decision, trace = policies(hyps, duration, cfg)
        decisions[key] = decision
        streams[key] = hyps
        for policy in ("refine_gate", "refine_vad", *supplemental):
            hyp, detail = apply_policy(hyps, duration, decision, trace, policy)
            text = rttm(hyp, key)
            if policy in saved:
                (directory / "rttm" / policy / (key + ".rttm")).write_text(text, encoding="utf-8")
            if policy == cfg["fixed_primary"]:
                traces[key] = dict(recording=key, corpus=row["dataset"], **decision, **detail)
            elif policy in supplemental:
                traces[key].update({policy + "_" + k: v for k, v in detail.items()
                                    if k == "selected" or k.startswith("overlap_refine_")})
            streams[key][policy] = read_rttm(text)

    archived = verified(args.root, label, rows, collars, ORDER)
    costs = {(k, s): entry["der_s"] for (k, s, c), entry in archived.items()
             if c == cfg["primary_collar"]}
    folds = heldout_choices(groups, costs, decisions, cfg["selection_pool"])
    results = []
    for row in rows:
        key, corpus = row["key"], row["dataset"]
        ref = read_rttm(checked(row, "reference").read_text(encoding="utf-8-sig"))
        selected = dict(decisions[key], refine_gate="refine_gate", refine_vad="refine_vad",
                        leave_corpus_out=decisions[key][folds[corpus]])
        selected.update({p: p for p in supplemental})
        traces[key].update(heldout_policy=folds[corpus], heldout_system=selected["leave_corpus_out"])
        for c in collars:
            scored = {s: evaluate(row, ref, hyp, c, s, archived.get((key, s, c)))
                      for s, hyp in streams[key].items()}
            results.extend(dict(scored[selected[p]], system=p) for p in [*cfg["sensitivity"], *supplemental])

    _write(directory, "decisions", list(traces.values()))
    _write(directory, "folds", [dict(heldout=c, policy=p) for c, p in folds.items()])
    subset_stats(directory, results, saved, collars)
    summary = summarize(results, directory)
    primary = next(r for r in summary if r["corpus"] == "ALL" and r["system"] == cfg["fixed_primary"]
                   and r["collar"] == cfg["primary_collar"])
    print(label, primary["n"], Counter(r["selected"] for r in traces.values()), primary["micro_der"])


def main():
    args = options(__doc__, allow_interaction=True)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.json").write_text(json.dumps(args.config, indent=2), encoding="utf-8")
    for label in (args.config["primary_encoder"], args.config["replication_encoder"]):
        run(args, label)


if __name__ == "__main__":
    main()

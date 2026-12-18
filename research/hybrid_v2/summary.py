"""Hybrid benchmark summaries with paired source-level resampling of micro DER."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .metrics import rates

BOOTSTRAP_DRAWS = 4000
SEED = 42
MIN_GROUPS = 8

_ADDITIVE = (
    "duration uem_s scored_s ref_s der_s miss_s fa_s speaker_error_s "
    "overlap_error_s nonoverlap_error_s overlap_ref_s nonoverlap_ref_s "
    "speech_tp_s speech_fp_s speech_fn_s overlap_tp_s overlap_fp_s overlap_fn_s "
    "jer_sum jer_n covered_s ref_covered_s speech_runs ref_speech_runs turns ref_turns "
    "boundary_n boundary_error_sum_s turn_n turn_error_sum_s"
).split()


def _write(outdir, stem, rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    with (outdir / (stem + ".csv")).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (outdir / (stem + ".json")).open("w", encoding="utf-8") as file:
        json.dump(rows, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


def _aggregate(rows):
    totals = {k: math.fsum(r[k] for r in rows) for k in _ADDITIVE}
    corpus_totals = defaultdict(lambda: [0., 0.])
    for r in rows:
        sums = corpus_totals[r["corpus"]]
        sums[0] += r["der_s"]
        sums[1] += r["ref_s"]
    macro = [err / ref for err, ref in corpus_totals.values() if ref]
    file_rates = [r["der"] for r in rows if r["der"] is not None]
    result = rates(totals)
    result["micro_der"] = result.pop("der")
    result["macro_der"] = sum(macro) / len(macro) if macro else None
    result["recording_macro_der"] = sum(file_rates) / len(file_rates) if file_rates else None
    result["n"] = len(rows)
    result["n_groups"] = len({r["group"] for r in rows})
    for field in ("count_accuracy", "count_mae"):
        result[field] = sum(r[field] for r in rows) / len(rows)
    times = [r.get("seconds") for r in rows]
    seconds = sum(times) if None not in times else None
    result["seconds"] = seconds
    result["rtf"] = seconds / totals["duration"] if seconds is not None and totals["duration"] else None
    for field in ("peak_ram_mb", "peak_vram_mb"):
        result[field] = max((r[field] for r in rows if r.get(field) is not None), default=None)
    return {**result, **totals}


def _bootstrap(by_group):
    """Resample whole sources jointly, recomputing micro DER differences."""
    n = len(by_group)
    if n < MIN_GROUPS:
        return None, None
    rng = np.random.default_rng(SEED)
    values = np.asarray(list(by_group.values()))
    samples = []
    for i in range(0, BOOTSTRAP_DRAWS, 128):
        indices = rng.integers(n, size=(min(BOOTSTRAP_DRAWS - i, 128), n))
        err, ref = values[indices].sum(axis=1).T
        if np.any(ref == 0):
            return None, None
        samples.extend(err / ref)
    return np.quantile(samples, [.025, .975]).tolist()


def _paired(baseline, candidate, labels):
    shared = sorted(baseline.keys() & candidate.keys())
    by_group = defaultdict(lambda: [0., 0.])
    items = []
    for key in shared:
        a, b = baseline[key], candidate[key]
        if a["group"] != b["group"] or any(
            not math.isclose(a[k], b[k], abs_tol=1e-8)
            for k in ("duration", "uem_s", "scored_s", "ref_s", "overlap_ref_s", "ref_count")
        ):
            raise ValueError(f"Mismatched protocol for {key}")
        group = by_group[a["group"]]
        group[0] += b["der_s"] - a["der_s"]
        group[1] += a["ref_s"]
        if a["der"] is not None:
            items.append(dict(**labels, source_corpus=key[0], recording=key[1], group=a["group"],
                              baseline_der=a["der"], candidate_der=b["der"],
                              delta=b["der"] - a["der"]))
    if not items:
        return None, []
    ci_low, ci_high = _bootstrap(by_group)
    values = np.array([r["delta"] for r in items])
    worst = items[int(np.argmax(values))]
    err, ref = np.sum(list(by_group.values()), axis=0)
    q05, q50, q95 = np.quantile(values, [.05, .50, .95]).tolist()
    result = dict(**labels, n_baseline=len(baseline), n_candidate=len(candidate),
                  n_shared=len(shared), n_defined=len(items), n_groups=len(by_group),
                  delta=float(err / ref), ci_low=ci_low, ci_high=ci_high,
                  improved=int((values < -1e-10).sum()), degraded=int((values > 1e-10).sum()),
                  tied=int((abs(values) <= 1e-10).sum()), p05=q05, median=q50, p95=q95,
                  worst_delta=worst["delta"], worst_recording=worst["recording"],
                  worst_corpus=worst["source_corpus"])
    return result, items


def _comparisons(systems):
    for candidate in sorted(systems):
        baselines = {"A0", "always_vad", "fixed_consensus"}
        if candidate == "refine_gate":
            baselines.add("gate")
        if candidate == "refine_agreement":
            baselines.update(("agreement", "refine_vad"))
        if candidate.startswith("B"):
            baselines.add("B0")
        if candidate == "B3":
            baselines.add("B2")
        if candidate == "B5":
            baselines.update(("B3", "B4"))
        if candidate.startswith(("C", "D")):
            baselines.add("B5")
        for baseline in sorted(baselines.intersection(systems) - {candidate}):
            yield baseline, candidate


def _plot(aggregate, outdir):
    """Use a shared scale across the collar panels without imputing undefined metrics."""
    from matplotlib.figure import Figure

    rows = [row for row in aggregate if row["corpus"] == "ALL"]
    panels = sorted({row["collar"] for row in rows})
    systems = sorted({row["system"] for row in rows})
    mapping = {(r["collar"], r["system"]): r for r in rows}
    for stem, title, labels, fields, colors in (
        ("der", "Pooled diarization error", ("Miss", "False alarm", "Speaker error"),
         ("miss", "fa", "speaker_error"), ("#35688c", "#e79a39", "#ab456e")),
        ("overlap", "Overlap detection", ("Precision", "Recall", "F1"),
         ("overlap_precision", "overlap_recall", "overlap_f1"), ("#35688c", "#e79a39", "#168276")),
    ):
        fig = Figure(figsize=(5 * len(panels) + 2, 1.8 + .37 * len(systems)), layout="constrained")
        axes = fig.subplots(1, len(panels), squeeze=False, sharey=True, sharex=True)[0]
        for ax, collar in zip(axes, panels):
            y = np.arange(len(systems))
            ax.set_yticks(y, systems)
            ax.set_title(f"Collar {collar:g} s")
            ax.set_xlabel("Percent")
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.grid(axis="x", alpha=.2)
            ax.set_axisbelow(True)
            left = np.zeros(len(systems))
            for j, (field, label, color) in enumerate(zip(fields, labels, colors)):
                data = [mapping.get((collar, name), {}).get(field) for name in systems]
                values = np.array([np.nan if v is None else 100 * v for v in data])
                if stem == "der":
                    ax.barh(y, values, height=.7, left=left, color=color, label=label)
                    left += values
                else:
                    ax.scatter(values, y + .21 * (j - 1), color=color, s=22, label=label)
                    ax.set_xlim(-2, 102)
        axes[0].invert_yaxis()
        fig.suptitle(title + " by system · missing values omitted", fontsize=13)
        axes[-1].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
        fig.savefig(outdir / f"{stem}.png", dpi=150)


def summarize(rows, outdir):
    """Write recording, corpus and pooled tables plus paired deltas in fractions.

    Macro DER gives equal weight to corpora, recording_macro_der to files.
    Pairs use shared files only, with both original sample sizes disclosed.
    Group keys must be globally consistent across corpora. Positive delta
    means degradation. No CI is reported for fewer than eight source groups.
    """
    rows = [dict(r) for r in rows]
    for row in rows:
        seconds = row.get("seconds")
        row["rtf"] = seconds / row["duration"] if seconds is not None and row["duration"] else None
    if not rows:
        raise ValueError("No benchmark rows")
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = (row["corpus"], row["recording"])
        if key[0] == "ALL" or row["group"] is None:
            raise ValueError("Provide a non-reserved corpus and a source group")
        for corpus in (key[0], "ALL"):
            files = groups[corpus, row["collar"]][row["system"]]
            if key in files:
                raise ValueError(f"Duplicate score for {key}, {row['system']}, {row['collar']}")
            files[key] = row
    aggregate, paired, deltas = [], [], []
    for (corpus, collar), systems in sorted(groups.items()):
        for system, files in sorted(systems.items()):
            aggregate.append(dict(corpus=corpus, collar=collar, system=system,
                                  **_aggregate(list(files.values()))))
        for base, system in _comparisons(systems):
            labels = dict(corpus=corpus, collar=collar, baseline=base, system=system)
            pair, itemized = _paired(systems[base], systems[system], labels)
            if pair is not None:
                paired.append(pair)
                if corpus == "ALL":
                    deltas.extend(itemized)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, table in (("per_recording", rows), ("aggregate", aggregate),
                        ("paired", paired), ("paired_deltas", deltas)):
        _write(outdir, name, table)
    _plot(aggregate, outdir)
    return aggregate

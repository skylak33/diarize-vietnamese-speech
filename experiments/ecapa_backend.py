"""Backend-only ECAPA evaluation on fixed speech windows."""
from collections import Counter, defaultdict
from pathlib import Path
import subprocess
import sys
import time
from statistics import mean

import numpy as np
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate
from scipy.optimize import linear_sum_assignment

from diarize.cluster import cluster_embeddings, merge_short_segments, smooth_labels
from diarize.pipeline import merge_consecutive_segments, partition_overlapping_windows, segments_to_rttm
from eval.der import _evaluation_inputs, aggregate_results, evaluate_annotations
from utils.provenance import sha256


BACKENDS = ("fixed_ahc", "validation_tuned_ahc", "robust_adaptive_ahc", "nme_sc", "vbx_auto",
            "vbx_oracle_k", "oracle_raw", "oracle_constrained", "oracle_current", "oracle_assignment")
AUTOMATIC = BACKENDS[:5]
ORACLE_AHC = BACKENDS[6:9]
DEFAULT_VBX = dict(loop_p=.90, fa=1., fb=1., max_iters=10)
NME_MAX_ANCHORS = 192


def vbx_research_root():
    listing = subprocess.check_output(["git", "worktree", "list", "--porcelain"], text=True)
    for block in listing.split("\n\n"):
        if "branch refs/heads/research/large-scale-plda-vbx" in block:
            return Path(block.splitlines()[0].removeprefix("worktree "))
    raise ValueError("VBx research worktree is required for VBx")


def vbx_components(root=None):
    root = Path(root or vbx_research_root()).resolve()
    if not (root/"research/vbx_research/core.py").is_file():
        raise ValueError(f"Existing VBx research modules missing at {root}")
    if str(root) not in sys.path:
        sys.path.append(str(root))
    from research.vbx_research import core, plda

    if any(not Path(module.__file__).is_relative_to(root) for module in (core, plda)):
        raise ValueError("VBx modules resolved to a different worktree")
    return core, plda


def load_compatible_plda(path, settings, root=None):
    import json

    core, plda = vbx_components(root)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))
    fields = ("checkpoint_sha256", "layer_order", "encoder_sha256", "extractor_sha256",
              "audio_loader_sha256", "sample_rate", "minimum_samples", "padding", "output_normalization")
    if (any(meta["encoder"][k] != settings[k] for k in fields) or meta["plda_sha256"] != sha256(path)
            or meta["plda_code_sha256"] != sha256(plda.__file__)
            or meta["vbx_code_sha256"] != sha256(core.__file__) or meta["window_seconds"] != 1.5):
        raise ValueError(f"{path.name}: PLDA provenance does not match this encoder and VBx")
    model = plda.PLDA.load(path)
    if model.checkpoint != settings["checkpoint_sha256"] or len(model.center) != 192:
        raise ValueError(f"{path.name}: incompatible PLDA checkpoint or embedding dimension")
    return core.vbx, model


def validate_vbx_options(options):
    if (not np.isfinite([options["loop_p"],options["fa"],options["fb"]]).all()
            or not 0 <= options["loop_p"] <= 1 or min(options["fa"],options["fb"]) <= 0
            or options["max_iters"] < 1):
        raise ValueError("VBx requires Loop P in [0, 1], positive Fa/Fb and at least one iteration")
    return options


def label_count(windows, labels):
    return len({int(label) for (a, b), label in zip(windows, labels, strict=True) if round(b-a,3)>0})


def timeline_stages(windows, labels, mode):
    """Expose geometry and every heuristic separately, with optional K conservation."""
    windows = list(map(tuple, windows))
    labels = np.asarray(labels, dtype=int)
    cells = partition_overlapping_windows(windows)
    stages = {"reconstructed": (cells, labels)}
    if mode != "raw":
        k = label_count(cells, labels)
        smoothed = smooth_labels(windows, labels, window=3)
        if mode == "constrained" and label_count(cells, smoothed) != k:
            smoothed = labels
        stages["smoothed"] = (cells, smoothed)
        spans, revised = merge_short_segments(cells, smoothed, min_duration=.3)
        if mode == "constrained" and label_count(spans, revised) != k:
            spans, revised = cells, smoothed
        stages["short_merged"] = (spans, revised)
    else:
        spans, revised = cells, labels
    stages["final"] = merge_consecutive_segments(spans, revised, gap_threshold=0.)
    return stages


def reference_count(record, reference):
    if "uem" not in record:
        return len({speaker for _, _, speaker in reference})
    a, b, region = _evaluation_inputs(record["id"], reference, [], record["duration"], record["uem"])
    a, _ = DiarizationErrorRate(collar=.25, skip_overlap=False).uemify(
        a, b, uem=region, collar=.25, skip_overlap=False)
    return len(a.labels())


def assign_reference(windows, reference):
    """Assign the dominant reference speaker per window. Keep off-reference VAD as unknown."""
    speakers = sorted({s for _, _, s in reference})
    result = []
    for a, b in windows:
        weights = Counter()
        for start, end, speaker in reference:
            seconds = min(end, b) - max(start, a)
            if seconds > 0:
                weights[speaker] += seconds
        result.append(speakers.index(min(weights, key=lambda s: (-weights[s], s))) if weights else len(speakers))
    return np.asarray(result, dtype=int)


def keep_active_states(result):
    """Use one distinct posterior-supported window for each inactive Oracle K state."""
    labels = result.labels.copy()
    if len(set(labels)) < len(result.state_ids):
        rows, cols = linear_sum_assignment(-np.log(np.maximum(result.posterior.T, 1e-15)))
        labels[cols] = result.state_ids[rows]
    return labels


def infer_backend(backend, windows, embeddings, threshold, k=None, plda=None, vbx_options=None,
                  oracle_seed=None):
    if backend in ORACLE_AHC:
        return oracle_seed if oracle_seed is not None else cluster_embeddings(embeddings, n_speakers=k)
    if backend == "nme_sc":
        if len(embeddings) <= NME_MAX_ANCHORS:
            return cluster_embeddings(embeddings, method="nme_sc", threshold=.65)
        anchors = np.linspace(0, len(embeddings)-1, NME_MAX_ANCHORS, dtype=int)
        vectors = embeddings[anchors]
        sampled = cluster_embeddings(vectors, method="nme_sc", threshold=.65)
        labels = np.concatenate([sampled[np.argmax(block @ vectors.T, axis=1)]
                                 for block in np.array_split(embeddings, (len(embeddings)+511)//512)])
        labels[anchors] = sampled
        return labels
    if backend == "robust_adaptive_ahc":
        return cluster_embeddings(embeddings, threshold=.65, count_estimator="adaptive_ahc_robust")
    if backend in {"vbx_auto", "vbx_oracle_k"}:
        if not len(embeddings):
            return np.empty(0, dtype=int)
        infer, model = plda
        oracle = backend == "vbx_oracle_k"
        seed = (oracle_seed if oracle_seed is not None else cluster_embeddings(embeddings, n_speakers=k)) if oracle else (
            cluster_embeddings(embeddings, threshold=.65, count_estimator="adaptive_ahc_robust"))
        result = infer(model.transform(embeddings), model.phi, seed, timestamps=np.mean(windows, axis=1),
                       step_seconds=.75, **(vbx_options or DEFAULT_VBX))
        return keep_active_states(result) if oracle else result.labels
    return cluster_embeddings(embeddings, threshold=.65 if backend == "fixed_ahc" else threshold)


def score_timeline(record, reference, spans, labels, *, jer=True):
    rid = record["id"]
    # Match the legacy RTTM quantization and skip zero-length speech cells.
    keep = [i for i,(a,b) in enumerate(spans) if round(b-a,3)>0]
    rttm = segments_to_rttm([spans[i] for i in keep], [labels[i] for i in keep], rid)
    hyp = []
    for line in rttm.splitlines():
        fields = line.split()
        start, length = float(fields[3]), float(fields[4])
        if length > 0:
            hyp.append((start, start+length, fields[7]))
    region = record.get("uem")
    metrics = evaluate_annotations({rid: reference}, {rid: hyp}, collar=.25, skip_overlap=False,
                                   durations={rid:record["duration"]},
                                   uem_data=None if region is None else {rid: region})[rid]
    if jer and reference:
        anns = _evaluation_inputs(rid, reference, hyp, record["duration"], region)
        metrics["JER"] = 100 * JaccardErrorRate(collar=.25, skip_overlap=False)(*anns[:2], uem=anns[2])
    return metrics, rttm


def compare_record(record, reference, windows, embeddings, backends, threshold, plda=None,
                   vbx_options=None, *, embeddings_seconds=0., save_rttm=None, audit_stages=False,
                   compute_jer=True, vbx_v2_options=None, posterior=None, hybrid=None,hybrid_decisions=None,
                   consensus=None, cocam=None, merge_history=None, cacr=None, refinement_history=None):
    if "uem" in record:
        record = dict(record, uem=[(a,min(b,record["duration"])) for a,b in record["uem"]
                                  if a < record["duration"]])
    needs_k = any(mode in (*ORACLE_AHC, "vbx_oracle_k") for mode in backends)
    vad_seconds = None
    if record.get("vad_probabilities"):
        if sha256(record["vad_probabilities"]) != record["vad_probabilities_sha256"]:
            raise ValueError(f"{record['id']}: VAD timing provenance mismatch")
        with np.load(record["vad_probabilities"], allow_pickle=False) as data:
            if "seconds" in data:
                vad_seconds = float(data["seconds"])
    k = reference_count(record, reference) if needs_k else None
    feasible = k is not None and (1 <= k <= len(windows) or (k == 0 and not len(windows)))
    seed = None
    seed_seconds = 0.
    if feasible:
        start = time.perf_counter()
        seed = cluster_embeddings(embeddings, n_speakers=k) if k else np.empty(0, dtype=int)
        seed_seconds = time.perf_counter() - start
    results, details = [], []
    scored_timelines = {}

    def score_stage(spans, labels, jer):
        key = (tuple(spans), tuple(labels))
        if key not in scored_timelines or (jer and "JER" not in scored_timelines[key][0] and reference):
            scored_timelines[key] = score_timeline(record, reference, spans, labels, jer=jer)
        return scored_timelines[key]

    merge_evidence = None
    refinement_evidence = None
    for backend in backends:
        uses_k = backend in (*ORACLE_AHC, "vbx_oracle_k")
        base = dict(key=record["key"], recording=record["id"], dataset=record["dataset"],
                    split=record["split"], source_group=record["group"], mode=backend,
                    threshold=.65 if backend == "fixed_ahc" else threshold if backend == "validation_tuned_ahc" else None,
                    oracle_k=k if uses_k else None, n_windows=len(windows))
        if uses_k and not feasible:
            results.append(dict(base, status="infeasible"))
            continue
        start = time.perf_counter()
        mode = ("raw" if backend in ("oracle_raw", "oracle_assignment") else "constrained"
                if backend in ("oracle_constrained", "vbx_oracle_k") else "current")
        if backend == "hybrid_ahc_vbx" or (consensus is not None and backend in consensus):
            runtime=hybrid if backend=="hybrid_ahc_vbx" else consensus[backend]
            labels,mode,trace=runtime.run(windows,embeddings,record["duration"])
            if hybrid_decisions is not None:
                hybrid_decisions.append(dict(base,**trace))
        elif backend == "vbx_v2":
            from diarize.vbx_v2 import VBxTrack
            infer,model=plda
            labels,trace=VBxTrack(windows,embeddings,model,infer,threshold).run(vbx_v2_options)
            mode = "raw" if vbx_v2_options.postprocess=="posterior" else vbx_v2_options.postprocess
            if posterior is not None:
                posterior.append(dict(base,**trace))
        else:
            labels = (assign_reference(windows, reference) if backend == "oracle_assignment" else
                      infer_backend(backend, windows, embeddings, threshold, k, plda, vbx_options, seed))
        stages = timeline_stages(windows, labels, mode)
        elapsed = time.perf_counter() - start + (seed_seconds if uses_k else 0.)
        counts = {f"K_{stage}": label_count(spans, ids) for stage, (spans, ids) in stages.items()}
        spans, ids = stages["final"]
        metrics, rttm = score_stage(spans, ids, compute_jer)
        if save_rttm is not None:
            target = save_rttm/backend/(record["key"] + ".rttm")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(rttm + ("\n" if rttm else ""), encoding="utf-8")
        results.append(dict(base, status="ok", K_input=len(set(labels)), **counts, audio_seconds=record["duration"],
                            embedding_seconds=embeddings_seconds, backend_seconds=elapsed, vad_seconds=vad_seconds,
                            RTF=None if vad_seconds is None else (elapsed+embeddings_seconds+vad_seconds)/record["duration"],
                            backend_RTF=elapsed/record["duration"],
                            cached_frontend_RTF=(elapsed+embeddings_seconds)/record["duration"], **metrics))
        if cacr is not None and not uses_k:
            begin = time.perf_counter()
            if refinement_evidence is None:
                refinement_evidence = cacr.evidence(windows, embeddings, record["duration"])
            revised_spans, revised_ids, events = cacr.policy.run(spans, ids, refinement_evidence)
            refined_elapsed = elapsed + time.perf_counter() - begin
            revised_metrics, revised_rttm = score_stage(list(map(tuple,revised_spans)), revised_ids, compute_jer)
            name = backend + "_cacr"
            row = dict(results[-1], **revised_metrics)
            row.update(mode=name,K_final=label_count(revised_spans,revised_ids),backend_seconds=refined_elapsed,
                       backend_RTF=refined_elapsed/record["duration"],
                       cached_frontend_RTF=(refined_elapsed+embeddings_seconds)/record["duration"],
                       RTF=None if vad_seconds is None else
                       (refined_elapsed+embeddings_seconds+vad_seconds)/record["duration"])
            results.append(row)
            if refinement_history is not None:
                refinement_history.append(dict(base,original_labels=list(map(int,ids)),
                    refined_labels=list(map(int,revised_ids)),original_spans=spans,
                    refined_spans=revised_spans.tolist(),K_before=counts["K_final"],K_after=row["K_final"],
                    events=events))
            if save_rttm is not None:
                target=save_rttm/name/(record["key"]+".rttm")
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_text(revised_rttm + ("\n" if revised_rttm else ""),encoding="utf-8")
        if cocam is not None and not uses_k:
            merge_start = time.perf_counter()
            if merge_evidence is None:
                merge_evidence = cocam.evidence(windows, embeddings, record["duration"])
            revised, decisions = cocam.policy.run(spans, ids, merge_evidence)
            merge_elapsed = elapsed + time.perf_counter() - merge_start
            merged, merge_rttm = score_stage(spans, revised, compute_jer)
            name = backend + "_cocam"
            row = dict(results[-1], **merged)
            row.update(mode=name, K_final=label_count(spans, revised), backend_seconds=merge_elapsed,
                       backend_RTF=merge_elapsed/record["duration"],
                       cached_frontend_RTF=(merge_elapsed+embeddings_seconds)/record["duration"],
                       RTF=None if vad_seconds is None else
                       (merge_elapsed+embeddings_seconds+vad_seconds)/record["duration"])
            results.append(row)
            if merge_history is not None:
                merge_history.append(dict(base, K_before=counts["K_final"], K_after=row["K_final"], events=decisions))
            if save_rttm is not None:
                target = save_rttm/name/(record["key"] + ".rttm")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(merge_rttm + ("\n" if merge_rttm else ""), encoding="utf-8")
        if audit_stages and backend in (*ORACLE_AHC, "oracle_assignment", "vbx_oracle_k"):
            for stage, (spans, ids) in stages.items():
                values, _ = score_stage(spans, ids, stage == "final" and compute_jer)
                details.append(dict(base, stage=stage, K_input=len(set(labels)), K=counts[f"K_{stage}"], **values))
    return results, details


def summarize_backend(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row.get("model",""), row["mode"], row["dataset"]].append(row)
    out = []
    for (model, mode, dataset), values in sorted(groups.items()):
        scored = [row for row in values if row["status"] == "ok"]
        jer = [row["JER"] for row in scored if row.get("JER") is not None]
        rtf = [row["RTF"] for row in scored if row.get("RTF") is not None]
        summary = (dict(**aggregate_results(scored), JER=mean(jer) if jer else None,
                        mean_K_input=mean(row["K_input"] for row in scored),
                        mean_K_final=mean(row["K_final"] for row in scored),
                        backend_RTF=sum(row["backend_seconds"] for row in scored)/sum(row["audio_seconds"] for row in scored),
                        RTF=mean(rtf) if rtf else None, n_measured_RTF=len(rtf))
                   if scored else {})
        out.append(dict(model=model, mode=mode, dataset=dataset, requested=len(values),
                        infeasible=len(values)-len(scored), **summary))
    return out

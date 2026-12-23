"""Reference-blind hybrid ECAPA backend."""
from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score,silhouette_score

from diarize.cluster import cluster_embeddings
from diarize.pipeline import partition_overlapping_windows
from diarize.vbx_v2 import VBxTrack


@dataclass
class Candidates:
    ahc: np.ndarray
    vbx: np.ndarray
    vbx_raw: np.ndarray
    refined: np.ndarray
    features: dict
    trace: dict
    posterior: np.ndarray | None = None


def _distribution(values,prefix):
    values=np.asarray(values,dtype=float)
    if not len(values):
        return {f"{prefix}_{name}":0. for name in ("mean","std","p10","p50","p90")}
    quantiles=np.quantile(values,[.10,.50,.90])
    return {f"{prefix}_{name}":float(value) for name,value in
            zip(("mean","std","p10","p50","p90"),(values.mean(),values.std(),*quantiles),strict=True)}


def _runs(cells,labels):
    if not len(cells):
        return np.empty(0)
    breaks=np.r_[True,(labels[1:]!=labels[:-1])|(cells[1:,0]-cells[:-1,1]>1e-5)]
    return np.add.reduceat(np.maximum(0.,cells[:,1]-cells[:,0]),np.flatnonzero(breaks))


def _partition(x,cells,labels,prefix):
    unique,inverse,counts=np.unique(labels,return_inverse=True,return_counts=True)
    secs=np.maximum(0.,cells[:,1]-cells[:,0])
    duration=np.bincount(inverse,weights=secs,minlength=len(unique))
    sample=np.linspace(0,len(x)-1,min(128,len(x)),dtype=int)
    selected=labels[sample]
    distinct=len(np.unique(selected))
    silhouette=float(silhouette_score(x[sample],selected,metric="cosine")) if 1<distinct<len(sample) else 0.
    runs=_runs(cells,labels)
    return {f"{prefix}_k":float(len(unique)),f"{prefix}_silhouette":silhouette,
            f"{prefix}_switches_per_speech_second":(len(runs)-1)/max(float(secs.sum()),.01) if len(runs) else 0.,
            f"{prefix}_short_cluster_fraction":float(np.mean(duration<1.5)) if len(duration) else 0.,
            **_distribution(counts,prefix+"_cluster_windows"),
            **_distribution(duration,prefix+"_cluster_seconds"),**_distribution(runs,prefix+"_run_seconds")}


def refine(ahc,vbx,gamma,states,threshold=.85):
    """Relabel high-posterior windows only when the two partitions share an aligned state."""
    aligned=ahc.copy()
    if not len(ahc) or not len(states):
        return aligned
    ks,ri=np.unique(ahc,return_inverse=True)
    count=np.asarray([[np.sum((vbx==state)&(ri==i)) for state in states] for i in range(len(ks))])
    left,right=linear_sum_assignment(-count)
    confidence=gamma.max(axis=1)
    for i,j in zip(left,right,strict=True):
        if count[i,j]==0:
            continue
        mask=(vbx==states[j])&(confidence>=threshold)
        proposal=aligned.copy()
        proposal[mask]=ks[i]
        if len(set(proposal))==len(ks):
            aligned=proposal
    return aligned


def features_from_candidates(windows,x,ahc,vbx,trace,duration):
    cells=np.asarray(partition_overlapping_windows(list(map(tuple,windows)))).reshape(-1,2)
    regions=_runs(cells,np.zeros(len(cells),dtype=int))
    selected=np.linspace(0,len(x)-1,min(128,len(x)),dtype=int)
    left,right=np.triu_indices(len(selected),k=1)
    cosine=np.einsum("ij,ij->i",x[selected[left]],x[selected[right]])
    counts=[len(set(cluster_embeddings(x,threshold=t))) for t in (.60,.70)]
    k=len(set(ahc))
    elbo=trace["ELBO"]
    denom=max(1,len(x)*trace.get("plda_dimension",1))
    return dict(audio_seconds=float(duration),speech_seconds=float(regions.sum()),vad_regions=float(len(regions)),
                **_distribution(regions,"vad_region_seconds"),**_distribution(cosine,"cosine"),
                **_partition(x,cells,ahc,"ahc"),**_partition(x,cells,vbx,"vbx"),
                ahc_k_low=float(counts[0]),ahc_k_high=float(counts[1]),
                ahc_k_instability=float(abs(counts[0]-k)+abs(counts[1]-k)),
                vbx_initial_k=float(trace["K_seed"]),vbx_states_dropped=float(
                    sum(bool(s) for s in trace["drop_reason"])),
                posterior_entropy=trace["posterior_entropy"],
                elbo_normalized=elbo[-1]/denom if elbo else 0.,
                elbo_gain_normalized=(elbo[-1]-elbo[0])/denom if elbo else 0.,
                ar_agreement=float(adjusted_rand_score(ahc,vbx)) if len(ahc) else 1.,
                **_distribution(np.asarray(trace["occupancy"])/max(len(x),1),"posterior_occupancy"))


def candidates(windows,x,duration,infer,plda,options,tuned_threshold=.65):
    start=time.perf_counter()
    if not len(x):
        x=np.empty((0,len(plda.center)),dtype=np.float32)
    ahc=cluster_embeddings(x,threshold=.65)
    ahc_seconds=time.perf_counter()-start
    track=VBxTrack(windows,x,plda,infer,tuned_threshold)
    vbx,trace,gamma,states,vbx_raw=track.run(options,return_posterior=True)
    trace["plda_dimension"]=len(plda.phi)
    refined=refine(ahc,vbx,gamma,states)
    fields=features_from_candidates(windows,x,ahc,vbx,trace,duration)
    trace.update(ahc_seconds=ahc_seconds,total_seconds=time.perf_counter()-start)
    return Candidates(ahc,vbx,vbx_raw,refined,fields,trace,gamma)


def heuristic(f):
    return (f["vbx_silhouette"]-f["ahc_silhouette"] + .25*f["ar_agreement"]
            -.15*f["posterior_entropy"] -.10*abs(f["vbx_k"]-f["ahc_k"])
            -.10*f["vbx_short_cluster_fraction"]+.04*f["ahc_k_instability"])


def confidence(method,bundle,features):
    if method in ("heuristic","gated_refinement"):
        return heuristic(features)
    x=np.asarray([[features[k] for k in bundle["features"]]],dtype=float)
    model=bundle["models"][method]
    if method=="regression":
        return float(model.predict(x)[0])
    return float(model.predict_proba(x)[0,list(model.classes_).index(1)])


def select(bundle,features,method):
    if method not in bundle["thresholds"]:
        raise ValueError(f"Unknown hybrid policy {method}")
    score=confidence(method,bundle,features)
    threshold=bundle["thresholds"][method]
    switch=threshold is not None and score>=threshold
    backend=("gated_refinement" if method=="gated_refinement" else "vbx_v2") if switch else "fixed_ahc"
    return backend,dict(confidence=score,threshold=threshold,decision=backend,policy=method,
                        reason="passed_validation_gate" if switch else "below_validation_gate"
                        if threshold is not None else "validation_disabled_switch",features=features)

"""Bounded co-association consensus and a reference-blind three-backend selector."""
import numpy as np
from sklearn.cluster import AgglomerativeClustering,KMeans
from sklearn.metrics import adjusted_rand_score

from diarize.hybrid_ahc_vbx import _partition, candidates
from diarize.pipeline import partition_overlapping_windows

MAX_ANCHORS = 192
MAX_EXPERT_STATES = 16


def agreement_vectors(labels, weights, *, posterior=None, embeddings=None, cosine_weight=0.):
    """Represent equality kernels and posterior dot products without a time-square matrix."""
    partitions = tuple(np.asarray(z) for z in labels)
    weights = np.asarray(weights,dtype=float)
    if (len(partitions)!=len(weights) or not np.isfinite(weights).all() or (weights<0).any()
            or weights.sum()==0 or not 0<=cosine_weight<1):
        raise ValueError("Invalid consensus weights")
    weights = weights/weights.sum()
    blocks = []
    for i,(z,w) in enumerate(zip(partitions,weights,strict=True)):
        if i==1 and posterior is not None:
            representation = np.asarray(posterior,dtype=float)
            if representation.ndim!=2 or len(representation)!=len(z) or representation.shape[1]>MAX_EXPERT_STATES:
                raise ValueError("Invalid VBx posterior shape")
        else:
            states,codes = np.unique(z,return_inverse=True)
            if len(states)>MAX_EXPERT_STATES:
                raise ValueError("Unsupported expert state count")
            representation = np.eye(len(states))[codes]
        blocks.append(representation*np.sqrt(w*(1-cosine_weight)))
    if cosine_weight:
        x=np.asarray(embeddings,dtype=float)
        x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
        blocks.extend((x*np.sqrt(cosine_weight/2),np.full((len(x),1),np.sqrt(cosine_weight/2))))
    return np.concatenate(blocks,axis=1)


def consensus_labels(labels, weights, *, posterior=None, embeddings=None, cosine_weight=0.,
                     method="ahc", cutoff=.55):
    n = len(labels[0])
    if n < 2:
        return np.zeros(n,dtype=int)
    x=agreement_vectors(labels,weights,posterior=posterior,embeddings=embeddings,cosine_weight=cosine_weight)
    # shortcut: uniformly spaced anchors approximate the full hierarchy above MAX_ANCHORS windows.
    anchors=np.linspace(0,n-1,min(n,MAX_ANCHORS),dtype=int)
    gram=np.clip(x[anchors]@x[anchors].T,0,1)
    if method=="ahc":
        distance=1-gram
        np.fill_diagonal(distance,0.)
        y=AgglomerativeClustering(metric="precomputed",linkage="average",n_clusters=None,
                                 distance_threshold=cutoff).fit_predict(distance)
        if len(set(y))>10:
            y=AgglomerativeClustering(metric="precomputed",linkage="average",n_clusters=10).fit_predict(distance)
    elif method=="spectral":
        w=np.asarray(weights)
        counts=np.array([len(np.unique(z)) for z in labels])
        order=np.argsort(counts)
        k=int(np.clip(counts[order[np.searchsorted(np.cumsum(w[order]),w.sum()/2)]],1,len(anchors)))
        if k==1:
            return np.zeros(n,dtype=int)
        np.fill_diagonal(gram,1.)
        scale=np.sqrt(np.maximum(gram.sum(axis=1),1e-12))
        _, vectors=np.linalg.eigh(gram/scale[:,None]/scale[None,:])
        coordinates=vectors[:,-k:]
        coordinates=coordinates/np.maximum(np.linalg.norm(coordinates,axis=1,keepdims=True),1e-12)
        y=KMeans(n_clusters=k,n_init=5,random_state=42).fit_predict(coordinates)
    else:
        raise ValueError(f"Unknown consensus method {method}")
    if n==len(anchors):
        return y
    states=np.unique(y)
    prototypes=np.stack([x[anchors[y==s]].mean(axis=0) for s in states])
    result=np.concatenate([states[(x[i:i+512]@prototypes.T).argmax(axis=1)] for i in range(0,n,512)])
    result[anchors]=y
    return result


def expert_candidates(w,x,seconds,infer,plda,options,threshold,nme=None):
    from experiments.ecapa_backend import infer_backend

    pair=candidates(w,x,seconds,infer,plda,options,threshold)
    if nme is None:
        nme=infer_backend("nme_sc",w,x,.65)
    labels=(pair.ahc,pair.vbx,nme)
    cells=np.asarray(partition_overlapping_windows(list(map(tuple,w)))).reshape(-1,2)
    extra=_partition(x,cells,nme,"nme")
    if len(w):
        extra.update(nme_ahc_ari=adjusted_rand_score(pair.ahc,nme),nme_vbx_ari=adjusted_rand_score(pair.vbx,nme))
    else:
        extra.update(nme_ahc_ari=1.,nme_vbx_ari=1.)
    return labels,pair.posterior,{**pair.features,**extra}


def safe_choice(gains, margin, *, ordered=None):
    """Invalid or insufficient gain abstains to the fixed baseline."""
    values=np.asarray(gains,dtype=float)
    if values.shape!=(2,) or margin is None or not np.isfinite(margin) or not np.isfinite(values).all():
        return 0
    i=int(values.argmax()) if ordered is None else int(ordered)
    return i+1 if values[i]>0 and values[i]>=margin else 0

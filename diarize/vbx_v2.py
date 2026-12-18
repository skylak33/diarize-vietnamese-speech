"""Opt-in VBx initialization, state selection and diagnostics."""
from dataclasses import dataclass
import time

import numpy as np

from diarize.cluster import cluster_embeddings

INITIALIZATIONS = ("robust", "fixed", "tuned", "nme", "plda", "multi")
STRATEGIES = ("estimated", "fixed_k", "overseed", "nme_k", "plda_k")
SELECTORS = ("elbo", "penalty", "stability")
POSTPROCESS = ("current", "raw", "constrained", "posterior")


@dataclass(frozen=True)
class VBxOptions:
    initialization: str = "fixed"
    strategy: str = "estimated"
    selector: str = "penalty"
    k: int = 3
    loop_p: float = .9
    fa: float = 1.
    fb: float = 1.
    smoothing: float = 7.
    max_iters: int = 10
    min_occupancy: float = 0.
    gap_policy: str = "constant"
    postprocess: str = "current"

    def __post_init__(self):
        if (self.initialization not in INITIALIZATIONS or self.strategy not in STRATEGIES
                or self.selector not in SELECTORS or self.postprocess not in POSTPROCESS
                or self.gap_policy not in ("constant","elapsed")
                or not np.isfinite([self.loop_p,self.fa,self.fb,self.smoothing,self.min_occupancy]).all()
                or not 0<=self.loop_p<=1 or min(self.fa,self.fb)<=0
                or min(self.smoothing,self.min_occupancy)<0
                or not isinstance(self.k,int) or self.k<1
                or not isinstance(self.max_iters,int) or self.max_iters<1):
            raise ValueError("Invalid VBx-v2 settings")


class VBxTrack:
    def __init__(self, windows, embeddings, plda, infer, tuned_threshold=.65):
        start=time.perf_counter()
        self.windows=np.asarray(windows).reshape(-1,2)
        self.embeddings=embeddings
        self.times=self.windows.mean(axis=1)
        if len(self.times)!=len(embeddings) or np.any(np.diff(self.times)<=0):
            raise ValueError("VBx windows must align with embeddings and have increasing times")
        self.plda=plda
        self.infer=infer
        self.features=plda.transform(embeddings)
        self.feature_seconds=time.perf_counter()-start
        self.threshold=tuned_threshold
        self.seeds={}
        self.fits={}

    def seed(self,name,k=None):
        key=(name,k)
        if key not in self.seeds:
            start=time.perf_counter()
            x=self.embeddings
            if not len(x):
                labels=np.empty(0,dtype=int)
            elif k is not None:
                labels=cluster_embeddings(x,n_speakers=min(k,len(x)))
            elif name=="robust":
                labels=cluster_embeddings(x,threshold=.65,count_estimator="adaptive_ahc_robust")
            elif name=="nme":
                from experiments.ecapa_backend import infer_backend
                labels=infer_backend("nme_sc",self.windows,x,.65)
            elif name=="plda":
                from research.vbx_research.benchmark import CONFIG,plda_ahc
                labels=plda_ahc(x,self.plda,CONFIG)
            else:
                labels=cluster_embeddings(x,threshold=self.threshold if name=="tuned" else .65)
            self.seeds[key]=labels,time.perf_counter()-start
        return self.seeds[key]

    def candidate(self,name,options):
        from research.large_scale_plda.initialization import Arm
        extra_seconds=0.
        k=None
        if options.strategy in ("fixed_k","overseed"):
            k=options.k
        elif options.strategy in ("nme_k","plda_k"):
            estimated,extra_seconds=self.seed(options.strategy.removesuffix("_k"))
            k=max(1,len(np.unique(estimated)))
        labels,seed_seconds=self.seed(name,k)
        key=(labels.tobytes(),options.loop_p,options.fa,options.fb,options.smoothing,options.max_iters,
             options.gap_policy)
        if key not in self.fits:
            start=time.perf_counter()
            result=self.infer(self.features,self.plda.phi,labels,timestamps=self.times,step_seconds=.75,
                             loop_p=options.loop_p,fa=options.fa,fb=options.fb,smoothing=options.smoothing,
                             max_iters=options.max_iters,gap_policy=options.gap_policy)
            self.fits[key]=result,time.perf_counter()-start
        result,runtime=self.fits[key]
        occupancy=result.posterior.sum(axis=0)
        cut=max(options.min_occupancy,2. if options.strategy=="overseed" else 0.)
        keep=occupancy>=cut
        if len(keep):
            keep[occupancy.argmax()]=True
        gamma=result.posterior[:,keep]
        states=result.state_ids[keep]
        mass=gamma.sum(axis=1,keepdims=True)
        gamma=np.divide(gamma,mass,out=np.full_like(gamma,1/max(1,len(states))),where=mass>0)
        final=states[gamma.argmax(axis=1)] if len(states) else labels
        active=set(final)
        diagnostics=dict(seed=name,K_seed=len(np.unique(labels)),K_after_prune=len(states),
                         K_hard=len(active),ELBO=list(result.objective),
                         state_ids=result.state_ids.tolist(),priors=result.prior.tolist(),
                         occupancy=occupancy.tolist(),drop_reason=[
                             ("low_occupancy" if not retain else "no_argmax_frames" if state not in active else "")
                             for state,retain in zip(result.state_ids,keep,strict=True)])
        objective=result.objective[-1] if result.objective else None
        return Arm(final,seed_seconds+runtime+extra_seconds,len(np.unique(labels)),name,objective),diagnostics,gamma,states

    def run(self,options,*,return_posterior=False):
        from research.large_scale_plda.initialization import canonical,select_blind
        start=time.perf_counter()
        names=INITIALIZATIONS[:-1] if options.initialization=="multi" else (options.initialization,)
        candidates={}
        for name in names:
            result=self.candidate(name,options)
            seed,_=self.seed(name)
            signature=canonical(seed) if options.strategy=="estimated" else options.strategy
            candidates.setdefault(signature,result)
        fits=list(candidates.values())
        winner=select_blind([a for a,*_ in fits],options.selector)
        _,details,gamma,states=next(item for item in fits if item[0] is winner)
        labels=winner.labels
        if options.postprocess=="posterior" and len(labels)>2:
            gamma=posterior_filter(gamma,self.times)
            labels=states[gamma.argmax(axis=1)]
        entropy=-np.sum(gamma*np.log(np.maximum(gamma,1e-300)),axis=1)
        trace=dict(details,posterior_entropy=float(entropy.mean()) if len(entropy) else 0.,
                           K_decoded=len(np.unique(labels)),candidates=[d for _,d,_,_ in fits],
                           backend_seconds=sum(a.seconds for a,*_ in fits)+self.feature_seconds+
                           max(0.,time.perf_counter()-start-sum(a.seconds for a,*_ in fits)))
        return (labels,trace,gamma,states,winner.labels) if return_posterior else (labels,trace)


def posterior_filter(gamma,times):
    """Mix adjacent posteriors when their window centers are within one hop."""
    weight=(np.diff(times)<=.75+1e-6)[:,None]*.25
    pooled=gamma.copy()
    pooled[:-1]+=weight*gamma[1:]
    pooled[1:]+=weight*gamma[:-1]
    return pooled/pooled.sum(axis=1,keepdims=True)

"""Inference for frozen multi-backend selectors and co-association models."""
import numpy as np

from diarize.consensus import consensus_labels, safe_choice


MODES = ("fixed_ahc", "frozen", "nme_sc")
SELECTORS=("multi","catboost","ranking","confidence","individual")


def ranking_features(x):
    return np.column_stack((np.repeat(x,2,axis=0),np.tile(np.eye(2),(len(x),1))))


def prediction(bundle,model,method,x):
    if method=="confidence":
        jobs=np.stack([tree.predict(x) for tree in bundle["multi"].estimators_])
        return np.quantile(jobs,.20,axis=0),None
    if method=="ranking":
        ranks=bundle[method].predict(ranking_features(x)).reshape(-1,2)
        return bundle["multi"].predict(x),ranks.argmax(axis=1)
    if method=="individual":
        return bundle["individual"][model].predict(x),None
    return bundle[method].predict(x),None


def fuse(config,labels,posterior,embeddings,gains):
    cfg=config.copy()
    weights=cfg.pop("weights")
    if isinstance(weights,str):
        z=np.clip(np.r_[0.,gains]/8.,-3,3)
        weights=np.exp(z-z.max())
    use_posterior=cfg.pop("posterior",False)
    return consensus_labels(labels,weights,posterior=posterior if use_posterior else None,
                            embeddings=embeddings,**cfg)


def route(bundle,name,method,labels,posterior,features,x):
    design=np.array([[features[key] for key in bundle["fields"]]])
    if method in SELECTORS:
        scores,rank=prediction(bundle,name,method,design)
        i=safe_choice(scores[0],bundle["selectors"][method],ordered=None if rank is None else rank[0])
        return labels[i],MODES[i],dict(predicted_gain=dict(zip(MODES[1:],scores[0].tolist(),strict=True)),
                                      margin=bundle["selectors"][method])
    scores=bundle["multi"].predict(design)[0] if bundle["consensus"][method]["weights"]=="dynamic" else [0.,0.]
    return fuse(bundle["consensus"][method],labels,posterior,x,scores),method,dict(config=bundle["consensus"][method])

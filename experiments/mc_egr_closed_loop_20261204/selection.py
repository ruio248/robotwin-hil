"""Deterministic tie-breaking and per-decision uniform rank sampling."""
import numpy as np

def select(scores, mode, seed, decision):
    scores=np.asarray(scores)
    if scores.shape!=(32,) or not np.isfinite(scores).all():
        raise ValueError('Expected 32 finite raw Q values')
    order=np.argsort(-scores,kind='stable')
    rng=np.random.default_rng([20261203,int(seed),int(decision)])
    if mode=='random':
        choice=int(rng.integers(32))
    elif mode=='max':
        choice=int(order[0])
    elif mode=='min':
        choice=int(np.argmin(scores))
    elif mode in ('top4','top8'):
        k={'top4':4,'top8':8}[mode]
        choice=int(order[rng.integers(k)])
    else:
        raise ValueError(mode)
    return choice,int(np.flatnonzero(order==choice)[0])+1

def check():
    scores=np.arange(32, dtype=float)
    assert select(scores,'max',0,0)==(31,1) and select(scores,'min',0,0)==(0,32)
    assert select(np.ones(32),'max',1,0)==(0,1) and select(np.ones(32),'min',1,0)==(0,1)
    results={}
    for mode,k in [('top4',4),('top8',8),('random',32)]:
        values=[select(scores,mode,790000+i//64,i%64)[1] for i in range(16384)]
        counts=np.bincount(values,minlength=k+1)[1:]
        assert len(counts)==k and max(abs(counts-16384/k))<6*np.sqrt(16384/k*(1-1/k))
        results[mode]=counts.tolist()
    return results

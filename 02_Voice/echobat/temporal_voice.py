"""Time-ordered cepstral features for push-to-talk commands."""
import numpy as np
from scipy.special import softmax
from pathlib import Path
from functools import lru_cache
from .dynamic_voice import analyze,delta

def extract(x):
    pooled,why,c=analyze(x)
    # Soft bins, centered at 1/12 ... 11/12, avoid sensitivity to hard boundaries.
    u=(np.arange(c.shape[1])+.5)/c.shape[1]
    w=np.maximum(0,1-abs(6*u[:,None]-(.5+np.arange(6))))
    w=w/np.maximum(w.sum(0),1e-6)
    d=delta(c)
    thirds=np.array_split(c,3,axis=1)
    std=np.concatenate([v.std(1) if v.size else np.zeros(13) for v in thirds])
    v=np.r_[pooled,(c@w).T.ravel(),(d@w).T.ravel(),std,np.log1p(c.shape[1])]
    return v.astype('f'),why,c

@lru_cache(maxsize=1)
def temporal_model():
    with np.load(Path(__file__).resolve().parents[1]/'models/temporal.npz',allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def scores(x,m):
    x=np.clip((x-m['mean'])/m['std'],-5,5)
    parts=[]
    for i in range(int(m['count'])):
        z=x
        for j in range(3):
            z=z@m[f'w{i}_{j}']+m[f'b{i}_{j}']
            if j<2:z=np.maximum(0,z)
        parts.append(softmax(z,axis=-1))
    return np.mean(parts,axis=0)

def classify(x,m):
    if len(x)<2400:return 'short',0.,(),'Hold O longer',None
    if not np.isfinite(x).all():return 'quiet',0.,(),'Invalid input',None
    v,reason,c=extract(x)
    if reason:return 'unknown',0.,(),reason,c
    p=scores(v,m)
    i=int(np.argmax(p[:4]))
    if p[4]>=m['cut']:reason='Unknown sound'
    elif p[i]-np.partition(p[:4],-2)[-2]<m['margin']:reason='Uncertain word'
    return 'unknown' if reason else str(m['labels'][i]),float(p[i]),tuple(map(float,p[:4])),reason,c


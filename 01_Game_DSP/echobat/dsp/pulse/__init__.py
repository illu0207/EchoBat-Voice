"""Pulse v4. One ranking pass for independent beams, without room metadata."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import hashlib
import pickle
import numpy as np
from scipy import fft
from ..unified import direct_fit
from .frontend import frontend
from .phase import features
from .rank import stack, pick
from .weights import SHA256
from . import native,batch,group_rank

@dataclass(frozen=True)
class Verdict:
    lag: int | None
    support: float = 0.
    risk: float = 1.
    candidates: tuple = ()

@lru_cache(maxsize=1)
def models():
    out=[]
    for name in ('onset.bin','weak.bin','model.bin','risk.bin'):
        buf=Path(__file__).with_name(name).read_bytes()
        if hashlib.sha256(buf).hexdigest()!=SHA256[name]:
            raise ValueError('Pulse weight checksum mismatch: '+name)
        out.append(pickle.loads(buf))
    return tuple(out)

def _common(t,n,profile):
    freq=fft.rfftfreq(n,1/t.fs)
    tx=fft.rfft(t.samples,n)
    return tx,abs(tx)**2,freq,profile.at(freq),t.energy


def beam_votes(samples,t,pre,cap,profile,rms):
    # Reuse only the known probe and background spectrum across directions.
    # Received signals, direct fits and candidate rankings remain independent.
    common=_common(t,samples.shape[1],profile)
    if native.library() is not None and len(samples)>=4:
        return rank_batch(batch.groups(samples,t,pre,cap,common,rms))
    return rank_batch([extract(y,t,pre,cap,profile,rms,common) for y in samples])


def extract(y,t,pre,cap,profile,rms,common=None):
    if t.fs!=48000 or pre<0 or cap<1 or len(y)<pre+cap+len(t.samples):
        raise ValueError('Pulse requires a complete synchronized mono 48 kHz window')
    if cap<78 or t.energy<=1e-18:return None
    if common is None:common=_common(t,len(y),profile)
    shared=(*common,fft.rfft(y))
    residual=direct_fit(y,t.samples,pre,t.fs,rms)
    f=frontend(y,t,pre,cap,profile,rms,residual,shared)
    if f is None:return None
    u=features(y,t,pre,cap,profile,rms,residual,shared)
    if u is None:return None
    quant=np.rint(np.clip(f[1],-7,7)*18).astype('i1')
    return (f[0].astype(np.int16),quant),u

def rank_batch(items):
    out=[Verdict(None)]*len(items)
    valid=[i for i,item in enumerate(items) if item is not None]
    if not valid:return out
    onset,weak,phase,risk=models()
    X=np.vstack([items[i][0][1] for i in valid])
    Z=np.vstack([items[i][1][1] for i in valid])
    a,b,c=[native.predict(m,x).astype('f') for m,x in ((onset,X),(weak,X),(phase,Z))]
    same=len({(len(items[i][0][0]),len(items[i][1][0])) for i in valid})==1
    if len(valid)>=4 and same and native.library() is not None:
        groups=group_rank.stack_equal([items[i] for i in valid],a,b,c)
    else:
        j=h=0
        groups=[]
        for i in valid:
            f,u=items[i]
            n,m=len(f[0]),len(u[0])
            groups.append(stack(f,a[j:j+n],b[j:j+n],u,c[h:h+m]))
            j+=n
            h+=m
    probs=native.predict(risk,np.vstack([x for k,x in groups]))
    j=0
    for i,(k,x) in zip(valid,groups):
        p=probs[j:j+len(k)]
        j+=len(k)
        lag=pick((k,p),.20)
        candidates=tuple((int(v),float(r[0]),float(r[3])) for v,r in zip(k,p))
        if lag is not None:
            row=p[np.flatnonzero(k==lag)[0]]
            out[i]=Verdict(int(lag),float(row[0]),float(row[3]),candidates)
        else:
            out[i]=Verdict(None,candidates=candidates)
    return out

def infer(items):
    return [v.lag for v in rank_batch(items)]

def single(y,t,pre,cap,profile,rms):
    return infer([extract(y,t,pre,cap,profile,rms)])[0]


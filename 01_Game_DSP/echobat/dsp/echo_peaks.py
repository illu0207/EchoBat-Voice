"""Confidence-only wrapper. All lags and the old diagnostic scores come from v1."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..config import SPEED_OF_SOUND
from .channel import phase_delay
from .pursuit import separate
from . import echo_legacy as baseline
from .echo_legacy import MIN_SCORE, Diagnostics

REPEATS = 16
STABILITY_CM = 1.


@dataclass(frozen=True)
class Peak(baseline.Peak):
    previous: float
    contribution: float
    discrimination: float
    stability: float
    recovered: int
    repeats: int

    @property
    def support(self):
        return min(self.contribution,self.discrimination)


def reconstruction(y,atoms,alternatives):
    """Return partial R-squared vs removal and vs a rival, refitting all amplitudes."""
    def rss(matrix):
        weights=np.linalg.lstsq(matrix,y,rcond=1e-8)[0]
        residual=y-matrix@weights
        return float(residual@residual)

    full=rss(atoms)
    eps=np.finfo(float).eps*max(float(y@y),np.finfo(float).tiny)
    def support(reduced):
        return max(0.,1.-(full+eps)/(reduced+eps)) if reduced+eps>0 else 0.

    out=[]
    for j,rival in enumerate(alternatives,1):
        keep=np.delete(atoms,j,axis=1)
        contribution=support(rss(keep))
        if rival is None:
            discrimination=contribution
        else:
            discrimination=support(rss(np.column_stack((keep,rival))))
        out.append((contribution,discrimination))
    return out


def pair_matches(base,other,fs):
    """A new return may only confirm one original candidate with the same sign."""
    if not base or not other:
        return ()
    scale=100*SPEED_OF_SOUND/(2*fs)
    cm=np.abs(np.subtract.outer([p.lag for p in base],[p.lag for p in other]))*scale
    same=np.multiply.outer([p.gain for p in base],[p.gain for p in other])>0
    ok=same & (cm<=STABILITY_CM)
    i,j=linear_sum_assignment(np.where(ok,cm,(1+len(base))*STABILITY_CM))
    return tuple(int(a) for a,b in zip(i,j) if ok[a,b])


def repeat_counts(peaks,received,x,origin,start,stop,fs,rms):
    y=np.asarray(received,dtype='<f8')
    rng=np.random.default_rng(int.from_bytes(sha256(y.tobytes()).digest()[:16],'little'))
    counts=np.zeros(len(peaks),dtype=int)
    for _ in range(REPEATS):
        noisy=y+rng.normal(0,rms,y.shape)
        fits=separate(noisy,x,origin,start,stop,fs,np.hypot(rms,rms),include_ambiguous=True)
        for i in pair_matches(peaks,fits,fs):
            counts[i]+=1
    return counts


def analyze(received,pulse,origin,start,stop,fs,rms):
    """Rescore the exact v1 candidates without a source name, truth or echo count."""
    original=baseline.analyze(received,pulse,origin,start,stop,fs,rms)
    fits=original.peaks
    if not fits:
        return original
    x=np.asarray(pulse,dtype=float)
    y=np.asarray(received,dtype=float)[origin:]
    paths=[phase_delay(x,p.lag,len(y)) for p in fits]
    rivals=[phase_delay(x,p.rival_lag,len(y)) if p.rival_lag is not None else None for p in fits]
    design=np.column_stack([np.pad(x,(0,len(y)-len(x))),*paths])
    evidence=reconstruction(y,design,rivals)
    n=REPEATS if rms>0 else 0
    counts=repeat_counts(fits,received,x,origin,start,stop,fs,rms) if n else [0]*len(fits)
    rows=[]
    for p,(c,b),k in zip(fits,evidence,counts):
        stability=int(k)/n if n else 1.
        score=p.fit_quality*stability*min(c,b)
        rows.append(Peak(p.lag,p.gain,score,p.competitor,p.rival_lag,p.fit_quality,
                         p.confidence,c,b,stability,int(k),n))
    return Diagnostics(tuple(rows),original.sidelobe,original.correlation,original.start,original.stop)


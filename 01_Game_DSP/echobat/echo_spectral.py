"""Spectral consistency test for a fitted, calibrated echo train.

Use the full capture to estimate persistent interference, then test each
accepted path conditional on the others. No class, echo count or truth.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy import fft, ndimage
from scipy.special import ndtri
from .dsp import echo_joint


@dataclass(frozen=True)
class CheckedPeak(echo_joint.JointPeak):
    joint_score: float
    spectral_ratio: float | None


def _conditional(y, x, origin, peaks, rms):
    # Full-length DFT with guard samples retained. The same data are used
    # for estimation and checking, so this is a diagnostic, not a p-value.
    n=len(y)
    f=fft.rfftfreq(n)
    omega=-2j*np.pi*f
    lags=np.array([0.]+[p.lag for p in peaks])
    X=fft.rfft(x,n)
    A=X[:,None]*np.exp(omega[:,None]*(origin+lags))
    Y=fft.rfft(y)
    # Estimate the noise spectrum after removing the fitted paths.
    # Exclude Nyquist, whose phase is ambiguous for fractional delays.
    weights=np.full(len(f),2./n)
    weights[0]=1./n
    if n%2==0:
        weights[-1]=0.
    residual=Y-A@np.array([1.]+[p.gain for p in peaks])
    # Refit the direct gain too, even when it differs from unity.
    residual-=A[:,0]*((A[:,0].conj()*weights)@residual).real/max(float(weights@abs(X)**2),1e-30)
    power=abs(residual)**2/n
    span=2*int(np.ceil(np.log2(n)))+1
    smooth=ndimage.uniform_filter1d(power,size=span)
    # Shrink the local estimate toward the calibrated broadband variance.
    noise=(span*np.maximum(smooth,0.)+rms*rms)/(span+1)
    w=weights/np.maximum(noise,1e-30)
    # Adjacent paths can absorb a small delay error. Include their first
    # derivatives as nuisance directions so that such errors are not echoes.
    B=np.column_stack((A,omega[:,None]*A[:,1:]))
    gram=(B.conj().T@(w[:,None]*B)).real
    rhs=(B.conj().T@(w*Y)).real
    out=[]
    for i,p in enumerate(peaks,1):
        keep=np.delete(np.arange(len(rhs)),len(lags)+i-1)
        g=gram[np.ix_(keep,keep)]
        inv=np.linalg.pinv(g,hermitian=True,rcond=1e-12)
        if inv[i,i]<=0:
            out.append(1e12)
            continue
        z=float(inv[i]@rhs[keep])/np.sqrt(inv[i,i])
        out.append(float(z*np.sign(p.gain)))
    return np.array(out)


def verify(diagnostics,received,pulse,origin,rms):
    peaks=diagnostics.peaks
    active=[j for j,p in enumerate(peaks) if p.accepted]
    if not active or rms==0:
        return diagnostics
    y=np.asarray(received,float)
    x=np.asarray(pulse,float)
    # Same per-search nominal Gaussian penalty as the joint estimator.
    cells=2*(diagnostics.stop-diagnostics.start)+1
    critical=float(-ndtri(.01/(2*cells)))
    scores=[None]*len(peaks)
    while active:
        strength=_conditional(y,x,origin,[peaks[j] for j in active],rms)
        ratios=np.maximum(0.,strength)/critical
        # Remove one weak explanation at a time. Retest the rest so two
        # highly correlated hypotheses cannot veto one another in one pass.
        k=int(np.argmin(ratios))
        if ratios[k]>=1:
            for j,r in zip(active,ratios):
                scores[j]=float(r)
            break
        scores[active.pop(k)]=float(ratios[k])
    checked=[]
    for p,r in zip(peaks,scores):
        conf=p.confidence if r is None or r>=1 else min(p.confidence,r/(1+r))
        checked.append(CheckedPeak(**{**vars(p),'confidence':conf},
                                   joint_score=p.confidence,spectral_ratio=r))
    return replace(diagnostics,peaks=tuple(checked))


def analyze(received,pulse,origin,start,stop,fs,rms):
    original=echo_joint.analyze(received,pulse,origin,start,stop,fs,rms)
    return verify(original,received,pulse,origin,rms)


"""Diagnostic ranking for the calibrated echo laboratory.

The fitter receives only the recording, transmit waveform, hardware timing and
noise setting. Competing alignments are compared on isolated components, not
on the known simulated distances. No class-specific thresholds are used.
"""
from dataclasses import dataclass
import numpy as np
from scipy import signal
from .channel import phase_delay
from .pursuit import Echo, separate, _OVERSAMPLE

MIN_SCORE = .50


@dataclass(frozen=True)
class Peak:
    lag: float
    gain: float
    confidence: float
    competitor: float
    rival_lag: float | None
    fit_quality: float

    @property
    def accepted(self):
        return self.confidence >= MIN_SCORE


@dataclass(frozen=True)
class Diagnostics:
    peaks: tuple[Peak,...]
    sidelobe: float
    correlation: np.ndarray
    start: int
    stop: int

    @property
    def accepted(self):
        return tuple(Echo(p.lag,p.gain,p.confidence) for p in self.peaks if p.accepted)


def analyze(received, pulse, origin, start, stop, fs, rms):
    """Generate candidates with OMP, then score uniqueness in the original band."""
    x=np.asarray(pulse,dtype=float)
    y=np.asarray(received,dtype=float)[origin:]
    stop=min(stop,len(y)-len(x))
    energy=float(x@x)
    if not energy or stop<start:
        return Diagnostics((),0.,np.zeros(max(1,stop+1)),start,stop)
    ac=signal.correlate(x,x,mode='full',method='fft')[len(x)-1:]/energy
    side=signal.find_peaks(abs(ac))[0]
    sidelobe=float(abs(ac[side]).max(initial=0))
    fits=separate(received,x,origin,start,stop,fs,rms,include_ambiguous=True)
    # A joint least-squares projection removes the direct pulse even if an
    # echo overlaps it. The display trace still includes all reflected paths.
    atoms=np.column_stack([np.pad(x,(0,len(y)-len(x)))] +
                          [phase_delay(x,e.lag,len(y)) for e in fits])
    gains=np.linalg.lstsq(atoms,y,rcond=1e-8)[0]
    reflected=y-atoms[:,0]*gains[0]
    residual=reflected-atoms[:,1:]@gains[1:]
    def trace(a):
        return signal.correlate(a,x,mode='valid',method='fft')[:stop+1]/energy
    curve=abs(trace(reflected))
    rows=[]
    for i,e in enumerate(fits,1):
        # Remove the other fitted paths before looking for an alternate
        # alignment. Two real, equally strong echoes need not penalize each other.
        one=residual+atoms[:,i]*gains[i]
        fine=abs(signal.resample_poly(trace(one),_OVERSAMPLE,1,window=('kaiser',8.6)))
        first=start*_OVERSAMPLE
        last=stop*_OVERSAMPLE
        local=signal.find_peaks(fine[first-1:last+2])[0]+first-1
        center=np.clip(round(e.lag*_OVERSAMPLE),first,last)
        # One connected main lobe is one hypothesis, regardless of grid size.
        maxima=local[abs(local-center)<=_OVERSAMPLE]
        selected=int(maxima[np.argmax(fine[maxima])]) if maxima.size else int(center)
        alternatives=local[abs(local-selected)>_OVERSAMPLE]
        rival=int(alternatives[np.argmax(fine[alternatives])]) if alternatives.size else None
        primary=float(fine[selected])
        competitor=0. if rival is None else float(fine[rival])/max(primary,1e-15)
        margin=max(0.,1.-competitor**2)
        score=float(np.clip(e.confidence*margin,0,1)) if primary>1e-15 else 0.
        rows.append(Peak(e.lag,e.gain,score,competitor,
                         rival/_OVERSAMPLE if rival is not None else None,e.confidence))
    return Diagnostics(tuple(rows),sidelobe,curve,start,stop)


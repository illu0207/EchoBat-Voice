"""Batched regularized matched filter and positive orthogonal pursuit.

Only microphone samples, the known transmitter and receiver parameters are used.
"""
from dataclasses import dataclass, replace
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import fft
from ..audio import Receiver, Detection, Analysis
from ..config import SPEED_OF_SOUND
from .channel import capture
from . import pulse
from .unified import direct_fit
from .detect import BEAM_PFA, MIN_DELAY_S, detect_batch


@dataclass
class PulseAnalysis(Analysis):
    pulse_lag: int | None = None
    pulse_support: float = 0.
    pulse_status: str = ""


def _scores(x, t, profile, rms, pre, cap):
    # Complete pulses and the search interval fit inside the acquisition.
    # Circular FFT correlation at all valid lags therefore needs no extra padding.
    n = x.shape[-1]
    tx = fft.rfft(t.samples, n)
    tx[0] = 0.
    if n % 2 == 0:
        tx[-1] = 0.
    power = abs(tx)**2
    psd = np.maximum(profile.at(fft.rfftfreq(n,1/t.fs)),1e-12)
    rx = fft.rfft(x,axis=-1)
    # A regularized inverse caps a narrow tone's leverage. Noise-dominated
    # bins revert to a matched filter. The variance is for the real trace.
    ridge = np.maximum(n*rms*rms*psd, power.max()*np.finfo(float).eps)
    weight = 1/np.maximum(power+ridge,1e-30)
    kernel = fft.irfft(power*weight,n)
    norm = max(kernel[0],1e-20)
    sigma = max(1e-10,rms)*np.sqrt(max(0.,2*np.sum(power*weight**2*psd)/n))/norm
    score = fft.irfft(rx*(tx.conj()*weight),n,axis=-1)[:,pre:pre+cap+1]/norm
    return score,kernel/norm,sigma

def _offset(trace,rows,p):
    center=trace[rows,p]
    left=trace[rows,np.maximum(p-1,0)]
    right=trace[rows,np.minimum(p+1,trace.shape[1]-1)]
    return np.clip(.5*(right-left)/np.maximum(2*center-left-right,1e-20),-.5,.5)

def _pursuit(score,kernel,gate,start,guard):
    # Active-set batched OMP on the autocorrelation Gram matrix. Echo
    # gains must be positive in the virtual channel. Ignore small residual
    # atoms caused by fractional delays and dispersive wall responses.
    idx=np.arange(len(score))
    grid=np.arange(score.shape[1])
    peaks=np.empty((len(idx),0),dtype=int)
    residual=score.copy()
    candidates=[[] for _ in idx]
    for _ in range(5):
        if not len(idx):break
        allowed=np.broadcast_to(grid>=start,residual.shape).copy()
        for p in peaks.T:allowed &= abs(grid-p[:,None])>=guard
        best=np.where(allowed,residual,-np.inf).argmax(axis=1)
        row=np.arange(len(idx))
        val=residual[row,best]
        mad=np.median(abs(residual),axis=1)/.67449
        floor=np.maximum(gate,np.maximum(5*mad,.05*np.max(score[idx],axis=1)))
        keep=(val>floor)&allowed[row,best]
        lag=np.clip(best+_offset(residual,row,best),start,grid[-1])
        for j in np.flatnonzero(keep):
            candidates[idx[j]].append((lag[j],val[j]))
        idx=idx[keep]
        if not len(idx):break
        peaks=np.column_stack((peaks[keep],best[keep]))
        gram=kernel[peaks[:,:,None]-peaks[:,None,:]]
        rhs=score[idx[:,None],peaks]
        gains=np.linalg.solve(gram+1e-7*np.eye(peaks.shape[1]),rhs[...,None])[...,0]
        residual=score[idx].copy()
        for p,g in zip(peaks.T,gains.T):
            residual-=kernel[grid-p[:,None]]*g[:,None]
    return candidates

def _verify_secondary(score,kernel,gate,start,peak,lag,packets):
    """Test for independent energy after fitting the strongest return.

    Use the actual regularized receiver response, not the raw tone period,
    for both the resolution guard and prediction of sidelobes.
    """
    rows=np.flatnonzero([bool(p) for p in packets])
    if not len(rows):return
    y=score[rows]
    grid=np.arange(y.shape[1])
    k=grid-peak[rows,None]
    delta=(lag[rows]-peak[rows])[:,None]
    # Quadratic interpolation of the shifted point spread function.
    h=kernel[k]+.5*delta*((kernel[k-1]-kernel[k+1])+
                          delta*(kernel[k-1]+kernel[k+1]-2*kernel[k]))
    row=np.arange(len(rows))
    p=peak[rows]
    gain=y[row,p]/np.maximum(h[row,p],.5)
    residual=y-gain[:,None]*h
    # A second atom must be distinct, positive and improve the fit even
    # after allowing for noise, wall dispersion and fractional-delay error.
    half=np.flatnonzero(kernel[:len(grid)]<.5)
    guard=max(3,2*int(half[0])) if half.size else len(grid)
    independent=1-h*h
    mad=np.median(abs(residual[:,start:]),axis=1)/.67449
    floor=np.maximum(np.maximum(gate,6*mad),.10*gain)
    valid=((grid>=start)&(abs(k)>=guard)&(independent>.75)&
           (y>gate)&(y>=np.roll(y,1,axis=1))&(y>=np.roll(y,-1,axis=1)))
    # Conditional gain * residual is the reduction in weighted squared error.
    improvement=np.where(valid & (residual>0),residual**2/np.maximum(independent,.01),0)
    best=improvement.argmax(axis=1)
    evidence=np.sqrt(improvement[row,best])
    delay=np.clip(best+_offset(y,row,best),start,grid[-1])
    for j in np.flatnonzero(evidence>floor):
        # Bounded evidence margin, not a calibrated probability.
        confidence=(1-floor[j]/evidence[j])*independent[j,best[j]]
        packets[rows[j]].append((delay[j],y[j,best[j]],float(confidence)))

_scan_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="echo-rank")

def calibrated_batch(samples,template,angles,pre,cap,profile,rms,*,matched=None):
    """A blank-channel recording provides an exact reference for this instrument."""
    return auto_batch(samples,template,angles,pre,cap,profile,rms,matched=matched)

def auto_batch(samples,template,angles,pre,cap,profile,rms,*,matched=None,measured=None,direct_reference=None):
    """Pulse ranks the first arrival. The virtual instrument also supplies a blank calibration."""
    samples=np.asarray(samples,float)
    if (samples.ndim!=2 or len(samples)!=len(angles) or pre<0 or cap<1 or
        samples.shape[1]<pre+cap+len(template.samples) or not np.isfinite(samples).all()
        or not np.isfinite(template.samples).all() or not np.isfinite(rms) or rms<0):
        raise ValueError("Incomplete or invalid receive window")
    fs=template.fs
    start=max(1,round(MIN_DELAY_S*fs))
    if template.energy<=1e-18 or cap<start:
        return [PulseAnalysis(**vars(row),pulse_status="unresolved") for row in detect_batch(samples,template,angles,pre,cap,profile,rms)]
    if fs!=48000:raise ValueError("Pulse requires 48 kHz")
    if measured and direct_reference is None:
        votes=pulse.beam_votes(samples,template,pre,cap,profile,rms)
        return _measured(samples,template,angles,pre,cap,profile,rms,votes)
    # Ranking and blank-channel calibration read the same immutable buffer.
    # They meet only at the per-direction confirmation step.
    args=(samples,template,pre,cap,profile,rms)
    task=_scan_pool.submit(pulse.beam_votes,*args) if len(samples)>=4 else None
    try:
        out,score,kernel,threshold=_calibrated_peaks(samples,template,angles,pre,cap,
                                                    profile,rms,matched,direct_reference,start)
    finally:
        if task is not None:votes=task.result()
    if task is None:votes=pulse.beam_votes(*args)
    return [_calibrate(row,vote,score[i],kernel,start,threshold,fs)
            for i,(row,vote) in enumerate(zip(out,votes,strict=True))]

def _calibrated_peaks(samples,template,angles,pre,cap,profile,rms,matched,direct_reference,start):
    fs=template.fs
    if direct_reference is not None:
        ref=np.asarray(direct_reference,float)
        if ref.shape!=(samples.shape[1],) or not np.isfinite(ref).all():
            raise ValueError('Invalid synchronized direct reference')
    else:
        # Recreate feedthrough without requesting any scene data.
        ref=capture(template,[()],cap*SPEED_OF_SOUND/(2*fs),0.,profile,np.random.default_rng(0)).samples[0]
        # Align the nominal feedthrough to the receiver clock even for
        # variable-size windows. Do not infer the source from array shape.
        shift=pre-template.guard-35
        if shift:ref=np.roll(ref,shift)
        if len(ref)!=samples.shape[1]:
            ref=np.pad(ref,(0,max(0,samples.shape[1]-len(ref))))[:samples.shape[1]]
    residual=samples-ref
    score,kernel,sigma=_scores(residual,template,profile,rms,pre,cap)
    threshold=max(1e-9,sigma*np.sqrt(2*np.log((cap-start+1)/BEAM_PFA)))
    tonal=template.sidelobe>.5
    if tonal:
        rows=np.arange(len(score))
        peak=np.argmax(score[:,start:],axis=1)+start
        lag=np.clip(peak+_offset(score,rows,peak),start,cap)
        packets=[[(u,v)] if v>threshold else [] for u,v in zip(lag,score[rows,peak])]
        _verify_secondary(score,kernel,threshold,start,peak,lag,packets)
    else:
        if matched is None:
            matched=detect_batch(samples,template,angles,pre,cap,profile,rms)
        packets=_pursuit(score,kernel,threshold,start,max(2,template.guard))
    out=[]
    for i,packet in enumerate(packets):
        hits=tuple(Detection(float(u),u/fs,SPEED_OF_SOUND*u/(2*fs),float(v),
                 extra[0] if extra else float((1-template.sidelobe)*(1-threshold/v)))
                   for u,v,*extra in sorted(packet))
        if not tonal:
            b=matched[i]
            if not hits or (len(hits)==1 and b.first and abs(b.first.lag-hits[0].lag)<=template.guard):
                out.append(replace(b,reason='MF + OMP agreement' if hits else 'MF fallback / '+b.reason))
                continue
        reason=('Wiener MF + verified echo' if len(hits)>1 else 'Wiener MF' if hits else 'Wiener MF / no return') if tonal else f'OMP / {len(hits)} peaks'
        out.append(Analysis(Receiver(fs,float(angles[i]),cap,pre),template.samples,samples[i],
                   residual[i],np.maximum(score[i],0.),np.arange(cap+1),hits,True,0.,
                   reason=reason,cfar=np.full(cap+1,threshold),direct_removed=residual[i]))

    return out,score,kernel,threshold


def _calibrate(row,vote,score,kernel,start,gate,fs):
    # The trained target tolerance is 5 cm. A calibrated receiver can localize
    # the selected packet to sub-sample precision within this interval.
    row=PulseAnalysis(**vars(row))
    row.pulse_lag=vote.lag
    row.pulse_support=vote.support
    row.pulse_status='unresolved' if vote.lag is None else 'unconfirmed'
    if vote.lag is None or not row.first:
        return row
    tol=int(.05*2*fs/SPEED_OF_SOUND)
    first=row.first
    if abs(first.lag-vote.lag)<=tol:
        # Positive confirmation contributes to map evidence. The two estimators
        # share the same input, so this is a score, not an independent probability.
        certainty=vote.support*(1.-vote.risk)
        score0=float(np.clip(first.confidence,0.,1.))
        fused=max(score0,.5*(score0+certainty))
        row.detections=(replace(first,confidence=fused),)+row.detections[1:]
        row.pulse_status='confirmed'
        return row
    # An earlier Pulse candidate may be hidden beneath a strong single echo.
    # Require a distinct positive maximum in the independently calibrated
    # residual and in the original trace. Never synthesize a return from
    # a classifier vote alone, or replace an earlier verified arrival.
    if len(row.detections)!=1 or vote.lag+tol>=first.lag:
        return row
    peak=int(round(first.lag))
    grid=np.arange(len(score))
    offset=grid-peak
    frac=first.lag-peak
    h=kernel[offset]+.5*frac*((kernel[offset-1]-kernel[offset+1])+
        frac*(kernel[offset-1]+kernel[offset+1]-2*kernel[offset]))
    gain=score[peak]/max(.5,h[peak])
    if gain<=gate:return row
    residual=score-gain*h
    valid=((grid>=start)&(grid<peak-tol)&(abs(grid-vote.lag)<=tol)&
           (score>gate)&(score>=np.roll(score,1))&(score>=np.roll(score,-1))&
           (abs(h)<.5))
    if not np.any(valid):return row
    j=int(np.argmax(np.where(valid,residual,-np.inf)))
    floor=max(gate,6*np.median(abs(residual[start:]))/.67449,.10*gain)
    if residual[j]<=floor:return row
    u=float(j+_offset(residual[None,:],np.array([0]),np.array([j]))[0])
    conf=float((1-floor/residual[j])*vote.support)
    recovered=Detection(u,u/fs,SPEED_OF_SOUND*u/(2*fs),float(score[j]),conf)
    row.detections=(recovered,first)
    row.reason='First echo verified'
    row.pulse_status='recovered'
    return row


def _measured(samples,t,angles,pre,cap,profile,rms,votes):
    # No simulated blank or positive-wall assumption for real channels.
    out=[]
    for y,angle,v in zip(samples,angles,votes):
        residual=direct_fit(y,t.samples,pre,t.fs,rms)
        scores,_,sigma=_scores(residual[None,:],t,profile,rms,pre,cap)
        trace=np.abs(scores[0])
        hits=()
        if v.lag is not None:
            lag=v.lag
            # Refine an isolated high-SNR signed arrival locally.
            lo=max(1,lag-13)
            j=lo+int(np.argmax(trace[lo:min(cap+1,lag+14)]))
            if trace[j]>max(8*sigma,8*np.median(trace)):
                lag=j
            hits=(Detection(float(lag),lag/t.fs,SPEED_OF_SOUND*lag/(2*t.fs),
                            float(trace[lag]),v.support),)
        out.append(PulseAnalysis(Receiver(t.fs,float(angle),cap,pre),t.samples,y,residual,trace,
                    np.arange(cap+1),hits,True,0.,reason='First echo detected' if hits else 'First echo uncertain',
                    direct_removed=residual,pulse_lag=v.lag,pulse_support=v.support,pulse_status='measured'))
    return out

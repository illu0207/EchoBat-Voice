"""Single-probe, time-aligned acoustic receiver. No RIR or room metadata."""
import numpy as np
from scipy import fft, signal, linalg, ndimage
from ..audio import Analysis, Detection, Receiver
from ..config import SPEED_OF_SOUND

def direct_fit(y, pulse, pre, fs, noise):
    """Estimate a short signed direct transfer function by regularized least squares."""
    start=max(0,pre-round(.0005*fs))
    count=min(pre-start+round(.00075*fs),len(y)-len(pulse)-start+1)
    if count<1:raise ValueError('Incomplete probe window')
    ac=signal.correlate(pulse,pulse,mode='full',method='fft')[len(pulse)-1:len(pulse)-1+count]
    rhs=signal.correlate(y[start:],pulse,mode='valid',method='fft')[:count]
    ac=np.pad(ac,(0,count-len(ac)))
    ac[0]+=max(ac[0]*1e-8,noise**2,1e-22)
    taps=linalg.solve_toeplitz(ac,rhs)
    model=signal.fftconvolve(taps,pulse)
    residual=y.copy()
    residual[start:start+len(model)]-=model
    return residual

def evidence(y,t,pre,cap,profile,noise):
    """Estimate the channel and noise level with two Wiener inverses."""
    x=t.samples
    residual=direct_fit(y,x,pre,t.fs,noise)
    n=len(y)
    if residual@residual<=noise**2*(n+6*np.sqrt(2*n)):
        return residual,None,None
    # Scale the ridge to this recording, not to a fixed virtual speaker gain.
    tx=fft.rfft(x,n)
    rx=fft.rfft(y)
    power=abs(tx)**2
    shape=profile.at(fft.rfftfreq(n,1/t.fs))
    var=n*noise**2*shape
    gain2=max((y@y-n*noise**2)/t.energy,1.e-20)
    ridge=np.maximum(var/gain2,power.max()*1.e-10)
    weights=tx.conj()/(power+np.array([.15,2.])[:,None]*ridge)
    norm=fft.irfft(weights*tx,n,axis=1)[:,0]
    weights/=np.maximum(norm[:,None],1.e-15)
    z=fft.irfft(weights*rx,n,axis=1)[:,pre:pre+cap+1]
    sigma=np.maximum(1e-14,np.sqrt(2*np.sum(var*abs(weights)**2,axis=1))/n)
    clean=fft.irfft(weights*fft.rfft(residual),n,axis=1)[:,pre:pre+cap+1]
    kernel=fft.irfft(weights*tx,n,axis=1)
    energy=ndimage.uniform_filter1d(z*z,9,axis=1)
    env=np.sqrt(np.maximum(energy,0))
    scale=np.maximum(sigma,np.max(abs(z[:,:24]),axis=1))
    amp=abs(z)/scale[:,None]
    joint=np.sqrt(amp[0]*amp[1])
    # Peak candidates must exceed independently estimated noise in both views.
    k=signal.find_peaks(joint,distance=8)[0]
    k=k[(k>=round(.001*t.fs))&(k<cap)]
    peak=ndimage.maximum_filter1d(abs(z),9,axis=1)[:,k]
    history=np.maximum(0,k[:,None]-np.arange(10,46))
    bg=np.maximum(sigma[:,None],np.median(env[:,history],axis=2))
    contrast=env[:,k]/bg
    ring=ndimage.maximum_filter1d(abs(kernel),9,axis=1)[:,k]
    ratio=peak/scale[:,None]
    net=ratio/np.maximum(ring,.005)
    sn=peak/sigma[:,None]
    # Cross-check against the inverse after subtracting a short direct FIR.
    cp=ndimage.maximum_filter1d(abs(clean),9,axis=1)[:,k]
    per=np.sqrt(np.maximum(0,ndimage.uniform_filter1d(clean**2,13,axis=1)))
    rms_bg=np.maximum(sigma[:,None],np.median(per[:,history],axis=2))
    clean_rise=(per[:,k]/rms_bg).min(0)
    consistency=np.min(cp/np.maximum(peak,1.e-16),axis=0)
    clean_sn=np.min(cp/sigma[:,None],axis=0)
    # Relative to the residual's own robust scale, to account for late reverberation.
    diffuse=np.median(abs(clean),axis=1)/.67449
    distinct=np.min(cp/np.maximum(diffuse,sigma)[:,None],axis=0)
    feat=np.stack([k,ratio.min(0),sn.min(0),contrast.min(0),contrast.max(0),net.min(0),joint[k],
                   consistency,clean_sn,clean_rise,distinct])
    return residual,joint,feat

def pick(feat):
    """Return the first supported packet or abstain on distant conflicts."""
    if feat is None:
        return None
    k,amp,snr,low,high,leak,peak,ratio,clean_snr,rise,distinct=feat
    stable=(ratio>.5)&(ratio<2.)&(amp>.025)&(snr>=3)&(clean_snr>=3)
    edge=(high>=1.5)&(np.sqrt(low*rise)>=1.5)
    isolated=(distinct>=3)&(rise>=2)&(low>=1.2)&(leak>=2)
    ids=np.flatnonzero(stable&(distinct>=2)&(edge|isolated))
    if not len(ids):
        return None
    packet=ids[k[ids]<=k[ids[0]]+12]
    j=packet[np.argmax(peak[packet]*np.minimum(1,ratio[packet]))]
    # Multiple earlier competing peaks over 2 ms away make the selected
    # range unsafe even if it is the strongest in its own neighbourhood.
    earlier=(k<k[j]-100)&(amp>.025)&(snr>=2)&(clean_snr>=2)
    if earlier.sum()>=3 and peak[earlier].max()>=.7*peak[j]:
        return None
    if earlier.sum()>=6 and distinct[j]<3.5:
        return None
    # Margin above acceptance criteria. Not a probability.
    support=min(snr[j]/3,clean_snr[j]/3,distinct[j]/2,amp[j]/.025)
    return int(k[j]),float(1-1/support)

def measured_batch(samples,template,angles,pre,cap,profile,rms):
    """One 48 kHz synchronized, uncalibrated recording per row.
    pre is the sample aligned to the start of the direct copy of the probe.
    rms and profile are the noise standard deviation and spectral shape.
    """
    data=np.asarray(samples,dtype=float)
    if (template.fs!=48000 or data.ndim!=2 or len(angles)!=len(data)
        or pre<0 or cap<1 or data.shape[1]<len(template.samples)+pre+cap
        or not np.isfinite(data).all() or not np.isfinite(template.samples).all()
        or not np.isfinite(rms) or rms<0 or template.energy<=1e-18):
        raise ValueError("Expected aligned, finite 48 kHz probes and complete receive windows")
    out=[]
    for y,angle in zip(data,angles):
        residual,trace,feat=evidence(y,template,pre,cap,profile,rms)
        result=pick(feat)
        hits=()
        if trace is None:
            trace=np.zeros(cap+1)
            reason="Direct path and noise explain recording"
        elif result is None:
            reason="No reliable first reflection"
        else:
            lag,confidence=result
            delay=lag/template.fs
            hits=(Detection(float(lag),delay,delay*SPEED_OF_SOUND/2,
                            float(trace[lag]),confidence),)
            reason="Measured first reflection"
        out.append(Analysis(Receiver(template.fs,float(angle),cap,pre),
                            template.samples,y,residual,trace,np.arange(cap+1),
                            hits,True,0.,reason=reason,direct_removed=residual))
    return out

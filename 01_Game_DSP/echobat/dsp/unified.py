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

def observations(y,t,pre,cap,profile,noise):
    """Estimate the channel and noise level with two Wiener inverses."""
    x=t.samples
    residual=direct_fit(y,x,pre,t.fs,noise)
    n=len(y)
    if residual@residual<=noise**2*(n+6*np.sqrt(2*n)):
        return residual,None,None,None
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
    k=k[(k>=round(.00085*t.fs))&(k<cap)]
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
    return residual,joint,features(k,feat,z,clean,env,per,sigma,kernel),feat[:,k>=48]


def features(k,f,z,clean,env,per,sigma,kernel):
    """Local features plus competition from earlier acoustic packets.
    The scorer never receives the position, clip ID, range or absolute lag.
    """
    if not k.size:return None
    _,a,s,lo,hi,r,c,cons,cn,cr,d=f
    keep=(s>=1.5)&(cn>=1.5)&(c>=.005)
    k=k[keep]
    if not len(k):return None
    a,s,lo,hi,r,c,cons,cn,cr,d=f[1:,keep]
    fts=[a,s,lo,hi,r,c,cons,cn,cr,d,c/a,np.sqrt(lo*cr),1/(1+abs(np.log(cons+1e-9)))]
    def local(x,b,e):
        return np.mean(x[:,np.clip(k[:,None]+np.arange(b,e),0,x.shape[1]-1)],axis=2)
    for envs in (env,per):
        px=envs[:,k]+sigma[:,None]
        for b,e in [(-70,-16),(-20,-8),(10,36),(18,85)]:
            ratio=px/(local(envs,b,e)+sigma[:,None])
            fts.extend(ratio)
    for tr in [clean,z]:
        # Sharp leading edges and polarity-invariant local curvature.
        diff=np.diff(tr,axis=1)
        high=ndimage.maximum_filter1d(abs(diff),9,axis=1)[:,k]
        fts.append(np.min(high/(sigma[:,None]+abs(tr[:,k])),axis=0))
    # Similarity to the early direct wave, allowing dispersion and inversion.
    for row in z:
        w=min(len(row),20)
        t=row[:w]
        num=signal.correlate(row,t,mode='valid',method='fft')
        den=np.sqrt(np.maximum(0,signal.correlate(row**2,np.ones(w),mode='valid'))*np.dot(t,t))
        sim=ndimage.maximum_filter1d(abs(num)/(den+1e-20),9)
        fts.append(.1+sim[np.minimum(k,len(sim)-1)])
    for strength in [c, np.minimum(s,cn)*np.sqrt(lo*cr),d*np.minimum(lo,cr)]:
        idx=np.searchsorted(k,k-18)
        hist=np.r_[0,np.maximum.accumulate(strength)][idx]
        fts.extend([(strength+.01)/(hist+.01), (strength+.01)/(np.max(strength)+.01)])
    # Preserve phase within short packets while whitening the envelope of
    # the direct channel. A tonal probe has few independent frequency bins.
    # These scores demand repeatable local contrast across two regularizers.
    for row in z:
        n=fft.next_fast_len(2*len(row))
        window=min(36,len(row))
        h=row[:window]*signal.windows.tukey(2*window,.5)[window:]
        spec=fft.rfft(h,n)
        power=abs(spec)**2
        w=spec.conj()/(power+.1*max(power.max(),1e-16))
        inv=fft.irfft(fft.rfft(row,n)*w,n)[:len(row)]
        env2=np.sqrt(np.maximum(0,ndimage.uniform_filter1d(inv**2,9)))
        amp2=ndimage.maximum_filter1d(abs(inv),9)[k]
        med=max(1e-12,np.median(abs(inv)))
        fts.extend([amp2/med,
             (env2[k]+med)/(local(env2[None],-45,-10)[0]+med),
             (env2[k]+med)/(local(env2[None],10,42)[0]+med)])
    # Cumulative evidence instead of a hard maximum arrival time.
    evidence=np.clip((np.minimum(s,cn)-2)/3,0,1)*np.clip(np.sqrt(lo*cr)-1,0,2)
    fts.append(1+np.r_[0,np.cumsum(evidence)][np.searchsorted(k,k-18)])
    X=np.clip(np.log(np.maximum(np.column_stack(fts),1e-6)),-5,5)
    return k,X,c,lo,cn,d

from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=1)
def parameters():
    with np.load(Path(__file__).with_name('packet_linear.npz'),allow_pickle=False) as z:
        return z['mu'],z['sd'],z['beta']

@lru_cache(maxsize=1)
def interactions():
    with np.load(Path(__file__).with_name('interaction.npz'),allow_pickle=False) as z:
        return z['A'],z['B']

def rank(feat):
    if feat is None:return None
    k,x,c,lo,cn,d=feat
    mu,sd,b=parameters()
    u=np.clip((x-mu)/sd,-4,4)
    A,B=interactions()
    score=u@b[:-1]+b[-1]+np.tanh(u@A[:-1]+A[-1])@B
    # The extra hypothesis at logit zero denotes no reliable reflection.
    scale=max(0,float(score.max()))
    mass=np.exp(score-scale)
    mass/=mass.sum()+np.exp(-scale)
    prefix=np.r_[0,np.cumsum(mass)]
    total=prefix[np.searchsorted(k,k+14,side='right')]-prefix[np.searchsorted(k,k-14)]
    j=np.argmax(total)
    q=np.argmax(mass*(abs(k-k[j])<=14))
    # Quantify incompatible ranges without averaging two different echoes.
    earlier=mass[k<k[q]-100].sum()
    return int(k[q]),float(total[j]),float(earlier),float(c[q]),mass


from .field import pick

def decide(f,p,r,limit=34.):
    """Reject dispersed timing votes. The risk scale is in cm, not a probability."""

    if not r:return None
    peak,prob,before,_,mass=r
    k=f[0]
    cost=(mass@np.minimum(abs(k-peak)*(SPEED_OF_SOUND*50/48000),80)**2)**.5
    agree=p is not None and abs(p-peak)<=14
    if cost>limit*(1.4 if agree else 1):return None
    if prob<.12 and not agree:return None
    if p is not None and p<peak-70 and before>.1:return None
    return peak

def refine(y,t,angle,pre,cap,profile,noise):
    """Refit the direct FIR and rank signed early packets in a mismatched beam."""
    residual,trace,feat,raw=observations(y,t,pre,cap,profile,noise)
    ranked=rank(feat)
    prior=pick(raw)
    lag=decide(feat,None if prior is None else prior[0],ranked)
    hits=()
    if trace is None:
        trace=np.zeros(cap+1)
        reason='Direct path and noise explain recording'
    elif lag is None:
        reason='Ambiguous first reflection'
    else:
        conf=float(ranked[4][abs(feat[0]-lag)<=14].sum())
        delay=lag/t.fs
        hits=(Detection(float(lag),delay,delay*SPEED_OF_SOUND/2,float(trace[int(lag)]),conf),)
        reason='Unified / signed arrival'
    return Analysis(Receiver(t.fs,float(angle),cap,pre),t.samples,y,residual,trace,
                    np.arange(cap+1),hits,True,0.,reason=reason,direct_removed=residual)

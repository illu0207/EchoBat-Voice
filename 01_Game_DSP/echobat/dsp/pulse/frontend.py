"""Single-window, signed multiband echo evidence. No sample or source IDs."""
import numpy as np
from scipy import fft,signal,ndimage as nd
CM=34300/96000

def frontend(y,t,pre,cap,profile,rms,residual,shared):
    assert t.fs==48000
    x=t.samples
    n=len(y)
    if residual@residual <= (n+6*np.sqrt(2*n))*rms**2:return None
    tx,power,freq,shape,energy,rx=shared
    noise=n*rms**2*shape
    g2=max(1e-20,(y@y-n*rms**2)/energy)
    # Estimate a smooth colour correction. Avoid deep inverse nulls.
    local=lambda a: nd.uniform_filter1d(a,max(5,round(n/120)))
    gspec=local(abs(rx)**2)/(local(power)+local(noise)/g2+1e-30)
    ridge=np.maximum(noise/np.clip(gspec,.015*g2,8*g2),1e-10*power.max())
    w=tx.conj()/(power+ridge)
    u=tx.conj()/(power+np.maximum(noise/g2*.12,power.max()*1.e-10))
    lo=1/(1+(freq/2200)**6)
    z=fft.irfft(np.array([w*rx,u*rx,w*fft.rfft(residual,n)]),n)
    z=np.roll(z,16-pre,axis=1)
    h=z[0,:52]*signal.windows.tukey(52,.55)
    ref=fft.rfft(h,n)
    whiten=ref.conj()/(abs(ref)**2+max(1e-22,.04*abs(ref).max()**2))
    aligned=fft.rfft(z[0])*whiten
    # Real cepstrum gives a phase-independent check for repeated packets.
    cep=fft.irfft(.5*np.log((abs(rx)**2+noise+1e-28)/(power*g2+noise+1e-28)),n)
    v=fft.irfft(np.array([aligned,aligned*lo,aligned*(1-lo)]),n)
    count=cap+1
    a=np.vstack((z[:,:count],np.roll(v,16,axis=1)[:,:count],np.roll(cep,16)[:count]))
    a/=np.maximum(1.e-15,np.sqrt(np.mean(a[:,48:]**2,axis=1)))[:,None]
    def env(v,n):return np.sqrt(np.maximum(1e-12,nd.uniform_filter1d(v*v,n,axis=1)))
    e=env(a,11)
    der=env(np.diff(a,axis=1,prepend=a[:,:1]),9)
    # Dense bins plus sub-bin local maximum avoid losing subthreshold arrivals.
    base=np.arange(16+36,count-8,8)
    if not len(base):return None
    offsets=np.arange(-3,5)
    grid=base[:,None]+offsets
    pooled=np.sqrt(abs(a[0])*abs(a[1]))+.5*abs(a[3])
    center=grid[np.arange(len(base)),np.argmax(pooled[grid],1)]
    k=center-16
    levels=e[:,center]
    direct=np.max(e[:,8:40],axis=1,keepdims=True)
    floor=np.maximum(.05,np.median(e[:,45:],axis=1,keepdims=True))
    F=[]
    def add(z):F.extend(np.clip(np.log(np.maximum(z,1e-6)),-7,7))
    add(levels/floor);add(levels/(direct+.01));add(der[:,center]/(levels+.01))
    add(nd.maximum_filter1d(abs(a),9,axis=1)[:,center]/(levels+.01))
    for span,shift in [(20,-17),(54,-36),(22,18),(62,44),(120,108)]:
        surround=nd.uniform_filter1d(e,span,axis=1)[:,(center+shift).clip(0,count-1)]
        add((levels+.3*floor)/(surround+.3*floor))
    mx=nd.maximum_filter1d(e,23,axis=1)[:,center]
    # History excludes the packet under consideration and direct feedthrough.
    past=np.maximum.accumulate(np.where(np.arange(count)[None,:]<48,0,e),axis=1)[:,center-19]
    add((levels+floor)/(past+floor))
    add((levels+.1)/(np.max(e[:,48:],axis=1,keepdims=True)+.1))
    add((mx+.1)/(levels+.1))
    for row in a[[0,1,3,4,5]]:
        wsize=32
        r=row[8:8+wsize]
        corr=signal.correlate(row,r,mode='valid',method='direct')
        denom=np.sqrt(np.maximum(1.e-12,signal.correlate(row**2,np.ones(wsize),mode='valid')*(r@r)))
        coeff=corr/denom
        pos=np.minimum(center-8,len(corr)-1)
        F.extend([nd.maximum_filter1d(coeff,11)[pos],nd.minimum_filter1d(coeff,11)[pos]])
    # Probability of a sustained earlier onset versus isolated narrowband peaks.
    strength=np.log1p(levels/floor)
    for y0 in (strength[0],strength[3],strength[4],strength[5]):
        z0=np.maximum(y0-1.,0)
        F.extend([np.log1p(np.r_[0.,0.,np.cumsum(z0)][:len(k)]),
            y0-np.maximum.accumulate(y0[::-1])[::-1]])
    return k,np.asarray(F,dtype=np.float32).T


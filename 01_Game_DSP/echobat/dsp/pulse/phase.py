"""Source-normalized innovations and coherent early-return features."""
from scipy import fft,signal,ndimage as nd
import numpy as np
from .frontend import CM
def features(y,t,pre,cap,profile,rms,residual,shared):
    x=t.samples
    n=len(y)
    if residual@residual<=(n+6*np.sqrt(2*n))*rms*rms:return None
    X,power,f,shape,energy,Y=shared
    var=n*rms*rms*shape
    gain=max(1e-18,(y@y-n*rms*rms)/energy)
    ridge=np.maximum(var/gain,1e-10*power.max())
    wide=X.conj()/(power+ridge)
    z=np.roll(fft.irfft(wide*Y,n),16-pre)
    w=z[:46]*signal.windows.tukey(46,.5)
    direct=fft.rfft(w,n)
    p=abs(direct)**2
    # Partial whitening centered on the direct impulse. Do not amplify nulls.
    snr=power/(power+ridge)
    root=direct.conj()/np.sqrt(p+.015*max(p.max(),1e-24))
    # Estimate predictable band-limited sidelobes outside the direct region.
    main=fft.rfft(z)
    filt=np.stack([np.ones_like(root),root,root*snr,root*(1-snr),root*snr/(1+(f/2500)**6),root*(1-1/(1+(f/4800)**4))])
    v=fft.irfft(filt*main,n,axis=1)
    kernel=fft.irfft(filt*snr*direct,n,axis=1)
    kernel[1:]=np.roll(kernel[1:],16,axis=1)
    v[1:]=np.roll(v[1:],16,axis=1)
    # Use direct and later echoes to predict sidelobes, then keep the unexplained evidence.
    trace=v.copy()
    for i in range(len(v)):
        pwr=np.dot(kernel[i,6:32],kernel[i,6:32])
        d=np.dot(v[i,6:32],kernel[i,6:32])/max(pwr,1e-24)
        trace[i]-=d*kernel[i]
    grid=np.arange(51,cap-6,7)
    if len(grid)<3:return None
    loc=grid[:,None]+np.arange(-3,4)
    scaled=abs(trace[:,loc])/np.maximum(np.std(trace[:,52:cap],axis=1)[:,None,None],1e-15)
    anchor=grid+np.argmax(np.mean(np.log1p(scaled),axis=0),axis=1)-3
    k=anchor-16
    samp=trace[:,:cap+1]
    # Opposite half of the circular response gives context for ringing and diffuse energy.
    tail=trace[:,-min(cap,n//3):]
    floor=np.maximum(1e-15,np.median(abs(tail),axis=1,keepdims=True)/.67449)
    scale=np.max(abs(v[:,5:31]),axis=1,keepdims=True)
    sigma=np.maximum(floor,.002*scale)
    amp=nd.maximum_filter1d(abs(samp),9,axis=1)[:,anchor]
    F=[]
    def add(a):F.extend(np.log(np.maximum(a,1.e-10)).clip(-7,7))
    env=np.sqrt(np.maximum(0,nd.uniform_filter1d(samp*samp,13,axis=1)))
    e=env[:,anchor]
    add(amp/sigma);add(amp/(scale+sigma));add(e/sigma)
    add(amp/(e+sigma))
    for dx,span in [(-17,18),(-38,52),(19,18),(44,50)]:
        u=nd.uniform_filter1d(env,span,axis=1)[:,np.clip(anchor+dx,0,cap)]
        add((e+sigma)/(u+sigma))
    # Transient evidence in the same local time window across frequency bands.
    for i in (0,1,4,5):
        template=kernel[i,5:32]
        a=signal.correlate(samp[i],template,mode='same',method='direct')
        b=(template@template)*signal.correlate(samp[i]**2,np.ones(len(template)),mode='same',method='direct')
        sim=a/np.sqrt(np.maximum(b,1e-32))
        F.extend([nd.maximum_filter1d(sim,13)[anchor],nd.minimum_filter1d(sim,13)[anchor]])
    for arr in (amp,e):
        z=np.maximum.accumulate(arr,axis=1)
        prev=np.column_stack([np.zeros((len(arr),3)),z])[:,:len(anchor)]
        add((arr+sigma)/(prev+sigma))
        add((arr+sigma)/(arr.max(axis=1,keepdims=True)+sigma))
    return k,np.rint(np.asarray(F).T.clip(-7,7)*18).astype(np.int8)


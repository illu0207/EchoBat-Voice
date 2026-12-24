"""Vectorized equivalents of frontend.py and phase.py. Axis zero is beam.
The transmitted waveform and calibration are shared. Never pool receive data."""
import numpy as np
from scipy import fft, signal, linalg, ndimage as nd
from .native import correlations, WORKERS

def direct_residual(y,x,pre,noise):
    start=max(0,pre-24)
    count=min(pre-start+36,y.shape[1]-len(x)-start+1)
    ac=signal.correlate(x,x,mode='full',method='fft')[len(x)-1:len(x)-1+count]
    rhs=signal.fftconvolve(y[:,start:],x[None,::-1],mode='valid',axes=-1)[:,:count]
    ac=np.pad(ac,(0,count-len(ac)))
    ac[0]+=max(ac[0]*1.e-8,noise**2,1.e-22)
    taps=linalg.solve_toeplitz(ac,rhs.T).T
    model=signal.fftconvolve(taps,x[None,:],axes=-1)
    residue=y.copy()
    residue[:,start:start+model.shape[-1]]-=model
    return residue

def gather(a,index):
    return np.take_along_axis(a,index[:,None,:],axis=-1)

def aligned_features(n,pre,cap,common,rx,noise,g2,residual):
    tx,power,freq,_,_=common
    local=lambda a:nd.uniform_filter1d(a,max(5,round(n/120)),axis=-1)
    received=abs(rx)**2
    gain=local(received)/(local(power)+local(noise)/g2+1e-30)
    ridge=np.maximum(noise/np.clip(gain,.015*g2,8*g2),1e-10*power.max())
    w=tx.conj()/(power+ridge)
    u=tx.conj()/(power+np.maximum(noise/g2*.12,power.max()*1.e-10))
    lo=1/(1+(freq/2200)**6)
    z=fft.irfft(np.stack([w*rx,u*rx,w*fft.rfft(residual,n)],axis=1),n)
    z=np.roll(z,16-pre,axis=-1)
    ref=fft.rfft(z[:,0,:52]*signal.windows.tukey(52,.55),n)
    whiten=ref.conj()/(abs(ref)**2+np.maximum(1e-22,.04*abs(ref).max(-1,keepdims=True)**2))
    aligned=fft.rfft(z[:,0])*whiten
    cep=fft.irfft(.5*np.log((received+noise+1e-28)/(power*g2+noise+1e-28)),n)
    v=fft.irfft(np.stack([aligned,aligned*lo,aligned*(1-lo)],axis=1),n)
    count=cap+1
    a=np.empty((len(rx),7,count))
    a[:,:3]=z[:,:,:count]
    a[:,3:6,:16]=v[:,:,-16:]
    a[:,3:6,16:]=v[:,:,:count-16]
    a[:,6,:16]=cep[:,-16:]
    a[:,6,16:]=cep[:,:count-16]
    a/=np.maximum(1.e-15,np.sqrt(np.mean(a[:,:,48:]**2,axis=-1,keepdims=True)))
    env=lambda v,s:np.sqrt(np.maximum(1e-12,nd.uniform_filter1d(v*v,s,axis=-1)))
    e=env(a,11)
    der=env(np.diff(a,axis=-1,prepend=a[:,:,:1]),9)
    base=np.arange(52,count-8,8)
    grid=base[:,None]+np.arange(-3,5)
    pooled=np.sqrt(abs(a[:,0])*abs(a[:,1]))+.5*abs(a[:,3])
    center=base-3+np.argmax(pooled[:,grid],axis=-1)
    k=center-16
    levels=gather(e,center)
    direct=e[:,:,8:40].max(-1,keepdims=True)
    floor=np.maximum(.05,np.median(e[:,:,45:],axis=-1,keepdims=True))
    fields=[]
    def add(value):fields.append(np.clip(np.log(np.maximum(value,1.e-6)),-7,7))
    add(levels/floor)
    add(levels/(direct+.01))
    add(gather(der,center)/(levels+.01))
    add(gather(nd.maximum_filter1d(abs(a),9),center)/(levels+.01))
    for span,shift in [(20,-17),(54,-36),(22,18),(62,44),(120,108)]:
        surround=gather(nd.uniform_filter1d(e,span),(center+shift).clip(0,cap))
        add((levels+.3*floor)/(surround+.3*floor))
    mx=gather(nd.maximum_filter1d(e,23),center)
    history=e.copy()
    history[:,:,:48]=0
    past=gather(np.maximum.accumulate(history,axis=-1),center-19)
    add((levels+floor)/(past+floor))
    add((levels+.1)/(e[:,:,48:].max(-1,keepdims=True)+.1))
    add((mx+.1)/(levels+.1))
    rows=a[:,[0,1,3,4,5]].reshape(-1,count)
    match=correlations(rows,rows[:,8:40],0,1e-12).reshape(len(rx),5,-1)
    pos=np.minimum(center-8,match.shape[-1]-1)
    fields.append(np.stack([gather(op(match,11),pos) for op in
                 (nd.maximum_filter1d,nd.minimum_filter1d)],axis=2).reshape(len(rx),10,-1))
    y0=np.log1p(levels/floor)[:,[0,3,4,5]]
    z0=np.maximum(y0-1.,0)
    cum=np.pad(np.cumsum(z0,axis=-1),((0,0),(0,0),(2,0)))[:,:,:k.shape[1]]
    diff=y0-np.maximum.accumulate(y0[:,:,::-1],axis=-1)[:,:,::-1]
    fields.append(np.stack((np.log1p(cum),diff),axis=2).reshape(len(rx),8,-1))
    x=np.concatenate(fields,axis=1).astype('f')
    return k.astype('i2'),np.rint(x.clip(-7,7)*18).astype('i1').transpose(0,2,1)

def phase_features(n,pre,cap,common,rx,noise,gain):
    tx,power,f,_,_=common
    ridge=np.maximum(noise/gain,1.e-10*power.max())
    wide=tx.conj()/(power+ridge)
    z=np.roll(fft.irfft(wide*rx,n),16-pre,axis=-1)
    direct=fft.rfft(z[:,:46]*signal.windows.tukey(46,.5),n)
    p=abs(direct)**2
    snr=power/(power+ridge)
    root=direct.conj()/np.sqrt(p+.015*np.maximum(p.max(-1,keepdims=True),1.e-24))
    main=fft.rfft(z)
    filt=np.stack([np.ones_like(root),root,root*snr,root*(1-snr),
                   root*snr/(1+(f/2500)**6),root*(1-1/(1+(f/4800)**4))],axis=1)
    v=fft.irfft(filt*main[:,None,:],n)
    kernel=fft.irfft(filt*snr[:,None,:]*direct[:,None,:],n)
    # Read only the head and opposite tail required below. This avoids
    # shifting six full long recordings and their kernels for each beam.
    span=min(cap,n//3)
    def crop(data):
        out=np.empty((len(rx),6,cap+1+span))
        out[:,0,:cap+1]=data[:,0,:cap+1]
        out[:,0,-span:]=data[:,0,-span:]
        out[:,1:,:16]=data[:,1:,-16:]
        out[:,1:,16:cap+1]=data[:,1:,:cap-15]
        out[:,1:,-span:]=data[:,1:,-span-16:-16]
        return out
    v=crop(v)
    kernel=crop(kernel)
    ref=kernel[:,:,6:32]
    direct_energy=np.sum(ref*ref,axis=-1)
    coeff=np.sum(v[:,:,6:32]*ref,axis=-1)/np.maximum(direct_energy,1.e-24)
    trace=v-coeff[:,:,None]*kernel
    grid=np.arange(51,cap-6,7)
    loc=grid[:,None]+np.arange(-3,4)
    scaled=abs(trace[:,:,loc])/np.maximum(np.std(trace[:,:,52:cap],axis=-1)[:,:,None,None],1.e-15)
    anchor=grid+np.argmax(np.mean(np.log1p(scaled),axis=1),axis=-1)-3
    samp=trace[:,:,:cap+1]
    tail=trace[:,:,-min(cap,n//3):]
    floor=np.maximum(1.e-15,np.median(abs(tail),axis=-1,keepdims=True)/.67449)
    scale=abs(v[:,:,5:31]).max(axis=-1,keepdims=True)
    sigma=np.maximum(floor,.002*scale)
    amp=gather(nd.maximum_filter1d(abs(samp),9),anchor)
    fields=[]
    def add(value):fields.append(np.log(np.maximum(value,1.e-10)).clip(-7,7))
    env=np.sqrt(np.maximum(0,nd.uniform_filter1d(samp*samp,13)))
    e=gather(env,anchor)
    add(amp/sigma)
    add(amp/(scale+sigma))
    add(e/sigma)
    add(amp/(e+sigma))
    for dx,span in [(-17,18),(-38,52),(19,18),(44,50)]:
        u=gather(nd.uniform_filter1d(env,span),np.clip(anchor+dx,0,cap))
        add((e+sigma)/(u+sigma))
    rows=samp[:,[0,1,4,5]].reshape(-1,cap+1)
    refs=kernel[:,[0,1,4,5],5:32].reshape(-1,27)
    sim=correlations(rows,refs,13,1.e-32).reshape(len(rx),4,-1)
    fields.append(np.stack([gather(op(sim,13),anchor) for op in
                 (nd.maximum_filter1d,nd.minimum_filter1d)],axis=2).reshape(len(rx),8,-1))
    for arr in (amp,e):
        z=np.maximum.accumulate(arr,axis=-1)
        prev=np.pad(z,((0,0),(0,0),(3,0)))[:,:,:anchor.shape[1]]
        add((arr+sigma)/(prev+sigma))
        add((arr+sigma)/(arr.max(axis=-1,keepdims=True)+sigma))
    return anchor-16,np.rint(np.concatenate(fields,axis=1)*18).astype('i1').transpose(0,2,1)

def extract_many(y,t,pre,cap,common,rms):
    n=y.shape[-1]
    if t.fs!=48000 or pre<0 or n<pre+cap+len(t.samples):
        raise ValueError('Pulse requires a complete synchronized mono 48 kHz window')
    out=[None]*len(y)
    if cap<78 or common[4]<=1e-18:return out
    with fft.set_workers(1):
        residual=direct_residual(y,t.samples,pre,rms)
        limit=n+6*np.sqrt(2*n)
        active=np.flatnonzero([r@r>max(limit*rms**2,limit*rms*rms) for r in residual])
        if not active.size:return out
        rx=fft.rfft(y[active])
        energy=np.array([y[i]@y[i] for i in active])[:,None]
        g2=np.maximum(1e-20,(energy-n*rms**2)/common[4])
        m,x=aligned_features(n,pre,cap,common,rx,n*rms**2*common[3],g2,residual[active])
        g=np.maximum(1e-18,(energy-n*rms*rms)/common[4])
        k,z=phase_features(n,pre,cap,common,rx,n*rms*rms*common[3],g)
    for i,j in enumerate(active):out[j]=((m[i],x[i]),(k[i],z[i]))
    return out



# Separate from the native worker pool, so a job can wait for correlations
# without a dependency cycle. Keep each block small enough for CPU cache.
from concurrent.futures import ThreadPoolExecutor
directions=ThreadPoolExecutor(max_workers=min(WORKERS,4),thread_name_prefix='echo-dsp')

def groups(samples,t,pre,cap,common,rms):
    parts=min(4,WORKERS,max(1,len(samples)//5))
    width=max(1,min(8,68000//samples.shape[1],(len(samples)+parts-1)//parts))
    def run(start):
        return extract_many(samples[start:start+width],t,pre,cap,common,rms)
    if len(samples)<=width:return run(0)
    tasks=[directions.submit(run,i) for i in range(width,len(samples),width)]
    result=run(0)
    for job in tasks:result.extend(job.result())
    return result

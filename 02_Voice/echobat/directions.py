"""Runtime equivalent of the supplied speech/common.py and fitted calibrated SVC."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.fft import dct,rfft
from scipy.special import expit
from scipy.signal.windows import hann
from scipy.spatial.distance import cdist

@lru_cache(maxsize=1)
def melbank():
    step=200/3
    top=15+np.log(8)*27/np.log(6.4)
    m=np.linspace(0,top,130)
    freq=np.where(m<15,m*step,1000*np.exp((m-15)*np.log(6.4)/27))
    ramps=freq[:,None]-np.linspace(0,8000,201)
    width=np.diff(freq)[:,None]
    weights=np.maximum(0,np.minimum(-ramps[:-2]/width[:-1],ramps[2:]/width[1:])).astype('f')
    weights*=2/(freq[2:]-freq[:-2])[:,None]
    return weights

def mono16(audio,sr):
    a=np.asarray(audio,'f')
    if a.ndim>1:a=a.mean(1)
    if sr!=16000:
        import soxr
        n=int(np.ceil(len(a)*16000/sr))
        a=soxr.resample(a,sr,16000,quality='HQ')
        a=np.pad(a[:n],(0,max(0,n-len(a))))
    return a

def coefficients(a):
    # librosa trim with centered frames, then the original two-second window.
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(a,1024),2048)[::512]
    level=np.sqrt(np.mean(frames**2,axis=1))
    active=np.flatnonzero(level>level.max()*10**(-25/20))
    if len(active):a=a[512*active[0]:512*(active[-1]+1)]
    a=np.pad(a[:32000],(0,max(0,32000-len(a))))
    peak=np.max(abs(a))
    if peak>1e-6:a=a/peak
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(a,200),400)[::160]
    stft=rfft(frames*hann(400,sym=False),axis=1).astype('complex64')
    power=melbank()@(np.abs(stft.T)**2)
    db=10*np.log10(np.maximum(1e-10,power))
    coeff=dct(np.maximum(db,db.max()-80),axis=0,norm='ortho')[:13]
    return coeff

def features(a):
    coeff=coefficients(a)
    return np.r_[coeff.mean(1),coeff.std(1)]

@lru_cache(maxsize=1)
def weights():
    with np.load(Path(__file__).resolve().parents[1]/'models/directions.npz',allow_pickle=False) as src:
        return {k:src[k] for k in src.files}

def probabilities(row,w=None):
    if w is None:w=weights()
    x=np.asarray(row,dtype='f').copy()
    x-=w['mean']
    x/=w['std']
    parts=[]
    for idx in range(int(w['folds'])):
        sv,coef,bias,gamma,count,cal=[w[str(idx)+k] for k in ('sv','coef','bias','gamma','count','sigmoid')]
        kernel=np.exp(-gamma*cdist(x[None],sv,'sqeuclidean')[0])
        edges=np.r_[0,np.cumsum(count)]
        scores=np.zeros(4);votes=np.zeros(4);k=0
        for i in range(4):
            for j in range(i+1,4):
                a=slice(edges[i],edges[i+1]);b=slice(edges[j],edges[j+1])
                margin=coef[j-1,a]@kernel[a]+coef[i,b]@kernel[b]+bias[k]
                votes[i if margin>=0 else j]+=1
                scores[i]+=margin;scores[j]-=margin
                k+=1
        decision=votes+scores/(3*(abs(scores)+1))
        p=expit(-cal[:,0]*decision-cal[:,1])
        parts.append(p/p.sum())
    return np.mean(parts,axis=0)

def speech_gate(a):
    # Require a sustained, changing speech envelope with some voiced harmonics.
    frames = np.lib.stride_tricks.sliding_window_view(a,400)[::160]
    energy = np.mean(frames**2,axis=1)
    use = energy > max(energy.max()*.015, .003**2)
    if use.sum()<10:
        return 'Brief impact'
    if use.sum()>145:
        return 'Say one word'
    power = np.abs(rfft(frames[use]*hann(400),axis=1))**2
    power /= power.sum(axis=1,keepdims=True)+1e-12
    if np.quantile(power[:,2:96].sum(axis=1),.75)<.56:
        return 'Outside speech band'
    if np.median(power.max(axis=1))>.46:
        return 'Pure tone'
    if np.median(np.exp(np.log(power+1e-12).mean(axis=1))*power.shape[1])>.23:
        return 'Noise'
    bands=np.sqrt(power[:,1:161].reshape(len(power),20,8).sum(axis=2))
    if np.mean(np.var(bands,axis=0))*20<.035:
        return 'Steady sound'
    return ''

def command_trace(audio,sr,model=None):
    a=mono16(audio,sr)
    if model is not None and 'temporal' in model:
        from .temporal_voice import classify
        return classify(a,model)
    if model is not None and 'dynamic' in model:
        from .dynamic_voice import classify
        return classify(a,model)
    if len(a)<3200:return 'short',0.,(), 'Hold O longer',None
    if not np.isfinite(a).all() or np.sqrt(np.mean(a**2))<.01:
        return 'quiet',0.,(), 'Speak louder',None
    matrix=coefficients(a)
    p=probabilities(np.r_[matrix.mean(1), matrix.std(1)],model)
    i=int(p.argmax())
    reason=speech_gate(a)
    if not reason and (p[i]<max(.64,float(weights()['threshold'])) or
                       p[i]-np.partition(p,-2)[-2]<.24):
        reason='Uncertain word'
    word='unknown' if reason else str(weights()['labels'][i])
    return word,float(p[i]),tuple(float(v) for v in p),reason,matrix

def analyze_command(audio,sr):
    return command_trace(audio,sr)[:4]

def recognize(audio,sr):
    return analyze_command(audio,sr)[:2]


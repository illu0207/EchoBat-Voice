"""Direction-only MFCC dynamics and RBF support rejection."""
import numpy as np
from scipy.fft import dct,rfft
from scipy.signal import butter,sosfilt
from scipy.signal.windows import hann
from .directions import melbank
HP=butter(2,80,btype='highpass',fs=16000,output='sos')
WIN=hann(400,sym=False).astype('f')
def delta(c):
    y=np.pad(c,((0,0),(2,2)),mode='edge')
    return (y[:,3:-1]-y[:,1:-3]+2*(y[:,4:]-y[:,:-4]))*.1

def analyze(x):
    x=sosfilt(HP,np.asarray(x,dtype='f')).astype('f')
    x=np.pad(x,(200,200))
    frames=np.lib.stride_tricks.sliding_window_view(x,400)[::160]
    energy=np.sqrt(np.mean(frames**2,axis=1))
    peak=float(np.max(energy))
    live=np.flatnonzero(energy>max(.0001,.06*peak))
    reason=''
    if peak<.003: reason='Speak louder'
    elif len(live)<7:reason='Too brief'
    elif len(live)>160:reason='Say one word'
    if len(live):frames=frames[max(0,live[0]-3):live[-1]+4]
    frames=frames[:180]
    power=np.abs(rfft(frames*WIN,axis=1))**2
    mel=melbank()@power.T
    db=10*np.log10(np.maximum(mel,1e-14))
    c=dct(np.maximum(db-db.max(),-75),axis=0,norm='ortho')[:13]
    v=delta(c)
    z=np.vstack([c,v,delta(v)])
    return np.r_[z.mean(1),z.std(1)],reason,c

from pathlib import Path
from functools import lru_cache
from scipy.spatial.distance import cdist
from .directions import probabilities
@lru_cache(maxsize=1)
def dynamic_model():
    m={}
    for name in ['dynamic','gate']:
        with np.load(Path(__file__).resolve().parents[1]/'models'/(name+'.npz'),allow_pickle=False) as f:
            m.update({k:f[k] for k in f.files})
    m['reference']=m['reference'].astype(float)
    return m

def classify(x,m):
    if len(x)<2400:return 'short',0.,(),'Hold O longer',None
    if not np.isfinite(x).all():return 'quiet',0.,(),'Invalid input',None
    v,reason,c=analyze(x)
    if reason:return 'unknown',0.,(),reason,c
    z=((v-m['mean'])/m['std'])[None,:]
    nearest=cdist(z,m['reference'],'sqeuclidean').min()
    if nearest>m['radius']:return 'unknown',0.,(),'OOD / unfamiliar sound',c
    kernel=np.exp(-cdist(z,m['support'],'sqeuclidean')[0]/78)
    if kernel@m['dual']+m['bias']<m['cut']:return 'unknown',0.,(),'Non-direction word',c
    p=probabilities(v,m)
    i=int(p.argmax())
    if p[i]<.50 or p[i]-np.partition(p,-2)[-2]<.12:reason='Uncertain word'
    return 'unknown' if reason else str(m['labels'][i]),float(p[i]),tuple(map(float,p)),reason,c


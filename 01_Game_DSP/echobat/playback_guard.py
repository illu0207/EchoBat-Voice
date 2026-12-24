"""Speakers only: compare automatic scan candidates with recent playback."""
import numpy as np
from scipy.signal import correlate,resample_poly
from math import gcd

def similarity(raw,fs,references,now):
    # Accept up to 600 ms output + input buffering and queue delay. References
    # contain only game audio, never earlier microphone captures.
    scale=12000
    g=gcd(fs,scale)
    x=resample_poly(raw,scale//g,fs//g).astype(float)
    x-=x.mean()
    power=x@x
    if not power:return 0.
    best=0.
    for start,sound,loop in references:
        end=round((now-start)*scale)+1200
        begin=end-8400-len(x)
        if loop:
            ref=sound[np.arange(begin,end)%len(sound)]
        else:
            if begin>=len(sound) or end<=0:continue
            ref=np.zeros(end-begin)
            i=max(0,begin);j=min(len(sound),end)
            ref[i-begin:j-begin]=sound[i:j]
        sums=np.r_[0.,np.cumsum(ref*ref,dtype=float)]
        energy=sums[len(x):]-sums[:-len(x)]
        cross=correlate(ref,x,mode='valid',method='fft')
        best=max(best,float(np.max(abs(cross)/np.sqrt(power*np.maximum(energy,1e-6)))))
    return best

"""Joint sparse delay estimation for the calibrated F Echoes lab.
No distances, echo count, source label or evaluation seed enter this module.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from scipy import fft, signal
from scipy.special import ndtri
from .pursuit import _noise_shape, _upsample, _at, _OVERSAMPLE
from .echo_peaks import REPEATS, STABILITY_CM, pair_matches
from .echo_legacy import Diagnostics, MIN_SCORE
from ..config import SPEED_OF_SOUND


@dataclass(frozen=True)
class Arrival:
    lag: float
    gain: float


@dataclass(frozen=True)
class JointPeak(Arrival):
    confidence: float
    contribution: float
    discrimination: float
    stability: float
    recovered: int
    repeats: int
    rival_lag: float | None

    @property
    def accepted(self):
        return self.confidence >= MIN_SCORE


class Search:
    """Gram matrix and matched filter on a continuous delay dictionary.
    Half-sample search, fractional least-squares updates and global path swaps.
    """
    def __init__(self,recording,x,origin,start,stop,fs,rms):
        self.origin=origin
        self.start=start
        self.stop=stop
        self.band=2*fs*(STABILITY_CM/100)/SPEED_OF_SOUND
        self.grid=np.arange(2*start,2*stop+1)*.5
        self.index=(self.grid*_OVERSAMPLE).astype(int)
        self.critical=float(-ndtri(.01/(2*len(self.grid))))
        self.n=fft.next_fast_len(len(recording)+len(x)+4)
        f=fft.rfftfreq(self.n,1/fs)
        X=fft.rfft(x,self.n)
        power=abs(X)**2
        shape=_noise_shape(recording,origin,origin+stop+len(x),fs,f)
        # Regularized prewhitening reduces excessive coherence in resonant bands.
        weight=1/(shape+power/(2*power.mean()))
        # The Nyquist bin of a real, fractionally delayed pulse cannot
        # represent arbitrary phase. Taper the outer transition band.
        edge=np.clip((f/(fs/2)-.90)/.10,0,1)
        weight*=.5+.5*np.cos(np.pi*edge)
        scale=fft.irfft(power*weight,self.n)[0]
        self.filter=X.conj()*weight/scale
        self.kernel=_upsample(power*weight/scale,self.n)
        self.window=max(4.,.0005*fs)
        self.sigma=max(1e-10,rms*np.sqrt(fft.irfft(abs(self.filter)**2*shape,self.n)[0]))

    def cross(self,y):
        return _upsample(fft.rfft(y[self.origin:],self.n)*self.filter,self.n)

    def gram(self,lags):
        return _at(self.kernel,lags[:,None]-lags)

    def fit(self,lags,cross):
        gram=self.gram(lags)
        inv=np.linalg.inv(gram+np.eye(len(lags))*1e-10)
        b=_at(cross,lags)
        gains=inv@b
        return gains,inv,float(gains@b)

    def update(self,lags,cross):
        # Variable projection: eliminate all amplitudes and jointly update
        # delays by Gauss-Newton, excluding the fixed direct-path origin.
        lags=np.array(lags,float)
        step=1/_OVERSAMPLE
        gains,inv,energy=self.fit(lags,cross)
        for _ in range(10):
            d=lags[1:,None]-lags[None,:]
            plus,minus=_at(self.kernel,d+step),_at(self.kernel,d-step)
            deriv=(plus-minus)/(2*step)
            curvature=(2*_at(self.kernel,d)-plus-minus)/(step*step)
            grad=(_at(cross,lags[1:]+step)-_at(cross,lags[1:]-step))/(2*step)-deriv@gains
            proj=curvature[:,1:]-deriv@inv@deriv.T
            regularizer=max(1e-10,np.max(abs(curvature))*1e-6)
            move=np.linalg.solve(proj+np.eye(len(grad))*regularizer,grad)
            delta=np.divide(move,gains[1:],out=np.zeros_like(move),where=abs(gains[1:])>1e-10)
            delta=np.clip(delta,-2.,2.)
            if max(abs(delta))<.0003:
                break
            for factor in (1.,.5,.25,.125):
                trial=lags.copy()
                trial[1:]=np.clip(lags[1:]+delta*factor,self.start,self.stop)
                if np.min(np.diff(np.sort(trial)))<self.band:
                    continue
                test=self.fit(trial,cross)
                if test[2]>energy:
                    lags=trial
                    gains,inv,energy=test
                    break
            else:
                break
        return lags,gains,inv,energy

    def scan(self,lags,cross):
        # Rank a trial atom by the energy it adds AFTER refitting every
        # current path. Strong arrivals are subtracted before each search.
        gains,inv,energy=self.fit(lags,cross)
        # All grid lags are integral on the upsampled lattice. Interpolate
        # one offset per path instead of constructing dense delayed WAVs.
        off=self.index[:,None]-lags[None,:]*_OVERSAMPLE
        idx=np.floor(off).astype(int)
        t=off[0]-idx[0]
        k=self.kernel
        a,b,c,d=k[idx-1],k[idx],k[idx+1],k[idx+2]
        mat=b+.5*t*(c-a+t*(2*a-5*b+4*c-d+t*(-a+3*b-3*c+d)))
        norm=1.-np.sum((mat@inv)*mat,axis=1)
        residual=cross[self.index]-mat@gains
        ok=(norm>1e-5)&(np.min(abs(off),axis=1)>=self.band*_OVERSAMPLE)
        score=np.where(ok,abs(residual)/np.sqrt(np.maximum(norm,1e-5)),0.)
        return score,energy

    def pair_proposal(self,center,rest):
        """Consider both shoulders of a merged peak before fixing a path.
        Project out all other paths and solve each local two-atom Gram system.
        """
        grid=self.grid[abs(self.grid-center)<=self.window]
        grid=grid[np.min(abs(grid[:,None]-rest),axis=1)>=self.band]
        if len(grid)<2:
            return None
        ix=np.rint(grid*_OVERSAMPLE).astype(int)
        corr=_at(self.kernel,grid[:,None]-rest)
        proj=corr@np.linalg.inv(self.gram(rest)+np.eye(len(rest))*1e-10)
        gram=self.kernel[ix[:,None]-ix]-proj@corr.T
        norm=gram.diagonal()
        det=norm[:,None]*norm-gram**2
        mask=(grid[:,None]-grid>=self.band)&(det>1e-5)
        return grid,ix,proj,gram,norm,np.where(mask,det,np.inf)

    def pair_choice(self,center,cross,rest):
        data=self.pair_proposal(center,rest)
        if data is None:
            return None
        grid,ix,proj,gram,norm,det=data
        b=cross[ix]-proj@_at(cross,rest)
        power=(norm[:,None]*b**2+norm*b[:,None]**2-2*gram*b[:,None]*b)/det
        j,k=np.unravel_index(power.argmax(),power.shape)
        if power[j,k]<=0:
            return None
        return self.update(np.r_[rest,grid[k],grid[j]],cross)

    def solve(self,cross,sigma):
        lags=np.array([0.])
        for _ in range(5):
            score,base=self.scan(lags,cross)
            # Unexplained periodic echoes inflate the median across many
            # delays. Estimate the search floor from the guard spectrum;
            # use residual statistics only after extracting strong paths.
            floor=sigma
            best=int(score.argmax())
            if score[best]<self.critical*floor:
                break
            trial,g,inv,power=self.update(np.append(lags,self.grid[best]),cross)
            nearest=int(np.argmin(abs(lags-self.grid[best])))
            if nearest>0 and abs(self.grid[best]-lags[nearest])<=2*self.window:
                pair=self.pair_choice(lags[nearest],cross,np.delete(lags,nearest))
                if pair is not None and pair[-1]>power:
                    trial,g,inv,power=pair
            if power-base<(self.critical*floor)**2:
                break
            lags=trial
            if len(lags)>2:
                # Leave one out and search again, allowing a bad local
                # solution to move to a completely different delay mode.
                for j in range(1,len(lags)):
                    rest=np.delete(lags,j)
                    curve,without=self.scan(rest,cross)
                    b=int(curve.argmax())
                    if without+curve[b]**2>power+1e-12:
                        trial,g2,inv2,val=self.update(np.insert(rest,j,self.grid[b]),cross)
                        if val>power:
                            lags,g,inv,power=trial,g2,inv2,val
        while len(lags)>1:
            g,inv,power=self.fit(lags,cross)
            floor=max(sigma,np.median(self.scan(lags,cross)[0])/.67448975)
            support=abs(g[1:])/np.sqrt(np.maximum(np.diag(inv)[1:],1e-12))
            # Retain the original -40 dB relative gain floor for tiny artifacts.
            tiny=abs(g[1:])<.01*max(abs(g[1:]))
            support[tiny]=0.
            if min(support)>=self.critical*floor:
                break
            lags=np.delete(lags,1+np.argmin(support))
            if len(lags)>1:
                lags=self.update(lags,cross)[0]
        lags.sort()
        g,inv,power=self.fit(lags,cross)
        return lags,g,power

    def evidence(self,cross,lags,power):
        # Loss of explainable weighted energy vs deletion and replacement.
        # Express both relative to a search-wide noise threshold, avoiding
        # dependence on the length of the noise-only tail in the recording.
        noise=max(self.sigma,np.median(self.scan(lags,cross)[0])/.67448975)
        cost=(self.critical*noise)**2
        def evidence(delta):
            delta=max(0.,float(delta))
            return delta/(delta+cost)
        for j,lag in enumerate(lags[1:],1):
            curve,base=self.scan(np.delete(lags,j),cross)
            peaks=signal.find_peaks(np.r_[-1.,curve,-1.])[0]-1
            peaks=peaks[(abs(self.grid[peaks]-lag)>self.band)&(curve[peaks]>0)]
            rival=None
            swap=base
            if len(peaks):
                k=peaks[np.argmax(curve[peaks])]
                rival=float(self.grid[k])
                swap+=curve[k]**2
            yield evidence(power-base),evidence(power-swap),rival


def analyze(received,pulse,origin,start,stop,fs,rms):
    x=np.asarray(pulse,float)
    y=np.asarray(received,float)
    if x.ndim!=1 or y.ndim!=1 or not np.isfinite(y).all() or not np.isfinite(x).all() or fs<=0 or rms<0 or origin<0:
        raise ValueError('Finite mono input, known clock and nonnegative noise required')
    stop=min(int(stop),len(y)-origin-len(x))
    start=max(1,int(np.ceil(start)))
    if stop<start or not x.size or x@x<=1e-18:
        return Diagnostics((),0.,np.zeros(max(1,stop+1)),start,stop)
    solver=Search(y,x,origin,start,stop,fs,rms)
    cross=solver.cross(y)
    lags,gains,power=solver.solve(cross,solver.sigma)
    ac=signal.correlate(x,x,mode='full',method='fft')[len(x)-1:]/(x@x)
    sidelobe=float(abs(ac[signal.find_peaks(abs(ac))[0]]).max(initial=0))
    reflected=y[origin:].copy()
    reflected[:len(x)]-=gains[0]*x
    curve=abs(signal.correlate(reflected,x,mode='valid',method='fft')[:stop+1])/(x@x)
    arrivals=[Arrival(float(l),float(g)) for l,g in zip(lags[1:],gains[1:])]
    if not arrivals:
        return Diagnostics((),sidelobe,curve,start,stop)
    n=REPEATS if rms>0 else 0
    counts=np.zeros(len(arrivals),int)
    rng=np.random.default_rng(int.from_bytes(sha256(y.astype('<f8',copy=False).tobytes()).digest()[:16],'little'))
    for _ in range(n):
        noisy=y+rng.normal(0,rms,y.shape)
        ll,gg,_=solver.solve(solver.cross(noisy),solver.sigma*np.sqrt(2))
        other=[Arrival(l,g) for l,g in zip(ll[1:],gg[1:])]
        for i in pair_matches(arrivals,other,fs):
            counts[i]+=1
    out=[]
    for item,k,(c,b,rival) in zip(arrivals,counts,solver.evidence(cross,lags,power)):
        stability=int(k)/n if n else 1.
        # Give the stability and reconstruction families equal log weight.
        score=float(np.sqrt(stability*np.sqrt(c*b)))
        out.append(JointPeak(item.lag,item.gain,score,c,b,stability,int(k),n,rival))
    return Diagnostics(tuple(out),sidelobe,curve,start,stop)


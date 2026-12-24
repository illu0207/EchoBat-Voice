"""Acoustic instrument inside the virtual crystal. The simulator owns the
reflector geometry. Only the View object crosses the imaging boundary."""
from dataclasses import dataclass
import numpy as np
from .dsp.channel import Path,capture,DIRECT_GAIN
from .dsp.noise import white_spectrum
from .dsp.hybrid import calibrated_batch
from .dsp.detect import detect_batch, MIN_DELAY_S
from .dsp.calibrated import DirectCalibration
from .rune_imaging import View

@dataclass(frozen=True)
class Cavity:
    sides: int
    size: float
    rotation: float

    def ranges(self,origin,angles):
        # Rays start inside a hollow reflector. Use nearest forward intersection.
        rays=np.column_stack((np.cos(angles),np.sin(angles)))
        if not self.sides:
            along=rays@origin
            return np.sqrt(along**2+self.size**2-np.dot(origin,origin))-along
        initial=np.pi/4 if self.sides==4 else np.pi/2
        t=self.rotation+initial+np.arange(self.sides)*2*np.pi/self.sides
        normals=np.column_stack((np.cos(t),np.sin(t)))
        forward=rays@normals.T
        plane=self.size*np.cos(np.pi/self.sides)-normals@origin
        return np.divide(plane,forward,out=np.full_like(forward,np.inf),where=forward>1e-8).min(axis=1)

    def record(self,origin,angles,template,reach,noise,profile,rng):
        paths=[(Path(float(d),.78,.08),) if d<=reach else ()
               for d in self.ranges(origin,angles)]
        rec=capture(template,paths,reach,noise,profile,rng)
        return rec.samples,rec.pre,rec.max_lag

def new_cavity(seed):
    rng=np.random.default_rng(seed)
    return Cavity(int(rng.choice([0,3,4])),rng.uniform(.89,1.10),rng.uniform(-.19,.19))

BEAM_COUNT=23

def pose(position,target,second):
    # Scaled mechanical coupling between the bat and the internal probe.
    origin=.14*np.subtract(position,target)
    # Two complementary 220-degree fan sweeps overlap for registration.
    angles=np.deg2rad(np.linspace(-110,110,BEAM_COUNT))+(np.pi if second else 0.)
    return origin,angles

def acquire(cavity,position,target,second,template,reach,noise,profile,seed,mode='Auto'):
    origin,angles=pose(position,target,second)
    profile=profile or white_spectrum(template.fs)
    samples,pre,cap=cavity.record(origin,angles,template,min(reach,1.5),noise,profile,np.random.default_rng(seed))
    args=(samples,template,angles,pre,cap,profile,noise)
    if mode=='Raw':beams=detect_batch(*args,whiten=False)
    else:beams=calibrated_batch(*args)
    return View(tuple(position),tuple(origin),tuple((float(a),float(b.first.distance))
                for a,b in zip(angles,beams) if b.first is not None))

def scan_rune(job,cavity,target,second,seed,filtered):
    scan,truth=job()
    scan.rune_view=acquire(cavity,scan.position,target,second,scan.template,scan.strategy.reach,
        scan.noise_rms,scan.source.noise_profile,seed,scan.routing if filtered else 'Raw')
    return scan,truth


"""Reconstruction from measured ranges in the crystal's local metre frame.
No simulator, map, truth, waveform or pattern imports.
"""
from dataclasses import dataclass
from math import dist
import numpy as np
from scipy.ndimage import binary_dilation

@dataclass(frozen=True)
class View:
    position: tuple       # player position, for the movement check
    origin: tuple         # receiver position in crystal coordinates
    returns: tuple        # (steering angle, measured range) only

    def cloud(self):
        if not self.returns:return np.empty((0,2))
        a,d=np.asarray(self.returns,float).T
        return np.asarray(self.origin)+d[:,None]*np.column_stack((np.cos(a),np.sin(a)))

def ordered(points):
    a=np.arctan2(points[:,1],points[:,0])
    i=np.argsort(a)
    return points[i],np.diff(np.r_[a[i],a[i[0]]+2*np.pi])

def raster(points):
    # Only connect adjacent measurements. Never draw an inferred class template.
    canvas=np.zeros((45,45),bool)
    if not len(points):return canvas
    p,gaps=ordered(points)
    for u,v,gap in zip(p,np.roll(p,-1,axis=0),gaps):
        line=np.linspace(u,v,24 if gap<np.deg2rad(32) else 1)
        x,y=np.rint(22+16*line).astype(int).T
        ok=(x>=0)&(x<45)&(y>=0)&(y<45)
        canvas[y[ok],x[ok]]=True
    return binary_dilation(canvas)

def identify(points):
    # Compare radial variation with distance to 3 or 4 supporting lines.
    # Estimate orientation and scale from the measurements. No bitmap lookup.
    p,gaps=ordered(points)
    if gaps.max()>np.deg2rad(45):return '',0.
    r=np.linalg.norm(p,axis=1)
    a=np.arctan2(p[:,1],p[:,0])
    errors={}
    for n,name in [(0,'RING'),(3,'TRIANGLE'),(4,'DIAMOND')]:
        if n:
            sector=2*np.pi/n
            orientation=np.linspace(0,sector,120,endpoint=False)[:,None]
            residual=(a-orientation+sector/2)%sector-sector/2
            support=r*np.cos(residual)
        else:support=r[None,:]
        centre=np.median(support,axis=1,keepdims=True)
        error=np.abs(support-centre)/np.maximum(centre,1e-6)
        errors[name]=float(np.min(np.mean(np.minimum(error,.4),axis=1)))
    first,second=sorted(errors,key=errors.get)[:2]
    score=1-errors[first]
    return (first if score>=.92 and errors[second]-errors[first]>.035 else ''),score

class RuneImage:
    def __init__(self):
        self.views=[]
        self.layers=[]
        self.clouds=[]
        self.pixels=raster([])
        self.label=''
        self.score=0.
    def add(self,view):
        if self.label or (self.views and dist(view.position,self.views[0][0])<.21):return False
        points=view.cloud()
        if len(points)<9 or not np.isfinite(points).all():return False
        self.views.append((view.position,view.origin))
        self.clouds.append(points)
        self.layers.append(raster(points))
        self.pixels=raster(np.vstack(self.clouds))
        if len(self.views)==2:
            self.label,self.score=identify(np.vstack(self.clouds))
            if not self.label:
                # A bad first observation must not trap the player forever.
                self.views.clear()
                self.clouds.clear()
                self.layers.clear()
                self.pixels=raster([])
                return False
        return True


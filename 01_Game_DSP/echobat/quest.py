"""Quest game rules. The renderer only sees locations for marked objectives and temporary contacts."""
from dataclasses import replace
from math import atan2, cos, sin, dist, hypot, pi
import numpy as np
from scipy import ndimage as ndi
from .mapping import Fusion
from .flight_audit import FlightAudit
from .maze import shortest_route
from .monsters import cell, center, occluded, path_from_position
from .strategy import describe
from .config import METRES_PER_CELL

STAGES = ("Points", "Denoise", "Contour", "Bridge")
TASKS = ("Reveal the hidden gate", "Read the echo glyph", "Break the guardian shield", "Reach the exit")
TEAL = (99, 244, 222)
GOLD = (255, 190, 98)


def pulse_profile(t, floor, peak, mode, noise):
    """Map signal quality into the playable range. This is a game mechanic in metres."""
    base = describe(t, floor, peak, mode, noise)
    relative = np.sqrt(t.energy / max(1,len(t.samples))) * base.amplitude_scale
    level = np.log1p(relative / hypot(.003,noise)) / np.log1p(.22/.005)
    clarity = .32 + .68*(t.bandwidth/(t.bandwidth+1200))**.5
    certainty = 1 - .58*np.clip(t.sidelobe,0,1)
    budget = mode.reach * (.12 + .94*level) * clarity * certainty
    # Sustained tones carry, but short precise transients excite fewer listeners.
    # Amplitude is calibrated against the mic floor. No WAV-name branches.
    carry = .25 + .75*(1-np.exp(-relative/.1))
    carry *= .46 + .54*min(1., t.seconds/.12)
    carry *= 1.35 - .65*float(np.clip(t.sidelobe,0,1))
    ears = min(base.heard_radius, .14 + 5.46*carry)
    return replace(base, reach=float(np.clip(budget,.30,base.reach)), heard_radius=float(ears))


def image_stages(raw, clean):
    """Four products of one acquisition. No geometry or reference map is used."""
    def paint(e, points):
        rgb=np.full((*points.shape,3),(4,11,19),np.uint8)
        rgb[e.free>.08]=(18,57,80)
        rgb[points]=TEAL
        return rgb
    wall=clean.occupied>.08
    edge=ndi.binary_dilation(wall) & ~wall
    outline=paint(clean,edge)
    inferred=np.zeros_like(edge)
    for length in (3,5):
        for shape in ((length,1),(1,length)):
            inferred |= ndi.binary_closing(wall,np.ones(shape,bool))
    inferred &= ~wall & (clean.free<.1)
    bridge=outline.copy()
    bridge[inferred]=GOLD
    return (paint(raw,raw.occupied>0),paint(clean,wall),outline,bridge),inferred


def glyphs():
    y,x=np.mgrid[-22:23,-22:23]
    return {"RING": (x*x+y*y<=18**2)&(x*x+y*y>=10**2),
            "DIAMOND": abs(x)+abs(y)<=19,
            "TRIANGLE": (y>=-19)&(y<=14)&(abs(x)<=(y+20)*.58)}


SYMBOLS=glyphs()


class Glyph:
    """Virtual inscription sampled in two views. Only measured pixels enter the matcher."""
    def __init__(self, pattern):
        self.pattern=pattern
        self.pixels=np.zeros_like(pattern)
        self.views=[]
        self.label=''
        self.score=0.

    def expose(self,scan,beams):
        pose=(scan.position,scan.aim)
        for p,a in self.views:
            if dist(p,pose[0])<.21 and cos(a-pose[1])>cos(pi/5):
                return False
        if len(self.views)>=2:
            self.views.clear()
            self.pixels.fill(False)
        y,x=np.indices(self.pixels.shape)
        stripe=(x<=24) if not self.views else (x>=20)
        # Narrow returns preserve more detail. Beam strengths modulate readout.
        sigma=min(2.8,scan.strategy.resolution*7)
        reflectance=ndi.gaussian_filter(self.pattern.astype(float),sigma)
        strengths=[b.first.confidence for b in beams]
        gain=np.interp(y.ravel(),np.linspace(0,44,len(strengths)),strengths).reshape(x.shape)
        self.pixels |= stripe & (reflectance*(.8+.2*gain)>.46)
        self.views.append(pose)
        mask=ndi.binary_closing(self.pixels,iterations=1)
        contour=mask ^ ndi.binary_erosion(mask)
        def match(target):
            boundary=target ^ ndi.binary_erosion(target)
            iou=(target & mask).sum()/max(1,(target|mask).sum())
            overlap=(contour & ndi.binary_dilation(boundary)).sum()/max(1,contour.sum())
            return .75*iou+.25*overlap
        scores=sorted(((match(t),name) for name,t in SYMBOLS.items()), reverse=True)
        self.score,label=scores[0]
        if len(self.views)==2 and self.score>=.82 and self.score-scores[1][0]>.09:
            self.label=label
        return True


class Quest:
    def __init__(self,game,difficulty):
        path=shortest_route(game._maze)
        self.stations=[path[round((len(path)-1)*v)] for v in (.22,.49,.77,1.)]
        self.progress=0
        self.opened=False
        self.glyph=Glyph(tuple(SYMBOLS.values())[int(np.sum(game._maze.walls))%3])
        self.locks={}
        self.lock_time={"Easy":7., "Normal":5., "Hard":4.}[difficulty]
        self.speed={"Easy":.68, "Normal":.84, "Hard":1.}[difficulty]
        self.cooldown={"Easy":1.55, "Normal":2., "Hard":2.5}[difficulty]
        self.maps={(f,c):Fusion(game.size) for f in (False,True) for c in (False,True)}
        self.products={}
        self.ink=np.zeros_like(game.fusion.observed)
        self.scored=game.fusion
        self.audit=FlightAudit()
        self.report_data=None
        self.last_profile=None
        self.previous_profile=None
        self.stage=0
        self.frame=0
        self.chime=''
        self.stuns=0
        self.charges=0
        self.warning=0.
        self.guide=False
        self.trail=[]
        self.route_key=None
        self.photo_cache=None

    @property
    def target(self):
        return center(self.stations[self.progress])

    def hint(self,game):
        if self.progress==3:
            return "All three crystals restored. Fly to the exit."
        if self.opened:
            return "Seal broken. Fly onto the crystal to collect it."
        if dist(game.position,self.target)>1.32 or occluded(game._maze,game.position,self.target):
            return "Follow the beacon. Get within 1.3 m with a clear view."
        if self.progress==0:
            return "Aim here or use Q for 360. Clap or click for fine detail."
        if self.progress==1:
            if len(self.glyph.views)==1:
                return "Move half a cell or turn 36 degrees. Scan the glyph again."
            return "Scan the glyph twice from different positions or angles."
        if -1 in self.locks:
            return "Locked! Fist then palm, or J for an assisted shockwave."
        return "Scan the guardian first. Use Q for a full sweep."

    def view(self,game):
        # Switching layers never counts a second acquisition.
        game.enhancement=self.stage!=0
        game.fusion=self.maps[game.filtering,game.enhancement]

    def observe(self,game,scan,filtered,targets):
        self.previous_profile=self.last_profile
        self.last_profile=(scan.strategy,scan.template.bandwidth,scan.template.seconds,
                           scan.source.origin,scan.mode.arc)
        self.frame+=1
        self.scored.update(scan.variants[game.published_settings])
        for k,e in scan.variants.items():
            self.maps[k].update(e)
        for f in (False,True):
            self.products[f]=image_stages(scan.variants[f,False],scan.variants[f,True])
        self.ink |= scan.variants[filtered,False].observed
        self.view(game)
        valid=[b for b in scan.beams(filtered) if b.first is not None and b.first.confidence>=.18]
        if not valid:
            return
        def illuminate(p,limit):
            # Game interaction is gated by measured beams. Wall truth never supplies a range.
            d=dist(scan.position,p)
            if d>min(limit,scan.strategy.reach) or occluded(game._maze,scan.position,p):
                return False
            bearing=atan2(p[1]-scan.position[1],p[0]-scan.position[0])
            return any(d<.25 or (cos(b.receiver.angle-bearing)>.94 and b.first.distance+.24>=d)
                       for b in valid)

        for i,p in enumerate(targets):
            if illuminate(p,2.6):
                self.locks[i]=(p,self.lock_time)
        if self.progress==3 or self.opened or not illuminate(self.target,1.32):
            if self.locks:
                game.notify("Target lock  /  Shockwave amplified")
            return
        if self.progress==0:
            if scan.strategy.resolution>.13 or len(valid)<2:
                game.notify("Gate needs two clear returns and resolution below 13 cm",2)
                return
            self.opened=True
        elif self.progress==1:
            if not self.glyph.expose(scan,valid):
                game.notify("Same view. Move 0.21 m or turn at least 36 degrees",2)
                return
            self.opened=bool(self.glyph.label)
            if not self.opened:
                game.notify("Partial glyph  /  Change viewpoint and scan again",2)
                return
        else:
            self.locks[-1]=(self.target,self.lock_time)
            game.notify("Guardian locked  /  Open your palm after a fist",2)
            self.chime='lock'
            return
        self.chime='open'
        game.notify("Seal open  /  Collect the crystal",2)

    def shock(self,game):
        self.charges+=1
        if self.progress==2 and -1 in self.locks and dist(self.target,game.position)<=2.6 and not occluded(game._maze,game.position,self.target):
            self.opened=True
            del self.locks[-1]
            self.chime='open'
            return True
        self.chime='shock'
        return False

    def tick(self,game,dt,old):
        for item,(p,t) in list(self.locks.items()):
            if t<=dt:
                del self.locks[item]
            else:
                self.locks[item]=(p,t-dt)
        for fusion in (*self.maps.values(),self.scored):
            fusion.balance *= np.exp(-dt/game.memory_seconds)
        if game.status=='loss':
            return
        if game.status=='victory' and self.progress<3:
            game.status='playing'
            game.notify("Exit sealed  /  Restore all three crystals first")
        if self.progress<3 and cell(game.position)==self.stations[self.progress]:
            if self.opened:
                self.progress+=1
                self.opened=False
                game.collected=self.progress
                game.health=min(game.max_health,game.health+1)
                game.energy=game.max_energy
                game.hit_cooldown=1.
                self.chime='collect'
                game.notify(f"Crystal {self.progress}/3  /  Energy restored  +1 HP",2)
            elif self.progress==0:
                game.position=old
                game.notify("Hidden gate  /  Scan with a short sharp sound")
        if self.guide:
            k=cell(game.position),self.progress
            if k!=self.route_key:
                self.trail=path_from_position(game._maze,game.position,self.stations[self.progress])
                self.route_key=k
        self.warning=max(0.,self.warning-dt)
        if any(not m.stunned and dist(m.position,game.position)<.94 and
               not occluded(game._maze,game.position,m.position) for m in game.monsters):
            if not self.warning:
                self.chime=self.chime or 'danger'
                self.warning=1.25

    def photograph(self,rgb,won=False):
        from PIL import Image
        key=(self.frame,self.progress,won)
        if self.photo_cache and self.photo_cache[0]==key:
            return self.photo_cache[1:]
        photo=Image.fromarray(rgb)
        photo.thumbnail((480,384))
        values=np.array(photo,dtype=float)
        gray=values@np.array([.299,.587,.114])
        edges=np.hypot(ndi.sobel(gray,0),ndi.sobel(gray,1))
        base=np.clip(edges/4,0,95)[:,:,None]*np.array([.24,.8,1.])+[4,10,19]
        # Persistent scan coverage spreads locally, one restoration pass per crystal.
        width=max(2,round(len(self.ink)*(.025+.035*self.progress)))
        mask=ndi.binary_dilation(self.ink,iterations=width)
        alpha=np.asarray(Image.fromarray(mask.astype('f')).resize(photo.size,Image.Resampling.BILINEAR))
        alpha=np.clip(alpha,0,1)
        if won:
            alpha=np.ones_like(alpha)
        color=alpha[...,None]
        restored=np.uint8(np.clip(base*(1-color)+values*color,0,255))
        self.photo_cache=key,restored,float(alpha.mean())
        return self.photo_cache[1:]


"""Stationary seal guardian and play cues. Read existing sonar decisions only."""
from math import dist,cos,sin,pi,hypot
from time import perf_counter
from functools import lru_cache
import pygame as pg
from .monsters import center,occluded
from .lumen_art import light
from .game import SPEED,collides
from .gothic import GOLD,VIOLET,AQUA,WHITE

class Warden:
    warning_time=2.5
    radius=.28
    def __init__(self,q):
        self.q=q
        self.position=center(q.stations[2])
        self.contact=-10.
        self.defeat=None
        self.shields=2
        self.fracture=-10.
        self.reset_cast()
    def reset_cast(self):
        self.remaining=7.5 if self.shields==2 else 6.5
        self.mark=None
        self.blast=None
        self.afterglow=0.
    def advance(self,g,dt):
        if not (self.active and self.q.active and g.status=='playing'):return
        self.afterglow=max(0.,self.afterglow-dt)
        self.remaining-=dt
        if self.remaining<=self.warning_time and self.mark is None:
            # A ground-targeted strike never follows the player after telegraphing.
            self.mark=tuple(g.position)
        if self.remaining>1e-8:return
        self.blast=self.mark
        self.mark=None
        self.afterglow=.65
        self.remaining=7.5 if self.shields==2 else 6.5
        if g.presentation or (g.demo and g.options.infinite_health):
            g.notify('Demo protection   /   No damage',1.)
        elif dist(g.position,self.blast)>self.radius or occluded(g._maze,self.position,g.position):
            g.notify('Dodged!',1.)
        elif g.hit_cooldown<=0:
            g.health=max(0,g.health-1)
            g.monster_hits+=1
            g.hit_cooldown=1.2
            g.notify('Ground strike   /   -1 HP',1.)
            if not g.health:g.status='loss'
    @property
    def active(self):
        return self.q.progress==2 and not self.q.opened
    def intercept(self,g,motion,dt):
        if not self.active or not any(motion):return motion
        x,y=g.position
        step=SPEED*min(.05,max(0.,dt))/max(1.,hypot(*motion))
        nx=x+step*motion[0]
        if collides(g._maze,nx,y):nx=x
        ny=y+step*motion[1]
        if collides(g._maze,nx,ny):ny=y
        d=dist((nx,ny),self.position)
        if d<.32 and d<dist(g.position,self.position):
            self.contact=g.elapsed
            return (0,0)
        return motion
    def update(self,g):
        if self.defeat is None and (self.q.progress>2 or self.q.progress==2 and self.q.opened):
            self.defeat=g.elapsed

def aimed(g):
    x,y=g.position
    u,v=g.quest.target
    d=hypot(u-x,v-y)
    return d<.25 or g.scan_mode!='Directional' or ((u-x)*cos(g.aim)+(v-y)*sin(g.aim))>=.94*d

def next_step(a):
    g=a.game;q=g.quest
    if q.progress==3:return 'Follow the blue ring to the exit.'
    if q.opened:return 'Seal broken   /   Press Enter to collect' if getattr(q,'awaiting_enter',False) else 'Seal broken   /   Automatically collecting'
    if getattr(g,'scan_muted',False) and q.active and -1 not in q.locks:return 'Press X to resume scanning.'
    d=dist(g.position,q.target)
    blocked=occluded(g._maze,g.position,q.target)
    if q.progress==2 and -1 in q.locks:
        if d>2.6 or blocked:return 'Get closer with a clear path to the shield.'
        if g.attack_wait>0:return f'Shockwave recharging   {g.attack_wait:.1f} s'
        if a.team.fist_until>perf_counter():return 'Open your palm now!   /   J to strike'
        return 'Make a fist, then open your palm   /   J' if a.team.cam else 'Press J to strike or G for hand gestures.'
    if d>1.8:return 'Enter the crystal ring.   H shows the route.'
    if blocked:return 'A wall blocks the seal.   H shows the route.'
    if not q.active:
        if q.progress==2:return 'Press E to face the Dreadguard.' if q.guardian.shields==2 else 'Press E to resume   /   One shield left.'
        return 'Press E to start the puzzle.'
    scan='Press Space' if g.offline else 'Hold V and clap' if a.listen=='Hold V' else 'Clap'
    if q.progress==1 and not g.offline:
        scan='Hold V and sound' if a.listen=='Hold V' else 'Make a sound'
    if q.progress!=1 and g.offline and a.offline_name not in ('Clap','Tongue click'):scan='Press 1 then Space'
    if q.progress==1 and len(q.glyph.views)==1:
        p,angle=q.glyph.views[0]
        if dist(p,g.position)<.21:
            return 'Move to the cyan ring.' if getattr(a,'field',None) and a.field.cues.spot else 'Move a little, then scan again.'
    if q.progress==0:
        return 'Press Space to charge the crystal.' if g.offline else 'Hold V and make a sound.' if a.listen=='Hold V' else 'Make a sound to charge the crystal.'
    if q.progress==1:
        return scan+(' for the second view.' if len(q.glyph.views)==1 else ' to start the rune scan.' if not q.glyph.views else ' to retry with a sharper sound.')
    return scan+(' to lock the first shield.' if q.guardian.shields==2 else ' again to lock the final shield.')

INK=(9,9,24)
CARMINE=(190,35,65)
FIRE=(255,100,81)
BRASS=(191,123,55)
IRON=(56,65,101)
STEEL=(141,167,204)

@lru_cache(maxsize=48)
def sprite(knight,phase,locked):
    # Supersample the armour and pointed silhouette before displaying at game size.
    s=pg.Surface((384,384),pg.SRCALPHA)
    def poly(col,*pts,edge=INK):
        p=[(192+x*4,192+y*4) for x,y in pts]
        pg.draw.polygon(s,col,p)
        if edge:pg.draw.lines(s,edge,True,p,4)
    v=round(4*sin(phase*pi/6))
    for k in (-1,1):
        def side(col,*p,edge=INK):
            poly(col,*[(k*x,y) for x,y in p],edge=edge)
        if knight:
            side((68,27,74),(1,-17),(18,-15),(27,24),(19,19),(17,31),(1,21),edge=VIOLET)
            side(IRON,(4,5),(14,6),(15,24),(19,28),(3,28),edge=STEEL)
            side(BRASS,(6,-19),(20,-34),(18,-22),(9,-10),edge=GOLD)
            side(IRON,(2,-12),(18,-19),(28,-9),(23,-3),(4,-3),edge=GOLD)
            side(STEEL,(10,-12),(18,-17),(25,-11),(18,-13),edge=None)
            side(IRON,(0,-32),(11,-26),(10,-13),(0,-6),edge=GOLD)
            side(STEEL,(1,-30),(9,-25),(2,-23),edge=None)
            side(INK,(0,-20),(10,-23),(9,-17),(0,-14))
            side(AQUA if locked else FIRE,(1,-18),(9,-21),(7,-18),(2,-16),edge=None)
        else:
            side((90,11,44),(6,-8),(20,-13),(34,-16+v),(27,-4+v),(30,2+v),(20,0),(17,8),(6,6),edge=FIRE)
            side(CARMINE,(7,-6),(28,-12+v),(17,-5),(17,4),edge=None)
            side((55,10,41),(0,0),(14,2),(12,12),(16,22+v),(7,17),(1,28-v),edge=CARMINE)
            side(INK,(2,-10),(15,-23),(14,-9),(10,-3),edge=FIRE)
    if knight:
        c=AQUA if locked else GOLD
        poly(IRON,(0,-12),(19,-6),(16,12),(0,26),(-16,12),(-19,-6),edge=c)
        poly(INK,(0,-8),(15,-3),(12,10),(0,21),(-12,10),(-15,-3),edge=BRASS)
        poly(AQUA if locked else (255,56,70),(0,-4),(7,5),(0,16),(-7,5),edge=WHITE)
        poly(WHITE,(0,-3),(0,8),(-5,5),edge=None)
        if locked:
            for k in (-1,1):
                poly(AQUA,(k*6,6),(k*12,2),(k*11,6),(k*18,3),(k*10,9),edge=None)
    else:
        poly(INK,(0,-16),(13,-10),(15,2),(8,12),(0,16),(-8,12),(-15,2),(-13,-10),edge=FIRE)
        for k in (-1,1):
            poly((255,45,55),(k*2,0),(k*12,-6),(k*9,3),(k*4,4),edge=None)
            poly((255,238,164),(k*5,1),(k*10,-2),(k*7,2),edge=None)
            poly(WHITE,(k*3,8),(k*7,7),(k*4,12),edge=None)
    return pg.transform.smoothscale(s,(96,96))

def draw(s,p,t,knight=False,locked=False,small=False,recoil=False):
    phase=int(t*10)%12
    x,y=map(round,p)
    y+=round(2*sin(t*4))
    if recoil:x+=round(3*sin(t*60))
    light(s,x,y,46,(37,18,65) if knight else (75,7,17))
    icon=sprite(knight,phase,locked)
    if knight and not small:
        from .boss_art import aura
        aura(s,x,y,t,locked)
        icon=pg.transform.smoothscale(icon,(138,138))
    if small:icon=pg.transform.smoothscale(icon,(58,58))
    s.blit(icon,icon.get_rect(center=(x,y)))


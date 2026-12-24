"""Quest guidance, cosmetic effects and opt-in camera warm-up."""
from math import atan2,pi,dist,cos,sin
from time import perf_counter
import numpy as np
import pygame as pg
from .gothic import label,action,AQUA,GOLD,VIOLET,WHITE,SILVER,SLATE,DUSK
from .monsters import occluded
from .game import collides
from .ui_draw import fit_array
from . import warden

RED=(255,123,103)
def menu(a):
    if a.more:return
    def size():
        if a.size_override==13:
            a.update_setting('size_override',getattr(a,'prior_size',None))
        else:
            a.prior_size=a.size_override
            a.update_setting('size_override',13)
    small=a.size_override==13
    action(a,'Small maze','Small   13 x 13' if small else f'Maze   {a.maze_size} x {a.maze_size}   >',(473,757,195,51),size,small,18)
    t=a.team
    def preflight():
        a.warm=not a.warm
        if a.warm:t.toggle()
        else:t.stop_hand()
    action(a,'Prepare camera','Camera on' if t.cam else 'Starting...' if a.warm else 'Start camera',(681,757,214,51),preflight,a.warm,18)
    if a.warm or t.hand_error:
        msg=t.hand_error or ('Camera ready  /  Click to stop' if t.cam else 'Opening camera...')
        label(a.screen,msg,788,731,17,GOLD,limit=389)

def hand_status(t):
    if t.hand_error:return t.hand_error
    if t.camera_start:return 'Starting camera...'
    if t.frame is None:return 'Waiting for camera'
    if t.landmarks is None:return t.hand or 'Show your whole hand'
    h,w=t.frame.shape[:2]
    p=t.landmarks/np.array([w,h])
    if p.min()<.035 or p.max()>.965:return 'Move hand to center'
    if max(np.ptp(p,axis=0))<.16:return 'Move hand closer'
    return 'Ready   '+t.hand.split('  /')[0]

def second_spot(g):
    q=g.quest
    if not q or q.progress!=1 or q.opened or len(q.glyph.views)!=1:return
    p,_=q.glyph.views[0]
    x,y=p
    for r in (.30,.25,.22,.4):
        for j in range(16):
            a=j*pi/8
            v=x+r*cos(a),y+r*sin(a)
            if not .28<=dist(v,q.target)<=1.78 or occluded(g._maze,v,q.target):continue
            if all(not collides(g._maze,x+u*(v[0]-x),y+u*(v[1]-y)) for u in (.2,.4,.6,.8,1.)):return v

def danger(g):
    return min((m for m in g.monsters if not m.stunned and dist(g.position,m.position)<.94 and
                not occluded(g._maze,g.position,m.position)),key=lambda m:dist(g.position,m.position),default=None)

def pan(g,cue):
    m=danger(g)
    if m is None:return cue
    v=np.clip((m.position[0]-g.position[0])/max(.05,dist(g.position,m.position)),-1,1)
    return cue*np.array([1-.67*v,1+.67*v],dtype=cue.dtype)

def arrow(s,p,a,r,c,n=10):
    x,y=p
    def pt(d,b):return round(x+d*cos(a)-b*sin(a)),round(y+d*sin(a)+b*cos(a))
    pg.draw.polygon(s,c,[pt(r+n,0),pt(r-n,-n*.75),pt(r-n*.51,0),pt(r-n,n*.75)])

def rank(g):
    if g.status!='victory':return 'Incomplete'
    hits=g.collisions+g.monster_hits
    return 'S' if hits==0 else 'A' if hits<=2 else 'B' if hits<=5 else 'C'

class Cues:
    def __init__(self,a):
        self.a=a
        self.progress=a.game.quest.progress if a.game.quest else 0
        self.take=-10
        self.break_at=-10
        self.spot=None
        self.restore=None
        self.last_hint=''
        self.until=0
        self.peak=0
        self.quiet=0
        self.last_scan=-10
    def note(self,text):
        self.last_hint=text
        self.until=self.a.game.elapsed+1.25
    def observe(self,block):
        self.peak=max(self.peak,float(np.std(block)))
    def listen(self,armed,captured):
        a=self.a;g=a.game;d=a.microphone.detector
        peak,self.peak=self.peak,0
        if not armed or captured or d.active or d.calibrating or d.cooldown or g.pending or g.scan_cooldown:
            self.quiet=0
            return
        if d.overlong:self.note('Pause between sounds')
        elif peak>=d.threshold:self.note('Brief sound   /   Try a sharper clap')
        elif peak>max(2*d.floor,d.threshold*.38):
            self.quiet+=1
            if self.quiet>=2:self.note('Below mic threshold   /   Clap closer')
        else:self.quiet=0
    def scan(self,sc):
        g=self.a.game;q=g.quest
        self.last_scan=g.elapsed
        self.until=0
        self.spot=second_spot(g)
        valid=sum(b.first is not None and b.first.confidence>=.18 for b in sc.beams(g.published_settings[0]))
        if not valid:self.note('No clear echo   /   Aim at a nearby wall and clap')

    def update(self):
        g=self.a.game;q=g.quest
        if not q:return
        if q.progress>self.progress:
            self.take=g.elapsed
            self.progress=q.progress
            self.until=0
        if q.progress==2 and q.opened and self.break_at<0:self.break_at=g.elapsed
    def compass(self):
        a=self.a;g=a.game;q=g.quest;s=a.screen
        if not q:return
        d=dist(g.position,q.target)
        x,y=349,61
        pg.draw.circle(s,DUSK,(x,y),37)
        pg.draw.circle(s,SLATE,(x,y),37,2)
        from .beacon import waypoint
        goal=waypoint(g)
        ang=atan2(goal[1]-g.position[1],goal[0]-g.position[0])
        ink=AQUA if q.opened or q.progress==3 else VIOLET
        arrow(s,(x,y),ang,28,ink,8)
        pg.draw.circle(s,ink,(x,y),5)
    def effects(self):
        a=self.a;g=a.game;q=g.quest;s=a.screen
        if not q or g.full_map_visible:return
        t=g.elapsed;p=a.game_position(g.position)
        m=None if q.active else danger(g)
        if m:
            ang=atan2(m.position[1]-g.position[1],m.position[0]-g.position[0])
            arrow(s,p,ang,60+4*sin(12*t),RED,12)
            pg.draw.arc(s,RED,(p[0]-48,p[1]-48,96,96),-ang-.45,-ang+.45,4)
        if q.active and self.spot and q.progress==1 and len(q.glyph.views)==1 and not q.opened:
            start,b=q.glyph.views[0]
            if dist(start,g.position)<.21:
                x,y=a.game_position(self.spot)
                pg.draw.circle(s,AQUA,(x,y),round(18+3*sin(t*6)),2)
                pg.draw.circle(s,WHITE,(x,y),5,1)
                label(s,'Move here',x,y+39,16,AQUA)
        z=(t-self.break_at)/.78
        if 0<=z<1:
            x,y=a.game_position(q.guardian.position)
            # Split the actual guardian sprite into rising, fading strips.
            icon=pg.transform.smoothscale(warden.sprite(True,0,True),(144,144))
            for k in range(12):
                strip=icon.subsurface((k*12,0,12,144)).copy()
                strip.set_alpha(int(255*(1-z)**2))
                s.blit(strip,(x-72+k*12+(k-5.5)*7*z,y-72-(36+17*(k%4))*z))
            for j in range(24):
                b=j*2.4
                r=24+z*(56+9*(j%6))
                u=x+r*cos(b);v=y+r*sin(b)+z*z*62
                size=(1-z)*(5+j%6)
                pg.draw.polygon(s,(GOLD,AQUA,VIOLET)[j%3],[(u+size*cos(b+i*2.1+5*z),v+size*sin(b+i*2.1+5*z)) for i in range(3)])
        z=(t-self.take)/.88
        if 0<=z<1:
            x,y=p
            for j in range(26):
                b=2*pi*j/26+z*2;r=(24+z*78)*(1+.13*sin(7*j))
                pg.draw.circle(s,AQUA if j%2 else GOLD,(x+r*cos(b),y+r*sin(b)),max(1,int(4*(1-z))))
            if not q.active:label(s,'Energy restored',x,y-45-31*z,18,AQUA)
    def photo(self,q):
        a=self.a
        if a.game.status!='victory':return q.photograph(a.rgb)
        if self.restore is None:
            old,f=q.photograph(a.rgb)
            new,_=q.photograph(a.rgb,True)
            self.restore=(perf_counter(),old,new,f)
        start,old,new,f=self.restore
        z=min(1.,(perf_counter()-start)/1.65)
        if z>=1:return new,1.
        cut=int(new.shape[1]*(z*z*(3-2*z)))
        frame=old.copy()
        frame[:,:cut]=new[:,:cut]
        frame[:,cut:cut+2]=AQUA
        return frame,f


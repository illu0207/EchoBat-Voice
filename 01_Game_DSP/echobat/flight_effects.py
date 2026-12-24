"""Continuous visual encoding of the signal used by the actual sweep."""
from math import atan2,dist,sin,cos,pi,exp,log1p,sqrt
from colorsys import hsv_to_rgb
from dataclasses import dataclass
import pygame as pg
from .lumen_art import light
from .night_bat import bat
from .ui_draw import ICE, AMBER, CYAN
LILAC=(193,159,254)

@dataclass(frozen=True)
class Ink:
    colour:tuple
    level:float
    width:float
    trail:float
    spacing:float
    ripple:float

def style(bandwidth,centroid,seconds,rms,resolution,sidelobe):
    # Smooth, bounded controls in physical units. No class or source metadata.
    b=max(0.,bandwidth)
    c=max(0.,centroid)
    detail=b/(b+1400.)
    pitch=c/(c+1200.)
    tone=max(0.,min(1.,sidelobe))
    hue=(.055+.51*pitch+.17*detail+.21*tone)%1.
    colour=tuple(round(255*k) for k in hsv_to_rgb(hue,.68-.34*detail,1.))
    level=.23+.77*(1-exp(-max(0.,rms)*9.))
    width=.008+.13*(1-exp(-max(0.,resolution)*3.2))
    return Ink(colour,level,width,.08+seconds*3.8,.115-.07*pitch, .12+.82*tone)

def ink_for(w):
    return style(w.bandwidth,w.centroid,w.duration,w.rms,w.resolution,w.sidelobe)

def scan_ink(scan):
    t=scan.template
    return style(t.bandwidth,t.centroid,t.seconds,scan.source.rms,scan.strategy.resolution,t.sidelobe)

def tint(c,k):
    return tuple(min(255,max(0,round(v*k))) for v in c)

# Display time is expanded uniformly across all beams of one emission.
CHARGE=.10
LEG=.325
RETURN_END=CHARGE+2*LEG

def flight_motion(a,dt):
    g=a.game
    if g.blind:return
    now=g.position
    delta=g.aim-a.heading
    a.heading+=atan2(sin(delta),cos(delta))*(1-exp(-19*dt))
    if not a.tail or dist(now,a.tail[-1][0])>.02:
        a.tail.append((now,0.))
    a.tail=[(pos,t+dt) for pos,t in a.tail if t+dt<.40][-16:]
    a.wing_time+=dt*(1.34 if len(a.tail)>3 else .82)

def flyer(screen,center,g,a=None):
    if a and len(a.tail)>1:
        for side in (-1,1):
            pts=[]
            for pos,t in a.tail:
                x,y=a.game_position(pos)
                w=side*10*(1-t/.4)
                p=(x-w*sin(a.heading),y+w*cos(a.heading))
                if pts:pg.draw.aaline(screen,tint(CYAN,.52*(1-t/.4)),pts[-1],p)
                pts.append(p)
    charge=max([max(0.,1-w.age/.24) for w in g.waves]+[0.])
    size=(60 if g.demo or g.full_map_visible else 106)*(1+.13*charge)
    bat(screen,center,(a.wing_time if a else g.elapsed)+charge*.065,a.heading if a else g.aim,size)
    if g.hit_cooldown>.58:pg.draw.circle(screen,(255,110,130),center,24,2)

def pulse(app,wave,scale):
    ox,oy=app.game_position(wave.position)
    draw_wave(app.screen,wave,scale,ox,oy,app.game.demo)

def draw_wave(screen,wave,scale,ox,oy,demo):
    if wave.reach<=0:return
    def point(a,r):
        return round(ox+scale*r*cos(a)),round(oy+scale*r*sin(a))
    age=wave.age
    ink=ink_for(wave)
    color=ink.colour
    env=wave.envelope or (1.,)
    high=max(1e-9,max(env))
    def level(t):
        x=max(0.,min(1.,t))*(len(env)-1)
        i=int(x)
        return ((1-x+i)*env[i]+(x-i)*env[min(i+1,len(env)-1)])/high
    if wave.echoes is None:
        radius=6+12*level(age%1.)+4*sin(17*age)
        pg.draw.circle(screen,tint(color,ink.level),(ox,oy),round(radius),2)
        return
    # Slowed display clock, shared by outgoing and returning paths.
    if age<CHARGE:
        progress=age/CHARGE
        light(screen,ox,oy,45,(19,58,80))
        for i in range(12):
            p=point(i*pi/6+progress*.6,(40-25*progress)/scale)
            pg.draw.circle(screen,color,p,2)
        pg.draw.circle(screen,color,(ox,oy),round(32-13*progress),2)
        return
    age-=CHARGE
    front=wave.reach*age/LEG
    width=min(16,max(1,round(ink.width*scale)))
    points=[(a,cos(a),sin(a),hit) for a,hit in wave.echoes]
    if demo and age<.86:
        pg.draw.circle(screen,(138,87,48),(ox,oy),max(1,round(scale*wave.heard_radius)),1)
    # The wave train samples the actual time envelope, terminated per beam.
    samples=min(22,max(3,round(ink.trail*scale/3.5)))
    for j in range(samples,-1,-1):
        u=j/samples
        r=front-u*ink.trail
        if r<=0 or r>wave.reach:continue
        power=(.42+.58*level(u))*(.72+.28*cos(2*pi*u*ink.trail/ink.spacing))*(.47+.53*ink.level)
        power=(.51+.49*ink.level) if j==0 else power*.98*(1-u)**.42
        tint1=tint(color,power)
        seg=[]
        def flush():
            if not seg:return
            if len(seg)==1:
                pg.draw.circle(screen,tint1,seg[0],1)
            else:
                if not j:
                    pg.draw.lines(screen,tint(color,.29*ink.level),False,seg,width+4)
                    pg.draw.lines(screen,tint1,False,seg,min(4,width))
                    pg.draw.aalines(screen,tuple(min(255,k+55) for k in tint1),False,seg)
                else:
                    pg.draw.lines(screen,tint1,False,seg,2 if j%2==0 else 1)
            seg.clear()
        for a,dx,dy,hit in points:
            if hit and hit.distance<r:
                flush()
                continue
            # Ripples are restricted to the trailing part of the wave.
            radial=r if not j else max(0.,r-ink.ripple*min(.045,r*.08)*(1+sin(a*11+age*15+j*.24)))
            seg.append((round(ox+scale*radial*dx),round(oy+scale*radial*dy)))
        flush()
    # A trailing set of thin illuminated wavefronts echoes the signal bandwidth.
    # Extents come only from the current pulse, never from a reference wall.
    gap=ink.spacing*3.6
    count=max(3,min(10,round(4+ink.trail*9)))
    delta=(points[1][0]-points[0][0]) if len(points)>1 else 0.
    for j in range(1,count+1):
        r=front-j*gap
        if r<=.05 or r>wave.reach:continue
        gain=(1-.36*j/count)*(.88+.12*level(j/count))*(.86+.14*ink.level)
        tone=tint(color,gain)
        for a,dx,dy,hit in points:
            if hit and hit.distance<r:continue
            span=delta*.47
            p0,p1,p2=point(a-span,r),point(a,r),point(a+span,r)
            pg.draw.lines(screen,tint(color,.18),False,[p0,p1,p2],4)
            pg.draw.aalines(screen,tone,False,[p0,p1,p2])
            if (a*10)%3<1.4:
                pg.draw.line(screen,tone,p0,p1,2)
            if scale>130 and j<5:
                light(screen,*p1,13,(10,41,43))
    for a,dx,dy,hit in points:
        if hit is None or hit.distance>front:continue
        d=hit.distance
        since=max(0,age-LEG*d/wave.reach)
        glow=exp(-2.8*since)*(.42+.58*hit.confidence)
        p=point(a,d)
        weight=max(0.,min(1.,hit.confidence))
        # Only a measured hit can spark. Confidence continuously controls luminance.
        if since<.17:
            age_ratio=since/.17
            flash=(1-age_ratio)*(.22+.78*weight)
            light(screen,*p,24,(22,64,80) if weight>.4 else (10,21,34))
            pg.draw.circle(screen,tint(color,flash),p,3+round(13*age_ratio),1)
            for k in (-1,0,1):
                heading=a+pi+.88*k
                length=(4+11*age_ratio)*(1-.22*abs(k))
                end=(p[0]+cos(heading)*length,p[1]+sin(heading)*length)
                pg.draw.aaline(screen,tint(ICE,flash),p,end)
        if since<.43:pg.draw.circle(screen,tint(color,glow),p,2+width//4)
        ret=2*d-front
        if ret>0:
            strength=.21+.79*weight
            pos=point(a,ret)
            end=min(d,ret+max(.16,21/scale))
            if weight<.4:
                for j in (0,.45,.9):
                    pg.draw.circle(screen,tint(AMBER,strength),point(a,ret+(end-ret)*j),1)
            else:
                light(screen,*pos,17,(91,56,13))
                for k in range(1,8):
                    pg.draw.circle(screen,tint(AMBER,strength*(1-k*.1)),point(a,ret+(d-ret)*k/8),1)
                pg.draw.aaline(screen,tint(AMBER,strength),pos,point(a,end))
            pg.draw.circle(screen,tint(AMBER,strength),pos,2 if weight<.4 else 3)
        elif -ret*LEG/wave.reach<.09:
            pg.draw.circle(screen,tint(AMBER,.28+.62*weight),(ox,oy),15+round(-ret*LEG/wave.reach*170),1)

def impact(s,pos,amount):
    if not 0<=amount<1:return
    power=(1-amount)**.7
    light(s,*pos,44,(66,20,84))
    for k in range(13):
        angle=2*pi*k/13
        reach=(10+36*amount**.6)*(.75+.36*sin(k*53))
        x,y=reach*cos(angle),reach*sin(angle)
        pg.draw.line(s,tint(ICE if k%2 else LILAC,power),
                     (pos[0]+.70*x,pos[1]+.70*y),(pos[0]+x,pos[1]+y),2)
    pg.draw.circle(s,tint(AMBER,power),pos,round(12+19*amount),1)

def shock(screen,origin,radius,progress):
    cx,cy=origin
    fade=1-progress
    for offset in (0,.11,.26):
        r=int(radius*max(0,progress-offset)**.74)
        if r>2:
            pg.draw.circle(screen,tint(LILAC,.42+.58*fade),origin,r,1 if offset else 3)
    for i in range(32):
        a=i*pi/16
        r=radius*(.6+.35*sin(13*a)**2)*progress**.7
        x,y=cos(a)*r,sin(a)*r
        pg.draw.aaline(screen,tint(ICE if i%2 else LILAC,fade),(cx+x,cy+y),(cx+x*.83,cy+y*.83))
        if i%4==0:
            pg.draw.circle(screen,tint(CYAN,fade),(cx+x,cy+y),2)


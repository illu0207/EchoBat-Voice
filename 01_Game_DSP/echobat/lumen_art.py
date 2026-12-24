"""Original articulated sprites, crystal facets and cave illumination."""
from functools import lru_cache
from math import sin,cos,pi
import numpy as np
import pygame as pg
from .resources import ASSETS

AQUA=(112,247,228)
GOLD=(255,204,118)

@lru_cache(3)
def scenery(name):
    if name=='abyss':name='undercroft'
    img=pg.image.load(str(ASSETS/(name+'.png'))).convert()
    return pg.transform.smoothscale(img,(1360,840))

@lru_cache(128)
def halo(radius,colour):
    n=radius*2+1
    s=pg.Surface((n,n))
    q=np.linspace(-1,1,n,dtype=np.float32)**2
    d=q[:,None]+q
    a=np.maximum(0,1-np.sqrt(d))**2
    pg.surfarray.blit_array(s,(a[:,:,None]*colour).astype('uint8'))
    return s

def light(s,x,y,r,c):
    s.blit(halo(r,c),(round(x)-r,round(y)-r),special_flags=pg.BLEND_RGB_ADD)

def spores(s,t,count=65):
    for i in range(count):
        x=round((71*i*i+23*i+65+16*sin(t*.38+i))%1360)
        y=round((i*43+i*i*33-t*(4+i%8))%840)
        k=(.5+.5*sin(i*9+t*.9))**2
        if k<.02:continue
        shade=(255,206,130) if i%4==0 else (97,218,228)
        if k>.56:light(s,x,y,10,(37,24,9) if i%4==0 else (8,34,46))
        pg.draw.circle(s,tuple(int(b*(k*.8+.16)) for b in shade),(x,y),2 if k>.94 else 1)

def curve(a,b,c):
    return [(a[0]*(1-t)**2+2*b[0]*t*(1-t)+c[0]*t*t,
             a[1]*(1-t)**2+2*b[1]*t*(1-t)+c[1]*t*t) for t in (.1,.2,.3,.4,.5,.6,.7,.8,.9,1)]

@lru_cache(96)
def wings(frame,hero=False,enemy=False):
    # Wingtip trails the wrist on the downstroke. Coordinates face upward.
    phase=frame*pi/16
    m=2 if hero else 1.2
    s=pg.Surface((round(274*m),round(194*m)),pg.SRCALPHA)
    def loc(a):return (round((137+side*a[0])*m),round((97+a[1])*m))
    def shape(col,points):
        pts=[loc(a) for a in points]
        pg.draw.polygon(s,col,pts)
        pg.draw.aalines(s,col,True,pts)
    def line(col,pts,width=1):
        pts=[loc(a) for a in pts]
        if width>1:pg.draw.lines(s,col,False,pts,width)
        pg.draw.aalines(s,col,False,pts)
    body=(7,14,36)
    rim=(255,117,134) if enemy else (141,255,239)
    mid=(158,34,82) if enemy else ((23,100,140) if hero else (28,169,193))
    for side in (-1,1):
        stroke=sin(phase)
        follow=sin(phase-.74)
        root=(10,-9)
        wrist=(54+5*stroke,-36-15*stroke)
        tip=(106+20*stroke,-20-46*follow)
        elbow=(27,-11-7*stroke)
        lead=[root]+curve(root,elbow,wrist)+curve(wrist,(83+18*stroke,-54-26*stroke),tip)
        knuckles=[tip,(72+13*stroke,15-23*follow),(46+4*stroke,32-15*follow),(23,42-8*follow),(6,35)]
        tail=[tip]
        for p,q in zip(knuckles,knuckles[1:]):
            tail+=curve(p,((p[0]+q[0])*.5-10,(p[1]+q[1])*.5-21),q)
        shape(body,lead+tail)
        for j,(a,b) in enumerate(zip(knuckles,knuckles[1:])):
            web=tail[j*10:j*10+11]
            spine=(wrist[0]-.6,wrist[1]+4)
            col=tuple(int(v*(.87-j*.11)) for v in mid)
            shape(col,[spine]+web)
            arc=curve(spine,((a[0]+spine[0])*.5+2,(spine[1]+a[1])*.5+6),a)
            shape(tuple(int(v*.57) for v in col),[spine]+arc+web[1:5])
            line(body,[spine]+arc,round(m*2))
            line(mid,web)
            if hero:
                line((54,165,184),[spine]+arc)
        shape(body,[root,elbow,wrist,(19,29),(2,40)])
        line(rim,lead,round(m*1.55))
        line(mid,[(12,0),elbow,wrist],2)
        shape(body,[(6,-9),(22,-36),(19,-14),(12,1)])
        line(rim,[(7,-12),(22,-36),(19,-17)],round(m))
        shape(mid,[(12,-13),(19,-27),(16,-10)])
    side=1
    shape(body,[(-13,-15),(0,-20),(13,-15),(18,3),(11,28),(0,49),(-11,28),(-18,3)])
    shape(mid,[(-11,7),(0,12),(11,7),(0,31)])
    shape(rim,[(0,11),(5,15),(0,24),(-5,15)])
    line(rim,[(-13,-15),(0,-19),(13,-15)],2)
    for side in (-1,1):
        shape((255,197,100) if hero or enemy else rim,[(4,-7),(13,-11),(8,-3),(4,-3)])
    return s

def bat(s,pos,t,angle,size,hero=False,enemy=False):
    rate=1.32 if hero else 3.15
    f=int(t*32*rate)%32
    clip=wings(f,hero,enemy)
    deg=-angle*180/pi-90
    out=pg.transform.rotozoom(clip,deg,size/clip.get_width())
    if not hero:light(s,*pos,46,(66,9,24) if enemy else (7,61,80))
    rect=out.get_rect(center=(round(pos[0]),round(pos[1])))
    if not hero:
        # Bright rim makes the player legible against dark, unscanned space.
        outline=pg.mask.from_surface(out,90).outline()
        if len(outline)>2:
            pg.draw.aalines(s,(255,124,163) if enemy else (149,255,244),True,
                            [(rect.x+x,rect.y+y) for x,y in outline])
        if not enemy:
            out.fill((17,77,92,0),special_flags=pg.BLEND_RGBA_ADD)
    s.blit(out,rect)
    if not hero and not enemy:
        pg.draw.circle(s,(223,255,246),rect.center,3)

def crystal(s,pos,t,r=16,open_=False,gate=False):
    x,y=round(pos[0]),round(pos[1])
    pulse=sin(3*t)
    bright,mid,dim=((221,255,249),AQUA,(28,126,172)) if open_ else ((249,231,255),(191,116,255),(123,35,211))
    light(s,x,y,54 if r>10 else 23,(22,101,104) if open_ else (80,22,123))
    if gate:
        for a in (t,-t*.7):
            for j in range(3):
                pg.draw.arc(s,mid,(x-r-4,y-r-4,2*r+8,2*r+8),a+j*2*pi/3,a+j*2*pi/3+1.7,2)
        pg.draw.circle(s,dim,(x,y),r-3,2)
        return
    y+=round(pulse*2)
    top=(x,y-r)
    left=(x-.65*r,y-r*.1)
    right=(x+.65*r,y-r*.1)
    tip=(x,y+r)
    p=(x-r*.13,y+r*.17)
    for col,pts in [(bright,[left,top,p]),(mid,[p,top,right]),(mid,[p,left,tip]),(dim,[p,right,tip])]:
        pg.draw.polygon(s,col,pts)
    pg.draw.aalines(s,bright,True,[left,top,right,tip])
    if r>=12:
        for i in range(7):
            a=i*2*pi/7+t*.5
            b=r+7+3*sin(i+t*3)
            pg.draw.circle(s,mid,(x+b*cos(a),y+b*sin(a)),1)


"""Visual language for the three active seals."""
from math import sin,cos,pi
from time import perf_counter
import numpy as np
import pygame as pg
from .gothic import label,panel,gem,AQUA,GOLD,SILVER,WHITE,DUSK,SLATE
from .lumen_art import light
from .ember import REVEAL,FLIGHT
from .ui_draw import fit_array

COLORS=((70,177,255),(202,134,255),(255,81,91))
NAMES=('Resonance','Rune','Guardian')

def icon(s,pos,t,k,r=20,won=False):
    x,y=pos;y+=sin(t*3)*2
    c=GOLD if won else COLORS[k]
    light(s,round(x),round(y),int(r*2.6),tuple(v//4 for v in c))
    def at(u,v):return (round(x+u*r),round(y+v*r))
    def poly(ink,*p):pg.draw.polygon(s,ink,[at(*pt) for pt in p])
    dim=tuple(v//2 for v in c)
    poly(dim,(0,-1.2),(.7,-.25),(.53,.54),(0,1.16),(-.53,.54),(-.7,-.25))
    poly(c,(0,-1.2),(.7,-.25),(0,.18),(-.7,-.25))
    poly(WHITE,(0,-1.2),(0,.18),(-.7,-.25))
    poly(c,(0,1.16),(-.53,.54),(-.7,-.25),(0,.18))
    if won:return
    if k==0:
        for j in (1.,1.37):
            d=round(j*r)
            for a in (0,pi):pg.draw.arc(s,c,(x-d,y-d,2*d,2*d),a-.58,a+.58,2)
    elif k==1:
        for j in range(5):
            a=t*.43+j*pi*.4
            u,v=1.27*cos(a),1.27*sin(a)
            poly(c,(u-.16,v),(u+.09,v-.25),(u+.16,v+.18))
        pg.draw.lines(s,DUSK,False,[at(-.53,-.5),at(.16,-.16),at(-.22,.07),at(.54,.52)],2)
    else:
        pg.draw.lines(s,c,True,[at(-1,-.87),at(0,-1.24),at(1,-.87),at(.9,.47),at(0,1.47),at(-.9,.47)],2)

def prompt(a):
    s=a.screen;q=a.game.quest;k=q.progress
    panel(s,(495,577,370,67),True,True)
    icon(s,(544,610),a.game.elapsed,k,15)
    pg.draw.rect(s,WHITE,(586,593,37,34),border_radius=5)
    label(s,'E',604,610,22,DUSK)
    label(s,'Interact   /   '+NAMES[k],642,610,20,WHITE,'left',limit=208)

def palm(s,x,y,opened,ink):
    pg.draw.rect(s,ink,(x-13,y-3,26,20),border_radius=6)
    for i in range(4):
        h=(12,19,22,16)[i] if opened else 7
        pg.draw.rect(s,ink,(x-13+7*i,y-h,5,h+3),border_radius=2)
    pg.draw.line(s,ink,(x-8,y+11),(x-22,y-4) if opened else (x+6,y+1),6)
    if not opened:pg.draw.line(s,DUSK,(x-9,y+3),(x+5,y),2)

def arrow(s,x,y,c):
    pg.draw.line(s,c,(x-13,y),(x+12,y),3)
    pg.draw.lines(s,c,False,[(x+4,y-7),(x+12,y),(x+4,y+7)],3)

def tutor(a,idx):
    g=a.game;q=g.quest;s=a.screen
    k=q.progress;t=g.elapsed;c=COLORS[k]
    panel(s,(1080,149,245,172))
    label(s,'E   Leave puzzle',1202,295,17,SILVER)
    if k==0:
        icon(s,(1247,210),t,k,19)
        for j in range(3):
            z=(t*1.1+j/3)%1
            x=1110+104*z
            pg.draw.arc(s,AQUA,(x-14,193,28,34),-.95,.95,2)
        label(s,'Sound',1142,258,18,WHITE)
        arrow(s,1202,258,AQUA)
        label(s,'Charge',1261,258,18,WHITE)
    elif k==1:
        for j in range(2):
            x=1142+j*120
            color=AQUA if j<len(q.glyph.views) else c
            pg.draw.ellipse(s,color,(x-27,216,54,15),2)
            label(s,str(j+1),x,197,24,color)
        arrow(s,1202,209,GOLD)
        label(s,('Scan here','Move to the ring','Scan again')[idx],1202,258,18,WHITE)
    elif -1 not in q.locks:
        icon(s,(1202,210),t,2,20)
        label(s,'Scan to lock',1202,258,18,WHITE)
    else:
        armed=a.team.fist_until>perf_counter()
        palm(s,1146,208,False,GOLD if not armed else SILVER)
        palm(s,1257,208,True,GOLD if armed else WHITE)
        arrow(s,1202,208,AQUA)
        label(s,'Fist, then open   /   J',1202,258,18,WHITE)

def unlock(a,p,origin):
    q=a.game.quest;t=q.absorb;s=a.screen
    z=min(1,max(0,(t-REVEAL)/FLIGHT))
    z=z*z*(3-2*z)
    x,y=origin;u=x+(p[0]-x)*z;v=y+(p[1]-y)*z-48*sin(z*pi)
    for j in range(16):
        b=j*pi/8+t*.48
        r=24+min(t,.9)*97
        if t<.9:
            pg.draw.line(s,GOLD,(x+r*cos(b),y+r*sin(b)),(x+(r+15*(1-t))*cos(b),y+(r+15*(1-t))*sin(b)),2)
        pg.draw.circle(s,GOLD,(u+31*cos(b),v+31*sin(b)),1+j%2)
    if q.progress!=2 or t>.45:
        rise=min(1,(t-.45)/.45) if q.progress==2 else 1
        icon(s,(u,v+22*(1-rise)),t,q.progress,(26-12*z)*(.55+.45*rise),True)

def reveal(a):
    q=a.game.quest;s=a.screen;t=q.absorb
    if t>=REVEAL:return
    if q.progress==1:
        from .beacon import reconstruction
        reconstruction(a)
    else:
        panel(s,(455,515,450,127),True,True)
        icon(s,(680,556),t,q.progress,21,True)
        label(s,'Resonance   /   100% charged' if not q.progress else 'Guardian defeated',680,609,24,GOLD)


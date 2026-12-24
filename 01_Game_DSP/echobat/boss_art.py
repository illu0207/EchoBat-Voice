"""Dreadguard telegraphs use the same ground coordinates and timer as damage."""
from math import sin,cos,pi,dist
import pygame as pg
from .gothic import label,panel,AQUA,GOLD,WHITE,SILVER,SLATE,DUSK
from .warden import FIRE,CARMINE,BRASS,STEEL,INK
from .lumen_art import light

def aura(s,x,y,t,locked):
    c=AQUA if locked else FIRE
    light(s,x,y,96,(7,38,49) if locked else (82,6,14))
    for j in range(12):
        a=j*pi/6+t*.32
        pg.draw.arc(s,c,(x-59,y-59,118,118),a,a+.36,2)
        r=63+3*sin(3*t+j)
        pg.draw.circle(s,c,(round(x+r*cos(a)),round(y+r*sin(a))),2)
    # Gold edged pauldrons, hanging crimson banners and flanking spikes.
    for k in (-1,1):
        def shape(fill,edge,pts):
            points=[(x+k*u,y+v) for u,v in pts]
            pg.draw.polygon(s,fill,points)
            pg.draw.lines(s,edge,True,points,2)
        shape((95,14,34),CARMINE,[(15,-21),(38,-13),(49,43),(32,30),(27,45),(16,16)])
        shape((49,53,78),GOLD,[(23,-11),(35,-41),(37,-21),(54,-27),(43,-4),(31,2)])
        shape(STEEL,BRASS,[(27,-10),(43,-18),(35,-6)])

def effects(a):
    g=a.game;s=a.screen;b=g.quest.guardian
    x,y=map(round,a.game_position(b.position))
    age=g.elapsed-b.fracture
    if 0<=age<.7 and b.shields:
        f=age/.7
        for j in range(18):
            angle=j*2.4
            r=24+f*(33+9*(j%6))
            u=x+r*cos(angle);v=y+r*sin(angle)+48*f*f
            pg.draw.polygon(s,(AQUA,GOLD,WHITE)[j%3],[(u+9*(1-f)*cos(angle+i*2.1+f*5),v+9*(1-f)*sin(angle+i*2.1+f*5)) for i in range(3)])
    if not g.quest.active or not b.active:return
    point=b.mark if b.mark is not None else b.blast if b.afterglow else None
    if point is None:return
    p=tuple(map(round,a.game_position(point)))
    r=max(5,round(dist(p,a.game_position((point[0]+b.radius,point[1])))))
    warning=b.mark is not None
    t=1-b.remaining/b.warning_time if warning else 1-b.afterglow/.65
    layer=pg.Surface((2*r+8,2*r+8),pg.SRCALPHA)
    o=(r+4,r+4)
    if warning:
        pg.draw.circle(layer,(245,30,52,45+round(28*sin(15*t))),o,r)
        pg.draw.circle(layer,(255,83,71,255),o,r,2)
        pg.draw.arc(layer,(255,202,144),(*[4]*2,2*r,2*r),pi/2,pi/2+2*pi*max(.001,t),4)
        for j in range(8):
            z=j*pi/4
            pg.draw.line(layer,FIRE,[(r+4)+int(r*k) for k in (cos(z),sin(z))],
                         [(r+4)+int(.85*r*k) for k in (cos(z),sin(z))],3)
    else:
        pg.draw.circle(layer,(255,57,42,int(110*(1-t))),o,r)
        pg.draw.circle(layer,(255,218,144,int(255*(1-t))),o,max(3,int(r*t**.4)),4)
        pg.draw.circle(layer,(255,90,47,int(200*(1-t))),o,max(2,int(r*t)),2)
    s.blit(layer,(p[0]-r-4,p[1]-r-4))

def status(a):
    s=a.screen;g=a.game;q=g.quest;b=q.guardian
    panel(s,(30,169,274,176),decor=True)
    label(s,'Dreadguard',166,198,22,GOLD)
    for j in range(2):
        x=52+j*120
        c=(AQUA if -1 in q.locks and j==b.shields-1 else FIRE) if j<b.shields else SLATE
        pg.draw.rect(s,c,(x,224,109,10),border_radius=4)
    label(s,f'{b.shields} / 2   Shields left',166,257,17,WHITE)
    text=f'Locked   /   {q.locks[-1][1]:.1f} s' if -1 in q.locks else 'Scan to lock'
    label(s,text,166,286,18,AQUA)
    label(s,f'Ground strike in {b.remaining:.1f} s',166,318,16,FIRE if b.mark else SILVER)

def alert(a):
    g=a.game;b=g.quest.guardian
    safe=dist(g.position,b.mark)>b.radius
    msg='Demo protection   /   No damage' if g.presentation else 'Safe   /   Stay outside' if safe else 'Move out of the red circle or break the shield!'
    panel(a.screen,(393,108,574,42),True)
    label(a.screen,msg,680,129,19,AQUA if safe or g.presentation else FIRE,limit=550)


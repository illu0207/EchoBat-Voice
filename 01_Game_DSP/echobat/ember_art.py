from math import sin,cos,pi,dist,atan2
import pygame as pg
from .gothic import AQUA,VIOLET,GOLD,WHITE,SLATE,DUSK,label,gem
from . import warden,sigil
from .ember import inside,in_range,RADIUS
from .monsters import occluded
from .lumen_art import crystal,light
from .config import METRES_PER_CELL

RED=(255,92,86)

def circle(a):
    g=a.game;q=g.quest
    if not q or q.progress==3 or g.full_map_visible:return
    s=a.screen;t=g.elapsed
    x,y=a.game_position(q.target)
    p=a.game_position(g.position)
    r=round(RADIUS*a.world_rect().width/(g.size*METRES_PER_CELL))
    live=inside(g)
    if not q.progress and q.active and 0<=t-q.gained_at<.58:
        z=(t-q.gained_at)/.58
        for j in range(6):
            h=max(0,min(1,1.45*z-j*.09))
            u=p[0]+(x-p[0])*h
            v=p[1]+(y-p[1])*h-38*sin(pi*h)
            pg.draw.circle(s,AQUA,(u,v),7-j)
    if dist(p,(x,y))>r+340:return
    ink=AQUA if q.active else GOLD if live else sigil.COLORS[q.progress]
    if not q.opened:
        for j in range(24):
            b=2*pi*j/24
            pg.draw.arc(s,ink,(x-r,y-r,2*r,2*r),b+.02,b+.24,2 if live else 1)
            if not j%2:gem(s,x+r*cos(b),y+r*sin(b),4,ink)
        if live:
            for j in range(8):
                v=t*.48+pi*j/4
                pg.draw.circle(s,ink,(x+43*cos(v),y+43*sin(v)),2)
        if q.progress<2:
            ratio=q.charge/100 if not q.progress else min(1,len(q.glyph.views)/2)
            pg.draw.circle(s,ink,(x,y),34,2)
            if ratio:pg.draw.arc(s,GOLD,(x-36,y-36,72,72),pi/2,pi/2+2*pi*ratio,5)
    else:
        sigil.unlock(a,p,(x,y))

def fight(a):
    g=a.game;s=a.screen;q=g.quest;t=g.elapsed
    if q and q.active:return
    for i,m in enumerate(g.monsters):
        locked=bool(q and i in q.locks)
        can=in_range(g,i,m)
        if not (locked or m.stunned or g.full_map_visible or can):continue
        x,y=a.game_position(m.position)
        if not m.stunned:warden.draw(s,(x,y),t,small=g.full_map_visible)
        if g.full_map_visible:continue
        if locked:
            pg.draw.circle(s,RED,(x,y),37,1)
            for k in range(4):
                b=k*pi/2
                pg.draw.line(s,RED,(x+30*cos(b),y+30*sin(b)),(x+44*cos(b),y+44*sin(b)),3)
        for k in range(2):
            pg.draw.rect(s,DUSK,(x-21+22*k,y-53,21,9))
            pg.draw.rect(s,RED if k<getattr(m,'hp',2) else SLATE,(x-19+22*k,y-51,17,5))
        if can and not g.attack_wait:
            label(s,'Attack!   /   J',x,y-70,17,GOLD)
        elif locked:label(s,f'Locked   {q.locks[i][1]:.1f}s',x,y-70,16,RED)
        elif m.stunned:label(s,'Stunned',x,y-70,16,VIOLET)
    for born,origin,damage,dead in getattr(g,'impacts',[]):
        x,y=a.game_position(origin);z=min(1,(t-born)/.88)
        if dead:
            smoke=pg.Surface((200,200),pg.SRCALPHA)
            for j in range(12):
                b=j*2.4
                pg.draw.circle(smoke,(15,4,24,int(185*(1-z))),(100+35*z*cos(b),100-45*z+29*z*sin(b)),int(19+10*z))
            s.blit(smoke,(x-100,y-100))
            for j in range(25):
                b=j*2.4;r=13+(1-(1-z)**3)*(34+j%8*7)
                u=x+r*cos(b);v=y+r*sin(b)+z*z*44
                pg.draw.line(s,RED if j%3 else GOLD,(u,v),(u+10*(1-z)*cos(b),v+10*(1-z)*sin(b)),2)
        label(s,f'-{damage}',x+25,y-23-50*z,24,GOLD if dead else WHITE)


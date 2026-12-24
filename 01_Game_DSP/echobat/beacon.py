"""Presentation overlays. All rune pixels and points come from accepted measurements."""
import pygame as pg
from math import dist
from .gothic import panel,label,AQUA,GOLD,VIOLET,WHITE,SILVER,SLATE,DUSK
from .monsters import center,cell,path_from_position,occluded,navigation_cell
from .ember import amount
from .rune_channel import BEAM_COUNT

def waypoint(g):
    q=g.quest
    if q.progress==1 and q.active and not q.opened and len(q.glyph.views)==1:
        from .aurora import second_spot
        p=second_spot(g)
        if p is not None and dist(g.position,q.glyph.views[0][0])<.21:return p
    goal=q.stations[q.progress]
    key=(cell(g.position),navigation_cell(g._maze,g.position),goal)
    if getattr(q,'_compass_key',None)!=key:
        q._compass_key=key
        q._compass_path=path_from_position(g._maze,g.position,goal)
    route=q._compass_path
    if len(route)<2:return center(goal)
    # The next bend, not a bearing through the maze. Recenter at a tight corner.
    point=center(route[0])
    for j in range(1,len(route)):
        candidate=center(route[j])
        if occluded(g._maze,g.position,candidate):break
        point=candidate
        if j+1<len(route) and all(a!=b for a,b in zip(route[j-1],route[j+1])):break
    return point

def markers(a):
    g=a.game;q=g.quest;s=a.screen
    for i,station in enumerate(q.stations[:3]):
        x,y=map(round,a.game_position(center(station)))
        ink=AQUA if i<q.progress else GOLD if i==q.progress else VIOLET
        r=14 if g.size<=21 else 10
        dx=r+7 if x<680 else -r-7
        dy=-r-8 if y>180 else r+8
        pg.draw.circle(s,ink,(x,y),r+3,2)
        pg.draw.line(s,ink,(x+dx//2,y+dy//2),(x+dx,y+dy),2)
        pg.draw.circle(s,DUSK,(x+dx,y+dy),r)
        pg.draw.circle(s,ink,(x+dx,y+dy),r,2)
        label(s,str(i+1),x+dx,y+dy,18 if r==14 else 14,ink,bold=True)
    if not q.active:
        panel(s,(31,184,245,169))
        label(s,'Crystal route',50,211,20,GOLD,'left')
        for i,name in enumerate(('Resonance','Rune','Guardian')):
            y=249+37*i
            ink=AQUA if i<q.progress else GOLD if i==q.progress else VIOLET
            label(s,f'{i+1}   {name}',50,y,17,ink,'left')
            label(s,'Done' if i<q.progress else 'Next' if i==q.progress else 'Later',252,y,15,ink,'right')

def meter(s,scan):
    res=scan.strategy.resolution if scan else None
    level={25:1,50:2,100:3}[amount(res)] if scan else 0
    ink=(SILVER,(255,158,110),GOLD,AQUA)[level]
    rank=('','Coarse','Medium','Fine')[level]
    label(s,f'{rank}   /   ~{100*res:.1f} cm' if scan else 'Echo resolution',681,757,17,ink,limit=205)
    for j in range(3):
        pg.draw.rect(s,ink if j<level else SLATE,(593+60*j,773,55,6),border_radius=3)
    label(s,'Smaller gap = finer detail' if scan else 'Scan to measure',681,794,14,WHITE,limit=210)

def draw_cloud(s,xy,r,clouds,outline=None):
    x,y=xy
    pg.draw.circle(s,(6,16,27),xy,r)
    for step in (r//2,r):pg.draw.circle(s,(38,61,75),xy,step,1)
    for dx,dy in ((r,0),(0,r)):
        pg.draw.line(s,(32,51,67),(x-dx,y-dy),(x+dx,y+dy))
    scale=r*.78
    if outline is not None:
        yy,xx=outline.nonzero()
        for u,v in zip(xx,yy):
            pg.draw.circle(s,(106,129,151),(x+round((u-22)*scale/16),y+round((v-22)*scale/16)),2)
    for cloud,ink in zip(clouds,(AQUA,VIOLET)):
        for u,v in cloud:
            pg.draw.circle(s,ink,(x+round(u*scale),y+round(v*scale)),3 if r<110 else 4)

def rune_view(s,gl):
    panel(s,(29,168,291,305),decor=True)
    label(s,'Rune   /   First view',174,196,20,GOLD)
    draw_cloud(s,(174,322),99,gl.clouds,gl.pixels)
    count=sum(map(len,gl.clouds))
    label(s,f'{count} hits   /   {BEAM_COUNT-count} missed' if gl.views else 'Waiting for a scan',174,445,17,AQUA)

def reconstruction(a):
    s=a.screen;q=a.game.quest;gl=q.glyph
    a.shade(138)
    panel(s,(173,164,1014,491),True,True)
    label(s,'Echo reconstruction',680,217,32,GOLD)
    label(s,'Two views of the same crystal',680,256,18,SILVER)
    for i,x in enumerate((355,680,1005)):
        merged=i==2
        clouds=gl.clouds if merged else gl.clouds[:1] if not i else ([],*gl.clouds[1:])
        count=sum(map(len,clouds))
        ink=(AQUA,VIOLET,GOLD)[i]
        label(s,('First scan','Second scan','Fused contour')[i],x,305,21,ink)
        draw_cloud(s,(x,449),120,clouds,gl.pixels if merged else None)
        label(s,f'{count} hits   /   {BEAM_COUNT-count} missed' if not merged else f'{gl.label}    /    {count} points',x,605,19,ink)
    label(s,'+',517,446,42,WHITE)
    label(s,'=',842,446,42,WHITE)


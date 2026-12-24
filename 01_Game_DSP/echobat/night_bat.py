"""Animated bat and wraith sprites for Night Dive."""
from math import sin,cos,pi
from functools import lru_cache
import pygame as pg
from .lumen_art import light,curve

@lru_cache(96)
def pose(frame,turn):
    phase=frame*pi/16
    body=(11,11,27)
    cyan=(141,248,239)
    ink=(20,18,39)
    rim=(194,207,238)
    sprite=pg.Surface((420,336),pg.SRCALPHA)
    def loc(p):return (round((105+side*p[0])*2),round((95+p[1])*2))
    def shape(c,v):
        pts=list(map(loc,v))
        pg.draw.polygon(sprite,c,pts)
        pg.draw.aalines(sprite,c,True,pts)
    def line(c,v,n=1):
        pts=list(map(loc,v))
        pg.draw.lines(sprite,c,False,pts,n)
        pg.draw.aalines(sprite,c,False,pts)
    for side in (-1,1):
        # The wrist leads the wing tip. Flex the web on the upstroke.
        f=sin(phase)
        follow=sin(phase-.83)
        root=(9,6)
        wrist=(37+6*f,-27-16*f)
        tip=(86+9*f,-30-42*follow)
        leading=[root]+curve(root,(23,1),wrist)+curve(wrist,(57+7*f,-57-21*f),tip)
        knuckles=[tip,(64+8*f,-1-25*follow),(48+4*f,13-16*follow),(31,21-9*f),(11,22)]
        edge=[tip]
        for j,(a,b) in enumerate(zip(knuckles,knuckles[1:])):
            edge+=curve(a,((a[0]+b[0])/2-9,(a[1]+b[1])/2-18+j),b)
        shape(ink,leading+edge)
        for j in range(4):
            part=edge[j*10:j*10+11]
            joint=(wrist[0],wrist[1]+2)
            vein=curve(joint,((joint[0]+part[0][0])*.5+1,(joint[1]+part[0][1])*.5-10),part[0])
            shape((92-11*j,63-8*j,130-10*j),[joint]+vein+part)
            shape((130-11*j,97-10*j,160-11*j),[joint]+vein[4:]+part[:4])
            line((32,28,61),[joint]+vein,4)
            line((155,136,188),[joint]+vein,2)
        line(rim,leading,4)
        line((91,85,144),[root]+leading[1:11],6)
        line((161,195,223),edge,3)
        shape(body,[(6,22),(14,23),(22,32),(13,29),(13,39),(5,29)])
    side=1
    pg.draw.ellipse(sprite,body,(167,151,86,103))
    for i in range(15):
        a=i*2*pi/15
        shape(body,[(16*cos(a-.3),9+21*sin(a-.3)),(25*cos(a),10+28*sin(a)),(18*cos(a+.32),7+21*sin(a+.32))])
    dx=turn*7
    for side in (-1,1):
        k=side*dx
        shape(ink,[(k+3,-10),(k+18,-46),(k+23,-28),(k+16,-5)])
        shape((117,75,139),[(k+7,-14),(k+18,-39),(k+17,-16)])
        line(rim,[(k+5,-18),(k+18,-46),(k+23,-28)],2)
    side=1
    pg.draw.ellipse(sprite,(13,12,26),(171+2*dx,154,78,70))
    for side in (-1,1):
        k=side*dx
        line((66,64,100),[(k,-16),(k+8,-15),(k+15,-12)],2)
        x,y=loc((k+8+turn*side*1,-3))
        pg.draw.ellipse(sprite,(251,154,58),(x-8,y-10,16,21))
        pg.draw.ellipse(sprite,(255,224,119),(x-6,y-8,12,16))
        pg.draw.circle(sprite,(255,252,220),(x-1,y-3),4)
    side=1
    shape((29,110,145),[(-8,14),(0,8),(8,14),(0,30)])
    shape(cyan,[(-5,16),(0,10),(6,16),(0,26)])
    shape((255,255,255),[(-5,16),(0,10),(0,18)])
    return sprite

def bat(s,pos,t,angle,size,hero=False,enemy=False):
    x,y=map(round,pos)
    if enemy:
        light(s,x,y,38,(40,5,23))
        for j in range(6):
            path=[(x+round((j-2)*4-i*1.35+4*sin(i*.47+j+t*6)),y+i*2) for i in range(16)]
            pg.draw.lines(s,(10,7,24),False,path,5)
        pg.draw.ellipse(s,(9,6,21),(x-14,y-17,28,33))
        for k in (-6,6):
            light(s,x+k,y-4,10,(113,5,9))
            pg.draw.circle(s,(255,73,62),(x+k,y-4),2)
        return
    turn=1 if cos(angle)>.25 else -1 if cos(angle)<-.25 else 0
    frame=pose(int(t*86)%32,turn)
    img=pg.transform.rotozoom(frame,-cos(angle)*17,size/420)
    r=img.get_rect(center=(x,y))
    light(s,x,y,max(14,int(size*.78)),(9,97,114))
    outline=pg.mask.from_surface(img,80).outline()
    if len(outline)>2:
        pts=[(r.x+i,r.y+j) for i,j in outline]
        pg.draw.lines(s,(83,151,179),True,pts,2)
        pg.draw.aalines(s,(157,255,238),True,pts)
    s.blit(img,r)
    light(s,x,y+round(size*.1),max(5,round(size*.1)),(0,78,89))


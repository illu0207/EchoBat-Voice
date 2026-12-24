"""Night Dive. Materials are drawn exclusively from the visible sonar raster.
The only source of level geometry is the RGB evidence handed to this module.
"""
from functools import lru_cache
from math import pi,cos,sin
import pygame as pg
import numpy as np
import cv2
from .resources import ASSETS
from .lumen_art import light

@lru_cache(1)
def atlas():
    return pg.image.load(str(ASSETS/'vault.png')).convert()

@lru_cache(40)
def material(index,w,h):
    art=atlas()
    d=art.get_width()//2
    section=pg.Rect(d*(index%2)+3,d*(index//2)+3,d-6,d-6)
    return pg.transform.smoothscale(art.subsurface(section),(w,h))

def classes(raster):
    r,g,b=raster.transpose(2,0,1)
    cells=np.zeros(r.shape,np.uint8)
    cells[(g>14)|(b>22)]=1
    cells[(r>=33)|(g>=90)]=2
    cells[(g>89)&(g>r)]=3
    cells[(r>=200)&(b<155)]=4
    cells[(b==255)&(r==115)]=5
    return cells

def pavement(s,t,dx,dy):
    w,h=t.get_size()
    for y in range(-dy%h-h,s.get_height(),h):
        for x in range(-dx%w-w,s.get_width(),w):
            s.blit(t,(x,y))

@lru_cache(48)
def facade(kind,width,height,sign):
    tile=material(kind,width,height).copy()
    if sign>0:
        veil=pg.Surface((width,height),pg.SRCALPHA)
        for sy in range(height):
            pg.draw.line(veil,(0,5,11,round(60+180*(sy/height)**2)),(0,sy),(width,sy))
        tile.blit(veil,(0,0))
    else:
        pg.draw.line(tile,(93,119,149),(0,0),(width-1,0))
    pg.draw.rect(tile,(17,24,43),(0,0,5,height))
    pg.draw.line(tile,(110,133,155),(1,0),(1,height))
    return tile

def texture(labels,cell,step,off,show_all):
    # Work in the bounding box of observed data, in fixed world units.
    n=labels.shape[0]
    bounds=cv2.boundingRect(labels)
    if not bounds[2]:return None
    x0,y0,nx,ny=bounds
    unit=max(2,round(1840/n))
    size=unit*step
    pad=round(size*1.34)
    w,h=nx*unit,ny*unit
    xbase,ybase=x0*unit,y0*unit
    small=labels[y0:y0+ny,x0:x0+nx]
    screen=pg.Surface((w+pad*2,h+pad*2),pg.SRCALPHA)
    ground=pg.Surface((w,h),pg.SRCALPHA)
    pavement(ground,material(0,size*2,size*2),xbase,ybase)
    zone=cv2.resize(small,(w,h),interpolation=cv2.INTER_NEAREST)
    wall=(zone>=2).astype('uint8')
    floor=(zone==1).astype('uint8')
    # Rim light, mortar and ambient occlusion. Dark fog is untouched beyond the explored region.
    interior=cv2.distanceTransform(floor,cv2.DIST_L2,3)
    shade=np.clip(111+interior*(205/max(1,unit)),100,255).astype('uint8')
    view=pg.surfarray.pixels3d(ground)
    for c in range(3):
        view[:,:,c]=cv2.multiply(view[:,:,c].T,shade,scale=1/255).T
    del view
    # A fading edge softens the blind end of each beam. No growth of the mask.
    obscurity=cv2.distanceTransform((zone>0).astype('uint8'),cv2.DIST_L2,3)
    alpha=np.clip(80+np.minimum(obscurity,unit)*215/max(1,unit*.55),80,255)
    pg.surfarray.pixels_alpha(ground)[:,:]=(floor*alpha).astype('uint8').T
    if not show_all:
        # Anchor each facade to a world row and a full stone bay. New
        # observations reveal clips of that bay without rescaling neighbours.
        for row in range(ny):
            for sign in (-1,1):
                behind=row-sign
                if not 0<=behind<ny:continue
                mask=(small[row]>=2)&(small[behind]==1)
                if 0<=row+sign<ny:mask &= small[row+sign]==0
                for lo,hi in np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2):
                    lo,hi=int(lo)+x0,int(hi)+x0
                    height=round(size*(.94 if sign<0 else .63))
                    top=pad+row*unit-height if sign<0 else pad+(row+1)*unit
                    for bay in range(lo//step,(hi-1)//step+1):
                        start=bay*step
                        left=max(lo,start)
                        right=min(hi,start+step)
                        width=(right-left)*unit
                        sx=(left-start)*unit
                        px=pad+left*unit-xbase
                        kind=2 if (bay+y0+row)%3 else 3
                        tile=facade(kind,size,height,sign)
                        screen.blit(tile,(px,top),(sx,0,width,height))
                        if sx<=size//2<sx+width:
                            off.append((px-sx+size//2,top+int(height*.81),kind))
        # Never cover explored floor or walls with projected masonry.
        backing=pg.surfarray.pixels_alpha(screen)
        backing[pad:pad+w,pad:pad+h][zone.T>0]=0
        del backing
    screen.blit(ground,(pad,pad))
    mass=pg.Surface((w,h),pg.SRCALPHA)
    pavement(mass,material(1,max(16,round(size*1.52)),max(16,round(size*1.65))),xbase,ybase)
    # Give each measured ledge a stone cap and an illuminated lip.
    edges=wall.copy()
    edges[:-1]&=1-wall[1:]
    upper=wall.copy()
    upper[1:]&=1-wall[:-1]
    top=cv2.dilate(upper,np.ones((3,1),np.uint8))*wall
    bottom=cv2.dilate(edges,np.ones((5,1),np.uint8))*wall
    lightmap=pg.surfarray.pixels3d(mass)
    sidewall=cv2.morphologyEx(wall,cv2.MORPH_GRADIENT,np.ones((1,5),np.uint8))*wall
    for j in range(3):
        layer=lightmap[:,:,j].T
        layer[:]=cv2.add(layer,top*(26,38,47)[j])
        layer[:]=cv2.add(layer,sidewall*(16,36,49)[j])
        layer[:]=cv2.subtract(layer,bottom*(14,17,20)[j])
        if j:
            layer[:]=cv2.add(layer,((zone==3)*((top|bottom)>0)).astype('uint8')*(108 if j==1 else 97))
    del layer,lightmap
    pg.surfarray.pixels_alpha(mass)[:,:]=wall.T*255
    screen.blit(mass,(pad,pad))
    for value,color in [(4,(255,190,98)),(5,(115,176,255))]:
        for yy,xx in np.argwhere(small==value):
            pg.draw.rect(screen,color,(pad+xx*unit,pad+yy*unit,unit,unit),max(1,unit//7))
    return screen,xbase-pad,ybase-pad,size

def project(chamber,cell):
    """Sample at world pixel centres, independent of crop and camera."""
    if chamber is None:return None
    img,x0,y0,size=chamber
    k=cell/size
    x,y=round(x0*k),round(y0*k)
    w,h=img.get_size()
    ix=np.clip(np.floor((np.arange(x,round((x0+w)*k))+.5)/k).astype(int)-x0,0,w-1)
    iy=np.clip(np.floor((np.arange(y,round((y0+h)*k))+.5)/k).astype(int)-y0,0,h-1)
    scaled=pg.Surface((len(ix),len(iy)),pg.SRCALPHA,32)
    pixels=pg.surfarray.pixels2d(img)
    dest=pg.surfarray.pixels2d(scaled)
    for i in range(0,len(ix),256):
        dest[i:i+256]=pixels[ix[i:i+256,None],iy[None,:]]
    del pixels,dest
    return scaled,x,y

def draw(a,raster):
    from .flight_effects import RETURN_END
    g=a.game
    rect=a.world_rect()
    cell=rect.w/g.size
    labels=classes(raster)
    step=len(labels)//g.size
    # Brightness can change with confidence without changing masonry.
    labels[labels>=2]=3
    cache=(id(g),g.full_map_visible,labels.shape,labels.tobytes())
    if getattr(a,'stone_id',None)!=cache:
        a.candle_points=[]
        a.chamber=texture(labels,cell,step,a.candle_points,g.full_map_visible)
        a.stone_id=cache
        a.stone_projection=None
    if a.chamber is None:return
    if a.stone_projection is None or a.stone_projection[0]!=rect.w:
        a.stone_projection=(rect.w,project(a.chamber,cell))
    s=a.screen
    area=s.get_clip()
    surface,dx,dy=a.stone_projection[1]
    exposure=getattr(a,'exposure',None)
    fade=1.
    if (exposure and not g.full_map_visible and not g.demo and
            exposure.scan is g.last_scan and g.filtering==exposure.filtering and
            g.enhancement==exposure.enhanced):
        fade=float(np.clip((exposure.pulse.age-RETURN_END)/.32,0.,1.))
        if fade<1.:
            if getattr(a,'prior_stone_key',None)!=(exposure,rect.w):
                prior=classes(exposure.before)
                prior[prior>=2]=3
                old_points=[]
                old_layer=texture(prior,cell,step,old_points,False)
                a.prior_stone=project(old_layer,cell)
                a.prior_lights={(u+old_layer[1],v+old_layer[2],kind) for u,v,kind in old_points}
                a.prior_stone_key=(exposure,rect.w)
            if a.prior_stone:
                prev,px,py=a.prior_stone
                s.blit(prev,(rect.x+px,rect.y+py))
    if fade>=1.:
        a.prior_stone_key=a.prior_stone=None
    surface.set_alpha(round(255*fade))
    s.blit(surface,(rect.x+dx,rect.y+dy))
    _,x0,y0,size=a.chamber
    k=cell/size
    for xx,yy,kind in a.candle_points:
        if fade<1. and (xx+x0,yy+y0,kind) not in a.prior_lights:
            continue
        u,v=rect.x+round((x0+xx)*k),rect.y+round((y0+yy)*k)
        if not area.inflate(200,200).collidepoint(u,v):continue
        if kind==3:
            light(s,u,v,85,(64,29,5))
            light(s,u,v,19+round(3*sin(g.elapsed*13+x0+xx)),(105,60,16))
        else:
            light(s,u,v,94,(9,29,53))
    if not g.full_map_visible:
        x,y=a.game_position(g.position)
        light(s,x,y,152,(6,22,33))

def overlay(a,raster,stable):
    # Edge hints are indicators only. The B replay keeps all DSP stages.
    edge=np.any(raster!=stable,axis=2)
    if not edge.any():return
    rect=a.world_rect()
    scale=rect.w/len(edge)
    for y,x in np.argwhere(edge):
        pos=(rect.x+round((x+.5)*scale),rect.y+round((y+.5)*scale))
        if a.screen.get_clip().collidepoint(pos):
            pg.draw.circle(a.screen,tuple(map(int,raster[y,x])),pos,max(1,round(scale*.13)))

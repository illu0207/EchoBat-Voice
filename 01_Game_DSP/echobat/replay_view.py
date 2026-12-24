"""Read-only presentation of one completed sweep. No access to the reference maze."""
from dataclasses import replace
from math import cos, sin, pi, log10
from time import perf_counter

import numpy as np
import pygame as pg

from . import flight_effects as fx, lumen
from .config import METRES_PER_CELL
from .quest import image_stages
from .ui_draw import text, box, fit_array, sonar_rgb, CYAN, ICE, TEXT, AMBER, MUTED
from .lumen_art import light, scenery
from .night_bat import bat
from .voice import waveform
from .dsp.template import trim

VIOLET = (190, 168, 255)
EDGES = (45, 79, 102)
STAGES = ('Points', 'Denoise', 'Edges', 'Gap Filling', 'Map Fusion')
CHAPTERS = ('Emit', 'Travel', 'Return', *STAGES)
NOTES = ('原始錄音決定發射波形，頻譜顯示發射片段的能量分布。',
         '各方向沿聲束前進，波帶粗細反映距離解析度。',
         '金色光點返回發射位置，虛線代表可信度較低。未採用的峰不畫回波。',
         '將各方向的有效距離投影成牆面散點。',
         '中值與高斯濾波抑制孤立雜訊，再進行形態學處理。',
         '從清理過的牆面擷取外緣，描出邊界。',
         '金色只標出可能的缺口連接，推測線不計入牆面得分。',
         '依發射當下的設定融合歷次觀測，保留本次掃描前的探索成果。')
# Narrative timing only. Physical delay always comes directly from Detection.
STARTS = (0., 1.05, 3.05, 5.05, 6.4, 7.75, 9.1, 10.45)
END = 12.
STEP = .16

def stage_at(age):
    return min(4, int((age - fx.RETURN_END) / STEP)) if age >= fx.RETURN_END else -1

def map_rgb(game):
    return sonar_rgb(game.fusion.labels, game.fusion.balance)

def viewport_crop(frame, centre, radius):
    x,y = centre
    r = radius
    region = np.full((2*r,2*r,3), (6,18,33), dtype=np.uint8)
    x0,y0,x1,y1=max(0,x-r),max(0,y-r),min(len(frame),x+r),min(len(frame),y+r)
    region[y0-y+r:y1-y+r,x0-x+r:x1-x+r]=frame[y0:y1,x0:x1]
    region[region[:,:,1]<=11]=(6,17,32)
    return region

class Exposure:
    """Keep the emission settings and the pre/post flight rasters, not a second simulation."""
    def __init__(self, game, before, pulse):
        scan = self.scan = game.last_scan
        self.filtering, self.enhanced = game.published_settings
        self.beams = scan.beams(self.filtering)
        self.pulse = pulse
        stages,_ = (game.quest.products[self.filtering] if game.quest else
                    image_stages(scan.variants[self.filtering,False], scan.variants[self.filtering,True]))
        self.before = before
        self.frames = (*stages, map_rgb(game))
        self.scale = len(before)/(game.size*METRES_PER_CELL)
        self.centre = tuple(round(v*self.scale) for v in scan.position)
        self.radius = max(4, round(self.scale*scan.strategy.reach*1.12))
        self.frame_cache = {}
        self.spectrum = np.abs(np.fft.rfft(scan.template.samples,n=max(4096,len(scan.template.samples))))
        self.serial = game.scans

    def flight(self, now):
        step = stage_at(self.pulse.age)
        if step < 0:
            return self.before
        if step == 4:
            return now
        if step not in self.frame_cache:
            frame = self.frames[step]
            result = self.before.copy()
            changed = frame[:,:,1] > 11
            result[changed] = frame[changed]
            self.frame_cache[step] = result
        return self.frame_cache[step]

    def crop(self,i):
        key = ('crop',i)
        if key not in self.frame_cache:
            src = self.before if i<0 else self.frames[i]
            region = viewport_crop(src,self.centre,self.radius)
            self.frame_cache[key] = pg.surfarray.make_surface(region.swapaxes(0,1))
        return self.frame_cache[key]

def features(source,template,resolution):
    return (20*log10(max(source.rms,1e-9)), template.centroid/1000,
            template.bandwidth/1000, resolution*100 if resolution is not None else None)

def readings(a):
    g = a.game
    scan = g.last_scan
    # Hold the exact measured features while showing the corresponding pulse.
    if scan and (g.offline or (a.exposure and a.exposure.pulse.age < 1.5)):
        return '本次掃描',features(scan.source,scan.template,scan.strategy.resolution)
    if g.offline or not a.microphone.stream:
        return '等待發聲',(None,)*4
    now = perf_counter()
    if now >= getattr(a,'meter_refresh',0):
        a.meter_refresh = now+.075
        detector = a.microphone.detector
        try:
            v = waveform(detector.tail,detector.fs,'Preview')
            t = trim(v.samples,v.fs,v.floor,preprocessed=True)
            a.meter_values = features(v,t,None)
        except ValueError:
            a.meter_values = (None,)*4
    return '即時輸入',a.meter_values

def meters(s,x,y,values,tag):
    lumen.tile(s,(x,y,590,61))
    text(s,tag,x+13,y+19,14,CYAN,bold=True)
    for j,(name,unit,full,c) in enumerate((('音量','dBFS',60,CYAN),('重心','kHz',8,ICE),
                                         ('頻寬','kHz',10,VIOLET),('解析度','cm',50,AMBER))):
        p=x+91+j*124
        value=values[j]
        num='—' if value is None else (f'{value:.0f}' if j==0 else f'{value:.2f}' if j<3 else f'{value:.1f}')
        text(s,name,p,y+6,12,MUTED,bold=True)
        text(s,num+' '+unit,p+111,y+20,15,c,align='right',mono=True)
        box(s,(p,y+44,111,4),EDGES,None,2)
        if value is not None:
            amount=max(0,min(1,(value+60 if j==0 else value)/full))
            if amount>0:box(s,(p,y+44,max(1,round(111*amount)),4),c,None,2)

def fly_panel(a):
    tag,values=readings(a)
    meters(a.screen,385,653,values,tag)
    lumen.btn(a,'Slow replay','慢動作  B',(1064,82,123,43),lambda:toggle(a),size=16)
    e=a.exposure
    if e and e.pulse.age<1.5:
        i=stage_at(e.pulse.age)
        state = ('發射' if e.pulse.age<fx.CHARGE else '聲波傳播與回收') if i<0 else STAGES[i]
        text(a.screen,state,680,615,17,AMBER,align='center',bold=True)
        for j in range(5):
            box(a.screen,(605+j*31,642,27,3),CYAN if i>=j else EDGES,None,1)

def toggle(a):
    if a.movie is not None:
        if a.team.cam:a.team.cam.poll()
        a.team.fist_until=0.
        a.movie=None
        a.pause=False
        a.buttons.clear()
        return
    g=a.game
    if a.pause or a.demo_menu or g.blind or a.scene!='play':
        return
    if g.pending or not a.exposure or a.exposure.scan is not g.last_scan:
        g.notify('請先完成一次掃描，再按 B 慢動作重播',1.8)
        return
    if a.team.pending or a.team.blocks is not None:
        g.notify('請先完成語音指令',1.8)
        return
    a.movie=Movie(a.exposure)
    a.pause=True
    a.team.fist_until=0.
    a.buttons.clear()

def chart(s, rect, data, col, positive=False, marks=()):
    """Min/max decimation preserves short impulses and narrow correlation peaks."""
    x,y,w,h=rect
    arr=np.asarray(data,dtype=float)
    if not arr.size:return
    amp=max(float(np.abs(arr).max()),1.e-15)
    n=min(len(arr),w)
    k=np.arange(n)*len(arr)//n
    hi=np.maximum.reduceat(arr,k)/amp
    lo=np.minimum.reduceat(arr,k)/amp
    zero=y+h if positive else y+h//2
    factor=h if positive else h//2
    for f in (0,.25,.5,.75,1):
        pg.draw.line(s,(23,47,65),(x+round(f*w),y),(x+round(f*w),y+h))
    pg.draw.line(s,EDGES,(x,zero),(x+w,zero))
    last=None
    for j in range(n):
        xx=x+round(j*(w-1)/max(1,n-1))
        top,bottom=zero-round(hi[j]*factor),zero-round(lo[j]*factor)
        if last: pg.draw.line(s,col,last,(xx,bottom))
        pg.draw.line(s,col,(xx,bottom),(xx,top))
        last=(xx,top)
    for u,ink in marks:
        if 0<=u<=1:
            xx=x+round(u*(w-1))
            peak=float(np.interp(u*(len(arr)-1),np.arange(len(arr)),arr))
            py=zero-round(peak/amp*factor)
            pg.draw.line(s,ink,(xx,py),(xx,y+h),1)
            if ink==AMBER:
                pg.draw.circle(s,(255,224,140),(xx,py),5)
            else:
                pg.draw.circle(s,VIOLET,(xx,py),3,1)

class Movie:
    def __init__(self,e):
        self.e=e
        self.index=e.scan.preferred(e.filtering)
        self.t=0.
        self.running=True
        self.rate=1.

    @property
    def chapter(self):
        return int(np.searchsorted(STARTS,self.t,side='right'))-1

    def advance(self,dt):
        if self.running:
            self.t=min(END,self.t+max(0,dt)*self.rate)
            if self.t>=END:self.running=False

    def play(self):
        if self.t>=END:self.t=0.
        self.running=not self.running

    def seek(self,i):
        self.t=STARTS[max(0,min(i,7))]+.02
        self.running=False

    def beam(self,d):
        self.index=(self.index+d)%len(self.e.beams)

    def speed(self):
        self.rate={1.:.5,.5:2.,2.:1.}[self.rate]

    def event(self,a,event):
        if event.type==pg.WINDOWFOCUSLOST:self.running=False
        elif event.type==pg.KEYDOWN:
            k=event.key
            if k in (pg.K_ESCAPE,pg.K_b):toggle(a)
            elif k==pg.K_SPACE:self.play()
            elif k in (pg.K_LEFT,pg.K_RIGHT):self.seek(self.chapter+(1 if k==pg.K_RIGHT else -1))
            elif k in (pg.K_UP,pg.K_DOWN):self.beam(1 if k==pg.K_DOWN else -1)
            elif k==pg.K_s:self.speed()
        elif event.type==pg.QUIT:a.running=False
        elif event.type in (pg.MOUSEMOTION,pg.MOUSEBUTTONDOWN):
            a.mouse=a.logical_pos(event.pos)
            if event.type==pg.MOUSEBUTTONDOWN and event.button==1:
                for r,cb in reversed(list(a.buttons.values())):
                    if r.collidepoint(a.mouse):
                        cb()
                        return

    def radar(self,s):
        e=self.e
        cx,cy,r=358,345,207
        step=self.chapter-3
        b=e.beams[self.index]
        hit=b.first
        fit_array(s,e.crop(max(-1,step)),(cx-r,cy-r,2*r,2*r))
        scale=r*e.scale/e.radius
        for i in range(1,5):
            pg.draw.circle(s,(24,60,75),(cx,cy),int(scale*e.scan.strategy.reach*i/4),1)
        for i in range(32):
            alpha=i*pi/16
            pg.draw.line(s,(65,109,131),(cx+cos(alpha)*(r-4),cy+sin(alpha)*(r-4)),
                        (cx+cos(alpha)*(r+3),cy+sin(alpha)*(r+3)),1)
        angle=b.receiver.angle
        length=(hit.distance if hit else e.scan.strategy.reach)*scale
        end=(cx+cos(angle)*length,cy+sin(angle)*length)
        if self.chapter>=2 and (not hit or self.t>=STARTS[1]+2*hit.distance/e.scan.strategy.reach):
            pg.draw.aaline(s,AMBER if hit else MUTED,(cx,cy),end)
            if hit:pg.draw.circle(s,AMBER,end,7,2)
        if self.chapter<3:
            age=np.interp(self.t,STARTS[:4],(0,fx.CHARGE,fx.CHARGE+fx.LEG,fx.RETURN_END))
            fx.draw_wave(s,replace(e.pulse,age=age),scale,cx,cy,False)
        bat(s,(cx,cy),self.t,e.scan.aim,54)
        text(s,'俯視圖   /   單次掃描',64,121,15,CYAN,bold=True)
        text(s,f'射程 {e.scan.strategy.reach:.2f} m',646,121,15,MUTED,align='right')
        text(s,CHAPTERS[self.chapter],358,563,23,TEXT,bold=True,align='center')
        text(s,NOTES[self.chapter],358,604,15,MUTED,align='center',limit=575)

    def draw(self,a):
        s=a.screen
        e=self.e
        scan=e.scan
        b=e.beams[self.index]
        hit=b.first
        s.blit(scenery('abyss'),(0,0))
        text(s,'Scan Replay',45,30,32,TEXT,bold=True)
        text(s,f'第 {e.serial} 發    /    '+('已濾波' if e.filtering else '未濾波')+
             '    /    '+('影像增強' if e.enhanced else '原始點陣')+'    /    遊戲暫停中',290,46,16,CYAN)
        lumen.btn(a,'Close replay','Esc   Return',(1134,29,181,47),lambda:toggle(a))
        lumen.tile(s,(42,99,632,550))
        self.radar(s)
        lumen.tile(s,(691,99,626,550))
        text(s,f'Beam  {self.index+1:02} / {len(e.beams)}',713,120,20,TEXT,bold=True)
        text(s,'合成接收訊號   ·   各圖獨立縮放',886,125,14,MUTED)
        for j,d in enumerate((-1,1)):
            lumen.btn(a,'Beam '+str(d),('Prev','Next')[j],(1126+87*j,112,80,37),lambda d=d:self.beam(d),size=14)
        span=max(1,b.lags[-1]-b.lags[0])
        marks=[((k-b.lags[0])/span,(131,105,175)) for k in b.rejected]
        if hit:marks.append(((hit.lag-b.lags[0])/span,AMBER))
        signals=(('Input',scan.source.raw,f'{scan.source.duration*1000:.1f} ms',CYAN),
                 ('Spectrum',e.spectrum,f'重心 {scan.template.centroid/1000:.2f} kHz   ·   頻寬 {scan.template.bandwidth/1000:.2f} kHz   ·   右端 {scan.template.fs/2000:g} kHz',ICE),
                 ('Received',b.received,f'{len(b.received)*1000/b.receiver.fs:.1f} ms',VIOLET),
                 ('Inverse' if (scan.adaptive or b.reason.startswith("OMP /")) and e.filtering else 'Correlation',b.correlation,f'紫圈未採用   ·   金點採用   ·   右端 {b.lags[-1]/b.receiver.fs*1000:.1f} ms',AMBER))
        for j,(label,arr,desc,col) in enumerate(signals):
            y=163+j*92
            text(s,label,715,y,16,col,bold=True)
            text(s,desc,1293,y,14,MUTED,align='right')
            chart(s,(716,y+30,576,48),arr,col,j in (1,3),marks if j==3 else ())
        box(s,(711,537,585,93),(10,34,48),EDGES,9)
        for j,(title,value) in enumerate((('Delay',f'{hit.delay*1000:.2f} ms' if hit else '—'),
             ('Distance',f'{hit.distance*100:.2f} cm' if hit else '無有效回波'),
             ('Confidence',f'{hit.confidence:.1%}' if hit else '—'))):
            text(s,title,734+192*j,550,15,MUTED)
            text(s,value,734+192*j,577,23,AMBER if j==1 else TEXT,bold=True)
        for j,name in enumerate(CHAPTERS):
            lumen.btn(a,'Chapter '+str(j),f'{j+1}  {name}',(42+j*160,670,153,46),
                lambda j=j:self.seek(j),on=j==self.chapter,size=16)
        box(s,(44,728,1271,4),EDGES,None,2)
        n=round(self.t/END*1271)
        if n:box(s,(44,728,n,4),CYAN,None,2)
        pg.draw.circle(s,CYAN,(44+n,730),6)
        lumen.btn(a,'Play replay','Pause  Space' if self.running else 'Replay  Space' if self.t>=END else 'Play  Space',
            (42,758,165,47),self.play,main=True)
        lumen.btn(a,'Speed replay',f'{self.rate:g}×   S',(219,758,107,47),self.speed)
        text(s,f'{self.t:04.1f} / 12 s',347,772,16,CYAN,mono=True)
        text(s,'左右鍵切換步驟　上下鍵選擇聲束　動畫已放慢，延遲與距離沿用本次量測。',1316,770,16,MUTED,align='right')


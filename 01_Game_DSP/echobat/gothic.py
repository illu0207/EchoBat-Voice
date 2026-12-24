"""Silver inlays, menu and instruments. Only sends existing game actions."""
from functools import lru_cache
from math import sin,cos,dist,pi
from time import perf_counter
import numpy as np
import pygame as pg

from .lumen_art import light,spores,scenery,crystal
from .night_bat import bat
from .ui_draw import text,fit_array,font
from .voice import SAMPLES
from .dsp_locale import display
from .directions import weights

WHITE=(240,235,222)
SILVER=(171,184,207)
AQUA=(116,245,236)
SLATE=(64,80,108)
DUSK=(7,12,23)
GOLD=(253,207,132)
VIOLET=(206,169,255)

@lru_cache(64)
def face(n,bold):
    return pg.font.SysFont('georgia,constantia,cambria,timesnewroman',n,bold)

def label(s,msg,x,y,n=18,c=WHITE,align='center',bold=False,limit=None):
    msg=display(str(msg))
    cjk=any('\u2e80' <= c <= '\u9fff' for c in msg)
    f=font(n,bold,cjk=True) if cjk else face(n,bold)
    if limit:
        while n>12 and f.size(msg)[0]>limit:
            n-=1
            f=font(n,bold,cjk=True) if cjk else face(n,bold)
    ink=f.render(msg,True,c)
    rect=ink.get_rect()
    setattr(rect,{'left':'midleft','center':'center','right':'midright'}[align],(round(x),round(y)))
    s.blit(f.render(msg,True,(0,3,10)),rect.move(1,2))
    s.blit(ink,rect)

def gem(s,x,y,r,col=AQUA):
    pts=[(x-r,y),(x,y-r*1.26),(x+r,y),(x,y+r*1.26)]
    pg.draw.polygon(s,col,pts)
    pg.draw.polygon(s,SLATE,[pts[0],pts[3],(x,y)])
    pg.draw.aalines(s,WHITE,True,pts)

def panel(s,r,active=False,decor=False):
    x,y,w,h=r
    p=min(h//3,12 if decor else 7)
    def corners(m):
        return [(x+m+p,y+m),(x+w-m-p,y+m),(x+w-m,y+m+p),(x+w-m,y+h-m-p),
                (x+w-m-p,y+h-m),(x+m+p,y+h-m),(x+m,y+h-m-p),(x+m,y+m+p)]
    pg.draw.polygon(s,(13,38,51) if active else DUSK,corners(0))
    pg.draw.aalines(s,SLATE,True,corners(3))
    pg.draw.aalines(s,AQUA if active else SILVER,True,corners(0))
    if decor:
        for px in (x,x+w):
            d=1 if px==x else -1
            for y1,dv in ((y,1),(y+h,-1)):
                pg.draw.aalines(s,SILVER,False,[(px,y1+dv*21),(px+9*d,y1+8*dv),(px+26*d,y1)])
            gem(s,px,y+h//2,5)

def action(a,key,caption,rect,fn,active=False,n=17,decor=False):
    r=pg.Rect(rect)
    hover=r.collidepoint(a.mouse)
    panel(a.screen,r,hover or active,decor)
    label(a.screen,caption,*r.center,n,AQUA if hover or active else WHITE,limit=r.w-14)
    a.buttons[key]=(r,fn)

def press(a,key):
    a.key(pg.event.Event(pg.KEYDOWN,key=key))

def menu(a):
    s=a.screen
    t=pg.time.get_ticks()*.001
    s.blit(scenery('dive'),(0,0))
    spores(s,t,39)
    if a.more:
        dim=pg.Surface(s.get_size(),pg.SRCALPHA)
        dim.fill((1,5,15,148))
        s.blit(dim,(0,0))
        panel(s,(257,115,846,604),decor=True)
        label(s,'Game Modes',680,176,36)
        for i,(title,attr,left,right,k1,k2,v) in enumerate((
            ('Adventure','quest_enabled','Crystal Quest','Free Flight','Crystal quest','Free flight',True),
            ('Interface','start_demo','Immersive','DSP Demo','Normal mode','Demo mode',False))):
            y=231+70*i
            label(s,title,323,y+24,21,SILVER,'left')
            for j,(cap,key,val) in enumerate(((left,k1,v),(right,k2,not v))):
                action(a,key,cap,(506+j*255,y,230,45),lambda k=attr,b=val:setattr(a,k,b),getattr(a,attr)==val,19)
        fit_array(s,a.rgb,(329,387,137,97),smooth=True)
        label(s,a.image_name,492,407,22,WHITE,'left',limit=300)
        label(s,f'{a.difficulty}    /    {a.maze_size} × {a.maze_size}',492,449,17,SILVER,'left')
        action(a,'Load image','Import Photo',(793,381,198,43),lambda:a.browse('preview'))
        action(a,'Generate maze','Maze Editor',(793,436,198,43),lambda:a.route('preview'))
        action(a,'Blind flight','Blind Flight',(327,523,212,52),lambda:a.start(False,blind=True))
        action(a,'Offline WAV test','Recorded Audio Mode',(566,523,212,52),lambda:a.start(True))
        action(a,'Start game','Start Game',(806,523,211,52),lambda:a.start(False),True)
        action(a,'Back','Esc   Back',(536,629,292,45),a.switch)
        return
    for i,((name,fn),r) in enumerate(zip(a.rows,a.zones)):
        a.buttons[name]=(r,fn)
        hot=i==a.focus
        if hot:
            light(s,65,r.centery,45,(10,65,88))
            star=[(65+(17 if j%2==0 else 5)*cos(j*pi/4),(r.centery+(18 if j%2==0 else 5)*sin(j*pi/4))) for j in range(8)]
            pg.draw.polygon(s,AQUA,star)
            gem(s,65,r.centery,5,WHITE)
            light(s,165,r.centery,126,(1,21,30))
        label(s,name,103,r.centery,41 if hot else 38,(192,255,250) if hot else WHITE,'left',hot,limit=r.right-110)
    hints=['Live microphone','Play with recorded sounds','Explore signal processing','Controls and quests','Microphone and audio','Leave the keep']
    label(s,hints[a.focus],61,792,17,SILVER,'left')
    action(a,'More','Tab    Game Modes   /   Maze Editor',(972,757,339,51),a.switch,n=18,decor=True)
    if a.status:text(s,a.status,459,701,14,GOLD,limit=472)

def bars(s,g):
    for i,(value,maximum,shade) in enumerate(((g.health,g.max_health,(182,26,60)),(g.energy,g.max_energy,(0,148,167)))):
        y=28+i*32
        panel(s,(68,y,235,25))
        w=max(0,round(223*value/maximum))
        if w>0:
            pg.draw.rect(s,shade,(74,y+4,w,17),border_radius=4)
            pg.draw.line(s,tuple(min(255,b+64) for b in shade),(75,y+6),(74+w,y+6),2)
            pg.draw.line(s,tuple(b//2 for b in shade),(75,y+20),(74+w,y+20))
        label(s,f'{round(value)} / {maximum}',187,y+12,16,WHITE,bold=True)
        gem(s,304,y+12,4)
    pg.draw.circle(s,DUSK,(64,56),43)
    for radius,c in ((43,SILVER),(39,SLATE),(35,SLATE)):
        pg.draw.circle(s,c,(64,56),radius,1)
    bat(s,(64,56),.12,-pi/2,78)
    gem(s,64,95,5)
    gem(s,64,15,4,SILVER)

def hud(a):
    from . import lumen, replay_view
    from .showcase import heatmap
    from .flight_effects import scan_ink
    s,g=a.screen,a.game
    q,t=g.quest,g.elapsed
    bars(s,g)
    panel(s,(535,20,290,47),decor=True)
    crystal(s,(571,44),t,13,False)
    label(s,f'Crystals   {q.progress} / 3' if q else f'Crystals   {g.collected}',699,44,22)
    if q:
        strip=pg.Surface((448,34),pg.SRCALPHA)
        strip.fill((2,8,17,185))
        s.blit(strip,(456,70))
        text(s,lumen.hint(g),680,76,16,WHITE,bold=True,align='center',limit=520)
    action(a,'Full map','M   Close Map' if g.full_map_visible else 'M   Map',(1079,22,120,40),g.toggle_full_map,g.full_map_visible)
    action(a,'Pause','Esc   Pause',(1212,22,124,40),a.toggle_pause)
    action(a,'Demo switch','F1   Demo',(1103,74,112,32),lambda:press(a,pg.K_F1),n=15)
    action(a,'Inspect scan','Inspect',(1226,74,110,32),a.open_analysis,n=15)
    if q:action(a,'Compare','Compare',(983,74,109,32),a.review_toggle,n=15)
    if g.message_time>0:
        msg=g.message
        if msg.endswith('beams accepted'):msg=msg.split()[0]+'   valid returns'
        if msg.startswith('Selected '):msg=a.offline_name+'   /   Space to emit'
        if msg.startswith('Follow'):msg=lumen.hint(g)
        x,y=(1167,186) if g.full_map_visible else (680,136)
        pg.draw.rect(s,(6,14,26),(x-169,y-16,338,32),border_radius=14)
        if any(ord(j)>255 for j in msg):text(s,msg,x,y-10,16,GOLD,align='center',limit=330)
        else:label(s,msg,x,y,18,GOLD,limit=316)
    if q and q.progress==1 and q.glyph.views:
        glyph=np.zeros((*q.glyph.pixels.shape,3),np.uint8)
        glyph[q.glyph.pixels]=VIOLET
        fit_array(s,glyph,(1221,127,93,93))
    if not g.scans and not g.full_map_visible:
        label(s,'Aim with the mouse',680,552,21,SILVER)
        label(s,'Space   ·   Send your first pulse' if g.offline else
            ('Hold V and make a sound' if a.listen=='Hold V' else 'Make a sound to scan'),680,586,25,AQUA)
    if g.offline:
        for i,k in enumerate(SAMPLES):
            slot=(33,510+47*i,165,38) if g.full_map_visible else (30+119*i,699,110,31)
            action(a,'WAV '+k,f'{i+1}  '+k,slot,lambda k=k:a.select_sample(k),k==a.offline_name,14)
    elif not a.microphone.stream:
        text(s,a.microphone.status,34,673,15,GOLD,limit=305)
        action(a,'Retry microphone','Retry microphone',(32,699,201,33),a.calibrate,n=15)
    else:
        d=a.microphone.detector
        text(s,('校正中，請安靜一秒' if d.calibrating else
            f'Mic    RMS {d.level:.4f}    Gate {d.threshold:.4f}    '+('Auto' if a.listen=='Automatic' else 'Hold V')),33,702,16,AQUA)
    for x in (30,1128):
        pg.draw.rect(s,DUSK,(x-5,794,217,21),border_radius=4)
    label(s,'H   Guide     P   Photo     Tab   Signal' if q else 'Tab   Signal',31,803,14,SILVER,'left')
    label(s,('J   Shockwave' if g.attack_wait<=0 else f'Cooldown   {g.attack_wait:.1f}s')+'     G   Gesture',1326,803,14,VIOLET,'right')
    action(a,'Pulse mode','Q   '+('Directional' if g.scan_mode=='Directional' else 'Radial'),(32,746,192,47),lambda:press(a,pg.K_q),n=19,decor=True)
    action(a,'Slow replay','B   Scan Replay',(1132,746,194,47),lambda:replay_view.toggle(a),n=19,decor=True)
    panel(s,(248,742,860,77),decor=True)
    scan=g.last_scan
    state = "Raw" if not g.filtering else "Echo scan"
    path_mode = "Multi" if g.multipath else "Single"
    panel(s,(512,653,336,34))
    label(s,f"Y  {path_mode}    /    {state}",680,670,16,GOLD)
    if scan and not g.full_map_visible:
        beams = scan.beams(g.filtering)
        separated = sum(len(b.detections)>1 for b in beams)
        method = "Raw" if not g.filtering else "Wiener + OMP" if scan.adaptive else (
            "Wiener MF" if scan.template.sidelobe>.5 else "MF + OMP")
        label(s,f"{method}    ·    {separated}/{len(beams)} beams with multiple peaks",680,638,15,AQUA)
    detector=a.microphone.detector
    sample=a.sample_source() if g.offline else None
    source=sample.raw if g.offline else detector.tail if a.microphone.stream else None
    col=scan_ink(scan).colour if scan else AQUA
    tag,vals=replay_view.readings(a)
    db,cent,bw,res=vals
    if tag=='本次掃描':source=scan.source.raw
    def unit(v,u,n=2):
        return '—' if v is None else f'{v:.{n}f} '+u
    values=['Range   '+unit(scan.strategy.reach if scan else None,'m'),
            'Bandwidth   '+unit(bw,'kHz'),'Resolution   '+unit(res,'cm',1)]
    for i,value in enumerate(values):
        label(s,value,391+285*i,766,20,WHITE)
        if i:gem(s,248+i*285,766,4)
    lumen.ribbon(s,(279,785,798,24),source,col,tag=='即時輸入')
    pg.draw.rect(s,DUSK,(1008,697,333,34),border_radius=10)
    label(s,('Last pulse' if tag=='本次掃描' else 'Live' if tag=='即時輸入' else 'Ready')+
          '   /   '+unit(db,'dBFS',0)+'     Centroid   '+unit(cent,'kHz'),1326,714,16,SILVER,'right')
    if g.full_map_visible:
        label(s,'Map   /   Assisted',1176,274,20,AQUA)
    elif a.exposure and a.exposure.pulse.age<1.48:
        j=replay_view.stage_at(a.exposure.pulse.age)
        name=('Echo' if j<0 else ('Points','Denoise','Edges','Gap Filling','Map Fusion')[j])
        label(s,name,680,709,18,GOLD)
    else:
        stage=('Points','Denoise','Edges','Gap Filling')[q.stage] if q else ('Clean' if g.enhancement else 'Raw')
        label(s,'Filter '+('On' if g.filtering else 'Off')+'      F   '+stage,680,714,15,SILVER)
    a.team.preview_command()
    team=a.team
    if team.blocks is not None or team.pending is not None or team.show_speech_until>perf_counter():
        panel(s,(30,506,287,155))
        title='Listening' if team.blocks is not None else 'Queued' if team.pending and team.remaining else 'Voice Command'
        label(s,title+'   /   MFCC',155,531,16,AQUA)
        if team.last_word and team.blocks is None:
            v=pg.Vector2(team.motion)
            n=pg.Vector2(-v.y,v.x)
            c=pg.Vector2(287,531)
            ink=GOLD if team.stopped else AQUA
            pg.draw.line(s,ink,c-v*10,c+v*8,3)
            pg.draw.polygon(s,ink,[c+v*12,c+v*2+n*7,c+v*2-n*7])
        if team.mfcc is not None:fit_array(s,heatmap(team.mfcc),(45,552,255,39),smooth=True)
        if len(team.scores)==4 and team.blocks is None:
            scores=dict(zip(weights()['labels'], team.scores))
            line='   '.join(f'{k[0].upper()} {scores[k]:.0%}' for k in ('up','down','left','right'))
            if team.personal is not None and 'temporal' in team.personal:
                line+=f'  ? {max(0.,1-sum(team.scores)):.0%}'
            text(s,line,46,596,15,SILVER,limit=253)
        status='Listening... release O' if team.blocks is not None else team.message
        if team.near_limit:status='Peak limit  /  '+status
        text(s,status,46,622,15,GOLD if team.near_limit else WHITE,limit=253)
    if team.cam or team.hand_error or team.camera_start:
        panel(s,(1115,481,209,188))
        if team.frame is not None:fit_array(s,team.frame[:,:,::-1].copy(),(1127,493,185,133))
        text(s,team.hand_error or team.hand or 'Waiting for camera',1219,635,15,VIOLET,align='center',limit=181)
    if q and pg.key.get_pressed()[pg.K_p] and not a.pause:
        photo,fraction=q.photograph(a.rgb)
        panel(s,(342,149,676,540),decor=True)
        fit_array(s,photo,(367,168,626,436),smooth=True)
        label(s,f'Photo recovery   {fraction:.1%}',680,655,21,AQUA)
    if a.pause:pause(a)

def pause(a):
    a.shade(171)
    panel(a.screen,(463,197,434,449),decor=True)
    label(a.screen,'Flight Paused',680,270,33)
    for j,(key,fn) in enumerate((('Resume',a.toggle_pause),('Restart',a.start),('Main menu',lambda:a.route('menu')))):
        action(a,key,key.title(),(527,338+78*j,306,51),fn,not j,21)


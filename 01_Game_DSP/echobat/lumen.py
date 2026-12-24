"""Lumen presentation. The game state, microphone and detection engines own gameplay."""
import math
from functools import lru_cache
from math import sin,cos,pi,dist
from time import perf_counter
import numpy as np
import pygame as pg
from .ui_draw import text,box,fit_array,CYAN,TEXT,AMBER,ICE,MUTED,RED
from .lumen_art import scenery,spores,light,crystal,AQUA,GOLD
from .night_bat import bat
from . import warden,sigil
from .voice import SAMPLES
from .config import METRES_PER_CELL
from . import flight_effects as fx

INK=(5,15,31)
SOFT=(175,203,219)
EDGE=(55,94,113)
VIOLET=(198,166,255)

@lru_cache(48)
def glass(w,h,active=False):
    z=pg.Surface((w,h),pg.SRCALPHA)
    box(z,z.get_rect(),(12,58,69,230) if active else (6,17,33,218),AQUA if active else (88,151,167,136),12)
    return z

def tile(s,rect,active=False):
    x,y,w,h=rect
    s.blit(glass(w,h,active),(x,y))

def btn(a,key,title,rect,cb,*,on=False,main=False,size=17,left=False,tag=''):
    r=pg.Rect(rect)
    hot=r.collidepoint(a.mouse)
    s=a.screen
    a.buttons[key]=r,cb
    if main:
        box(s,r,(168,255,241) if hot else AQUA,(197,255,246),12)
    else:
        tile(s,r,on or hot)
    ink=INK if main else AQUA if on or hot else TEXT
    text(s,title,r.x+23 if left else r.centerx,r.centery-size//2-2,size,ink,bold=True,
         align='left' if left else 'center',limit=r.width-16)
    if tag:
        text(s,tag,r.right-23,r.centery-10,15,(15,72,80) if main else SOFT,align='right',mono=True,bold=True)

@lru_cache(1)
def wordmark():
    z=pg.Surface((490,135),pg.SRCALPHA)
    face=pg.font.SysFont('georgia,cambria,dejavuserif',103,bold=True)
    first=face.render("Echo",True,(237,250,255))
    second=face.render("Bat",True,AQUA)
    z.blit(first,(0,0))
    z.blit(second,(first.get_width()-2,0))
    return z

def menu(a):
    t=pg.time.get_ticks()*.001
    s=a.screen
    s.blit(scenery('grotto'),(0,0))
    spores(s,t,76)
    x,y=946+31*sin(.58*t),339+15*sin(t*1.43)+4*cos(t*8)
    # The title illustration is decorative. No simulated readings here.
    bat(s,(x,y),t,-pi/2+.13*sin(t*.8),295,True)
    for i,(key,label,cb,w) in enumerate((
      ('How to play','玩法說明',lambda:a.route('help'),118),
      ('Microphone settings','麥克風設定',a.open_settings,131),
      ('Exit','離開',lambda:setattr(a,'running',False),79))):
        btn(a,key,label,((970,1098,1239)[i],31,w,42),cb,size=16)
    crystal(s,(77,74),t,12,True)
    text(s,'R E P L A Y    /    回 聲 之 境',101,61,17,AQUA,bold=True)
    s.blit(wordmark(),(56,91))
    text(s,'循著回聲，尋找三枚水晶，讓照片重現色彩。' if a.quest_enabled else '循著自己的聲音，穿越黑暗，找到出口。',66,224,19,SOFT)
    for i,(key,title,hint,act) in enumerate([
        ('Start game','開始探索','LIVE  /  MIC',lambda:a.start(False)),
        ('Offline WAV test','離線試玩','WAV  /  1–4',lambda:a.start(True)),
        ('DSP Laboratory','訊號實驗室','DSP LAB',lambda:a.route('lab'))]):
        btn(a,key,title,(66,298+73*i,392,59),act,left=True,main=i==0,size=22,tag=hint)
    btn(a,'Blind flight','聽音盲飛',(66,518,189,45),lambda:a.start(False,blind=True))
    btn(a,'Load image','匯入圖片',(269,518,189,45),lambda:a.browse('preview'))
    for j,(label,choices,flag) in enumerate([
        ('玩法',[('Crystal quest','水晶任務',True),('Free flight','自由探索',False)],'quest_enabled'),
        ('介面',[('Normal mode','沉浸遊玩',False),('Demo mode','技術展示',True)],'start_demo')]):
        yy=612+j*57
        text(s,label,67,yy+9,17,SOFT,bold=True)
        for i,(key,title,val) in enumerate(choices):
            btn(a,key,title,(133+167*i,yy,158,43),lambda k=flag,v=val:setattr(a,k,v),on=getattr(a,flag)==val)
    tile(s,(908,690,405,103))
    fit_array(s,a.rgb,(922,703,99,76),smooth=True)
    text(s,a.image_name,1036,704,20,TEXT,bold=True,limit=157)
    text(s,f'{a.difficulty}   ·   {a.maze_size} × {a.maze_size}',1036,744,14,SOFT,mono=True)
    btn(a,'Generate maze','編輯迷宮',(1197,719,101,44),lambda:a.route('preview'),size=16)
    text(s,a.status or '第一次玩？選「離線試玩」，按空白鍵發出聲波。',67,765,16,GOLD if a.status else SOFT,limit=806)

def overlay(a):
    a.shade(186)
    tile(a.screen,(464,203,432,434))
    text(a.screen,'暫停探索',680,252,32,AQUA,align='center',bold=True)
    for i,(key,label,cb) in enumerate([('Resume','繼續飛行',a.toggle_pause),
        ('Restart','重新挑戰',a.start),('Main menu','回到主選單',lambda:a.route('menu'))]):
        btn(a,key,label,(512,335+76*i,336,55),cb,main=i==0,size=19)

def compact(a):
    return not (a.game.demo or a.game.blind or not a.inline_dsp)

def bounds(a):
    return pg.Rect(361,100,638,638) if a.game.full_map_visible else pg.Rect(0,0,1360,840)

def waypoint(a,pos):
    # Same transform for aiming, pulse and raster. Leave safe headroom near edges.
    g=a.game
    extent=g.size*METRES_PER_CELL
    if g.full_map_visible:
        sc=638/extent
        return 361+pos[0]*sc,100+pos[1]*sc
    scale=1360/extent*a.flight_zoom()
    cx=min(max(a.camera[0],.34*1360/scale),extent-.34*1360/scale)
    cy=min(max(a.camera[1],.18*840/scale),extent-.18*840/scale)
    return (680+(pos[0]-cx)*scale,420+(pos[1]-cy)*scale)

@lru_cache(2)
def mist(index):
    # Smooth, low-contrast depth planes independent of the maze.
    import cv2
    rng=np.random.default_rng(472+index)
    mass=np.zeros((220,480),np.float32)
    for freq,gain in ((5,.7),(13,.27),(37,.12)):
        noise=rng.normal(size=(freq,3*freq)).astype('f')
        mass+=cv2.resize(noise,(480,220),interpolation=cv2.INTER_CUBIC)*gain
    a=np.clip(.34+.37*mass,0,1)
    a*=np.sin(np.linspace(0,np.pi,220))[:,None]**1.4
    surface=pg.surfarray.make_surface((a.T[:,:,None]*((7,20,25) if not index else (9,8,22))).astype('uint8'))
    return pg.transform.smoothscale(surface,(1710,760))

def fog(s,t,camera):
    for j in (0,1):
        x=-165+86*sin(.11*t+3*j)-min(70,camera[0]*(4+4*j))
        y=48+85*sin(.17*t+4*j)-min(68,camera[1]*(3+4*j))
        s.blit(mist(j),(round(x),round(y)),special_flags=pg.BLEND_RGB_ADD)
    light(s,280,208,270,(0,17,23))
    light(s,1065,530,300,(6,9,25))

@lru_cache(3)
def basalt(size):
    # A single continuous crystalline grain over the entire rock face.
    # Relief depends only on the texture, never on hidden maze geometry.
    import cv2
    rng=np.random.default_rng(370)
    h=np.zeros((size,size),np.float32)
    for n,amount in ((12,.75),(29,.43),(66,.19),(183,.095)):
        h+=cv2.resize(rng.normal(size=(n,n)).astype('f'),(size,size),interpolation=cv2.INTER_CUBIC)*amount
    y,x=np.ogrid[:size,:size]
    bands=(.048*x+.021*y+h*1.3)%1
    a=np.clip(.45+.2*h+.18*bands+.09*(bands<.08),0,1)
    return (np.floor(a*10)/10).astype('f')

def rocks(a,raster):
    """Render only the permitted display raster. Unknown pixels have zero alpha."""
    import cv2
    target=a.world_rect()
    s=a.screen
    n=len(raster)
    token=(id(a.game),target.width,raster.tobytes())
    if getattr(a,'_stone_key',None)!=token:
        size=min(target.width,756)
        def resize(m):return cv2.resize(m,(size,size),interpolation=cv2.INTER_NEAREST)
        r,g,b=[raster[:,:,i] for i in range(3)]
        seen=(r>4)|(g>9)|(b>14)
        measured=(g>85)|(r>130)
        block=seen&(measured|(r>32))
        tile=resize(block.astype('uint8'))
        alpha=resize(seen.astype('uint8'))*255
        body=basalt(size)
        if tile.any():
            # Carve relief inside known pixels only. Keep sparse measurements visible.
            inner=cv2.GaussianBlur(tile.astype('f'),(11,11),2.4)
            dd=cv2.distanceTransform(tile,cv2.DIST_L2,3)
            rim=tile.astype(bool)&(dd<4.5)
            cut=np.clip((inner-.38+(body-.5)*.34)*4.1,0.,1.)
            alpha[rim]=(235*cut[rim]**1.5+20).astype('uint8')
            # Ambient occlusion in explored corridors only.
            shadow=cv2.GaussianBlur(tile.astype('f'),(19,19),4.)
            dd=np.maximum(0,dd+2.8*(body-.5))
            shade_x=cv2.Sobel(dd,cv2.CV_32F,1,0,ksize=3)*.036
            high=np.clip(1-dd/8.,0,1)
            shade=cv2.Sobel(dd,cv2.CV_32F,0,1,ksize=3)*.055
            height=np.clip(body*.64+.22*high+shade+shade_x+.09,0,1)
        else:
            height=body
            shadow=0.
        stone=tile>0
        ink=resize(measured.astype('uint8'))>0
        img=pg.Surface((size,size),pg.SRCALPHA)
        px=pg.surfarray.pixels3d(img).swapaxes(0,1)
        for j,(floor,ambient,spec) in enumerate(((7,9,54),(28,18,91),(45,38,98))):
            layer=np.where(stone,ambient+height*spec,floor*(.8+body*.72)*(1-.75*shadow))
            if ink.any():
                layer[ink]=resize(raster[:,:,j])[ink]*(.48+height[ink]*.69)
            px[:,:,j]=np.clip(layer,0,255).astype('uint8')
        del px
        pg.surfarray.pixels_alpha(img)[:,:]=alpha.T
        a._stones=img
        a._stone_key=token
    img=a._stones
    if target.size==img.get_size():
        s.blit(img,target)
    else:
        visible=s.get_clip().clip(target)
        if not visible.width or not visible.height:return
        ratio=img.get_width()/target.width
        crop=pg.Rect(int((visible.left-target.x)*ratio),int((visible.top-target.y)*ratio),
                     math.ceil(visible.width*ratio)+1,math.ceil(visible.height*ratio)+1).clip(img.get_rect())
        dest=(target.x+round(crop.left/ratio),target.y+round(crop.top/ratio))
        s.blit(pg.transform.scale(img.subsurface(crop),(round(crop.w/ratio),round(crop.h/ratio))),dest)

def markers(a,scale):
    g=a.game
    s=a.screen
    q=g.quest
    cv=a.game_position
    view=a.flight_rect()
    if q.guide and len(q.trail)>1:
        from .monsters import center
        line=[cv(center(c)) for c in q.trail]
        pg.draw.lines(s,(109,89,69),False,line,1)
        for i,(p,b) in enumerate(zip(line,line[1:])):
            u=(g.elapsed*1.38)%1.
            pg.draw.circle(s,GOLD,(p[0]+u*(b[0]-p[0]),p[1]+u*(b[1]-p[1])),2)
    for key,(pos,time) in q.locks.items():
        x,y=cv(pos)
        if getattr(q,'guardian',None) and compact(a):continue
        if key>=0:warden.draw(s,(x,y),g.elapsed)
        pg.draw.arc(s,VIOLET,(x-22,y-22,44,44),0,2*pi*time/q.lock_time,3)
    p=cv(q.target)
    safe=view.inflate(-54,-54)
    if compact(a) and not g.full_map_visible:
        safe=pg.Rect(42,135,1248,497)
    x,y=max(safe.left,min(p[0],safe.right)),max(safe.top,min(p[1],safe.bottom))
    if (x,y)!=p:
        ang=math.atan2(p[1]-y,p[0]-x)
        if q.progress==3:crystal(s,(x,y),g.elapsed,13,True,True)
        else:sigil.icon(s,(x,y),g.elapsed,q.progress,13)
        pg.draw.lines(s,GOLD,False,[(x+r*cos(ang+b),y+r*sin(ang+b)) for r,b in ((20,-.42),(27,0),(20,.42))],3)
    elif q.opened and compact(a) and not g.full_map_visible and hasattr(q,'absorb'):
        pass
    elif q.progress==2 and not q.opened and getattr(q,'guardian',None):
        warden.draw(s,(x,y),g.elapsed,True,-1 in q.locks,g.full_map_visible,g.elapsed-q.guardian.contact<.23)
    else:
        if q.progress==3:crystal(s,(x,y),g.elapsed,19,True,True)
        else:sigil.icon(s,(x,y),g.elapsed,q.progress,19)
        if q.progress<2 and not q.opened and compact(a):
            from .ember import inside
            if not inside(g):
                veil=pg.Surface((50,50),pg.SRCALPHA)
                pg.draw.circle(veil,(13,4,30,129),(25,25),24)
                s.blit(veil,(x-25,y-25))
    if q.warning>.5:
        pg.draw.rect(s,(147,52,87),view,3)
        if not compact(a):text(s,'Creature nearby',view.centerx,view.top+9,17,RED,bold=True,align='center')

def hint(g):
    q=g.quest
    if not q:return '探索迷宮，找到出口'
    h=q.hint(g)
    for prefix,v in [('All','水晶已集齊，飛向出口'),('Seal','封印已解開，飛到水晶上收集'),
        ('Follow','靠近紫水晶至 1.3 m 內，避開障礙'),('Aim','朝水晶掃描，或按 Q 環掃，試試短促的聲音'),
        ('Move','移動半格或轉向 36°，再次掃描'),('Scan the glyph','從不同位置或角度掃描兩次'),
        ('Locked','已鎖定！握拳再張開，或按 J 震擊'),('Scan the guardian','先按 Q 環掃，鎖定守衛')]:
        if h.startswith(prefix):return v
    return h

def ribbon(s,rect,samples,col,live):
    x,y,w,h=rect
    y+=h//2
    pg.draw.line(s,EDGE,(x,y),(x+w,y))
    if samples is None or len(samples)<8:return
    v=np.asarray(samples,dtype=float)
    count=min(len(v),w//4)
    chunks=v[:len(v)//count*count].reshape(count,-1)
    rms=np.sqrt(np.mean(chunks**2,axis=1))
    height=np.clip(rms/(.14 if live else max(.01,rms.max())),0,1)*(h//2)
    for i,l in enumerate(height):
        if l>.3:pg.draw.line(s,col,(x+i*4,y-l),(x+i*4,y+l),2)

def hud(a):
    s,g,q=a.screen,a.game,a.game.quest
    t=g.elapsed
    a.team.preview_command()
    if a.team.blocks is not None or a.team.pending is not None or a.team.show_speech_until>perf_counter():
        from .showcase import heatmap
        tile(s,(33,503,277,145))
        text(s,'語音特徵    /    MFCC',50,517,16,AQUA,bold=True)
        if a.team.mfcc is not None:
            fit_array(s,heatmap(a.team.mfcc),(50,552,238,48),smooth=True)
        text(s,a.team.message or '正在收音，放開 O 送出',50,608,15,SOFT,limit=244)
    tile(s,(26,21,294,77))
    for j,(lab,k,m,col) in enumerate([('生命',g.health,g.max_health,(253,131,151)),('能量',g.energy,g.max_energy,AQUA)]):
        yy=34+j*29
        text(s,lab,45,yy,16,col,bold=True)
        box(s,(93,yy+9,143,6),(33,54,72),None,3)
        if k>0:box(s,(93,yy+9,max(1,round(143*k/m)),6),col,None,3)
        text(s,f'{k:.0f}/{m:.0f}',304,yy+1,15,TEXT,mono=True,align='right')
    tile(s,(340,21,435,77))
    if q:
        crystal(s,(364,45),t,10,True)
        label=['尋找隱藏之門','解讀回聲符紋','打破守衛護盾','前往出口'][q.progress]
        text(s,f'{q.progress}/3    {label}',382,31,18,GOLD,bold=True)
        text(s,f'{dist(g.position,q.target):.1f} m',754,33,16,GOLD,mono=True,align='right')
    else:text(s,'自由探索   /   '+a.image_name,359,31,18,GOLD,bold=True,limit=389)
    text(s,hint(g),358,62,16,SOFT,bold=True,limit=400)
    btn(a,'Full map','收起地圖  M' if g.full_map_visible else '全圖  M',(800,25,130,46),g.toggle_full_map,on=g.full_map_visible,size=16)
    btn(a,'Inspect scan','檢視掃描',(941,25,112,46),a.open_analysis,size=16)
    btn(a,'Demo switch','展示  F1',(1064,25,123,46),g.toggle_demo,size=16)
    btn(a,'Pause','暫停  Esc',(1198,25,135,46),a.toggle_pause,size=16)
    if q:
        btn(a,'Compare','影像對照',(1198,82,135,43),a.review_toggle,size=16)
        if q.progress==1 and q.glyph.views:
            img=np.zeros((*q.glyph.pixels.shape,3),np.uint8)
            img[q.glyph.pixels]=VIOLET
            fit_array(s,img,(1222,135,94,94))
    if g.message_time>0:
        msg=g.message
        if msg.endswith('beams accepted'):
            msg='有效回波方向   '+msg.split()[0]
        if msg.startswith('Selected '):msg='已選取 '+a.offline_name+'    按空白鍵發送'
        if msg.startswith('Too little energy'):msg='能量不足，請稍候。附近生物仍會聽見聲音。'
        if msg=='No reliable return':msg='沒有可靠回波'
        xx,yy,ww=(1155,256,304) if g.full_map_visible else (680,117,468)
        tile(s,(xx-ww//2,yy,ww,40))
        text(s,msg,xx,yy+8,16,GOLD,bold=True,align='center',limit=ww-21)
    if not g.scans and not g.full_map_visible and not a.team.blocks and (g.offline or a.microphone.stream):
        text(s,'移動滑鼠瞄準',680,554,17,SOFT,align='center')
        text(s,'按空白鍵發送第一道聲波' if g.offline else ('按住 V 發聲' if a.listen=='Hold V' else '對麥克風發聲，讓洞穴顯形'),680,581,21,AQUA,bold=True,align='center')
    tile(s,(27,731,1306,89))
    detector=a.microphone.detector
    wave=a.sample_source().raw if g.offline else detector.tail if a.microphone.stream else None
    src='離線錄音  /  '+a.sample_source().origin.removeprefix('WAV • ') if g.offline else ('麥克風校正中…' if detector.calibrating else ('按住 V 發聲' if a.listen=='Hold V' else '即時麥克風'))
    if not g.offline and not a.microphone.stream:src='麥克風未連線'
    text(s,src,48,738,16,AQUA,bold=True,limit=248)
    ribbon(s,(49,770,216,34),wave,AQUA,not g.offline)
    pg.draw.line(s,EDGE,(289,744),(289,802))
    if g.offline:
        for i,(name,zh) in enumerate(zip(SAMPLES,('拍手','彈舌','口哨','哼聲'))):
            btn(a,'WAV '+name,f'{i+1}  {zh}',(312+i*98,746,89,51),lambda k=name:a.select_sample(k),on=name==a.offline_name,size=16)
    else:
        live=a.microphone.stream
        text(s,('請保持安靜約一秒' if detector.calibrating else '按住 O 說出方向') if live else '請確認麥克風權限',314,740,16,SOFT,bold=True)
        text(s,(a.team.message or f'輸入 {detector.level:.4f}    門檻 {detector.threshold:.4f}') if live else a.microphone.status,314,773,15,CYAN if live else AMBER,limit=366)
        if not live:btn(a,'Retry microphone','重試',(583,735,103,38),a.calibrate,size=16)
    pg.draw.line(s,EDGE,(712,744),(712,802))
    text(s,'Q   '+('環形掃描' if g.scan_mode!='Directional' else '定向掃描'),735,741,16,TEXT,bold=True)
    text(s,'Space  發送' if g.offline else ('按住 V 發聲' if a.listen=='Hold V' else '自動收音'),735,774,16,SOFT)
    scan=g.last_scan
    if scan:
        col=fx.scan_ink(scan).colour
        text(s,'上次射程   %.2f m'%scan.strategy.reach,898,741,16,col,bold=True)
        text(s,'時長   %.1f ms'%(scan.template.seconds*1000),898,774,16,SOFT)
    else:
        text(s,'WASD   飛行',898,741,16,TEXT,bold=True)
        text(s,'滾輪   縮放',898,774,16,SOFT)
    pg.draw.line(s,EDGE,(1079,744),(1079,802))
    text(s,('震擊冷卻   %.1f s'%g.attack_wait if g.attack_wait>0 else 'J   震擊就緒'),1100,741,16,VIOLET,bold=True)
    text(s,a.team.hand_error or ('G   握拳後張掌' if a.team.cam else 'G   啟用手勢'),1100,774,15,SOFT,limit=217)
    if a.team.cam:
        if a.team.frame is not None:
            tile(s,(1125,492,196,179))
            fit_array(s,a.team.frame[:,:,::-1].copy(),(1133,500,180,130))
            text(s,a.team.hand or '等待手勢',1223,637,16,VIOLET,align='center',limit=175)
        else:
            text(s,'等待相機影像',1223,637,15,SOFT,align='center')
    from .replay_view import fly_panel
    fly_panel(a)
    if q:
        text(s,('H  關閉引導' if q.guide else 'H  路線引導')+'     P  照片     Tab  訊號面板',45,685,15,SOFT)
        text(s,['F  Points','F  Denoise','F  Edges','F  Fill'][q.stage]+('     Filter on' if g.filtering else '     Filter off'),1315,685,15,SOFT,align='right')
        if pg.key.get_pressed()[pg.K_p] and not a.pause:
            photo,fraction=q.photograph(a.rgb)
            tile(s,(342,149,676,540))
            fit_array(s,photo,(367,168,626,436),smooth=True)
            text(s,f'照片復原   {fraction:.1%}',680,631,21,AQUA,bold=True,align='center')
    if a.pause:overlay(a)

def help_screen(a):
    s=a.screen
    s.blit(scenery('abyss'),(0,0))
    spores(s,pg.time.get_ticks()/1000)
    text(s,'E C H O B A T      /      N I G H T   D I V E',69,48,17,AQUA,bold=True)
    text(s,'How to Play',65,89,39,TEXT,bold=True)
    btn(a,'Back to menu','Main Menu',(1131,46,156,45),lambda:a.route('menu'))
    items=[
        ('開始飛行','按 WASD 移動，滑鼠瞄準，滾輪縮放。','麥克風校正時安靜一秒，再試著發聲。','離線按 1–4 選錄音，空白鍵發送。'),
        ('讀懂回波','聲音掃過的地方會顯現石牆與通道。','聲波顏色跟著頻譜變化，金色光點是回波。','按 Q 切換定向與環形掃描。'),
        ('讓影像顯形','選單匯入照片，可用特徵點生成迷宮。','任務中按 F 看回波點、降噪、輪廓與補線。','按住 P 看照片復原進度，E 切換聲音濾波。'),
        ('收集水晶','靠近第一道門，用短促、清晰的聲音掃描。','第二道門要移動半格或轉向 36° 再掃描。','第三道門先掃描鎖定守衛，再用手勢震擊。'),
        ('語音與手勢','按住 O 說 up、down、left 或 right 後放開。','按 G 啟用鏡頭，握拳後一秒內張掌震擊。','按 F3 切換辨識方法。鍵盤移動優先。'),
        ('展示與輔助','F1 開關技術展示，Tab 切換訊號面板。','按 M 顯示全圖，H 開路線，J 模擬震擊。','輔助會標記本局。按 Esc 暫停或返回。')]
    for i,(title,*body) in enumerate(items):
        x=65+i%2*623
        y=176+i//2*190
        tile(s,(x,y,600,174))
        text(s,f'0{i+1}',x+23,y+18,20,AQUA,mono=True,bold=True)
        text(s,title,x+72,y+15,23,TEXT,bold=True)
        for j,line in enumerate(body):
            text(s,line,x+73,y+60+j*32,18,SOFT,limit=515)
    text(s,'按 B 慢動作重播上一發。空白鍵暫停，左右鍵切換步驟，上下鍵切換聲束。',69,762,18,GOLD)

LABELS={
'Back to menu':'返回主選單','Resume flight':'繼續飛行','Restart':'重新挑戰','Main menu':'主選單',
'Pause':'暫停','Hide map · M':'收起地圖  M','Full map · M':'全圖  M','Inspect scan':'檢視掃描',
'Demo options':'展示設定','Compare':'影像對照','Resume':'繼續','Capture live':'麥克風收音','Mic off':'關閉收音',
'Single view':'單一檢視','Compare 4':'四段對照','6 cm demo':'6 cm 示範',
'A  Image':'A  影像','B  Recordings':'B  錄音','C  Filtering':'C  濾波','D  Noise':'D  噪聲',
'E  Spatial audio':'E  空間音效','F  Echoes':'F  回波',
'Remove corners from maze':'移除角點','Enable corners':'啟用角點',
'Play recorded sample':'播放錄音','Replay scans':'掃描回放','Image DSP':'影像處理',
'Start game':'開始探索','Offline WAV test':'離線試玩','Calibrate':'校正麥克風','Play again':'再玩一次',
'Photo overlay':'疊合原圖','Load image':'匯入圖片','Generate maze':'生成迷宮'}


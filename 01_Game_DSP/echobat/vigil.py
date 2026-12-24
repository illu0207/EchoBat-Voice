"""Keep play HUD. All map overlays are read-only and driven by actual scans."""
from math import sin,cos,pi,dist,atan2
from time import perf_counter
import numpy as np
import pygame as pg
from .gothic import label,action,panel,bars,gem,press,AQUA,SILVER,GOLD,VIOLET,WHITE,DUSK,SLATE
from . import sigil,warden,aurora,ember_art,ember,beacon
from . import boss_art
from . import lumen,replay_view,flight_effects
from .ui_draw import fit_array
from .voice import SAMPLES
from .config import METRES_PER_CELL
from .monsters import occluded
from .flight_audit import FlightAudit
from .mapping import Fusion
from .showcase import heatmap

RED=(255,127,126)
GREEN=(138,229,169)
NAMES=('Points','Denoise','Edges','Gap fill','Fusion')
METHODS=('mediapipe','mp_gesture','skin')
def cap(s,msg,x,y,n=17,c=SILVER,w=270):
    label(s,msg,x,y,n,c,limit=w)
def left(s,msg,x,y,n=17,c=SILVER,w=270):
    label(s,msg,x,y,n,c,'left',limit=w)
def bar(s,x,y,w,t,col=AQUA):
    pg.draw.rect(s,SLATE,(x,y,w,4))
    pg.draw.rect(s,col,(x,y,round(w*min(1,max(0,t))),4))
def box(s,x,y,w,h):
    pg.draw.rect(s,(6,14,26),(x,y,w,h),border_radius=10)
    pg.draw.rect(s,(56,76,94),(x,y,w,h),1,border_radius=10)
def pts(pos,r,angle,n=6):
    return [(pos[0]+r*cos(angle+i*2*pi/n),pos[1]+r*sin(angle+i*2*pi/n)) for i in range(n)]
def seal(s,p,r,t,col):
    pg.draw.circle(s,col,p,int(r),1)
    for j in (0,1):pg.draw.polygon(s,col,pts(p,r-3,t+j*pi,3),1)
    for v in pts(p,r,t):pg.draw.circle(s,GOLD,v,2)
def status(m):
    if m.stunned:return 'Stunned',VIOLET
    return {'Chase':('Chase',RED),'Investigate':('Alert',GOLD)}.get(m.state,('Idle',GREEN))
def method(a):
    t=a.team
    if t.cam or t.camera_start or t.hand_error:t.toggle(METHODS[(METHODS.index(t.method)+1)%3])
    else:t.method=METHODS[(METHODS.index(t.method)+1)%3]

class Field:
    def __init__(self,a):
        self.a=a
        self.cues=aurora.Cues(a)
        g=a.game
        self.memory=np.zeros_like(g.fusion.labels,dtype=bool)
        self.seen=self.memory.copy()
        self.bright=np.zeros_like(self.memory,dtype='f')
        self.flash=self.earned=self.manual=self.shocks=self.stuns=self.gestures=self.hits=0
        self.parts=[]
        self.start_rows=len(a.voice_lab.rec.rows)
        self.opened=False
        self.stage=-1
        self.glyph_time=-10
        self.new=0
        self.photo=self.audit_page=False
        self.advanced=False
        self.tutor=0
        self.start=g.position
        if g.quest and not hasattr(g.quest,'guardian') and not g.blind:g.quest.guardian=warden.Warden(g.quest)
        self.last=None
        self.amber=0.
        self.pulse_wide=0.
        self.incoming=0
        self.audit=g.quest.audit if g.quest else FlightAudit()
        self.maps=g.quest.maps if g.quest else {(f,e):Fusion(g.size) for f in (False,True) for e in (False,True)}
        self.gesture_before=getattr(a.team,'casts',0)
        self.hit_before=getattr(a.team,'landed',0)
        self.stage_images=[]
    @property
    def coverage(self):return float(self.seen.mean())
    def scan(self):
        a=self.a;g=a.game;q=g.quest
        sc=g.last_scan
        if sc is None or self.last is sc:return
        self.last=sc
        self.cues.scan(sc)
        f,e=g.published_settings
        if not q:
            self.audit.record(sc,g._last_truth)
            for k,v in self.maps.items():v.update(sc.variants[k])
        ev=sc.variants[f,e]
        endpoints=ev.occupied>0
        if not g.full_map_visible and not getattr(q,'active',False):
            if not sc.hits(f):
                self.cues.note('No echo   /   Aim nearer or press Q for a full sweep')
            elif not np.any(endpoints & (g.fusion.labels==1)):
                self.cues.note('Weak wall evidence   /   Try a short clap')
            elif not np.any(endpoints & ~self.memory):
                self.cues.note('Known wall   /   Aim in a new direction')
        self.new=int(np.count_nonzero(ev.observed&~self.seen))
        self.seen|=ev.observed
        self.earned=round(self.coverage*1000)
        self.flash=g.elapsed+1.75
        self.memory[ev.free>.25]=False
        wall=ev.labels==1
        self.memory|=wall
        # Longer, lower sounds leave wider and longer visual traces only.
        self.pulse_wide=float(np.clip(sc.template.seconds/.28,0,1)/(1+sc.template.centroid/1400))
        self.bright[wall]=g.elapsed+1.65+2*self.pulse_wide
        self.amber=float(sc.strategy.heard_radius)
        self.stage_images=[]
        if a.exposure:
            ex=a.exposure
            # Common crop keeps all five measured stages aligned and legible.
            yy,xx=np.where(ex.frames[0][:,:,1]>11)
            if len(xx):
                cx,cy=(int(xx.min()+xx.max())//2,int(yy.min()+yy.max())//2)
                radius=max(5,round(.55*max(np.ptp(xx),np.ptp(yy)))+2)
            else:
                cx,cy=ex.centre
                radius=ex.radius
            for frame in ex.frames:
                self.stage_images.append(replay_view.viewport_crop(frame,(cx,cy),radius))
        if q and len(q.glyph.views)!=self.stage:
            self.stage=len(q.glyph.views)
            self.glyph_time=g.elapsed
        if q and q.opened and not self.opened:self.sparks(q.target,1)
        self.opened=bool(q and q.opened)
    def sparks(self,p,k=0):
        self.parts.append((p,self.a.game.elapsed,k))
    def update(self,old):
        a=self.a;g=a.game
        self.cues.update()
        if old!=g.position and dist(self.start,g.position)>.15:self.tutor=1
        self.parts=[b for b in self.parts if g.elapsed-b[1]<.65]
        if g.burst>self.incoming:
            self.shocks+=1
            success=False
            for m in g.monsters:
                if m.stunned>=1.9 and dist(m.position,g.attack_origin)<=g.attack_radius+.01:
                    self.sparks(m.position)
                    self.stuns+=1
                    success=True
            if g.quest and g.quest.progress==2 and g.quest.opened and not self.opened:
                self.sparks(g.quest.target,1)
                success=True
            if getattr(a.team,'casts',0)>self.gesture_before:
                self.gestures+=1
                self.hits=a.team.landed-self.hit_before
                self.gesture_before=a.team.casts
        self.opened=bool(g.quest and g.quest.opened)
        self.incoming=g.burst
    def traces(self):
        a=self.a;g=a.game
        if g.full_map_visible or g.blind or not self.seen.any():return
        r=a.world_rect()
        k=r.w/len(self.seen)
        s=a.screen
        # No hidden maze access. Stale wall evidence is distinct from active geometry.
        bright=self.bright>g.elapsed
        if a.exposure and a.exposure.pulse.age<flight_effects.RETURN_END:
            bright &= self.bright < self.flash-.1
        faded=self.memory&(g.fusion.labels<0)
        for mask,col,width in ((faded,(53,80,99),.24),(bright&self.memory,AQUA,.13)):
            for y,x in np.argwhere(mask):
                p=(r.x+int((x+.5)*k),r.y+int((y+.5)*k))
                if s.get_clip().collidepoint(p):
                    pg.draw.circle(s,col,p,max(1,int(k*width)))
        ex=a.exposure
        if ex and .0<=ex.pulse.age-flight_effects.RETURN_END<.75:
            j=min(3,int((ex.pulse.age-flight_effects.RETURN_END)/.1875))
            frame=ex.frames[j]
            for y,x in np.argwhere(frame[:,:,1]>110):
                p=(r.x+int((x+.5)*k),r.y+int((y+.5)*k))
                if s.get_clip().collidepoint(p):
                    pg.draw.circle(s,tuple(map(int,frame[y,x])),p,max(2,int(k*.21)),1)
    def effects(self):
        a=self.a;g=a.game;s=a.screen;q=g.quest;t=g.elapsed;team=a.team
        rect=a.flight_rect();clip=s.get_clip();s.set_clip(rect)
        if any(t-born<.14 for _,born,_ in self.parts) and not g.full_map_visible:
            s.scroll(round(3*sin(t*97)),round(2*cos(t*127)))
        p=a.game_position(g.position)
        if q:
            x,y=a.game_position(q.target)
            if dist(q.target,g.position)<2.1 and q.progress<3:
                for j in range(15):
                    v=j*2.4+t*.54
                    r=28+8*sin(t*2+j*8)
                    pg.draw.circle(s,VIOLET,(x+r*cos(v),y+r*sin(v)-((t*22+j*13)%29)),1+j%2)
            if q.progress==2:boss_art.effects(a)
            if q.progress==2 and not q.opened and rect.collidepoint(x,y):
                locked=-1 in q.locks
                r=26 if g.full_map_visible else 68
                ink=AQUA if locked else GOLD
                pg.draw.circle(s,ink,(x,y),r,1)
                if locked:
                    sec=q.locks[-1][1]
                    pg.draw.arc(s,ink,(x-r,y-r,2*r,2*r),pi/2,pi/2+2*pi*sec/q.lock_time,4)
                if not g.full_map_visible and dist(g.position,q.target)>.29:
                    cap(s,f'BREAK SHIELD   {sec:.1f}s' if locked else 'DREADGUARD',x,y-r-14,17,ink)
            if hasattr(q,'charge'):ember_art.circle(a)
        ember_art.fight(a)
        for origin,born,kind in self.parts:
            v=(t-born)/.65
            pos=a.game_position(origin)
            for j in range(22):
                angle=j*2.4
                r=(24+j%7*11)*(1-(1-v)**3)
                x,y=pos[0]+cos(angle)*r,pos[1]+sin(angle)*r+v*v*25
                pg.draw.line(s,(GOLD if j%3 else WHITE) if kind else (VIOLET if j%3 else AQUA),(x,y),(x+cos(angle)*(1-v)*10,y+sin(angle)*(1-v)*10),2)
        if team.fist_until>perf_counter():
            v=1-min(1,team.fist_until-perf_counter())
            seal(s,p,33+v*18,t*3,VIOLET)
            cap(s,'Open palm',p[0],p[1]-66,17,GOLD)
        if g.attack_wait>0:
            pg.draw.arc(s,VIOLET,(p[0]-31,p[1]-31,62,62),pi/2,pi/2+pi*2*g.attack_wait/(q.cooldown if q else 2.5),3)
        if team.blocks is not None or team.pending:
            pg.draw.circle(s,AQUA,p,30+int(4*sin(t*16)),2)
            cap(s,'Listening' if team.blocks is not None else 'Recognizing',p[0],p[1]-49,18,AQUA)
        elif team.show_speech_until>perf_counter() and team.last_word:
            dx,dy=team.motion
            x,y=p[0]+dx*54,p[1]+dy*54
            ink=GOLD if team.stopped else AQUA
            pg.draw.polygon(s,ink,[(x+dx*13,y+dy*13),(x-dx*5-dy*8,y-dy*5+dx*8),(x-dx*5+dy*8,y-dy*5-dx*8)])
        # Warn only about previously measured walls along the player's heading.
        if not g.full_map_visible:
            d=pg.key.get_pressed()
            dx,dy=d[pg.K_d]-d[pg.K_a],d[pg.K_s]-d[pg.K_w]
            if dx or dy:
                v=atan2(dy,dx)
                for r in (.13,.18,.23):
                    ix,iy=[int(x*len(self.memory)/(g.size*METRES_PER_CELL)) for x in (g.position[0]+r*cos(v),g.position[1]+r*sin(v))]
                    if 0<=ix<len(self.memory) and 0<=iy<len(self.memory) and self.memory[iy,ix]:
                        pg.draw.arc(s,RED,(p[0]-39,p[1]-39,78,78),-v-.54,-v+.54,4)
                        break
        self.cues.effects()
        s.set_clip(clip)

    def objective(self):
        a=self.a;g=a.game;q=g.quest;s=a.screen
        if not q:
            title='Free flight'
            hint='Find the exit'
        else:
            title=('Resonance','Rune','Guardian','The exit')[q.progress]
            hint=warden.next_step(a)
            if q.progress<3:title=f'{q.progress+1} / 3     {title}'
        box(s,392,19,576,80)
        gem(s,422,45,7,VIOLET)
        cap(s,title,680,44,24,GOLD,466)
        cap(s,hint,680,76,18,WHITE,545)
        if q and q.progress<3:
            for i in range(3):gem(s,895+i*20,44,6,AQUA if i<q.progress else VIOLET if i==q.progress else SLATE)
        if not q or q.progress==3:return
        near=ember.inside(g)
        if not q.active:return
        x=30;y=170
        if q.opened:
            box(s,x,y,261,86)
            left(s,'Seal broken',x+16,y+25,20,AQUA)
            left(s,f'{sum(map(len,q.glyph.clouds))} points   /   {q.glyph.label}' if q.progress==1 else 'Crystal restored',x+16,y+58,18,WHITE,230)
            return
        if q.progress==1:
            beacon.rune_view(s,q.glyph)
            return
        if q.progress==2:
            boss_art.status(a)
            return
        box(s,x,y,261,146)
        left(s,'Collect the crystal' if q.opened else ('Echo   /   Charge','Rune   /   Two views','Warden   /   Shield')[q.progress],x+16,y+24,20,GOLD)
        if q.progress==0:
            value=getattr(q,'charge',0)
            for j in range(4):
                gem(s,x+32+j*40,y+71,13,GOLD if value>j*25 else SLATE)
            cap(s,f'{value}%',x+207,y+71,22,AQUA)
            hint='Try a short clap or click'
            if g.last_scan:
                gain=ember.amount(g.last_scan.strategy.resolution)
                hint=f'Clear echo   /   +{gain}% per scan'
            left(s,hint,x+16,y+114,16,WHITE,230)
    def feedback(self):
        a=self.a;g=a.game;team=a.team;s=a.screen
        if team.blocks is not None or team.pending or team.show_speech_until>perf_counter():
            team.preview_command()
            msg=('Listening  /  Release O' if team.blocks is not None else 'Recognizing' if team.pending else team.message)
            msg=msg.replace(' /  Wall',' /  Blocked').replace('Rejected / ','').replace('Speak louder','Too quiet  /  Speak louder').replace('Hold O longer','Too short  /  Hold O longer').replace('Brief impact','Too short').replace('OOD / unfamiliar sound','Unfamiliar sound').replace('Non-direction word','Unknown word')
            box(s,30,530,269,110)
            cap(s,msg,164,553,18,GOLD if team.stopped or not team.last_word else AQUA,245)
            if team.mfcc is not None:fit_array(s,heatmap(team.mfcc),(46,575,237,47),smooth=True)
            else:cap(s,'Up    Down    Left    Right',164,596,16,SILVER)
        if team.cam or team.camera_start or team.hand_error:
            box(s,1114,476,216,186)
            if team.frame is not None:
                fr=team.frame;h,w=fr.shape[:2]
                k=min(192/w,132/h)
                rect=pg.Rect(0,0,int(w*k),int(h*k));rect.center=(1222,554)
                fit_array(s,fr[:,:,::-1].copy(),rect)
                if team.landmarks is not None:
                    points=team.landmarks*k+np.array(rect.topleft)
                    for chain in ([0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],[13,17,18,19,20],[17,0]):
                        pg.draw.lines(s,AQUA,False,points[chain].tolist(),2)
                    for p in points:pg.draw.circle(s,GOLD,p,3)
            cap(s,aurora.hand_status(team),1222,639,15,VIOLET,195)
    def reconstruction(self,x,y):
        s=self.a.screen;ex=self.a.exposure
        if not self.stage_images or not ex:return
        progress=np.clip((ex.pulse.age-flight_effects.RETURN_END)/.76,0.,1.)
        j=min(4,int(progress*5))
        box(s,x,y,235,224)
        left(s,'Echo map',x+15,y+21,18,WHITE)
        label(s,f'{j+1} / 5',x+220,y+21,16,GOLD,'right')
        fit_array(s,self.stage_images[j],(x+43,y+38,149,137))
        for i in range(5):bar(s,x+15+i*42,y+181,36,1 if i<=j else 0)
        cap(s,NAMES[j],x+118,y+204,17,AQUA)
    def controls(self):
        a=self.a;g=a.game;s=a.screen
        if getattr(g.quest,'awaiting_enter',False):return
        if g.offline:
            for i,k in enumerate(SAMPLES):
                r=(32,482+i*48,215,41) if g.full_map_visible else (354+i*165,667,155,38)
                action(a,'WAV '+k,f'{i+1}   {k}',r,lambda k=k:a.select_sample(k),k==a.offline_name,16)
        elif not a.microphone.stream:
            action(a,'Retry microphone','Retry microphone',(515,664,330,40),a.calibrate)
        box(s,26,738,1308,79)
        action(a,'Pulse mode',('Q   Directional' if g.scan_mode=='Directional' else 'Q   Full sweep'),(42,755,185,44),lambda:press(a,pg.K_q),n=18)
        action(a,'DSP','Tab    Signal lab',(1134,755,184,44),lambda:press(a,pg.K_TAB),n=18)
        d=a.microphone.detector
        source=a.sample_source() if g.offline else None
        sample=source.raw if source else d.tail
        if g.scan_muted:sample=None
        if a.team.blocks:sample=np.concatenate(a.team.blocks[-18:])
        tag=('Space    Emit' if g.offline else 'Calibrating' if d.calibrating else 'Hold V to scan' if a.listen=='Hold V' else 'Live mic')
        if g.offline:cap(s,tag,315,769,17,AQUA,154)
        else:
            action(a,'Scan mute','X   Scan muted' if g.scan_muted else 'X   '+tag,(239,752,158,39),a.toggle_scan,not g.scan_muted,16)
            bar(s,250,799,130,0 if g.scan_muted else min(1,d.level/max(.0001,d.threshold)),AQUA)
        if sample is not None and len(sample):lumen.ribbon(s,(410,756,155,42),sample,AQUA,not g.offline)
        beacon.meter(s,g.last_scan)
        cap(s,'Sonar',855,763,15)
        state=('Scanning' if g.pending else 'Muted' if g.scan_muted else
               'No mic' if not g.offline and not a.microphone.stream else
               'Voice move' if a.team.blocks is not None else
               'Playback' if not g.offline and perf_counter()<a.mute_until else
               'Wait' if g.scan_cooldown or (not g.offline and d.cooldown) else
               'Mapping' if a.exposure and a.exposure.pulse.age<flight_effects.RETURN_END+.32 and not g.full_map_visible else 'Ready')
        cap(s,state,855,790,19,WHITE if state=='Ready' else GOLD,121)
        cap(s,'J   Shockwave',1016,763,15)
        cap(s,f'{g.attack_wait:.1f} s' if g.attack_wait else 'Ready',1016,790,19,VIOLET)
    def hud(self):
        a=self.a;g=a.game;s=a.screen
        bars(s,g)
        self.objective()
        self.cues.compass()
        if g.full_map_visible and g.quest:beacon.markers(a)
        action(a,'Full map','M    Close' if g.full_map_visible else 'M    Map',(1036,27,130,44),g.toggle_full_map,g.full_map_visible,17)
        action(a,'Pause','Esc    Pause',(1178,27,150,44),a.toggle_pause,n=17)
        left(s,f'Explored   {self.coverage:.1%}     +{self.earned} pts',44,118,17,WHITE)
        bar(s,44,138,242,self.coverage)
        if g.elapsed<self.flash and self.new:
            cap(s,f'+{100*self.new/self.seen.size:.2f}% surveyed',162,154,15,AQUA)
        if g.last_scan and not getattr(g.quest,"active",False):
            if g.elapsed<self.flash:self.reconstruction(1093,125)
            if getattr(g,'kills',0):cap(s,f'Wraiths defeated   {g.kills}',1210,414,16,GOLD)
            yy=358
            action(a,'Slow replay','Replay',(1094,yy,110,35),lambda:replay_view.toggle(a),n=16)
            if g.quest:action(a,'Compare','Compare',(1215,yy,112,35),a.review_toggle,n=16)
        if getattr(g,'presentation',False):
            label(s,'Demo protection   /   On',1324,94,16,GOLD,'right')
        elif g.quest and g.quest.active:
            label(s,"Wraiths paused",1324,94,16,AQUA,"right")
        elif g.monsters:
            m=max(g.monsters,key=lambda m:0 if m.stunned else {'Chase':3,'Investigate':2}.get(m.state,1))
            tag,ink=status(m)
            label(s,'Wraith    /    '+tag,1324,94,17,ink,'right')
            if tag in ('Alert','Chase'):label(s,'Use quieter pulses' if tag=='Alert' else 'Move away or strike',1324,113,14,SILVER,'right')
        if g.quest and g.quest.opened:pass
        elif g.quest and g.quest.progress==2 and g.quest.active and g.quest.guardian.mark is not None:
            boss_art.alert(a)
        elif g.elapsed<self.cues.until:
            box(s,394,108,572,35)
            cap(s,self.cues.last_hint,680,125,17,GOLD,552)
        elif g.message_time>0 and not g.message.endswith('beams accepted') and not g.message.startswith(('Follow','Selected ','Guardian locked','Partial glyph','Seal open','Shield broken','Move to the glowing')):
            box(s,394,108,572,35)
            cap(s,g.message,680,125,17,GOLD,552)
        if not g.scans and not g.full_map_visible:
            line='Aim with the mouse.  '+('Press Space to scan.' if g.offline else 'Hold V and clap.' if a.listen=='Hold V' else 'Clap or click to scan.')
        elif not self.tutor:line='W A S D    Move'+('' if g.offline else '      /      Hold O and say a direction')
        elif g.elapsed<18 and g.quest:line='Follow the violet beacon.   Esc opens route assistance.'
        else:line=''
        q=g.quest
        if q and q.progress<3 and (ember.inside(g) or q.opened or -1 in q.locks):
            phase=q.progress
            steps=[('Interact','Charge','Absorb'),('Scan','Move','Scan again','Absorb'),('Scan','Strike','Scan','Strike','Absorb')][phase]
            if q.opened:idx=len(steps)-1
            elif phase==0:idx=1
            elif phase==1:
                idx=0
                if len(q.glyph.views)==1:
                    p,angle=q.glyph.views[0]
                    idx=1 if dist(p,g.position)<.21 else 2
            else:idx=2*(2-q.guardian.shields)+int(-1 in q.locks)
            if not g.full_map_visible and not q.active:sigil.prompt(a)
            elif not g.full_map_visible and not q.opened:
                sigil.tutor(a,idx)
                box(s,409,605,542,44)
                for j,word in enumerate(steps):
                    xx=410+(j+.5)*540/len(steps)
                    cap(s,('OK  ' if j<idx else str(j+1)+'   ')+word,xx,625,17,AQUA if j<idx else GOLD if j==idx else SILVER,128)
                    if j==idx:bar(s,xx-46,641,92,1,GOLD)
            line=''
        if line and not g.full_map_visible:
            box(s,410,605,540,43)
            cap(s,line,680,626,18,WHITE,513)
        self.feedback()
        self.controls()
        if q and q.opened:sigil.reveal(a)
        if not g.offline:
            left(s,'Hold O   Voice move',43,711,16)
        action(a,'Gesture','G   Camera '+('on' if a.team.cam else 'off'),(1134,684,184,36),lambda:press(a,pg.K_g),bool(a.team.cam),16)
        if getattr(q,'awaiting_enter',False):
            a.buttons.clear()
            action(a,'Collect crystal','Enter    Collect crystal',(517,669,326,50),a.accept_seal,True,21,True)
            return
        if self.photo or pg.key.get_pressed()[pg.K_p]:
            a.shade(162)
            panel(s,(346,136,668,554),decor=True)
            if g.quest:pic,v=g.quest.photograph(a.rgb)
            else:pic,v=a.rgb,1.
            fit_array(s,pic,(369,191,622,429),smooth=True)
            cap(s,f'Photo restored   {v:.1%}',680,166,21,GOLD)
            cap(s,'Release P to return',680,657,17)

    def dsp(self):
        a=self.a;g=a.game;s=a.screen;sc=g.last_scan
        if not self.advanced:
            from .prism import lab
            lab(a,True)
            self.show_photo()
            return
        cap(s,'Advanced tools',208,58,32,WHITE,367)
        action(a,'Two echoes','Two echoes',(434,32,184,46),lambda:setattr(self,'advanced',False),n=18)
        action(a,'Full map','M   Map',(747,32,124,46),g.toggle_full_map,g.full_map_visible)
        action(a,'Return view','Tab   Play',(886,32,141,46),lambda:press(a,pg.K_TAB),True)
        action(a,'Demo switch','F1   Demo',(1043,32,132,46),lambda:press(a,pg.K_F1))
        action(a,'Pause','Esc   Pause',(1190,32,136,46),a.toggle_pause)
        a.draw_map()
        box(s,742,109,585,693)
        left(s,'Acquisition',767,141,24,GOLD)
        st=sc.strategy if sc else None
        values=[('Range',f'{st.reach:.2f} m' if sc else '--'),('Bandwidth',f'{sc.template.bandwidth/1000:.2f} kHz' if sc else '--'),
                ('Resolution',f'{st.resolution*100:.1f} cm' if sc else '--'),('Creatures hear',f'{st.heard_radius:.2f} m' if sc else '--'),
                ('Centroid',f'{sc.template.centroid:.0f} Hz' if sc else '--'),('Returns',f'{sc.hits(g.filtering)} / {sc.mode.count}' if sc else '--')]
        for i,(k,v) in enumerate(values):
            x=852+178*(i%3);y=181+67*(i//3)
            cap(s,k,x,y,16,SILVER)
            cap(s,v,x,y+26,20,AQUA)
        if sc:
            lumen.ribbon(s,(770,300,526,50),sc.source.raw,flight_effects.scan_ink(sc).colour,False)
            for i,f in enumerate(self.stage_images):
                fit_array(s,f,(766+109*i,369,101,92))
                cap(s,NAMES[i],815+109*i,477,15,GOLD if g.quest and i==g.quest.stage else SILVER)
        else:
            cap(s,'Scan to compare five reconstruction stages',1035,390,19,SILVER,535)
        left(s,'Scan controls',766,524,21,GOLD)
        stage=NAMES[g.quest.stage] if g.quest else 'Enhanced' if g.enhancement else 'Raw'
        buttons=[('Pulse mode','Q   '+g.scan_mode,pg.K_q),('Echo mode','Y   '+('Multiple' if g.multipath else 'Single'),pg.K_y),
                 ('Filter','F4   Filter '+('on' if g.filtering else 'off'),pg.K_F4),('Image','F   '+stage,pg.K_f),
                 ('Slow replay','B   Replay',pg.K_b)]
        for j,(k,title,key) in enumerate(buttons):
            action(a,k,title,(766+181*(j%3),549+52*(j//3),171,42),lambda key=key:press(a,key),n=16)
        cap(s,"回波測距",1213,620,17,GOLD)
        action(a,'Inspect scan','Inspect',(766,655,171,42),a.open_analysis,n=16)
        if g.quest:action(a,'Compare','Compare',(947,655,171,42),a.review_toggle,n=16)
        action(a,'Photo','Photo',(1128,655,171,42),lambda:setattr(self,'photo',True),n=16)
        if g.offline:
            for i,k in enumerate(SAMPLES):
                action(a,'WAV '+k,k,(766+135*i,715,128,36),lambda k=k:a.select_sample(k),a.offline_name==k,15)
        cap(s,('Space    Emit selected sound' if g.offline else 'X   Scan muted' if g.scan_muted else 'Hold V to scan' if a.listen=='Hold V' else 'Microphone    /    Automatic'),1034,776,17,AQUA,510)
        self.show_photo()

    def show_photo(self):
        a=self.a;s=a.screen
        if self.photo or pg.key.get_pressed()[pg.K_p]:
            a.shade(182);a.buttons.clear()
            panel(s,(164,97,1032,632),decor=True)
            for i,(name,im) in enumerate((('Source',a.rgb),('Edges',a.source_edges),('Harris corners',a.source_preview))):
                fit_array(s,im,(191+330*i,177,314,367),smooth=True)
                cap(s,name,349+330*i,579,19,GOLD)
            action(a,'Close photo','Back to signal lab',(516,634,328,52),lambda:setattr(self,'photo',False))
    def pause_menu(self):
        a=self.a;g=a.game;q=g.quest
        a.shade(190);a.buttons.clear()
        panel(a.screen,(402,87,556,667),decor=True)
        cap(a.screen,'Flight paused',680,143,32,WHITE,400)
        def resume_key(k):
            a.toggle_pause()
            a.event(pg.event.Event(pg.KEYDOWN,key=k))
        def guide():
            q.guide=not q.guide
            g.assisted|=q.guide
        def ratings():
            a.rating_enabled=not a.rating_enabled
            a.voice_lab.prompt=None
            a.voice_lab.until=0
        rows=[('Resume','Resume flight',a.toggle_pause)]
        if hasattr(a,'mix'):rows.append(('Audio settings','Audio settings',a.mix.toggle))
        if hasattr(g,'presentation'):
            rows.append(('Demo protection','Demo protection     '+('On' if g.presentation else 'Off'),g.toggle_protection))
        if q:rows.append(('Guide','Route assistance     '+('On' if q.guide else 'Off'),guide))
        if not g.offline:
            rows+=[('Voice Lab','Voice Lab',lambda:resume_key(pg.K_F8)),('Rate commands','Rate voice commands     '+('On' if a.rating_enabled else 'Off'),ratings)]
        rows+=[('Gesture settings','Gesture method     '+a.team.method,lambda:method(a)),('Flight guide','Controls',lambda:setattr(a,'show_controls',True)),('Restart','Restart flight',a.start),('Main menu','Main menu',lambda:a.route('menu'))]
        for j,(key,title,fn) in enumerate(rows):
            action(a,key,title,(464,176+j*55,432,44),fn,j==0 or (key=='Demo protection' and g.presentation),19)
        if a.show_controls:guide_page(a,True)
    def report(self):
        a=self.a;g=a.game;s=a.screen;q=g.quest
        maze,metrics,base=a.last_result
        s.blit(lumen.scenery('undercroft'),(0,0));a.shade(120)
        cap(s,'Signal report' if self.audit_page else 'The keep is open' if g.status=='victory' else 'Flight ended',680,71,40,GOLD,980)
        cap(s,('Recorded Audio Mode' if g.offline else 'Live microphone')+('   /   Assisted' if g.assisted else ''),680,121,18,SILVER,820)
        panel(s,(109,161,1142,505),decor=True)
        if not self.audit_page:
            if q:
                pic,f=self.cues.photo(q)
                fit_array(s,pic,(147,216,479,356),smooth=True)
                cap(s,'Restoring photo...' if g.status=='victory' and f<1 else f'Photo restored   {f:.1%}',386,603,19,AQUA,430)
                if g.status=='victory':cap(s,f'Rank   {aurora.rank(g)}     /     {g.collisions+g.monster_hits} impacts',386,638,21,GOLD,425)
            else:
                fit_array(s,replay_view.map_rgb(g),(150,197,465,401))
                cap(s,'Echo map',380,627,20,AQUA)
            data=q.report_data if q else self.audit.summary(maze,self.maps)
            audio,combined=data['rows'][1:]
            error=audio['mae_cm']
            cap(s,f"{base+self.earned} points     /     {int(g.elapsed)//60:02}:{int(g.elapsed)%60:02}     /     {g.collected} crystals",937,217,23,WHITE,509)
            left(s,'How well did sonar work?',699,295,25,GOLD,493)
            rows=[('Echoes found',f"{audio['returned']} / {data['targets']}"),
                  ('Average distance error','No matches' if error is None else f'{error:.2f} cm'),
                  ('Wall overlap',f"{combined['iou']:.1%}" if data['region_pixels'] else 'No map')]
            for i,(tag,val) in enumerate(rows):
                y=361+i*68
                left(s,tag,700,y,21,SILVER,312)
                label(s,val,1191,y,24,AQUA,'right',limit=175)
                pg.draw.line(s,SLATE,(700,y+32),(1191,y+32))
            left(s,'Filtered echoes vs. simulated walls.',700,566,18,WHITE,490)
            left(s,'Error uses detected returns. Overlap uses the cleaned map.',700,602,16,SILVER,490)
        else:
            data=q.report_data if q else self.audit.summary(maze,self.maps)
            rows=data['rows']
            def cm(v):return '--' if v is None else f'{v:.2f} cm'
            def percent(v):return '--' if v is None else f'{v:.1%}'
            for i,tag in enumerate(('Simulated wall reference','Raw','Filtered','Filtered + image')):
                cap(s,tag,(313,625,867,1102)[i],212,21,GOLD,335)
            for j,(name,k,fn) in enumerate([('Detected / expected','returned',lambda v:f"{v} / {data['targets']}"),('Mean absolute error','mae_cm',cm),('Paired RMSE','paired_rmse_cm',cm),('False echoes','false_echoes',str),('Wall overlap (IoU)','iou',percent)]):
                y=264+j*51
                left(s,name,162,y,19,WHITE,330)
                for i,r in enumerate(rows):cap(s,fn(r[k]),625+239*i,y,20,AQUA)
            pg.draw.line(s,SLATE,(162,497),(1196,497))
            rated=[r for r in a.voice_lab.rec.rows[self.start_rows:] if r['mode']=='play']
            correct=sum(int(r['correct']) for r in rated)
            acc=f"{correct/len(rated):.0%}   ({correct}/{len(rated)})" if rated else 'Not rated'
            for i,(tag,val) in enumerate([('Valid returns',percent(g.beams_accepted/g.beams_attempted if g.beams_attempted else None)),('Voice ratings',acc),('Gesture hits / casts',f'{self.hits} / {self.gestures}')]):
                cap(s,tag,319+359*i,539,18,SILVER);cap(s,val,319+359*i,578,25,VIOLET)
            cap(s,f"RMSE 只比較濾波前後都測到的 {data['paired']} 筆回波。影像處理只改變地圖，不會改變測距結果。",680,630,17,SILVER,1020)
        for i,(key,title,fn) in enumerate([('Play again','Play again',a.start),('DSP comparison','Game results' if self.audit_page else 'DSP results',lambda:setattr(self,'audit_page',not self.audit_page)),('New maze','New maze',lambda:a.route('preview')),('Main menu','Main menu',lambda:a.route('menu'))]):
            action(a,key,title,(180+i*254,709,237,58),fn,i==1,20)

def guide_page(a,paused=False):
    s=a.screen
    a.buttons.clear()
    if paused:a.shade(200)
    else:s.blit(lumen.scenery('undercroft'),(0,0))
    panel(s,(137,83,1086,676),decor=True)
    cap(s,'Flight guide',680,149,36,GOLD,790)
    rows=[('Move','W A S D   or   hold O and say Up, Down, Left or Right.'),
    ('Explore','Aim with the mouse. Make a sound to reveal nearby walls.'),
    ('Echo seal','Press E inside each ring. Sound to charge. E to leave.'),
    ('Rune seal','Scan once, move to the glowing circle, then scan again.'),
    ('Guardian','Scan, strike, then repeat. Fist to palm or J. Dodge red circles.'),
    ('Stay safe','Strike twice or scan a wraith and strike once to defeat it.'),
    ('Tools','X mutes scans only. Tab compares echoes. M reveals the map.'),
    ('Recorded Audio Mode','Press 1–4 to choose a sound, then Space to scan.')]
    for i,(tag,msg) in enumerate(rows):
        left(s,tag,214,222+i*51,20,AQUA,200)
        left(s,msg,426,222+i*51,20,WHITE,730)
    action(a,'Back to menu','Back to pause' if paused else 'Back to menu',(510,660,340,55),lambda:setattr(a,'show_controls',False) if paused else a.route('menu'),True,20)


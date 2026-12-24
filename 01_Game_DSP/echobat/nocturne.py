"""Nocturne audio. Only playback is mixed here, never microphone or sonar data."""
from collections import deque
from math import exp,hypot
from time import perf_counter
import pygame as pg
from .resources import ASSETS
from .voice import FS
from . import mic_prefs
from .gothic import label,action,panel,AQUA,GOLD,WHITE,SILVER,SLATE

LEVEL={'menu':.50,'explore':.25,'puzzle':.20,'chase':.40,'guardian':.45,'victory':.55,'loss':.20}
DEFAULT={'Music':100,'SFX':80,'Echo':90,'demo':False}
def track(a):
    g=a.game
    if a.scene=='menu':return 'menu'
    if a.scene=='result':
        return None if getattr(a.field,'audit_page',False) else 'victory' if g.status=='victory' else 'loss'
    if a.scene!='play' or not g or g.blind or a.demo_menu or a.movie or a.comparing or not a.inline_dsp:return None
    if getattr(a.field,'photo',False):return None
    q=g.quest
    if q and q.active:return 'guardian' if q.progress==2 and not q.opened else 'puzzle'
    if any(m.state=='Chase' and not m.stunned for m in g.monsters):return 'chase'
    return 'explore'

class Mixer:
    def __init__(self,a):
        self.a=a
        self.path=a.data_path/'nocturne.json'
        self.values=DEFAULT.copy()
        if not a.check:
            for k,v in mic_prefs.load(self.path).items():
                if k=='demo' and type(v)==bool:self.values[k]=v
                elif k in ('Music','SFX','Echo') and type(v)==int and 0<=v<=100:self.values[k]=v
        self.panel=False
        self.error=''
        self.focused=True
        self.started=False
        self.samples={}
        self.slots=[None,None]
        self.vol=[0.,0.]
        self.duck=0.
        self.previous=None
        self.next_hover=0.
        self.last_game=None
        self.last_burst=0
        self.last_scan=None
        self.next_flap=0.
        self.next_growl=0.
        self.effect=None
        self.last_speech=0.
        self.command_active=False
        self.command_tail=0.
        self.references={}
        # Store only output volume changes, never a microphone waveform.
        self.gains=[deque(maxlen=512),deque(maxlen=512)]
        self.mono={}
        self.limit_until=0.
        self.prevented=0
    def remember(self,channel,key,loop):
        if key not in self.mono:
            from scipy.signal import resample_poly
            stereo=pg.sndarray.samples(self.sample(key))
            self.mono[key]=resample_poly(stereo.mean(axis=1)/32768.,1,4)
        self.references[channel]=(perf_counter(),self.mono[key],loop)
        if loop:self.gains[channel].clear()
    def music_level(self,i,gain):
        ch=pg.mixer.Channel(i)
        ch.set_volume(gain)
        actual=ch.get_volume()
        history=self.gains[i]
        if not history or actual!=history[-1][1]:
            history.append((perf_counter(),actual))
    def adjusted_music(self,i,now):
        # A sudden drop changes the waveform across the scan window. Recreate
        # the recent output at the same 12 kHz rate used by playback_guard.
        import numpy as np
        start,wave,_=self.references[i]
        history=self.gains[i]
        if len(history)<2 or history[-1][0]<now-1.2:return None
        first=now-1.2
        n=np.arange(14400)
        indices=n+round((first-start)*12000)
        positions,levels=np.array(history).T
        changes=np.rint((positions-first)*12000).astype(int)
        gain=np.r_[0.,levels][np.searchsorted(changes,n,side='right')]
        return first,wave[indices%len(wave)]*gain*(indices>=0),False
    def playback_only(self,cap):
        a=self.a
        if (a.scene!='play' or a.game.offline
            or not self.started or self.protected() or not self.references):return False
        from .playback_guard import similarity
        now=perf_counter()
        music=[i for i in (0,1) if i in self.references and pg.mixer.Channel(i).get_busy()]
        refs=[self.references[i] for i in music]
        if a.output_style=='Speakers':
            refs.extend(r for r in self.references.values() if not r[2])
        if not refs:return False
        # Keep the same majority-of-energy rule for both output devices.
        if similarity(cap.raw,cap.fs,refs,now)**2<.5:
            adjusted=[r for i in music if (r:=self.adjusted_music(i,now)) is not None]
            if not adjusted or similarity(cap.raw,cap.fs,adjusted,now)**2<.5:return False
        self.limit_until=now+8.
        self.prevented+=1
        # Rejected playback must not consume the next player's scan.
        detector=a.microphone.detector
        detector.reset()
        detector.cooldown=0
        return True
    def init(self):
        a=self.a
        if a.check or not a.sound or self.error:return False
        if self.started and pg.mixer.get_init():return True
        try:
            if not pg.mixer.get_init():pg.mixer.init(FS,-16,2,512,allowedchanges=0)
            if pg.mixer.get_init()!=(FS,-16,2):raise pg.error('Stereo output unavailable')
            pg.mixer.set_num_channels(16)
            pg.mixer.set_reserved(6)
            self.started=a.audio_ready=True
            return True
        except pg.error as exc:
            self.error='Audio unavailable   /   '+str(exc)
            return False
    def sample(self,name):
        if name not in self.samples:
            self.samples[name]=pg.mixer.Sound(str(ASSETS/'nocturne'/(name+'.wav')))
        return self.samples[name]
    def set(self,key,v):
        self.values[key]=bool(v) if key=='demo' else max(0,min(100,int(v)))
        if not self.a.check:
            try:mic_prefs.store(self.path,self.values)
            except OSError:self.a.status='Could not save audio preferences'
    def music_blocked(self):
        a=self.a
        return (not self.focused or not a.sound or a.voice_lab.mode or
                (a.microphone.stream is not None and a.microphone.detector.calibrating))
    def muted(self):
        # Effects and echo playback stay silent until command processing finishes.
        t=self.a.team
        return (self.music_blocked() or t.blocks is not None or t.pending is not None or
                t.waiting is not None or perf_counter()<t.silent_until)
    def stop_effects(self):
        for i in range(2,pg.mixer.get_num_channels()):pg.mixer.Channel(i).stop()
    def begin_command(self):
        if not self.started or not pg.mixer.get_init():return
        self.stop_effects()
        # Attenuate immediately, without restarting either crossfade channel.
        master=self.music_target(track(self.a),0.)
        for i,k in enumerate(self.slots):
            if k is not None:self.music_level(i,LEVEL[k]*master*self.vol[i])
    def quiet(self):
        if not self.started or not pg.mixer.get_init():return
        for i in range(2):self.music_level(i,0.)
        self.stop_effects()
        self.duck=0.
    def protected(self):
        a=self.a
        return bool(a.microphone.stream is not None and a.scene=='play' and not a.game.offline
                    and a.output_style=='Speakers' and self.values['demo'])
    def music_target(self,name,dt):
        a=self.a;d=a.microphone.detector
        live=a.microphone.stream is not None
        now=perf_counter()
        held=a.team.blocks is not None
        if self.command_active and not held:
            # Cover the router's 80 ms recording tail and its 120 ms timeout.
            self.command_tail=now+.12
        self.command_active=held
        command=held or now<self.command_tail
        if live and not command and (d.active or d.level>=d.threshold or (a.listen=='Hold V' and pg.key.get_pressed()[pg.K_v])):
            self.last_speech=perf_counter()+.28
        if not name or self.music_blocked() or self.protected() or self.panel:
            self.duck=0.
        else:
            gain=1.
            if a.scene=='play' and a.pause:gain=.27
            if live and self.values['demo']:gain*=.58
            if live and now<self.limit_until:gain*=.35
            if command:gain*=.40 if a.output_style=='Headphones' else .10
            elif live and now<self.last_speech:gain*=0. if self.values['demo'] else .12
            if live and perf_counter()<a.mute_until:gain*=.48
            self.duck=gain if gain<self.duck else gain+(self.duck-gain)*exp(-dt/.34)
        return self.duck*self.values['Music']/100
    def crossfade(self,name,dt):
        master=self.music_target(name,dt)
        if not name or self.music_blocked() or self.panel or self.protected():
            for i in range(2):self.music_level(i,0.)
            for i in (2,5):pg.mixer.Channel(i).stop()
            return
        if name not in self.slots:
            slot=0 if self.vol[0]<=self.vol[1] else 1
            self.slots[slot]=name
            self.vol[slot]=0
        for i,k in enumerate(self.slots):
            if k is None:continue
            ch=pg.mixer.Channel(i)
            wanted=k==name
            self.vol[i]=max(0,min(1,self.vol[i]+(1 if wanted else -1)*dt/1.05))
            if not self.vol[i] and not wanted:
                ch.stop();self.slots[i]=None
                continue
            if wanted and (not ch.get_busy() or ch.get_sound()!=self.sample(k)):
                ch.set_volume(0.)
                ch.play(self.sample(k),loops=-1)
                self.remember(i,k,True)
            self.music_level(i,LEVEL[k]*master*self.vol[i])
    def fx(self,name,gain=.6,pan=0.,channel=2,ambient=False):
        a=self.a
        if self.muted() or self.panel or not self.values['SFX'] or a.pause or not track(a):return
        if a.microphone.stream is not None and (a.microphone.detector.active or (ambient and self.protected())):return
        if not self.init():return
        try:
            sample=self.sample(name)
            vol=min(1.,gain*1.15)*self.values['SFX']/100
            if a.scene=='play' and not a.game.offline and a.output_style=='Speakers':
                if ambient and self.values['demo']:return
                if ambient:vol*=.85 if perf_counter()>=self.limit_until else .30
                else:
                    vol*=.95
                    a.mute_until=max(a.mute_until,perf_counter()+sample.get_length()+.12)
                    a.microphone.cut(a.mute_until)
            ch=pg.mixer.Channel(channel)
            ch.set_volume(vol*min(1,1-pan),vol*min(1,1+pan))
            ch.play(sample)
            if ambient:self.remember(channel,name,False)
        except (pg.error,OSError):a.status='Effect unavailable'
    def cue(self,g,kind):
        q=g.quest
        if kind=='collect':self.fx('absorb',.82,channel=3)
        elif kind=='open' and q.progress==0:self.fx('charge4',.85,channel=3)
        elif kind in ('open','fracture'):self.fx('shatter',.88,channel=3)
        elif kind=='lock' and q.active and q.progress==0:self.fx('charge'+str(max(1,min(4,q.charge//25))),.84,channel=3)
        elif kind=='lock' and q.active and q.progress==2:self.fx('rune',.68,channel=3)
        elif kind=='shock':self.fx('attack',.8,channel=4)
        else:return False
        return True
    def update(self,dt):
        a=self.a
        if self.music_blocked():
            self.quiet()
            return
        if not self.init():return
        k=track(a)
        try:self.crossfade(k,dt)
        except (OSError,pg.error) as exc:
            self.quiet()
            self.error='Music unavailable   /   '+str(exc)
            return
        if not k or self.panel or a.pause:return
        if a.scene=='menu':
            hover=next((key for key,(rect,_) in a.buttons.items() if rect.collidepoint(a.mouse)),None)
            if hover and hover!=self.previous and perf_counter()>self.next_hover:
                self.fx('hover',.21,channel=5)
                self.next_hover=perf_counter()+.1
            self.previous=hover
        if a.scene!='play':return
        g=a.game;t=g.elapsed
        if self.last_game is not g:
            self.last_game=g
            self.last_burst=0
            self.next_flap=self.next_growl=0.
            self.last_scan=None
            self.previous_pos=g.position
        q=g.quest
        if g.burst>self.last_burst and (not q or q.opened):self.fx('attack',.64,channel=4)
        self.last_burst=g.burst
        if self.last_scan is not g.last_scan:
            self.last_scan=g.last_scan
            if q and q.active and q.progress==1 and not q.opened and q.glyph.views:self.fx('rune',.49,channel=3)
        moving=g.position!=self.previous_pos
        self.previous_pos=g.position
        if q and q.active:return
        if moving and t>self.next_flap:
            self.fx('wings',.40,channel=2,ambient=True)
            self.next_flap=t+.84
        if t>self.next_growl:
            self.next_growl=t+(2.2 if k=='chase' else 4.7)
            source=g.nearest_audio()
            if source and source[0]<2.7:
                from math import sin
                d,angle,blocked,chasing=source
                self.fx('growl',(.76 if chasing else .60)*(1-d/3.3)*(.5 if blocked else 1),sin(angle)*.92,channel=5,ambient=True)
    def toggle(self):
        self.panel=not self.panel
        self.a.buttons.clear()
        if self.panel:self.quiet()
    def draw(self):
        a=self.a;s=a.screen
        a.shade(210);a.buttons.clear()
        panel(s,(302,95,756,650),decor=True)
        label(s,'Audio settings',680,158,35,GOLD)
        for j,key in enumerate(('Music','SFX','Echo')):
            y=211+j*82
            v=self.values[key]
            label(s,{'Music':'Music','SFX':'Sound effects','Echo':'Echo playback'}[key],366,y+20,19,WHITE,'left')
            action(a,key+' down','-',(556,y,49,42),lambda k=key:self.set(k,self.values[k]-5),n=22)
            for i in range(20):
                pg.draw.rect(s,AQUA if i*5<v else SLATE,(623+i*10,y+13,7,17),border_radius=2)
            label(s,str(v)+'%',864,y+21,19,WHITE)
            action(a,key+' up','+',(921,y,49,42),lambda k=key:self.set(k,self.values[k]+5),n=22)
        action(a,'Demo audio','Demo audio    '+('On' if self.values['demo'] else 'Off'),(373,470,290,50),lambda:self.set('demo',not self.values['demo']),self.values['demo'],19)
        action(a,'Master audio','Master    '+('On' if a.sound else 'Off'),(691,470,290,50),lambda:setattr(a,'sound',not a.sound),a.sound,19)
        label(s,'Demo audio silences music and ambience on speakers during live play.',680,566,18,SILVER,limit=675)
        label(s,self.error or 'If speakers trigger scans, enable Demo audio or use headphones.',680,599,18,AQUA,limit=675)
        action(a,'Close audio','Back',(526,647,308,54),self.toggle,True,21)


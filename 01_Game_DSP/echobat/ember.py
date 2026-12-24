"""Additional game rules only. Acquisition, beam selection and DSP are inherited."""
from math import dist,atan2,cos,sin,pi
from . import voice_game
from .voice_game import VoiceGame
from .quest import Quest
from .warden import Warden
import numpy as np
from functools import partial
from .rune_channel import new_cavity,scan_rune
from .rune_imaging import RuneImage
from .monsters import occluded,cell,path_from_position

RADIUS=1.8
REVEAL=2.4
FLIGHT=.5

def inside(g,p=None):
    q=g.quest
    if not q or q.progress>=3:return False
    pos=g.position if p is None else p
    return dist(pos,q.target)<=RADIUS and not occluded(g._maze,pos,q.target)

def amount(resolution):
    return 100 if resolution<=.13 else 50 if resolution<=.30 else 25

def in_range(g,i,m):
    return dist(m.position,g.position)<=(2.6 if g.quest and i in g.quest.locks else 1.5) and not voice_game.occluded(g._maze,g.position,m.position)

class EmberGame(VoiceGame):
    def __init__(self,maze,difficulty,**kw):
        super().__init__(maze,difficulty,**kw)
        if self.quest:self.quest=SealQuest(self,difficulty);self.quest.view(self)
        if self.quest:
            seed=int.from_bytes(np.packbits(maze.walls).tobytes(),'little')
            self._cavity=new_cavity(seed)
            self._rune_rng=np.random.default_rng([seed,17])
        self.kills=0
        self.presentation=False
        self.scan_muted=False
        self.impacts=[]
        self.checkpoints=[]
        for m in self.monsters:m.hp=2

    def begin(self,source):
        old=self.aim
        if inside(self) and self.quest.active and self.scan_mode=='Directional' and not self.quest.opened:
            x,y=self.quest.target
            self.aim=atan2(y-self.position[1],x-self.position[0])
        try:job=super().begin(source)
        finally:self.aim=old
        if job:
            self.scan_epoch=self.quest.epoch if self.quest and self.quest.active else None
            self.checkpoints=list(self.monsters)
            self.scan_station=self.quest.progress if self.quest else None
            if self.scan_epoch is not None and self.scan_station==1 and not self.quest.opened:
                settings,work=job
                return settings,partial(scan_rune,work,self._cavity,self.quest.target,
                    bool(self.quest.glyph.views),int(self._rune_rng.integers(2**32)),settings[0])
        return job

    def hand_attack(self):
        if self.status!='playing' or self.attack_wait>0:return
        q=self.quest
        if q and q.active and (q.progress!=2 or q.opened or -1 not in q.locks):
            if not q.opened:self.notify('Scan the knight first' if q.progress==2 else 'Make a sound to scan',1.)
            return
        self.attack_wait,self.burst=(q.cooldown if q else 2.5),.42
        self.attack_origin=self.position
        self.attack_radius=2.6 if q and q.locks else 1.5
        shield=bool(q and q.shock(self))
        survivors=[]
        locks={-1:q.locks[-1]} if q and -1 in q.locks else {}
        hits=deaths=0
        for i,m in enumerate(self.monsters):
            if not (q and q.active) and in_range(self,i,m):
                hits+=1
                damage=2 if q and i in q.locks else 1
                m.hp=max(0,getattr(m,'hp',2)-damage)
                self.impacts.append((self.elapsed,m.position,damage,m.hp==0))
                if not m.hp:
                    deaths+=1
                    continue
                m.stunned=2.
                if q:q.stuns+=1
            elif q and i in q.locks:locks[len(survivors)]=q.locks[i]
            survivors.append(m)
        if q:q.locks=locks
        if len(survivors)!=len(self.monsters):
            self.monsters[:]=survivors
            if self.pending:
                # Reindex asynchronous echo contacts by identity when one target dies mid-scan.
                by_id={id(m):p for m,p in zip(self.checkpoints,self.target_snapshot)}
                self.checkpoints=survivors[:]
                self.target_snapshot=[by_id[id(m)] for m in survivors]
        self.kills+=deaths
        old=self.energy
        self.energy=min(self.max_energy,self.energy+15*deaths)
        if deaths:self.notify(f'Wraith defeated    +{100*deaths} pts    +{self.energy-old:.0f} energy',1.5)
        elif shield:self.notify('First shield shattered   /   Scan again' if not q.opened else 'Guardian defeated!',1.4)
        elif hits:self.notify('Wraith stunned   /   Strike again',1.2)
        elif q and q.progress==2 and inside(self):self.notify('Scan the knight before striking',1.4)
        else:self.notify('Move closer to strike',1.)
        return hits+int(shield)

    def tick(self,dt,motion=(0,0)):
        self.impacts=[e for e in self.impacts if self.elapsed-e[0]<.88]
        q=self.quest
        if q and q.active and not q.opened and not inside(self):q.leave(self)
        if not self.presentation and not (q and q.active):return super().tick(dt,motion)
        # Keep the full enemy list for asynchronous returns, but omit patrol and
        # contact processing during the puzzle. Always restore the same list.
        patrol=self.monsters
        self.monsters=[]
        try:super().tick(dt,(0,0) if q and q.opened else motion)
        finally:self.monsters=patrol
        if q and q.active and not q.opened and not inside(self):q.leave(self)

    def toggle_protection(self):
        self.presentation=not self.presentation
        self.assisted |= self.presentation

    def interact(self):
        q=self.quest
        if not q or self.status!='playing' or q.progress==3 or q.opened:return False
        if q.active:
            q.leave(self)
            return False
        if not inside(self):
            self.notify('Follow the crystal. Enter its ring with a clear path.',1.4)
            return False
        q.epoch+=1
        q.active=True
        if q.progress==2:q.guardian.reset_cast()
        q.warning=0
        q.locks.clear()
        self.message_time=0
        return True

    def report(self):
        maze,metrics,score=super().report()
        return maze,metrics,score+100*self.kills

class SealQuest(Quest):
    def __init__(self,g,difficulty):
        super().__init__(g,difficulty)
        self.glyph=RuneImage()
        self.guardian=Warden(self)
        self.active=False
        self.epoch=0
        self.charge=0
        self.absorb=0
        self.awaiting_enter=False
        self.confirmed=False
        self.take_origin=None
        self.lock_time=10.
        self.last_gain=0
        self.gained_at=-2.

    def confirm(self):
        if self.awaiting_enter:
            self.awaiting_enter=False
            self.confirmed=True
            self.absorb=REVEAL

    def leave(self,game):
        self.active=False
        if self.progress==2:self.guardian.reset_cast()
        self.epoch+=1
        self.locks.pop(-1,None)
        game.hit_cooldown=max(game.hit_cooldown,.8)
        game.notify('Interaction ended   /   E to resume',1.1)

    def shock(self,game):
        if not self.active:return False
        if self.progress!=2:return super().shock(game)
        if self.opened or -1 not in self.locks or not inside(game):return False
        self.charges+=1
        self.locks.pop(-1)
        self.epoch+=1  # discard scans already in flight before this strike
        self.guardian.shields-=1
        self.guardian.fracture=game.elapsed
        self.guardian.reset_cast()
        self.opened=self.guardian.shields==0
        self.chime='open' if self.opened else 'fracture'
        if not self.opened:
            game.attack_wait=.55
            game.energy=min(game.max_energy,game.energy+25)
        return True

    def observe(self,game,scan,filtered,targets):
        # Retain the original per-beam wall and enemy processing; handle seals separately.
        was_open=self.opened
        self.opened=True
        try:super().observe(game,scan,filtered,() if self.active else targets)
        finally:self.opened=was_open
        self.last_gain=0
        if not self.active or getattr(game,'scan_epoch',None)!=self.epoch or not inside(game):return
        if self.opened or self.progress>=3 or getattr(game,'scan_station',self.progress)!=self.progress or not inside(game,scan.position):return
        valid=[b for b in scan.beams(filtered) if b.first is not None and b.first.confidence>=.18]
        if not valid and self.progress!=1:
            game.notify('No clear echo   /   Try a short clap')
            return
        if self.progress==0:
            self.last_gain=min(100-self.charge,amount(scan.strategy.resolution))
            self.gained_at=game.elapsed
            self.charge+=self.last_gain
            if self.charge<100:
                game.notify(f'+{self.last_gain}% charge   /   Sound again',1.)
                self.chime='lock'
                return
        elif self.progress==1:
            gl=self.glyph
            if gl.views and dist(gl.views[0][0],scan.position)<.21:
                game.notify('Move to the glowing ring',1.)
                return
            view=getattr(scan,'rune_view',None)
            if view is None or not gl.add(view):
                game.notify('Unclear echo   /   Try a sharp clap',1.6)
                return
            if not gl.label:
                game.notify('Move to the glowing ring',1.)
                return
        else:
            self.locks[-1]=(self.target,self.lock_time)
            self.chime='lock'
            game.notify('Guardian locked   /   Strike!',1.)
            return
        self.opened=True
        self.chime='open'
        game.notify('Seal open',.6)

    def tick(self,game,dt,old):
        if self.progress==2 and self.active and not self.opened and inside(game):
            self.guardian.advance(game,dt)
        if self.progress==0 and not self.opened and cell(game.position)==self.stations[0] and cell(old)!=self.stations[0]:
            game.position=old
            game.notify('Sound to charge' if self.active else 'Press E to interact',.7)
        if self.opened and self.progress<3 and game.status!='loss':
            self.absorb+=dt
            if game.presentation and not self.confirmed and self.absorb>=1.2:
                self.awaiting_enter=True
                self.absorb=1.2
            if self.absorb>=REVEAL+FLIGHT:
                self.confirmed=self.awaiting_enter=False
                self.active=False
                self.epoch+=1
                self.take_origin=self.target
                self.progress+=1
                self.opened=False
                self.absorb=0
                game.collected=self.progress
                game.health=min(game.max_health,game.health+1)
                game.energy=game.max_energy
                game.hit_cooldown=1.
                self.chime='collect'
                game.notify(f'Crystal acquired    {self.progress} / 3',1.7)

        for item,(p,t) in list(self.locks.items()):
            if t<=dt:
                del self.locks[item]
            else:
                self.locks[item]=(p,t-dt)
        for fusion in (*self.maps.values(),self.scored):
            fusion.balance *= np.exp(-dt/game.memory_seconds)
        if game.status=='loss':
            return
        if game.status=='victory' and self.progress<3:
            game.status='playing'
            game.notify("Exit sealed  /  Restore all three crystals first")
        if self.guide:
            k=cell(game.position),self.progress
            if k!=self.route_key:
                self.trail=path_from_position(game._maze,game.position,self.stations[self.progress])
                self.route_key=k
        self.warning=max(0.,self.warning-dt)
        if any(not m.stunned and dist(m.position,game.position)<.94 and
               not occluded(game._maze,game.position,m.position) for m in game.monsters):
            if not self.warning:
                self.chime=self.chime or 'danger'
                self.warning=1.25


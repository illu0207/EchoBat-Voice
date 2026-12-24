"""Input adapters. No system-wide hooks, no recordings saved."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
from .directions import command_trace,coefficients,mono16
from .game import SPEED, collides
from .config import METRES_PER_CELL

VECTORS={'up':(0,-1),'down':(0,1),'left':(-1,0),'right':(1,0)}

def open_hand(method):
    from gesture import GestureWorker,GestureConfig
    worker=GestureWorker(GestureConfig(method=method))
    try:
        return worker.start()
    except Exception:
        worker.stop()
        raise

def recognize_take(take,personal=None):
    audio=take.audio()
    if take.dropped:return 'unknown',0.,(),'Input dropped',None
    result=command_trace(audio,take.fs,personal)
    near_limit=np.count_nonzero(np.abs(audio)>=.999)>=3
    return (*result,near_limit)

class Controls:
    def __init__(self):
        self.personal=self.rating=None
        self.casts=0
        self.landed=0
        self.speech_pool=ThreadPoolExecutor(1,thread_name_prefix='directions')
        self.camera_pool=ThreadPoolExecutor(1,thread_name_prefix='hand')
        self.scores=()
        self.near_limit=False
        self.fist_until=0.
        self.mfcc=None
        self.show_speech_until=0.
        self.next_preview=0.
        self.command_fs=16000
        self.word_mic=None
        self.take=None
        self.landmarks=None
        self.method='mediapipe'
        self.cam=None
        self.camera_start=None
        self.hand_error=''
        self.message=''
        self.motion=(0,0)
        self.duration=1.5*METRES_PER_CELL/SPEED
        self.waiting=None
        self.voice_heading=None
        self.mouse_anchor=None
        self.last_word=''
        self.word_score=0.
        self.stopped=False
        self.remaining=0.
        self.blocks=None
        self.pending=None
        self.silent_until=0.
        self.ready_at=0.
        self.frame=None
        self.hand=''

    def begin(self,mic):
        if self.blocks is not None:return
        if self.waiting is not None:
            self.message='Next command already queued'
            return
        self.scores=()
        self.near_limit=False
        self.mfcc=None
        self.show_speech_until=perf_counter()+2.
        self.last_word=''
        if mic.stream is None:
            self.message='Live microphone required'
        elif mic.detector.calibrating:
            self.message='Wait for calibration'
        else:
            self.word_mic=mic
            self.take=mic.begin_word()
            self.blocks=self.take.frames
            self.command_fs=mic.detector.fs
            self.message='Listening... release O'

    def release(self,mic):
        if self.blocks is None:return
        take=self.take
        self.blocks=self.take=None
        mic.end_word(take)
        self.silent_until=perf_counter()+.45
        self.message='Recognizing...'
        task=self.speech_pool.submit(recognize_take,take,self.personal)
        if self.pending is None:
            self.pending=task
        else:
            self.waiting=task
        self.message='Queued' if self.remaining or self.waiting else 'Recognizing...' 

    def capture(self,frame):
        if self.blocks is not None and len(self.blocks)<300:self.blocks.append(frame)

    def preview_command(self):
        now=perf_counter()
        if self.blocks and now>=self.next_preview:
            self.next_preview=now+.1
            a=np.concatenate(self.blocks[:])[:2*self.command_fs]
            if len(a)>.06*self.command_fs:
                self.mfcc=coefficients(mono16(a,self.command_fs))

    def move(self,dt,manual,game=None,mouse=None):
        if any(manual):
            self.voice_heading=None
            if self.blocks is not None or self.pending is not None or self.remaining>0:
                self.message='Manual override'
                self.cancel_voice()
            return manual
        if self.remaining<=0 and self.pending is not None and self.pending.done():
            future,self.pending,self.waiting=self.pending,self.waiting,None
            try:
                word,prob,*detail=future.result()
                self.scores,reason=detail[:2] or ((), '')
                self.near_limit=bool(detail[3]) if len(detail)>3 else False
                self.mfcc=detail[2] if len(detail)>2 else None
                self.show_speech_until=perf_counter()+3.5
                self.message=('Rejected / '+reason) if reason else f'{word.upper()}  {prob:.0%}'
                self.last_word=''
                self.rating=word if word in VECTORS and not reason else "reject"
                if word in VECTORS and not reason:
                    self.motion=VECTORS[word]
                    self.last_word,self.word_score=word,float(prob)
                    self.stopped=False
                    self.voice_heading=float(np.arctan2(self.motion[1],self.motion[0]))
                    self.mouse_anchor=tuple(mouse) if mouse is not None else None
                    self.remaining=self.duration
            except Exception as e:
                self.message='Voice failed / '+type(e).__name__
        if self.remaining>0 and dt>0:
            dt=min(dt,.05)
            # Integrate the easing curve over the frame, including a partial
            # last frame. Its peak velocity is the normal keyboard speed.
            def ease(u):
                return u*u*(3-2*u)
            u=1-self.remaining/self.duration
            self.remaining=max(0.,self.remaining-dt)
            travel=METRES_PER_CELL*(ease(1-self.remaining/self.duration)-ease(u))
            dx,dy=self.motion
            if game is not None:
                x,y=game.position
                def blocked(d):
                    return collides(game._maze,x+d*dx,y+d*dy)
                if blocked(travel):
                    lo,hi=0.,travel
                    for _ in range(12):
                        mid=(lo+hi)/2
                        if blocked(mid):hi=mid
                        else:lo=mid
                    travel=max(0.,lo-1e-6)
                    self.remaining=0.
                    self.stopped=True
                    self.message=f'{self.last_word.upper()}  {self.word_score:.0%}  /  Wall'
            return tuple(v*travel/(SPEED*dt) for v in self.motion)
        return manual

    def toggle(self,method=None):
        if self.cam or self.camera_start:
            self.stop_hand()
            if not method:return
        if method:self.method=method
        self.hand_error=''
        self.camera_start=self.camera_pool.submit(open_hand,self.method)

    def stop_hand(self):
        self.landmarks=None
        self.fist_until=0.
        if self.camera_start:
            old,self.camera_start=self.camera_start,None
            def retire():
                try:worker=old.result()
                except Exception:return
                worker.stop()
            self.camera_pool.submit(retire)
        if self.cam:
            self.camera_pool.submit(self.cam.stop)
            self.cam=None
        self.frame=None
        self.hand=''

    def update_hand(self,game):
        if self.camera_start and self.camera_start.done():
            job,self.camera_start=self.camera_start,None
            try:
                self.cam=job.result()
                self.ready_at=perf_counter()
            except Exception as e:
                self.hand_error='Camera failed / '+type(e).__name__
                if game is not None:game.notify('Check camera access. G retries. F3 switches method.',3)
        if not self.cam:return
        out,self.frame=self.cam.latest()
        if self.cam.error or perf_counter()-(out.raw.t_frame if out else self.ready_at)>5:
            self.stop_hand()
            self.hand_error='Camera lost / G retries'
            return
        self.landmarks=None
        if out:
            points=getattr(out.raw,'landmarks_px',None)
            if isinstance(points,np.ndarray) and points.shape==(21,2) and np.isfinite(points).all():
                self.landmarks=points.copy()
            self.hand=out.smooth.value.upper()+'  /  '+out.phase
            if out.phase=='ARMED' and out.smooth.value.upper()=='FIST':
                self.fist_until=out.raw.t_frame+1.
            elif out.phase!='ARMED':
                self.fist_until=0.
        for event in self.cam.poll():
            if game is not None and event.kind=='attack' and 0<=perf_counter()-event.t_frame<.6:
                if getattr(game,'attack_wait',0)<=0:
                    hits=game.hand_attack()
                    self.casts+=1
                    self.landed+=int(bool(hits))

    def cancel_voice(self):
        self.mfcc=None
        self.show_speech_until=0.
        if self.word_mic is not None:
            if self.blocks is not None or self.pending is not None:
                self.word_mic.abort_word()
                self.silent_until=perf_counter()+.45
            self.word_mic=self.take=None
        self.blocks=None
        if self.pending:self.pending.cancel()
        if self.waiting:self.waiting.cancel()
        self.pending=self.waiting=None
        self.voice_heading=self.mouse_anchor=None
        self.last_word=''
        self.stopped=False
        self.remaining=0.
        self.scores=()
        self.near_limit=False

    def cancel(self):
        self.cancel_voice()
        self.message=''
        self.stop_hand()

    def close(self):
        self.cancel()
        self.camera_pool.shutdown(wait=True)
        self.speech_pool.shutdown(wait=True,cancel_futures=True)



def tick_flight(game,dt,motion,*,voice_motion=False):
    # Only voice gets a swept preflight. Never change health or hit cooldown.
    if voice_motion and any(motion):
        from math import hypot
        dx,dy=motion
        speed=SPEED*min(max(dt,0.),.05)/max(1.,hypot(dx,dy))
        x,y=game.position
        for part in (.25,.5,.75,1.):
            nx=x+dx*speed*part
            ny=y+dy*speed*part
            if (dx and collides(game._maze,nx,y)) or (dy and collides(game._maze,nx,ny)):
                motion=(0,0)
                break
    guardian=getattr(getattr(game,'quest',None),'guardian',None)
    if guardian:
        motion=guardian.intercept(game,motion,dt)
    game.tick(dt,motion)
    if guardian:guardian.update(game)

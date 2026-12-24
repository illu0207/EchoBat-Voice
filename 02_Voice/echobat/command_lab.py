"""Voice feedback and enrollment for live play."""
from time import perf_counter
import random,uuid
import pygame as pg
from .dynamic_voice import dynamic_model
from .temporal_voice import temporal_model
from .voice_profile import Records,WORDS,COLS,N,stats,inspect_take
from .gothic import label,panel,AQUA,GOLD,SILVER,WHITE,DUSK,VIOLET

ARROWS={pg.K_UP:'up',pg.K_DOWN:'down',pg.K_LEFT:'left',pg.K_RIGHT:'right'}
ENTER=(pg.K_RETURN,pg.K_KP_ENTER)

def summary(rows):
    _,c,n=stats(rows)
    return f'{c} correct    {n-c} wrong    {c/n:.1%}' if n else 'No ratings yet'

class VoiceLab:
    def __init__(self,a):
        self.app=a
        self.rec=Records(None if a.check else a.data_path/'voice_lab')
        self.mode=''
        self.prompt=None
        self.note=self.rec.error
        self.until=0
        self.job=None
        self.take=None
        self.clips=[]
        self.session=None
        self.page='play'
        self.sync()

    def sync(self):
        self.app.team.personal=temporal_model() if self.rec.temporal else dynamic_model() if self.rec.dynamic else self.rec.model if self.rec.active else None
        self.tally=summary(self.rec.view('play'))

    def reset(self):
        if self.take is not None or self.job:
            self.app.microphone.abort_word()
        if self.job:self.job.cancel()
        self.take=self.job=self.prompt=None
        self.mode=''
        self.clips=[]
        self.app.team.rating=None
        self.until=0

    def ready(self):
        a=self.app
        return (a.scene=='play' and not a.game.offline and not a.pause and not a.demo_menu
                and not a.comparing and not a.movie and a.path_entry is None)

    def open(self,mode):
        a=self.app
        a.team.cancel_voice()
        a.pending_audio=None
        if a.audio_ready and pg.mixer.get_init():pg.mixer.stop()
        a.microphone.cut(perf_counter()+.12)
        self.mode=mode
        self.note=self.rec.error
        self.prompt=None

    def leave(self):
        self.reset()
        self.app.team.silent_until=perf_counter()+.45
        self.app.microphone.cut(self.app.team.silent_until)

    def feedback(self,truth):
        self.rec.add('play',truth,self.prompt)
        self.sync()
        self.prompt=None
        self.note=self.tally
        self.until=perf_counter()+3
        if self.mode=='wrong':
            note=self.note
            self.leave()
            self.note=note
            self.until=perf_counter()+3

    def event(self,e):
        if e.type==pg.QUIT:return False
        if self.mode=='fitting':return True
        if e.type==pg.WINDOWFOCUSLOST:
            if self.mode:self.leave()
            self.prompt=None
            return False
        if not self.mode and not self.ready():return False
        if self.mode and e.type==pg.WINDOWCLOSE:return False
        if self.mode and e.type==pg.KEYUP and e.key==pg.K_o:
            if self.take:self.release()
            return True
        if e.type!=pg.KEYDOWN:return bool(self.mode)
        k=e.key
        if getattr(e,'repeat',False) and (self.mode or k in (*ENTER,pg.K_ESCAPE,pg.K_F8)):return True
        try:
            if not self.mode:
                if k==pg.K_F8:
                    self.open('stats')
                    self.page='play'
                    self.session=None
                elif self.prompt and perf_counter()<self.until and k in (*ENTER,pg.K_ESCAPE):
                    if k in ENTER and self.prompt=='reject':return True
                    if k in ENTER:self.feedback(self.prompt)
                    else:
                        pred=self.prompt
                        self.open('wrong')
                        self.until=perf_counter()+5
                        self.prompt=pred
                else:
                    if k==pg.K_o:self.prompt=None;self.until=0
                    return False
            elif self.mode=='wrong':
                if k in ARROWS and ARROWS[k]!=self.prompt:self.feedback(ARROWS[k])
                elif k==pg.K_ESCAPE:self.feedback('unknown')
                elif k==pg.K_BACKSPACE:self.leave()
            elif self.mode=='spectrum':
                if k in (pg.K_ESCAPE,pg.K_s,pg.K_F8):self.mode='stats'
                elif k in (pg.K_LEFT,pg.K_RIGHT):
                    self.inspect((self.plot_index+(1 if k==pg.K_RIGHT else -1))%(4*N))
            elif k in (pg.K_ESCAPE,pg.K_F8):
                self.leave()
            elif self.mode=='stats':
                if k==pg.K_TAB:
                    self.page='test' if self.page=='play' else 'play'
                    self.session=None
                elif k==pg.K_s:
                    if not self.rec.latest or not (self.rec.path/'train'/self.rec.latest/'up-0.wav').exists():
                        self.note='Personal WAVs not bundled. Train a profile first.'
                    else:self.inspect(0)
                elif k==pg.K_m or (self.rec.temporal and k in (pg.K_d,pg.K_b)):
                    self.rec.toggle_temporal()
                    self.sync()
                    self.session=None
                    self.note='Temporal MFCC + Unknown' if self.rec.temporal else 'Previous model restored'
                elif k==pg.K_d or (k==pg.K_b and self.rec.dynamic):
                    self.rec.toggle_dynamic()
                    self.sync()
                    self.session=None
                    self.note='Dynamic MFCC + OOD' if self.rec.dynamic else 'Previous model restored'
                elif k==pg.K_b:
                    self.rec.switch(not self.rec.active)
                    self.session=None
                    self.sync()
                    self.note='Profile changed'
                elif k in (pg.K_c,pg.K_t):
                    if self.app.microphone.stream is None:
                        self.note='Connect your mic and retry in game'
                        return True
                    self.app.microphone.cut(perf_counter()+.12)
                    self.mode='train' if k==pg.K_c else 'test'
                    self.words=list(WORDS)*(N if self.mode=='train' else 3)
                    if self.mode=='test':
                        random.SystemRandom().shuffle(self.words)
                        self.session=uuid.uuid4().hex
                    self.index=0
                    self.clips=[]
                    self.note=''
            elif self.mode=='save':
                if k in ENTER:
                    self.mode='fitting'
                    self.started=perf_counter()
                    self.note=''
                    self.job=self.app.team.speech_pool.submit(self.rec.train,self.clips[:])
                elif k==pg.K_BACKSPACE:
                    self.clips.pop()
                    self.index-=1
                    self.mode='train'
            elif not self.job and not self.take:
                mic=self.app.microphone
                if k==pg.K_o:
                    if mic.detector.calibrating:self.note='Wait for microphone calibration'
                    elif mic.stream is None:self.note='Microphone unavailable'
                    else:
                        self.take=mic.begin_word()
                        self.note=''
                elif k==pg.K_BACKSPACE and self.mode=='train' and self.index:
                    self.clips.pop()
                    self.index-=1
                    self.note='Record again'
        except (OSError,ValueError) as exc:
            self.note=str(exc)
            self.until=perf_counter()+4
        return True

    def inspect(self,i):
        from .training_spectrum import plot
        self.chart=plot(self.rec.path/'train'/self.rec.latest,i)
        self.plot_index=i
        self.mode='spectrum'
        self.note=''

    def release(self):
        self.app.microphone.end_word(self.take)
        self.job=self.app.team.speech_pool.submit(inspect_take,self.take,self.app.team.personal,self.mode=='train')
        self.take=None

    def update(self):
        a=self.app
        if not self.mode:
            if not getattr(a,'rating_enabled',False):
                self.prompt=a.team.rating=None
                self.until=0
                return
            if a.team.rating is not None:
                self.prompt=a.team.rating
                a.team.rating=None
                self.until=perf_counter()+5
            if not self.ready() or perf_counter()>=self.until:self.prompt=None
            return
        if self.mode=='wrong' and perf_counter()>=self.until:
            try:self.feedback('unknown')
            except OSError:
                self.leave()
                self.note='Could not save feedback'
                self.until=perf_counter()+4
            return
        a.microphone.poll(armed=False)
        if self.take and len(self.take.frames)>=300:self.release()
        if not self.job or not self.job.done():return
        job,self.job=self.job,None
        try:
            val=job.result()
            if self.mode=='fitting':
                self.sync()
                self.clips=[]
                self.mode='stats'
                self.page='test'
                self.session=None
                self.note='Weighted SVM ready. Press T to test on new recordings.'
                return
            truth=self.words[self.index]
            if self.mode=='train':
                from .voice_profile import fingerprint
                h=fingerprint(val)
                if h in self.rec.used or h in self.rec.public or any(fingerprint(x)==h for _,x in self.clips):
                    raise ValueError('Duplicate - record again')
                self.clips.append((truth,val))
                self.note='Sample accepted'
            else:
                digest,base,pred=val
                self.rec.add('test',truth,pred,self.session,base,digest)
                self.note='Trial recorded'
            self.index+=1
            if self.index==len(self.words):
                if self.mode=='train':self.mode='save'
                else:
                    self.mode='stats'
                    self.page='test'
                    self.note='Completed 12 trials. Tab switches to all play ratings.'
        except Exception as exc:
            if self.mode=='fitting':self.mode='save'
            self.note='Retry / '+str(exc)

    def draw(self):
        s=self.app.screen
        if not self.mode:
            if not self.ready() or not getattr(self.app,'rating_enabled',False) or not self.app.inline_dsp:return
            if self.prompt:
                message=self.prompt.upper()+('    Esc  Label rejection' if self.prompt=='reject' else '    Enter  Correct    Esc  Wrong')
            elif perf_counter()<self.until:message=self.note
            else:message='F8   Voice Lab    /    '+('Temporal MFCC' if self.rec.temporal else 'Dynamic + OOD' if self.rec.dynamic else 'Weighted SVM' if self.rec.active else 'Original')
            pg.draw.rect(s,DUSK,(28,665,327,29),border_radius=6)
            label(s,message,191,679,16,GOLD if self.prompt else SILVER,limit=310)
            return
        mask=pg.Surface(s.get_size(),pg.SRCALPHA)
        mask.fill((0,3,9,200))
        s.blit(mask,(0,0))
        panel(s,(235,94,890,652),decor=True)
        def line(msg,y,size=22,col=WHITE):
            label(s,msg,680,y,size,col,limit=834)
        line('VOICE LAB    /    '+('TEMPORAL MFCC + UNKNOWN' if self.rec.temporal else 'DYNAMIC MFCC + OOD' if self.rec.dynamic else 'WEIGHTED SVM   '+self.rec.latest[:6] if self.rec.active else 'ORIGINAL   SVM'),142,23,AQUA)
        pg.draw.line(s,(70,90,107),(290,177),(1070,177))
        if self.mode=='fitting':
            line('Training weighted SVM',292,37,GOLD)
            line(f'3-fold calibration    /    Personal weight 100x    /    {int(perf_counter()-self.started)} s',395,22,AQUA)
            line('Keep this window open. Results will appear when training finishes.',483,19)
        elif self.mode=='spectrum':
            s.blit(self.chart,(266,181))
            line('Left / Right    Change sample       Esc    Return',718,17,SILVER)
        elif self.mode=='stats':
            rows=self.rec.view(self.page,self.session if self.page=='test' else None)
            title='Play ratings' if self.page=='play' else ('Latest round' if self.session else 'All prompted trials')
            line(title+'     /     '+summary(rows),213,24,GOLD)
            mat,c,n=stats(rows)
            if self.page=='test' and n:
                b=sum(r['original']==r['truth'] for r in rows)
                ref='Dynamic v1' if self.rec.temporal else 'Demo 100x' if self.rec.dynamic else 'Original'
                line(f'{ref} on the same trials    {b} / {n}    {b/n:.1%}',253,19)
            else:line(f'{n-mat.sum()} unlabelled errors excluded from matrix only',253,18,SILVER)
            for i,k in enumerate(('Actual',)+COLS):
                label(s,k.title(),345+i*135,302,19,SILVER)
            for i,w in enumerate(WORDS):
                y=351+i*51
                label(s,w.title(),345,y,21,WHITE)
                for j,v in enumerate(mat[i]):
                    x=480+j*135
                    pg.draw.rect(s,(21,64,66) if i==j else (49,32,51) if v else (15,24,39),(x-58,y-20,116,41),border_radius=5)
                    label(s,str(v),x,y,22,AQUA if i==j else WHITE)
            line('Rows show actual words. Columns show predictions. Rejections count as errors.',551,17,SILVER)
            line('M  Temporal     T  Test 12     D  Dynamic     B  Back     C  Train SVM     S  Spectra',601,19,GOLD)
            line('Tab   Play / Test totals                       Esc   Resume',640,19)
        elif self.mode=='wrong':
            line('Prediction    /    '+self.prompt.upper(),259,30,GOLD)
            line('Which word did you say?',343,32)
            line('Press the matching arrow key',415,24,AQUA)
            line(f'Wrong in {max(0,int(self.until-perf_counter())+1)}s    /    Esc   Save now without label       Backspace   Cancel',560,20)
        elif self.mode=='save':
            line('40 samples ready',285,35,GOLD)
            line('Enter   Save training WAVs locally and train a weighted SVM',383,22)
            line('Backspace   Redo last sample        Esc   Discard',469,21,SILVER)
            line('The original SVM stays available.',560,20,AQUA)
        else:
            train=self.mode=='train'
            line(('SVM enrollment' if train else 'Prompted test')+f'     /     {self.index+1} of {len(self.words)}',238,24,GOLD)
            line(self.words[self.index].upper(),351,62)
            line('Listening... release O' if self.take else 'Processing...' if self.job else 'Hold O, say the word, then release',447,25,AQUA)
            line('Backspace   Redo previous     /     Esc   Discard' if train else 'Esc   End early. Completed trials remain in totals.',534,19)
            line('Training WAVs saved only on confirmation.' if train else 'Scores only. No test audio saved or used for training.',598,19,SILVER)
        line(self.note,699,18,VIOLET)


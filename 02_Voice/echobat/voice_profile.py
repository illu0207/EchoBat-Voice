"""Personal reference templates. Only explicitly enrolled speech enters fit()."""
from pathlib import Path
import hashlib, json, uuid, csv
from datetime import datetime
import numpy as np
from scipy.io import wavfile
from .directions import mono16,coefficients,weights,command_trace,speech_gate
from .mic_prefs import store,load

WORDS=('up','down','left','right')
COLS=WORDS+('reject',)
N=10
from .dynamic_voice import dynamic_model
from .temporal_voice import temporal_model
from .weighted_voice import public_ids,load_model,build,features

def fingerprint(x):
    return hashlib.sha256(np.asarray(x,dtype='<f4').tobytes()).hexdigest()

def predict(x,base,model):
    return base if model is None else command_trace(x,16000,model)

def outcome(trace):
    return trace[0] if trace[0] in WORDS else 'reject'

def inspect_take(take,model,train):
    x=mono16(take.audio(),take.fs)
    if take.dropped:raise ValueError('Input dropped')
    if train:
        if len(x)<3200 or not np.isfinite(x).all() or np.std(x)<.01:raise ValueError('Too quiet or short')
        if (np.abs(x)>=.999).sum()>=3:raise ValueError('Clipping - lower mic level')
        why=speech_gate(x)
        if why:raise ValueError(why)
        return x
    if model is not None and 'temporal' in model:
        base=command_trace(x,16000,dynamic_model())
    elif model is not None and 'dynamic' in model:
        baseline=load_model(Path(__file__).resolve().parents[1]/'models/demo100.npz')
        base=command_trace(x,16000,baseline)
    else:base=command_trace(x,16000)
    return fingerprint(x),outcome(base),outcome(predict(x,base,model))

def fit(folder):
    rows,labels,seen=[],[],set()
    for word in WORDS:
        for i in range(N):
            sr,x=wavfile.read(folder/f'{word}-{i}.wav')
            h=fingerprint(x)
            if sr!=16000 or x.ndim!=1 or h in seen:raise ValueError('Invalid enrollment set')
            seen.add(h)
            rows.append(features(x))
            labels.append(word)
    return build(folder,rows,labels,seen)

def stats(rows):
    m=np.zeros((4,5),int)
    for r in rows:
        if r['truth'] in WORDS:m[WORDS.index(r['truth']),COLS.index(r['pred'])]+=1
    return m,sum(int(r['correct']) for r in rows),len(rows)

class Records:
    def __init__(self,path):
        self.path=path
        config=load(path/'svm_profile.json') if path else {}
        self.latest=config.get('latest','')
        self.model=None
        self.error=''
        if self.latest:
            try:
                self.model=load_model(path/'train'/self.latest/'weighted.npz')
            except (OSError,ValueError,KeyError,IndexError):
                self.latest=''
                self.error='Profile unreadable - using original'
        self.active=bool(self.latest and config.get('active'))
        self.temporal=bool(config.get('temporal',False))
        if self.temporal:
            try:temporal_model()
            except (ValueError,OSError):
                self.temporal=False
                self.error='Temporal model unavailable'
        self.rows=[]
        self.used=set()
        self.public=public_ids().union(np.load(Path(__file__).resolve().parents[1]/'models/negative_ids.npy',allow_pickle=False).tolist())
        self.dynamic=bool(config.get('dynamic',False))
        if self.dynamic:
            try:dynamic_model()
            except (ValueError,OSError):
                self.dynamic=False
                self.error='Dynamic model unavailable'
        f_temporal=Path(__file__).resolve().parents[1]/'models/temporal_ids.npy'
        if f_temporal.exists():self.public=self.public.union(np.load(f_temporal,allow_pickle=False).tolist())
        if path:
            for f in (path/'train').glob('*/train.json'):
                self.used.update(load(f).get('hashes',[]))
            if (path/'results.csv').exists():
                with (path/'results.csv').open(encoding='utf8',newline='') as f:
                    for r in csv.DictReader(f):
                        if r.get('pred') in COLS and r.get('correct') in ('0','1'):
                            self.rows.append(r)
                            if r.get('hash'):self.used.add(r['hash'])

    @property
    def key(self):return 'temporal_v1' if self.temporal else 'dynamic_v1' if self.dynamic else self.latest if self.active else 'original'

    def toggle_temporal(self):
        if not self.temporal:temporal_model()
        if self.path:store(self.path/'svm_profile.json',dict(latest=self.latest,active=self.active,dynamic=self.dynamic,temporal=not self.temporal))
        self.temporal=not self.temporal

    def toggle_dynamic(self):
        if not self.dynamic:dynamic_model()
        if self.path:store(self.path/'svm_profile.json',dict(latest=self.latest,active=self.active,dynamic=not self.dynamic))
        self.dynamic=not self.dynamic
        self.temporal=False

    def switch(self,on):
        if on and self.model is None:raise ValueError('Train a profile first')
        if self.path:store(self.path/'svm_profile.json',dict(latest=self.latest,active=on))
        self.temporal=False
        self.active=on
        self.dynamic=False

    def train(self,clips):
        if len(clips)!=4*N:raise ValueError('Incomplete set')
        ids={fingerprint(x) for _,x in clips}
        if len(ids)!=len(clips) or self.used.intersection(ids) or self.public.intersection(ids):raise ValueError('Duplicate recording')
        key=uuid.uuid4().hex
        folder=self.path/'train'/key
        folder.mkdir(parents=True)
        for j,(word,x) in enumerate(clips):
            if word!=WORDS[j%4]:raise ValueError('Check training order')
            wavfile.write(folder/f'{word}-{j//4}.wav',16000,x.astype('f'))
        m=fit(folder)
        store(self.path/'svm_profile.json',dict(latest=key,active=True))
        self.temporal=False
        self.latest,self.model,self.active=key,m,True
        self.dynamic=False
        self.used.update(ids)

    def add(self,mode,truth,pred,session='',base='',digest=''):
        if digest and (digest in self.used or digest in self.public):raise ValueError('Duplicate - record a fresh word')
        r=dict(time=datetime.now().isoformat(timespec='seconds'),profile=self.key,mode=mode,
               session=session,truth=truth,pred=pred,correct=str(int(truth==pred and truth in WORDS)),
               original=base,hash=digest)
        if self.path:
            self.path.mkdir(parents=True,exist_ok=True)
            with (self.path/'results.csv').open('a',newline='',encoding='utf8') as f:
                w=csv.DictWriter(f,fieldnames=list(r))
                if f.tell()==0:w.writeheader()
                w.writerow(r)
        self.rows.append(r)
        if digest:self.used.add(digest)

    def view(self,mode,session=None):
        return [r for r in self.rows if r['profile']==self.key and r['mode']==mode
                and (session is None or session==r['session'])]


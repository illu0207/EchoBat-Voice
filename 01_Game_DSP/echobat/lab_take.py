"""One temporary microphone take for the two-reflector comparison."""
from time import perf_counter
from math import gcd
import numpy as np
from scipy.signal import resample_poly
import pygame as pg
from .voice import waveform,FS
from .gothic import panel,label,action,AQUA,GOLD,WHITE,SILVER

def excerpt(raw,fs):
    if len(raw)<fs//2 or not np.isfinite(raw).all():
        raise ValueError
    if fs!=FS:
        d=gcd(fs,FS)
        raw=resample_poly(raw,FS//d,fs//d)
    # Locate the strongest event in 10 ms blocks, keeping its attack.
    n=FS//100
    power=raw[:len(raw)//n*n].reshape(-1,n).std(axis=1)
    if power.max()<max(.001,2*np.percentile(power,15)):
        raise ValueError
    start=max(0,min(int(power.argmax())-12,len(power)-40))
    return waveform(raw[start*n:(start+40)*n],FS,'DSP Lab microphone')

class LabTake:
    take=None
    def __init__(self):
        self.clear()

    def clear(self):
        self.source=None
        self.results={}
        self.message=''

    def start(self,a):
        if self.take is not None:return
        m=a.microphone
        self.owned=m.stream is None
        a.mix.quiet()
        if self.owned and not m.open(a.device,sensitivity=a.sensitivity):
            self.message='無法開啟麥克風，請檢查輸入裝置和麥克風權限。'
            return
        m.cut(0.)
        self.take=m.begin_word()
        self.deadline=perf_counter()+2.5

    def cancel(self,a):
        a.microphone.abort_word()
        if self.owned:a.microphone.close()
        self.take=None
        self.message='已取消錄音。'

    def tick(self,a):
        if perf_counter()<self.deadline:return
        t=self.take
        self.cancel(a)
        try:
            if t.dropped:raise ValueError
            src=excerpt(t.audio(),t.fs)
            from .prism import experiment
            data=experiment(src,a.pair_gap)
        except (ValueError,FloatingPointError):
            self.message='未收到清楚的聲音，請靠近麥克風再錄一次。'+(' 已保留上一段錄音。' if self.source else '')
            return
        self.source=src
        self.results={a.pair_gap:data}
        self.message=('錄音音量過大，建議離麥克風遠一點再錄。' if src.clipped else
                      '已加入現場錄音。切換間距可用同一段聲音再測一次。')+'  錄音僅暫存在記憶體。'

    def draw(self,a):
        s=a.screen
        shade=pg.Surface(s.get_size(),pg.SRCALPHA)
        shade.fill((0,4,11,195))
        s.blit(shade,(0,0))
        a.buttons.clear()
        panel(s,(320,232,720,376),decor=True)
        label(s,'錄音中    %.1f 秒'%max(0,self.deadline-perf_counter()),680,301,32,GOLD)
        label(s,'現在拍一下手、彈舌，或短暫吹口哨、哼一聲。',680,366,22,WHITE)
        frames=self.take.frames[-8:]
        level=max((float(x.std()) for x in frames),default=0.)
        pg.draw.rect(s,(34,57,70),(420,410,520,12),border_radius=6)
        pg.draw.rect(s,AQUA,(420,410,int(520*min(1,(level*8)**.5)),12),border_radius=6)
        label(s,'自動擷取最響亮的片段，與四段預錄聲音比較。',680,463,18,SILVER)
        action(a,'Cancel recording','Esc   取消錄音',(559,517,242,48),lambda:self.cancel(a),n=19)

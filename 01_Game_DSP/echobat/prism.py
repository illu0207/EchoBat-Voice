"""Read-only, controlled two-reflector demonstration using the game's Auto path."""
from functools import lru_cache
import numpy as np
import pygame as pg
from .voice import ASSETS,SAMPLES,load_wav
from .dsp.channel import capture,Path
from .dsp.hybrid import calibrated_batch as auto_batch
from .dsp.noise import white_spectrum
from .dsp.template import trim
from .voice_sonar import NOISE_RMS
from .config import SPEED_OF_SOUND
from .gothic import label,action,panel,AQUA,GOLD,VIOLET,WHITE,SILVER,SLATE,DUSK,press
from . import lumen

class PairResult(tuple):
    """Retain the four legacy plot fields plus the actual first-arrival vote."""
    def __new__(cls, fields, beam):
        result=super().__new__(cls,fields)
        result.pulse_cm=None if beam.pulse_lag is None else beam.pulse_lag*SPEED_OF_SOUND*50/beam.receiver.fs
        result.status=beam.pulse_status
        return result

def experiment(src,gap):
    # The expected ranges are used only by the simulator and the evaluator.
    t=trim(src.samples,src.fs,src.floor,preprocessed=True)
    profile=white_spectrum(src.fs)
    noise=NOISE_RMS['Medium']
    paths=(Path(.8,.6),Path(.8+gap/100,.6))
    rec=capture(t,[paths],1.8,noise,profile,np.random.default_rng(857))
    beam=auto_batch(rec.samples,t,[0.],rec.pre,rec.max_lag,profile,noise)[0]
    distances=tuple(sorted(d.distance*100 for d in beam.detections))
    axis=beam.lags*SPEED_OF_SOUND*50/src.fs
    return PairResult((axis,np.asarray(beam.correlation),distances,t.sidelobe>.5),beam)

def verdict(values,gap):
    return len(values)==2 and abs(values[0]-80)<=3 and abs(values[1]-80-gap)<=3

@lru_cache(maxsize=12)
def sample(name,gap):
    return experiment(load_wav(ASSETS/SAMPLES[name]),gap)

def chart(s,x,y,w,h,data,gap):
    axis,curve,values,_=data
    def px(m):return x+round(w*(m-40)/120)
    pg.draw.rect(s,(5,14,25),(x,y,w,h),border_radius=6)
    for cm in (80,80+gap):
        for k in range(y+2,y+h-2,7):
            pg.draw.line(s,GOLD,(px(cm),k),(px(cm),k+3),1)
    mask=(axis>=40)&(axis<=160)
    z=np.abs(curve[mask])
    if len(z)>1:
        z=z/max(z.max(),1e-12)
        pg.draw.aalines(s,AQUA,False,[(px(m),y+h-6-round((h-15)*v)) for m,v in zip(axis[mask],z)])
    first=getattr(data,'pulse_cm',None)
    if first is not None and 40<=first<=160:
        pg.draw.circle(s,VIOLET,(px(first),y+h-6),4)
    for d in values:
        if 40<=d<=160:
            pg.draw.polygon(s,WHITE,[(px(d)-5,y+1),(px(d)+5,y+1),(px(d),y+8)])

def lab(a,flight):
    s=a.screen
    gap=a.pair_gap
    if not flight:s.blit(lumen.scenery('undercroft'),(0,0))
    label(s,'兩道回波，能分開嗎？',52,58,34,GOLD,'left',True)
    live=a.lab_take
    action(a,'Record live','重新錄音' if live.source else '現場錄音',(500,34,173,47),lambda:live.start(a),True,20)
    if live.source:action(a,'Clear live','清除錄音',(693,34,178,47),live.clear,n=18)
    def details():
        if flight:a.field.advanced=True
        else:a.lab_advanced=True
    action(a,'Advanced','Advanced',(895,34,188,47),details,n=19)
    if flight:
        action(a,'Return view','Tab   Resume',(1096,34,213,47),lambda:press(a,pg.K_TAB),True,19)
    else:action(a,'Back to menu','Esc   Main menu',(1096,34,213,47),lambda:a.route('menu'),True,19)
    panel(s,(51,108,1258,97),decor=True)
    label(s,f'模擬兩個反射面，距離分別是 80 cm 和 {80+gap} cm',81,141,23,WHITE,'left')
    label(s,'比對發出的聲音和收到的訊號。回波越早到，反射面就越近。',81,175,17,SILVER,'left')
    label(s,'間距',844,157,20,SILVER)
    for j,n in enumerate((10,25,50)):
        action(a,f'Gap {n}',f'{n} cm',(892+131*j,135,116,44),lambda n=n:setattr(a,'pair_gap',n),gap==n,18)
    rows=[(name,sample(name,gap)) for name in SAMPLES]
    sc=a.game.last_scan if flight else None
    if sc is not None:
        cached=getattr(a.field,'pulse_pair',None)
        if cached is None or cached[0] is not sc or cached[1]!=gap:
            a.field.pulse_pair=(sc,gap,experiment(sc.source,gap))
        rows.append(('Last scan',a.field.pulse_pair[2]))
    if live.source:
        if gap not in live.results:live.results[gap]=experiment(live.source,gap)
        rows.append(('現場錄音',live.results[gap]))
    panel(s,(51,226,1258,456))
    for x,title in [(83,'Sound'),(280,'Echo peaks'),(849,'校正後的距離'),(1135,'Result')]:
        label(s,title,x,260,19,GOLD,'left')
    for x in (40,80,120,160):
        label(s,str(x)+' cm',280+round((x-40)*520/120),657,15,SILVER)
    for j,(name,data) in enumerate(rows):
        y=283+(j+.5)*354/len(rows)
        y=round(y)
        label(s,name,83,y-9 if data[3] else y,21,AQUA if name=="現場錄音" else WHITE if j<4 else VIOLET,'left',limit=171)
        if data[3]:label(s,'週期性較強',83,y+14,15,GOLD,'left',limit=172)
        chart(s,280,y-27,520,54,data,gap)
        values=data[2]
        label(s,('  /  '.join(f'{v:.1f}' for v in values)+' cm') if values else 'None',849,y-10,19,WHITE,'left',limit=255)
        first=data.pulse_cm
        if first is None:
            detail='首波初估不明確'
        else:
            detail=f'首波初估 {first:.1f} cm'
            if values:detail+=f' · 差 {abs(first-values[0]):.1f} cm'
        label(s,detail,849,y+13,15,VIOLET,'left',limit=270)
        good=verdict(values,gap)
        label(s,'Separated' if good else 'Unresolved',1135,y,20,AQUA if good else SILVER,'left')
    label(s,'紫點是第一道回波的初估位置。扣除沒有牆壁時也會收到的聲音後，白色三角形標出測得的回波。',54,707,17,SILVER,'left',limit=1246)
    label(s,'金色虛線是模擬的牆面位置。兩個白色三角形各自離對應的金線不超過 3 cm，就算成功分離。',54,740,19,WHITE,'left',limit=1250)
    if live.message:
        label(s,live.message,54,796,18,GOLD,'left',limit=975)
    elif flight:
        label(s,'遊戲已暫停   /   '+('最後一列用你上次掃描的聲音重做這項實驗。' if sc else '回到迷宮掃描一次，就能加入自己的聲音。'),55,796,17,AQUA,'left',limit=805)
    if flight:
        action(a,'Photo','Photo to maze',(1059,774,248,44),lambda:setattr(a.field,'photo',True),n=18)
    elif not live.message:
        label(s,'現場錄音會當作發射聲音，測試同樣的兩面模擬牆。',54,792,18,AQUA,'left')


    if live.take is not None:live.draw(a)

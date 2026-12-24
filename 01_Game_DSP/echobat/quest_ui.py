"""Quest flight instruments and sound cues."""
from math import sin, cos, atan2, pi, dist
from time import perf_counter
import numpy as np
import pygame as pg
from .ui_draw import box, fit_array, text, CYAN, AMBER, MUTED, RED, TEXT, BG, ICE, BORDER
from . import showcase
from .quest import STAGES, TASKS, TEAL, GOLD
from .monsters import center
from .voice import FS

VIOLET=(199,165,255)

def cue(kind):
    notes={'collect':(554,830,1109),'lock':(520,780),'shock':(210,90),
           'open':(659,988),'danger':(160,138),'victory':(554,659,830,1109),
           'loss':(294,220,147)}[kind]
    t=np.arange(round(.105*FS))/FS
    y=np.hstack([np.sin(2*pi*f*t)*np.sin(pi*t/.105)**2*.14 for f in notes])
    return np.column_stack((y,y))


def terrain(game,labels,raster):
    q=game.quest
    if q.stage>=2 and q.products:
        stages,inferred=q.products[game.filtering]
        active=stages[2]
        edge=active[:,:,1]==TEAL[1]
        # Outline and possible links stay display-only, outside the scored occupancy grid.
        raster[edge]=ICE
        if q.stage==3:
            raster[inferred & (labels<0)]=GOLD
    return raster


def diamond(s,p,r,c,w=0):
    x,y=p
    pg.draw.polygon(s,c,[(x,y-r),(x+r*.75,y),(x,y+r),(x-r*.75,y)],w)


def meter(s,x,y,w,v,c,h=5):
    box(s,(x,y,w,h),BORDER,None,2)
    if v>0:
        pg.draw.rect(s,c,(x,y,max(1,round(w*min(1.,v))),h),border_radius=2)


def stages_panel(app,y):
    g=app.game
    q=g.quest
    s=app.screen
    scan=g.last_scan
    box(s,(735,y,577,159))
    state='FILTER ON' if g.filtering else 'FILTER OFF'
    text(s,f"F   /   IMAGE STAGES      E   /   {state}",750,y+9,14,CYAN,mono=True,bold=True)
    if app.game.demo and scan:
        app.button("Compare",(1180,y+3,116,29),app.review_toggle,size=14)
    else:
        text(s,"GOLD   /   INFERRED",1295,y+9,13,AMBER,align="right",mono=True)
    if scan:
        outputs=q.products[g.filtering][0]
        r,c=np.where(scan.variants[g.filtering,False].observed)
        if len(r):
            sl=np.s_[max(0,r.min()-2):r.max()+3,max(0,c.min()-2):c.max()+3]
        else:
            sl=np.s_[:,:]
    for i,label in enumerate(STAGES):
        x=750+i*138
        active=i==q.stage
        box(s,(x,y+35,130,109),BG,CYAN if active else BORDER,8)
        if scan:
            fit_array(s,outputs[i][sl],(x+6,y+40,118,73))
        else:
            for j in range(5):
                pg.draw.line(s,(22,46,59),(x+11,y+49+j*12),(x+118,y+49+j*12))
            text(s,"0"+str(i+1),x+65,y+60,21,MUTED,mono=True,align='center')
        text(s,label,x+65,y+117,15,CYAN if active else MUTED,bold=active,align='center')


def instruments(app,spark):
    g,q,s,t=app.game,app.game.quest,app.screen,app.team
    app.input_status()
    box(s,(735,264,577,124))
    photo,fraction=q.photograph(app.rgb)
    fit_array(s,photo,(749,277,120,79))
    text(s,f"P   /   {fraction:.0%}",809,359,13,CYAN,mono=True,align='center')
    for i in range(3):
        diamond(s,(894+i*20,284),7,CYAN if i<q.progress else AMBER,0 if i<q.progress else 1)
    text(s,f"{q.progress}/3    {dist(g.position,q.target):.1f} m",953,275,15,AMBER,mono=True)
    text(s,TASKS[q.progress],886,297,20,TEXT,bold=True,limit=315)
    text(s,q.hint(g),886,335,15,MUTED,limit=410)
    text(s,"H   Route assist" if not q.guide else "H   Route on  /  Assisted",886,359,14,AMBER if q.guide else ICE)
    if q.progress==1 or q.glyph.views:
        glyph=np.zeros((*q.glyph.pixels.shape,3),np.uint8)
        glyph[:]=BG
        glyph[q.glyph.pixels]=VIOLET
        fit_array(s,glyph,(1226,272,56,56))
        text(s,(q.glyph.label+' ' if q.glyph.label else 'MATCH ')+f"{q.glyph.score:.0%}",
             1296,359,13,VIOLET,mono=True,align='right')
    box(s,(735,399,577,113))
    detector=app.microphone.detector
    if g.offline:
        source=app.sample_source()
        name="Next   /   "+source.origin
        wave=source.raw
        tip="1 Clap   2 Click   3 Whistle   4 Hum     /     Space sends"
    else:
        name="Calibrating..." if detector.calibrating else app.microphone.status
        wave=detector.tail if app.microphone.stream else np.empty(0)
        tip=f"RMS {detector.level:.4f}     Gate {detector.threshold:.4f}    " + (
             "Playback muted" if perf_counter()<app.mute_until else app.listen)
    text(s,name,750,409,15,CYAN,bold=True,limit=239)
    spark(s,(750,435,224,42),wave,extent=None if g.offline else .23)
    scan=g.last_scan
    if scan:
        showcase.sound_card(app)
        tip="Last   /   "+scan.source.origin if g.offline else f"RMS {detector.level:.4f}  Gate {detector.threshold:.4f}"
        if g.offline:
            tip=tip.replace("WAV • ","")
    else:
        text(s,"Send your first pulse",993,412,18,bold=True)
        text(s,"Bandwidth shapes the pulse.",993,441,15,ICE)
        text(s,"Gold dots mark detected returns.",993,461,15,MUTED)
    text(s,"Processing pulse..." if g.pending else tip,750,485,14,AMBER if g.pending else MUTED,mono=True,limit=224 if scan else 546)
    if app.inline_dsp:
        detail=showcase.active_panel(app)
        if not detail:
            stages_panel(app,522)
    else:
        app.flight_signals((735,522,577,159))
    box(s,(735,691,577,103))
    text(s,"O    /    VOICE",750,701,14,CYAN,mono=True,bold=True)
    for i,word in enumerate(('DOWN','LEFT','RIGHT','UP')):
        x=750+i*53
        text(s,word,x,727,12,MUTED,mono=True)
        val=t.scores[i] if t.scores else 0
        meter(s,x,749,43,val,AMBER if t.message.startswith("Rejected") else CYAN)
        text(s,f"{val:.0%}" if t.scores else '–',x,760,13,TEXT,mono=True)
    pg.draw.line(s,BORDER,(965,703),(965,782))
    if t.frame is not None and not (app.inline_dsp and detail=="hand"):
        fit_array(s,t.frame[:,:,::-1].copy(),(976,702,103,80))
    else:
        pos=(1027,741)
        pg.draw.circle(s,BORDER,pos,29,2)
        pg.draw.circle(s,VIOLET,pos,18,1)
        diamond(s,pos,8,VIOLET)
    active=max(0.,t.fist_until-perf_counter())
    recharge=g.attack_wait
    text(s,t.hand or "G   /   FIST + PALM",1092,701,14,VIOLET,bold=True,limit=205)
    meter(s,1092,730,201,(1-recharge/q.cooldown) if recharge else active if active else 1,
          AMBER if recharge else VIOLET)
    text(s,f"Recharge {recharge:.1f} s" if recharge else f"Open now  {active:.1f} s" if active else
         f"LOCK  {max(v[1] for v in q.locks.values()):.1f} s    /   2.6 m" if q.locks else "Ready   /   1.5 m",
         1092,742,14,AMBER if recharge else TEXT,bold=True)
    text(s,"F3 method   C calibrate" if t.cam and t.method=='skin' else "J   Assisted shockwave",
         1092,766,13,MUTED)
    if g.message_time>0:
        text(s,g.message,710,13,15,AMBER,bold=True,limit=593)
    if pg.key.get_pressed()[pg.K_p] and not app.pause:
        view=app.flight_rect()
        box(s,view,BG,BORDER,12)
        text(s,"FIELD ALBUM    /    HOLD P",view.x+22,view.y+18,16,CYAN,bold=True,mono=True)
        fit_array(s,photo,view.inflate(-42,-115),smooth=True)
        text(s,f"Recovered color    {fraction:.1%}    /    {q.progress} of 3 crystals",view.x+22,view.bottom-44,17,AMBER)
    app.footer(("1–4  WAV   ·   Space  Send   ·   " if g.offline else "")+"WASD  Fly    ·    Q  Sweep    ·    F  Image    ·    E  Interact    ·    Tab  Signal    ·    P  Photo    ·    M  Map    ·    H  Route    ·    F1  Demo    ·    Esc  Pause")


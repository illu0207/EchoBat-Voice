"""Interactive views of delayed-copy fits. Gold markers are for display only."""
import numpy as np
import pygame as pg
from .ui_draw import AMBER,BG,BORDER,CYAN,ICE,MUTED,TEXT,box,series,text
from .dsp.echo_peaks import MIN_SCORE
from .voice import SAMPLES
from .voice_sonar import NOISE_RMS
from .echo_demo import simulate

VIOLET=(213,164,255)
CURVE=(90,139,176)


def show_score(value):
    # Avoid rounding a relative score up to certainty.
    return ">99.9%" if .999 < value < 1. else f"{value:.1%}"


def ratio_text(peak):
    r=getattr(peak,"spectral_ratio",None)
    if r is None:
        return "--"
    if r>=1000:
        return ">999"
    if r<1. and r>=.995:
        return "<1.00"
    return f"{r:.2f}"


def ink(peak):
    return CYAN if peak.accepted else VIOLET


def score_bar(screen,x,y,width,p):
    pg.draw.rect(screen,BORDER,(x,y,width,6),border_radius=3)
    if p.confidence>0:
        pg.draw.rect(screen,ink(p),(x,y,max(1,round(width*p.confidence)),6),border_radius=3)
    xx=x+round(width*MIN_SCORE)
    pg.draw.line(screen,TEXT,(xx,y-2),(xx,y+7))


def label(screen,xx,y,name,color):
    pg.draw.circle(screen,color,(xx,y+9),4)
    text(screen,name,xx+10,y,14,MUTED)


def chart(screen,rect,trial,*,limits=None,compact=False):
    """Plot the measured correlation and a separate stem per fitted gain."""
    x,y,w,h=rect
    box(screen,rect,BG,BORDER,7)
    d=trial.diagnostics
    cm=100*trial.metres_per_sample
    peaks=d.peaks
    if limits is None:
        positions=[p.lag*cm for p in peaks]+[100*r for r in trial.truth]
        lo,hi=(max(0,min(positions)-16),min(300,max(positions)+16)) if positions else (0,300)
    else:
        lo,hi=limits
    top=y+(10 if compact else 23)
    bottom=y+h-22
    def sx(pos):
        return round(x+19+(w-38)*(pos-lo)/(hi-lo))
    for v in np.linspace(lo,hi,5 if compact else 7):
        px=sx(v)
        pg.draw.line(screen,BORDER,(px,top),(px,bottom))
        text(screen,f"{v:.0f}",px,bottom+2,12,MUTED,mono=True,align='center')
    pg.draw.line(screen,BORDER,(sx(lo),bottom),(sx(hi),bottom))
    for pos in trial.truth:
        if lo<=pos*100<=hi:
            xx=sx(pos*100)
            for yy in range(top,bottom,8):
                pg.draw.line(screen,AMBER,(xx,yy),(xx,yy+4))
    # Keep the direct impulse outside the plotted search interval.
    ix=np.arange(d.start,d.stop+1)
    ix=ix[(ix*cm>=lo)&(ix*cm<=hi)]
    curve=d.correlation[ix]
    max_curve=float(curve.max(initial=0))
    base=max(.000001,max_curve,max((abs(p.gain) for p in peaks),default=0))
    if not peaks:
        base=max(base,1.)
    def sy(strength):
        return round(bottom-(bottom-top)*strength/base)
    if len(ix)>1:
        pg.draw.aalines(screen,CURVE,False,[(sx(lag*cm),sy(v)) for lag,v in zip(ix,curve)])
    used=[]
    for j,p in enumerate(peaks):
        xx=sx(p.lag*cm)
        yy=sy(abs(p.gain))
        color=ink(p)
        pg.draw.line(screen,color,(xx,bottom),(xx,yy),2)
        pg.draw.circle(screen,color,(xx,yy),4 if compact else 5,0 if p.accepted else 2)
        if not compact:
            tx,ty=xx,max(y+2,yy-21)
            while any(abs(tx-u)<17 and abs(ty-v)<18 for u,v in used):
                ty+=18
            used.append((tx,ty))
            text(screen,str(j+1),tx,ty,14,color,bold=True,align='center',mono=True)
    if not peaks:
        text(screen,"No significant fit",x+w//2,y+h//2-12,15,MUTED,bold=True,align='center')


def detail(lab,source,trial):
    app=lab.app
    s=app.screen
    d=trial.diagnostics
    peaks=d.peaks
    step=trial.metres_per_sample
    onset=trial.onset_ms
    title="Input waveform" if onset is None else f"Input onset   /   {onset:.2f} ms"
    series(s,(48,262,414,124),title,np.arange(len(source.raw))*1000/source.fs,source.raw,
           " ms",ICE,marks=() if onset is None else (onset,))
    series(s,(472,262,414,124),"Virtual receiver   /   mixed signal",
           (np.arange(len(trial.received))-trial.origin)*1000/trial.fs,trial.received," ms",CYAN)
    inv=trial.inverse
    series(s,(896,262,416,124),"Wiener response   /   threshold",
           np.arange(len(inv.response))*step,abs(inv.response)," m",ICE,overlay=inv.threshold)
    text(s,"Candidate peaks    /    distance in cm",49,397,18,TEXT,bold=True)
    label(s,639,400,"Correlation",CURVE)
    label(s,785,400,"Simulated",AMBER)
    label(s,925,400,"Used",CYAN)
    label(s,1025,400,"Review only",VIOLET)
    text(s,"Height = |gain|",1310,400,14,MUTED,align='right')
    chart(s,(48,430,1264,153),trial)
    box(s,(48,596,920,197))
    for x,title in ((66,"ID"),(106,"Distance"),(222,"Ratio" if lab.spectral else ("Gain" if lab.use_joint else "v1")),(306,"Removal"),(412,"Rival test"),
                    (528,"Stable"),(632,"Score"),(822,"Decision")):
        text(s,title,x,606,15,MUTED,bold=True)
    pg.draw.line(s,BORDER,(64,634),(952,634))
    for i,p in enumerate(peaks):
        y=641+i*29
        c=ink(p)
        n=f"{p.recovered}/{p.repeats}" if p.repeats else "Off"
        for xx,val in ((66,str(i+1)),(106,f"{p.lag*step*100:.2f} cm"),(222,ratio_text(p) if lab.spectral else (f"{p.gain:+.3f}" if lab.use_joint else f"{p.previous:.1%}")),
                       (306,show_score(p.contribution)),(412,show_score(p.discrimination)),
                       (528,n),(632,show_score(p.confidence))):
            text(s,val,xx,y,16,c if xx in (66,106,632) else TEXT,mono=True)
        score_bar(s,697,y+8,97,p)
        text(s,"Used" if p.accepted else "Review only",822,y,15,c,bold=True)
    if not peaks:
        text(s,"No fitted returns above the signal and noise thresholds.",66,662,18,MUTED)
    box(s,(980,596,332,197))
    old=len(trial.previous.accepted) if lab.use_joint else sum(p.previous>=MIN_SCORE for p in peaks)
    pair="Joint / Spec" if lab.spectral else ("Orig / Joint" if lab.use_joint else "v1 / Orig")
    text(s,f"{pair}     {old}   /   {len(trial.echoes)} used",995,606,19,TEXT,bold=True)
    target="   ".join(f"{100*v:.1f}" for v in trial.truth) or "None"
    text(s,f"Truth (cm)   {target}",995,639,15,AMBER,mono=True,limit=302)
    text(s,f"Sidelobe {d.sidelobe:.1%}    Cutoff {MIN_SCORE:.0%}",995,667,15,ICE,mono=True)
    if lab.use_joint:
        vals="  ".join(f"{100*v.lag*step:.1f}" for v in trial.previous.accepted) or "None"
        text(s,"Joint fit distances (cm)" if lab.spectral else "Original distances (cm)",995,701,15,MUTED)
        text(s,vals,995,723,15,TEXT,mono=True,limit=300)
    else:
        text(s,"Removal and rival tests measure how",995,703,15,MUTED)
        text(s,"much a fit improves reconstruction.",995,726,15,MUTED)
    hint="Stable counts repeat fits within 1 cm." if lab.noise_label!="Silent" else "Silent mode skips the repeat test."
    text(s,hint,995,755,15,CYAN)
    hint=("Joint fit combines removal, rival and repeat tests. Scores are relative. Select Joint fit to switch to Original." if lab.use_joint else
          "Original uses fit quality, repeat rate and the lower reconstruction score. The v1 column shows the first scoring method.")
    if lab.spectral:
        hint="Ratio below 1 sends a Joint fit peak to review. A dash means no extra test. Select Spectral to see Joint fit."
    app.footer(lab.mic_footer(hint))


def choose(lab,name):
    if lab.comparison:
        source=lab.get_recording(name)
        trial=dict(lab.comparison[1])[name]
        lab.echo_cache=((id(source),lab.echo_count,lab.echo_gap,lab.noise_label,lab.use_joint,lab.spectral),source,trial)
    lab.recording=name
    lab.compare_echoes=False


def preset(lab):
    lab.gain=1.
    lab.echo_count=2
    lab.echo_gap=6
    lab.noise_label="Medium"
    lab.compare_echoes=True


def compare(lab):
    app=lab.app
    s=app.screen
    key=(lab.echo_count,lab.echo_gap,lab.noise_label,lab.gain,lab.use_joint,lab.spectral)
    if not lab.comparison or lab.comparison[0]!=key:
        trials=[(name,simulate(lab.get_recording(name),lab.echo_count,lab.echo_gap/100,
                               NOISE_RMS[lab.noise_label],joint=lab.use_joint,spectral=lab.spectral)) for name in SAMPLES]
        lab.comparison=key,trials
    trials=lab.comparison[1]
    sim=trials[0][1]
    truth="  /  ".join(f"{100*v:.1f} cm" for v in sim.truth) or "Direct path only"
    text(s,f"Simulated     {truth}",49,265,18,AMBER,bold=True)
    label(s,629,269,"Correlation",CURVE)
    label(s,778,269,"Used",CYAN)
    label(s,879,269,"Review only",VIOLET)
    text(s,f"Confidence cutoff   {MIN_SCORE:.0%}",1310,268,15,MUTED,align='right')
    for x,v in ((64,"Recording"),(259,"Fitted peaks   /   cm"),(752,"Distance    ·    Score"),(1140,"Used   Joint / Spec" if lab.spectral else ("Used   Orig / Joint" if lab.use_joint else "Used   v1 / Orig"))):
        text(s,v,x,302,15,MUTED,bold=True)
    positions=[p.lag*t.metres_per_sample*100 for _,t in trials for p in t.diagnostics.peaks]
    positions.extend(100*r for r in sim.truth)
    limits=(max(0,min(positions)-13),min(300,max(positions)+13)) if positions else (0,300)
    for i,(name,t) in enumerate(trials):
        y=330+117*i
        box(s,(48,y,1264,108))
        app.button(name,(63,y+13,177,40),lambda name=name:choose(lab,name),size=16,key='Detail '+name)
        text(s,f"Side peak  {t.diagnostics.sidelobe:.1%}",66,y+67,14,ICE,mono=True)
        chart(s,(256,y+8,473,92),t,compact=True,limits=limits)
        peaks=t.diagnostics.peaks
        for j,p in enumerate(peaks):
            xx=752+(j//3)*202
            yy=y+12+29*(j%3)
            text(s,f"{100*p.lag*t.metres_per_sample:6.2f} cm",xx,yy,15,TEXT,mono=True)
            text(s,show_score(p.confidence),xx+97,yy,15,ink(p),bold=True,mono=True)
            pg.draw.circle(s,ink(p),(xx+164,yy+10),4,0 if p.accepted else 1)
        if not peaks:
            text(s,"No candidates",752,y+41,16,MUTED)
        count=len(t.previous.accepted) if lab.use_joint else sum(p.previous>=MIN_SCORE for p in peaks)
        text(s,f"{count}   →   {len(t.echoes)}",1220,y+27,24,CYAN if t.echoes else VIOLET,
             align='center',bold=True,mono=True)
        text(s,f"{len(peaks)} candidates",1220,y+66,14,MUTED,align='center')
    if lab.spectral:
        app.footer("Joint fit and Spectral use identical peaks. Select a sound to inspect the noise check or Spectral to switch to Joint fit.")
        return
    app.footer("Original and Joint fit analyze the same receiver signal. Select a recording for details or Joint fit to change methods." if lab.use_joint else
               "Original shows the previous estimator. Select a recording to compare its two scoring methods or Original to switch to Spectral.")

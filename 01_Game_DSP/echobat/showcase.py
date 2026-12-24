"""Live instruments, paired previews and the end-of-flight comparison."""
from time import perf_counter
import numpy as np
import pygame as pg
from .ui_draw import (CYAN,AMBER,MUTED,BG,ICE,TEXT,BORDER,RED,box,fit_array,
                      text,sonar_rgb,array_surface)
from .flight_effects import LILAC,scan_ink
from .flight_audit import LAYERS


def sound_card(app):
    s,g=app.screen,app.game
    scan=g.last_scan
    p=scan.strategy
    color=scan_ink(scan).colour
    text(s,f"BW {scan.template.bandwidth/1000:.2f} kHz   ·   {p.resolution*100:.1f} cm detail",
         986,405,15,color,bold=True,limit=311)
    prev=g.quest.previous_profile
    same_arc=prev and prev[-1]==scan.mode.arc
    for i,(name,val,ink) in enumerate((('Range',p.reach,color),('Echo',scan.farthest_return(g.filtering),ICE),
                                       ('Heard',p.heard_radius,AMBER))):
        y=431+23*i
        text(s,name,986,y,14,MUTED)
        box(s,(1039,y+7,180,6),BORDER,None,3)
        if val:
            pg.draw.rect(s,ink,(1039,y+7,round(180*val/5.6),6),border_radius=3)
        if same_arc and i!=1:
            old=prev[0].reach if i==0 else prev[0].heard_radius
            x=1039+round(old/5.6*180)
            pg.draw.line(s,TEXT,(x,y+3),(x,y+15),2)
        text(s,f"{val:.2f} m" if val else "—",1296,y,14,ink,align='right',mono=True)


def heatmap(coeff):
    # Normalize each coefficient independently to show its time variation.
    centered=coeff-np.median(coeff,axis=1,keepdims=True)
    scale=np.maximum(1.,np.abs(centered).max(axis=1,keepdims=True))
    a=(centered/scale)[::-1,:,None]
    rgb=np.array([14,28,46])+np.maximum(a,0)*[80,212,174]+np.maximum(-a,0)*[216,106,82]
    return np.asarray(rgb,dtype=np.uint8)


def speech_panel(app):
    s,t=app.screen,app.team
    t.preview_command()
    box(s,(735,522,577,159))
    text(s,"VOICE    /    MFCC    ·    13 coefficients",750,531,15,CYAN,bold=True)
    end=201
    if t.mfcc is not None:
        active=np.flatnonzero(t.mfcc[0]>t.mfcc[0].max()-100.)
        if len(active):
            end=min(201,max(50,int(active[-1])+7))
    text(s,f"{(end-1)*10} ms view",1294,533,13,MUTED,align="right",mono=True)
    box(s,(750,560,321,104),BG,BORDER,5)
    if t.mfcc is not None:
        s.blit(pg.transform.scale(array_surface(heatmap(t.mfcc)[:,:end]),(313,96)),(754,564))
    state="LISTENING" if t.blocks is not None else "ANALYZING" if t.pending else (
          "REJECTED" if t.message.startswith('Rejected') else "DIRECTION")
    text(s,state,1087,562,14,AMBER if state=='REJECTED' else CYAN,bold=True,mono=True)
    text(s,t.message.replace('Rejected / ',''),1087,586,18,TEXT,bold=True,limit=207)
    text(s,"Time runs left to right",1087,622,14,MUTED)
    text(s,"Class scores below",1087,644,14,MUTED)


def hand_panel(app):
    t=app.team
    s=app.screen
    box(s,(735,522,577,159))
    if t.frame is not None:
        fit_array(s,t.frame[:,:,::-1],(746,532,182,139),smooth=True)
    box(s,(938,532,136,139),BG,BORDER,7)
    if t.landmarks is not None:
        from gesture.draw import HAND_CONNECTIONS
        a=np.asarray(t.landmarks,float)
        lo=a.min(axis=0)
        span=np.ptp(a,axis=0)
        p=np.rint((a-lo-span/2)*113/max(1,span.max())+[1006,600]).astype(int)
        for i,j in HAND_CONNECTIONS:
            pg.draw.line(s,ICE,p[i],p[j],2)
        for i,v in enumerate(p):
            pg.draw.circle(s,CYAN if i%4 else AMBER,v,3 if i%4 else 4)
    else:
        text(s,"Skin contour" if t.method=='skin' else "Show hand",1006,590,15,MUTED,align='center')
    text(s,"HAND   /   "+("CONTOUR" if t.method=='skin' else "21 POINTS"),1089,540,14,LILAC,bold=True,mono=True)
    text(s,t.hand or "Waiting",1089,567,17,TEXT,bold=True,limit=206)
    text(s,"Hold a fist, then open",1089,601,15,MUTED)
    text(s,"C   Skin calibration" if t.method=='skin' else "F3   Change detector",1089,625,14,ICE)
    text(s,"G    Close camera",1089,647,14,ICE)


def active_panel(app):
    t=app.team
    now=perf_counter()
    if t.blocks is not None or t.pending or (t.show_speech_until>now and t.fist_until<=now and not app.game.burst):
        speech_panel(app)
        return "speech"
    # Give a new scan priority for three seconds unless the player is attacking.
    if t.cam and (t.fist_until>now or app.game.burst or now>app.image_until):
        hand_panel(app)
        return "hand"
    return False


def crop_pair(arrays):
    mask=np.logical_or.reduce([np.any(a!=[3,7,13],axis=2) for a in arrays])
    rows,cols=np.where(mask)
    if not len(rows):
        return arrays
    return [a[max(0,rows.min()-1):rows.max()+2,max(0,cols.min()-1):cols.max()+2] for a in arrays]


def compare(app):
    s,g=app.screen,app.game
    q=g.quest
    scan=g.last_scan
    f=g.filtering
    s.fill(BG)
    app.buttons.clear()
    text(s,"SCAN REVIEW    /    FLIGHT PAUSED",50,26,15,CYAN,mono=True,bold=True)
    text(s,"One pulse, two images",48,48,37,TEXT,bold=True)
    text(s,f"Scan {q.frame}    ·    {scan.source.origin}    ·    {scan.mode.arc}°    ·    "
         f"Audio filter {'on' if f else 'off'}    ·    {scan.hits(f)}/{scan.mode.count} accepted beams",50,103,17,MUTED)
    app.button("Resume", (1141,42,171,44),app.review_toggle,primary=True)
    src=scan.variants[f,False]
    out=scan.variants[f,True]
    before=src.labels==1
    after=out.labels==1
    colors=[sonar_rgb(e.labels,e.score) for e in (src,out)]
    colors[1][before&~after]=RED
    colors[1][after&~before]=AMBER
    images=crop_pair(colors)
    for i,label in enumerate(("01    /    Before    ·    Echo points", "02    /    After    ·    Image processing")):
        x=48+i*642
        box(s,(x,145,622,422))
        text(s,label,x+18,160,21,CYAN if i else TEXT,bold=True)
        text(s,f"{int((after if i else before).sum())} wall pixels",x+600,166,15,MUTED,align='right')
        box(s,(x+17,204,588,344),(3,7,13),None,8)
        fit_array(s,images[i],(x+26,214,570,324))
    for i,(caption,ink) in enumerate((("Retained",CYAN),("Added",AMBER),("Removed",RED))):
        val=((before&after),(after&~before),(before&~after))[i].sum()
        x=48+i*428
        box(s,(x,582,408,57))
        pg.draw.circle(s,ink,(x+25,610),6)
        text(s,f"{caption} wall pixels",x+43,596,18,MUTED)
        text(s,val,x+390,592,25,ink,mono=True,bold=True,align='right')
    text(s,f"Median filter    →    Gaussian filter    →    {g._morphology}  {g._kernel} × {g._kernel}",50,658,20,TEXT,bold=True)
    text(s,"Red marks former wall pixels for comparison only. Added pixels are estimates.",50,698,17,MUTED)
    old=q.previous_profile
    p=scan.strategy
    info=f"Range {p.reach:.2f} m    /    Detail {p.resolution*100:.1f} cm    /    Audible {p.heard_radius:.2f} m"
    if old:
        info+=f"       Previous pulse    {old[3]}   ·   {old[-1]}°   ·   {old[0].reach:.2f} m"
    text(s,info,50,750,16,ICE,mono=True,limit=1230)
    app.footer("Esc   Resume flight     ·     The same recording, audio filter, scale and crop are used on both sides.")


def dsp_report(app):
    g,s=app.game,app.screen
    q=g.quest
    data=q.report_data
    score=app.last_result[2]
    caption="Exit reached" if g.status=="victory" else "Game over"
    if g.assisted:
        caption+="   ·   Assisted"
    app.header("FLIGHT REPORT    /    SIMULATED WALL ECHOES",caption+"   /   DSP", 
               f"Score {score}    ·    {data['scans']} scans    ·    {data['targets']} wall rays    ·    "
               f"{data['blanks']} empty rays    ·    {data['paired']} paired returns    ·    {data['region_pixels']} evaluation pixels")
    rows=data['rows']
    maps=crop_pair([sonar_rgb(q.maps[k].labels,q.maps[k].balance) for k in LAYERS])
    for i,(title,desc) in enumerate((('Baseline','Unwhitened detector'),('Audio DSP','Filtered detector'),
                                     ('Audio + image','Filtered detector and cleaned map'))):
        x=48+428*i
        box(s,(x,137,408,218))
        text(s,title,x+16,147,20,(TEXT,ICE,CYAN)[i],bold=True)
        text(s,desc,x+16,177,14,MUTED)
        box(s,(x+15,204,378,136),(3,7,13),None,6)
        if data['scans']:
            fit_array(s,maps[i],(x+19,209,370,126))
        else:
            text(s,"No scans recorded",x+204,258,17,MUTED,align='center')
    box(s,(48,368,1264,307))
    for i,label in enumerate(('Metric','Baseline','Audio DSP','Audio + image')):
        text(s,label,(67,658,962,1291)[i],379,16,(MUTED,TEXT,ICE,CYAN)[i],
             align='left' if i==0 else 'right',bold=True)
    specs=(('RMSE on paired returns','paired_rmse_cm','{:.2f} cm'),
           ('RMSE on all returned wall rays','rmse_cm','{:.2f} cm'),
           ('Missed wall rays','missed','{}'),('False echoes on empty rays','false_echoes','{}'),
           ('Wall IoU','iou','{:.1%}'),('Wall recall','recall','{:.1%}'),
           ('False wall pixels','false_wall_pixels','{}'),('Pipeline time per scan','pipeline_ms','{:.2f} ms'))
    for j,(label,key,fmt) in enumerate(specs):
        y=415+32*j
        pg.draw.line(s,BORDER,(67,y-5),(1292,y-5))
        text(s,label,67,y,16,TEXT)
        for i,row in enumerate(rows):
            val=row[key]
            item=fmt.format(val) if val is not None and data['scans'] else '—'
            text(s,item,(658,962,1291)[i],y,17,(TEXT,ICE,CYAN)[i],align='right',mono=True)
    text(s,"All maps use the union of observed pixels. Image cleanup changes the map only. Times exclude capture, drawing and playback.",
         50,688,15,MUTED)
    app.button("Play again",(48,733,167,46),app.start,primary=True)
    app.button("Photo & stats",(228,733,182,46),lambda:setattr(app,"show_audit",False))
    app.button("New maze",(423,733,141,46),lambda:app.route("preview"))
    app.footer("Paired RMSE uses wall rays detected by both methods. A dash means there were no applicable measurements.")


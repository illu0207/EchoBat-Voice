"""End-to-end route test. Walk every corridor and use real WAV acquisition and detection."""
import os
os.environ.update(SDL_VIDEODRIVER='dummy', SDL_AUDIODRIVER='dummy')
from echobat.voice_ui import VoiceApp, VoiceGame, picture_maze, ASSETS, SAMPLES, load_wav
from echobat.monsters import center, cell
from echobat.maze import shortest_route
from echobat.game import SPEED
from math import dist, atan2
import pygame as pg
import numpy as np

def walk(g,p):
    start=g.position
    for _ in range(24):
        v=np.subtract(p,g.position)
        if g.status!='playing' or np.linalg.norm(v)<1e-5:
            break
        g.tick(.05,tuple(v/(.05*SPEED)))
    assert g.status=='victory' or dist(p,g.position)<1e-4, (start,g.position,p,g.status,g.message)

def shoot(g,name='Clap'):
    while g.scan_cooldown or g.energy<30:
        assert g.status=='playing'
        g.tick(.05)
    opts,run=g.begin(load_wav(ASSETS/SAMPLES[name]))
    g.publish(run(),opts)

def run(a,d,size,snap=False):
    g=a.game=VoiceGame(picture_maze(a.result_image,size),d,quest=True,offline=True)
    route=shortest_route(g._maze)
    q=g.quest
    g.scan_mode="360°"
    print(d,size,len(route),q.stations,flush=True)
    for i,c in enumerate(route[1:],1):
        if q.progress<3 and c==q.stations[q.progress]:
            x,y=center(c)
            g.aim=atan2(y-g.position[1],x-g.position[0])
            if q.progress==0:
                shoot(g,'Hum')
                assert not q.opened
            shoot(g)
            if q.progress==1:
                assert not q.opened and len(q.glyph.views)==1,g.message
                shoot(g)
                assert len(q.glyph.views)==1 and not q.opened
                if snap:
                    a.draw()
                    pg.image.save(a.screen,'glyph.png')
                g.aim+=1.2
                shoot(g)
                assert q.glyph.label
            if q.progress==2:
                assert -1 in q.locks, g.message
                while g.attack_wait:g.tick(.05)
                g.hand_attack()
            assert q.opened,(q.progress,g.message,g.last_scan.hits(True))
        walk(g,center(c))
    print(g.status,g.health,g.collected,q.glyph.label,g.scans,g.monster_hits,flush=True)
    assert g.status=='victory' and g.collected==3
    if snap:
        a.last_result=g.report()
        a.route('result')
        a.draw()
        pg.image.save(a.screen,'report.png')

if __name__=='__main__':
    a=VoiceApp(sound=False,check=True)
    a.start(True)
    try:
        for d,size in [('Easy',17),('Normal',21),('Hard',31)]:
            run(a,d,size,d=='Normal')
    finally:
        a.team.close()
        a.executor.shutdown()
        pg.quit()


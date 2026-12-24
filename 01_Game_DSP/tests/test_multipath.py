import unittest
import os
os.environ.setdefault("SDL_VIDEODRIVER","dummy")
os.environ.setdefault("SDL_AUDIODRIVER","dummy")
import numpy as np
from echobat.acoustics import Environment
from echobat.voice_sonar import voice_sweep,VOICE_MODES
from echobat.voice import SAMPLES,load_wav,ASSETS
from echobat.dsp.hybrid import auto_batch
from echobat.dsp.noise import white_spectrum
class MultipathTests(unittest.TestCase):
 def test_empty_and_closed_corridor(self):
    walls=np.ones((11,11),bool); walls[1:-1,1:-1]=False
    from echobat.config import METRES_PER_CELL
    pos=(METRES_PER_CELL*5.5,)*2
    e=Environment(walls)
    self.assertEqual(e.multipath(pos,0,.01),())
    p=e.multipath(pos,0,20)
    self.assertEqual(len(p),4)
    self.assertEqual(p[0],e.paths(pos,0,20)[0])
    self.assertTrue(all(a.distance<=b.distance for a,b in zip(p,p[1:])))
 def test_automatic_dispatch(self):
    from echobat.config import METRES_PER_CELL
    walls=np.ones((5,5),bool);walls[1:-1,1:-1]=False
    for name in SAMPLES:
        v=load_wav(ASSETS/SAMPLES[name])
        sc,truth=voice_sweep(Environment(walls),5,(METRES_PER_CELL*2.5,)*2,0,VOICE_MODES['Directional'],v,.004,20261218)
        a=sc.filtered[0].receiver
        y=np.stack([r.received for r in sc.filtered])
        out=auto_batch(y,sc.template,[r.receiver.angle for r in sc.filtered],a.pre_samples,a.max_lag,v.noise_profile or white_spectrum(v.fs),.004)
        self.assertEqual([r.detections for r in sc.filtered],[r.detections for r in out])
        self.assertTrue(any(len(t.echoes)>1 for t in truth))
        self.assertEqual(sc.routing,'Auto')


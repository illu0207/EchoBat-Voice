import unittest
from unittest.mock import Mock
import numpy as np
from night_dive import NightDive,pg
from echobat.prism import sample,verdict
from echobat.voice import SAMPLES
from echobat.monsters import center
from echobat.maze import shortest_route
from verify_route import shoot

class Prism(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=NightDive(check=True,sound=False)
    @classmethod
    def tearDownClass(cls):
        cls.a.team.close()
        cls.a.executor.shutdown()
        pg.quit()
    def setUp(self):
        self.a.size_override=13
        self.a.start(True)
    def key(self,k):self.a.event(pg.event.Event(pg.KEYDOWN,key=k))
    def test_muted_voice_and_resume(self):
        a=self.a
        a.start(False)
        m=a.microphone;g=a.game
        m.stream=Mock()
        m.detector.calibration_count=0
        a.listen='Automatic'
        m.detector.cooldown=0
        def clap():
            for i in range(16):
                b=np.sin(np.arange(480)*.12)*(.14 if i in range(3,9) else 0)
                m.callback(b[:,None].astype('f'),480,None,None)
            a.update(.04)
        try:
            self.key(pg.K_x)
            self.assertTrue(g.scan_muted)
            clap()
            self.assertEqual(g.scans,0)
            self.key(pg.K_o)
            self.assertIsNotNone(a.team.blocks)
            a.team.cancel_voice()
            a.team.silent_until=0
            self.key(pg.K_x)
            clap()
            self.assertEqual(g.scans,1)
            a.pending_job[2].result(timeout=15)
            a.drain()
        finally:
            m.stream=None
    def test_hold_enter_does_not_rate(self):
        a=self.a;g=a.game;q=g.quest
        g.toggle_protection()
        r=shortest_route(g._maze)
        g.position=center(r[r.index(q.stations[0])-1])
        g.interact()
        shoot(g)
        for _ in range(90):a.update(.05)
        self.assertTrue(a.holding())
        elapsed=g.elapsed
        a.update(.05)
        self.assertEqual(g.elapsed,elapsed)
        a.voice_lab.prompt='up'
        self.key(pg.K_RETURN)
        self.assertFalse(a.holding())
        self.assertIsNone(a.voice_lab.prompt)
        for _ in range(14):a.update(.05)
        self.assertEqual(g.collected,1)
    def test_pairs(self):
        for gap in (10,25,50):
            for name in SAMPLES:
                axis,score,ds,mode=sample(name,gap)
                self.assertTrue(np.isfinite(score).all())
                self.assertEqual(len(axis),len(score))
                self.assertTrue(verdict(ds,gap),(name,gap,ds))
        self.assertTrue(verdict((80,90),10))
        self.assertFalse(verdict((80,81),10))
        self.assertFalse(verdict((80,90,101),10))
    def test_periodic_controls(self):
        from echobat.prism import ASSETS,load_wav,trim,capture,Path,white_spectrum,auto_batch
        for name in ('Whistle','Hum'):
            src=load_wav(ASSETS/SAMPLES[name])
            t=trim(src.samples,src.fs,src.floor,preprocessed=True)
            self.assertGreater(t.sidelobe,.5)
            profile=white_spectrum(t.fs)
            rec=capture(t,[(),(Path(.8,.6),)],1.8,.004,profile,np.random.default_rng(832))
            out=auto_batch(rec.samples,t,[0.,0.],rec.pre,rec.max_lag,profile,.004)
            self.assertEqual([len(b.detections) for b in out],[0,1])
            self.assertAlmostEqual(out[1].detections[0].distance,.8,delta=.03)
    def test_pause_no_extra_scan(self):
        a=self.a;g=a.game
        self.key(pg.K_TAB)
        self.key(pg.K_SPACE)
        a.update(.04);a.draw()
        self.assertEqual(g.scans,0)
        self.assertEqual(g.elapsed,0.)
        self.key(pg.K_TAB)
        a.update(.04)
        self.assertGreater(g.elapsed,0)



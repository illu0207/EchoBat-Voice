import os
import unittest
import tempfile
from pathlib import Path
import numpy as np
from unittest.mock import Mock
from scipy.io.wavfile import read
from night_dive import NightDive,pg
from echobat.nocturne import LEVEL,track,Mixer
from echobat.resources import ASSETS

class Music(unittest.TestCase):
    def test_assets(self):
        for name in [*LEVEL,'hover','wings','growl','attack','rune','shatter','absorb',*['charge'+str(i) for i in range(1,5)]]:
            fs,b=read(ASSETS/'nocturne'/(name+'.wav'))
            self.assertEqual(b.shape[1],2)
            self.assertGreater(abs(b).max(),500)
            self.assertLess(abs(b).max(),31500)
            if name in LEVEL:
                self.assertGreater(len(b),fs*8)
                self.assertLess(np.max(np.abs(b[0].astype(float)-b[-1])),2400)

@unittest.skipUnless(os.environ.get('SDL_AUDIODRIVER')=='dummy','Requires dummy audio')
class MixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=NightDive(check=True,sound=True)
        cls.tmp=tempfile.TemporaryDirectory()
        cls.a.data_path=Path(cls.tmp.name)
    @classmethod
    def tearDownClass(cls):
        cls.a.team.close()
        cls.a.executor.shutdown()
        cls.tmp.cleanup()
        pg.quit()
    def setUp(self):
        a=self.a
        a.scene='menu'
        a.pause=False
        a.check=False
        a.sound=True
        a.microphone.stream=None
        a.team.blocks=None
        a.mix=Mixer(a)
        a.mix.values.update(Music=100,SFX=80,Echo=90,demo=True)
        a.mix.update(1.1)
    def tearDown(self):
        self.a.mix.quiet()
        self.a.microphone.stream=None
        self.a.team.blocks=None
        self.a.check=True
    def click(self,key):
        a=self.a
        a.draw()
        a.event(pg.event.Event(pg.MOUSEBUTTONDOWN,button=1,pos=a.buttons[key][0].center))
    def test_controls(self):
        a=self.a
        a.route('settings')
        self.click('Audio settings')
        self.click('Music down')
        self.click('Echo up')
        self.click('SFX down')
        self.click('Demo audio')
        self.assertEqual(Mixer(a).values,dict(Music=95,Echo=95,SFX=75,demo=False))
        self.click('Close audio')
        self.assertFalse(a.mix.panel)
        a.start(True)
        self.click('Pause')
        self.click('Audio settings')
        self.assertTrue(a.mix.panel)
        a.event(pg.event.Event(pg.KEYDOWN,key=pg.K_ESCAPE))
        self.assertTrue(a.pause)
    def test_music(self):
        a=self.a;m=a.mix
        self.assertTrue(pg.mixer.Channel(0).get_busy())
        self.assertGreater(pg.mixer.Channel(0).get_volume(),.25)
        a.start(True)
        g=a.game
        m.update(1.15)
        self.assertEqual(track(a),'explore')
        g.monsters[0].state='Chase'
        m.update(.5)
        self.assertEqual(track(a),'chase')
        self.assertTrue(all(pg.mixer.Channel(i).get_volume()>0 for i in (0,1)))
        g.quest.active=True
        self.assertEqual(track(a),'puzzle')
        g.quest.progress=2
        self.assertEqual(track(a),'guardian')
        a.inline_dsp=False
        m.update(.02)
        self.assertTrue(all(pg.mixer.Channel(i).get_volume()==0 for i in (0,1)))
        a.inline_dsp=True
        a.scene='result'
        g.status='victory'
        self.assertEqual(track(a),'victory')
        g.status='loss'
        self.assertEqual(track(a),'loss')
    def test_live(self):
        a=self.a;m=a.mix
        a.start(True)
        a.game.offline=False
        a.microphone.stream=Mock()
        a.output_style='Speakers'
        d=a.microphone.detector
        d.calibration_count=0
        d.level=0
        m.update(.05)
        self.assertTrue(m.protected())
        self.assertEqual(m.duck,0)
        m.fx('wings',ambient=True)
        self.assertFalse(pg.mixer.Channel(2).get_busy())
        a.output_style='Headphones'
        m.update(1.25)
        self.assertGreater(m.duck,0)
        d.level=d.threshold*2
        m.update(.02)
        self.assertEqual(m.duck,0)
        d.level=0
        a.team.blocks=[]
        m.update(.02)
        self.assertFalse(a.play_samples(np.zeros((200,2)),'Echo'))
        a.team.blocks=None
        m.values['Echo']=0
        self.assertFalse(a.play_samples(np.ones((320,2))*.2,'Echo'))
        self.assertTrue(a.play_samples(np.ones((320,2))*.2))
        d.calibrate()
        m.update(.05)
        self.assertEqual(m.duck,0)
        d.calibration_count=0
    def test_live_music_and_recovery(self):
        from echobat.nocturne import DEFAULT
        a=self.a;m=a.mix
        m.values=DEFAULT.copy()
        a.start(True)
        a.game.offline=False
        a.microphone.stream=Mock()
        a.output_style='Speakers'
        d=a.microphone.detector
        d.calibration_count=0
        d.level=0
        a.mute_until=0
        m.update(2.)
        self.assertFalse(m.protected())
        idx=m.slots.index('explore')
        self.assertAlmostEqual(pg.mixer.Channel(idx).get_volume(),.25,delta=.01)
        m.fx('wings',.4,ambient=True)
        self.assertTrue(pg.mixer.Channel(2).get_busy())
        self.assertEqual(a.mute_until,0)
        d.level=d.threshold*2
        m.update(.02)
        self.assertLess(m.duck,.15)
        d.level=0
        m.update(.02)
        self.assertLess(m.duck,.15)
        m.last_speech=0
        m.update(2)
        self.assertGreater(m.duck,.98)
        m.values['demo']=True
        m.update(.02)
        self.assertEqual(m.duck,0)
        self.assertFalse(pg.mixer.Channel(2).get_busy())
    def test_speaker_match(self):
        from types import SimpleNamespace
        from time import perf_counter
        a=self.a;m=a.mix
        a.start(True)
        a.game.offline=False
        a.microphone.stream=Mock()
        a.output_style='Speakers'
        m.values['demo']=False
        m.update(1.3)
        m.fx('wings',.40,ambient=True)
        m.references[2]=(perf_counter()-.28,m.mono['wings'],False)
        x=pg.sndarray.array(m.sample('wings')).mean(axis=1)[2400:9600]/32768.
        cap=SimpleNamespace(raw=x*.1,fs=48000)
        self.assertTrue(m.playback_only(cap))
        self.assertEqual(m.prevented,1)
        cap.raw=np.random.default_rng(19).normal(0,.1,len(x))
        self.assertFalse(m.playback_only(cap))
        a.output_style='Headphones'
        cap.raw=x*.1
        self.assertFalse(m.playback_only(cap))
    def test_effects(self):
        a=self.a;m=a.mix
        a.start(True)
        g=a.game
        g.quest.active=True
        g.quest.charge=50
        self.assertTrue(m.cue(g,'lock'))
        self.assertIs(pg.mixer.Channel(3).get_sound(),m.sample('charge2'))
        m.update(.016)
        self.assertTrue(pg.mixer.Channel(3).get_busy())
        self.assertTrue(m.cue(g,'open'))
        self.assertIs(pg.mixer.Channel(3).get_sound(),m.sample('charge4'))
        self.assertTrue(m.cue(g,'collect'))
        self.assertIs(pg.mixer.Channel(3).get_sound(),m.sample('absorb'))


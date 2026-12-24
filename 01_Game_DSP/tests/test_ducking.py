import os,unittest
from unittest.mock import Mock,patch
import numpy as np
from night_dive import NightDive,pg
from echobat.nocturne import track,LEVEL

@unittest.skipUnless(os.environ.get('SDL_AUDIODRIVER')=='dummy','Needs dummy output')
class CommandMusic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=NightDive(check=True,sound=True)
    @classmethod
    def tearDownClass(cls):
        cls.a.team.close()
        cls.a.executor.shutdown()
        pg.quit()
    def setUp(self):
        a=self.a
        a.check=True
        a.start(True)
        a.check=False
        a.sound=True
        a.game.offline=False
        a.microphone.stream=Mock()
        a.microphone.detector.calibration_count=0
        a.microphone.detector.level=0.
        a.team.silent_until=a.mute_until=0.
        a.mix.focused=True
        a.mix.command_tail=a.mix.limit_until=a.mix.last_speech=0.
        a.mix.values.update(Music=100,demo=False)
        a.output_style='Speakers'
        a.mix.update(4.)
    def tearDown(self):
        a=self.a
        a.team.cancel()
        a.microphone.abort_word()
        a.microphone.stream=None
        a.mix.quiet()
        a.voice_lab.mode=''
        a.check=True
    def test_hold_release(self):
        a=self.a
        m=a.mix
        for output,gain in [('Speakers',.1),('Headphones',.4)]:
            a.output_style=output
            a.team.silent_until=0.
            k=track(a)
            channel=pg.mixer.Channel(m.slots.index(k))
            original=channel.get_sound()
            self.assertIsNotNone(original)
            m.fx('wings',ambient=True)
            self.assertTrue(pg.mixer.Channel(2).get_busy())
            a.event(pg.event.Event(pg.KEYDOWN,key=pg.K_o))
            self.assertIsNotNone(a.team.blocks)
            self.assertFalse(pg.mixer.Channel(2).get_busy())
            self.assertAlmostEqual(channel.get_volume(),LEVEL[k]*gain,delta=.008)
            self.assertGreater(channel.get_volume(),0.)
            self.assertFalse(a.play_samples(np.zeros((200,2)),'Echo'))
            for i in range(20):
                a.microphone.callback(np.zeros((480,1),'f'),480,None,None)
                m.update(.01)
            self.assertAlmostEqual(m.duck,gain)
            a.event(pg.event.Event(pg.KEYUP,key=pg.K_o))
            self.assertIsNone(a.team.blocks)
            for i in range(8):a.microphone.callback(np.zeros((480,1),'f'),480,None,None)
            with patch('echobat.nocturne.perf_counter',return_value=100.) as clock:
                m.update(.01)
                clock.return_value=100.10
                m.update(.1)
                self.assertAlmostEqual(m.duck,gain)
                for i in range(1,13):
                    clock.return_value=100.1+i*.1
                    last=m.duck
                    m.update(.1)
                    self.assertGreater(m.duck,last)
                self.assertGreater(m.duck,.96)
                self.assertIs(channel.get_sound(),original)
            a.team.pending.result(timeout=4)
            a.team.pending=None
    def test_mutes_preserved(self):
        a=self.a;m=a.mix
        a.team.blocks=[]
        for key in ('demo','calibrate','lab','focus','off','slider'):
            m.values.update(demo=key=='demo',Music=0 if key=='slider' else 100)
            a.microphone.detector.calibration_count=int(key=='calibrate')
            a.voice_lab.mode='training' if key=='lab' else ''
            m.focused=key!='focus'
            a.sound=key!='off'
            m.update(.05)
            self.assertTrue(all(pg.mixer.Channel(i).get_volume()==0 for i in range(2)),key)
        a.team.blocks=None

    def test_headphone_music_and_clap(self):
        from types import SimpleNamespace as NS
        from time import perf_counter
        a=self.a;m=a.mix
        a.output_style='Headphones'
        i=m.slots.index(track(a))
        wave=m.mono[track(a)]
        now=perf_counter()
        m.references[i]=(now-1.,wave,True)
        music=wave[9600:11400].copy()
        self.assertTrue(m.playback_only(NS(raw=music,fs=12000)))
        clap=np.zeros_like(music)
        clap[700:1000]=np.random.default_rng(33).normal(0,.25,300)
        self.assertFalse(m.playback_only(NS(raw=clap+.1*music,fs=12000)))
    def test_output_envelope(self):
        m=self.a.mix
        i=m.slots.index(track(self.a))
        m.references[i]=(0.,np.ones(24000),True)
        m.gains[i].clear()
        m.gains[i].extend([(0.,1.),(.6,.10)])
        _,wave,_=m.adjusted_music(i,1.2)
        np.testing.assert_allclose(wave[:7200],1.)
        np.testing.assert_allclose(wave[7200:],.1)

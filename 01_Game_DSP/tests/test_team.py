import os,unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vendor'))
from unittest.mock import Mock,patch
import numpy as np
from concurrent.futures import Future
import pygame as pg
from echobat.voice_ui import VoiceApp
from echobat.controls import Controls,VECTORS,perf_counter
from echobat.directions import recognize
from echobat.game import SPEED
from echobat.voice import Microphone
from gesture import GestureConfig,HandState,GestureEvent
from gesture.pipeline import GesturePipeline
from gesture.types import FrameResult
class TestModule(unittest.TestCase):
    def test_manual(self):
        t=Controls()
        try:
            for word,vector in VECTORS.items():
                t.pending=Future();t.pending.set_result((word,.8))
                displacement=np.sum([t.move(.017,(0,0)) for j in range(32)],axis=0)*SPEED*.017
                np.testing.assert_allclose(displacement,np.array(vector)*.5)
            t.pending=Future();t.pending.set_result(('up',1))
            self.assertEqual(t.move(.02,(1,0)),(1,0))
            self.assertEqual(t.move(.02,(0,0)),(0,0))
            t.pending=Future();t.pending.set_result(('unknown',.4))
            self.assertEqual(t.move(.02,(0,0)),(0,0))
        finally:t.close()
    def test_quiet(self):
        self.assertEqual(recognize(np.zeros(16000),16000)[0],'quiet')
        self.assertEqual(recognize(np.zeros(1000),16000)[0],'short')
    def test_inputs(self):
        a=VoiceApp(sound=False,check=True);a.start(False)
        mic=a.microphone;mic.stream=Mock()
        def key(k,typ=pg.KEYDOWN):a.event(pg.event.Event(typ,key=k))
        try:
            key(pg.K_o)
            self.assertIsNotNone(a.team.blocks)
            for i in range(35):
                mic.callback(np.random.default_rng(i).normal(0,.1,(480,1)).astype('f'),480,None,None)
                a.update(.01)
            self.assertEqual(mic.detector.onsets,0)
            key(pg.K_o,pg.KEYUP)
            self.assertIsNotNone(a.team.pending)
            a.team.pending.result(timeout=10)
            self.assertIsNone(a.pending_job)
            a.team.cancel()
            key(pg.K_o)
            a.event(pg.event.Event(pg.WINDOWFOCUSLOST))
            a.update(.02)
            self.assertIsNone(a.team.blocks)
            self.assertTrue(a.pause)
            a.pause=False
            game=a.game;mob=game.monsters[0];mob.position=game.position
            cam=Mock();cam.error=None
            a.team.cam=cam
            detector=Mock();pipeline=GesturePipeline(GestureConfig(),detector)
            events=[];now=perf_counter()
            for j,state in enumerate([HandState.OPEN]*5+[HandState.FIST]*9+[HandState.OPEN]*12):
                stamp=now-(26-j)*.03
                detector.process.return_value=FrameResult(state,t_frame=stamp)
                out=pipeline.step(None,stamp)
                if out.attack:events.append(GestureEvent('attack',stamp,stamp,'mediapipe'))
            self.assertEqual(len(events),1)
            cam.poll.return_value=events
            cam.latest.return_value=(out,np.zeros((480,640,3),'uint8'))
            health=game.health
            a.update(.02)
            self.assertGreater(mob.stunned,1.9)
            self.assertEqual(game.health,health)
            self.assertIsNone(game.hand_attack())
            a.draw()
            self.assertIsNone(game.nearest_audio() if len(game.monsters)==1 else None)
            a.team.cancel()
            game.attack_wait=0;mob.stunned=0
            with patch('echobat.voice_game.occluded',return_value=True):
                self.assertEqual(game.hand_attack(),0)
            self.assertEqual(mob.stunned,0)
            a.start(True)
            key(pg.K_o)
            self.assertIsNone(a.team.blocks)
            a.draw()
        finally:
            a.team.close();a.close_input();a.executor.shutdown()
            pg.quit()
if __name__=='__main__':unittest.main()

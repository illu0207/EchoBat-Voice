import unittest,tempfile
from pathlib import Path
from unittest.mock import Mock
from time import perf_counter
import numpy as np
from echobat.mic_router import RoutedMicrophone
from echobat import mic_prefs
from echobat.controls import Controls
class InputChecks(unittest.TestCase):
    def setUp(self):
        self.m=RoutedMicrophone()
    def send(self,n,level=.4,status=None):
        for _ in range(n):self.m.callback(np.full((480,1),level,'f'),480,None,status)
    def test_backlog(self):
        self.send(17)
        t=self.m.begin_word()
        self.send(65)
        self.m.end_word(t)
        self.send(8)
        self.assertTrue(t.done.is_set())
        self.assertEqual(t.audio().size,(12+65+8)*480)
        self.assertEqual(self.m.poll(armed=True),[])
        self.assertEqual(self.m.detector.onsets,0)
        self.send(1)
        self.assertEqual(self.m.queue.qsize(),1)
    def test_cut_cancel(self):
        self.send(3)
        self.m.cut(perf_counter()+.3)
        self.send(4)
        t=self.m.begin_word()
        self.assertFalse(t.frames)
        self.send(1)
        self.m.abort_word()
        self.assertTrue(t.done.is_set())
        self.assertFalse(self.m.begin_word().frames)
    def test_drop_peak(self):
        self.m.stream=Mock()
        c=Controls()
        try:
            for status in ['overflow',None]:
                c.begin(self.m)
                self.send(35,1.,status)
                c.release(self.m)
                self.send(8)
                c.pending.result(timeout=5)
                self.assertEqual(c.move(.01,(0,0)),(0,0))
                if status:self.assertIn('Input dropped',c.message)
                else:self.assertTrue(c.near_limit)
        finally:c.close()
    def test_stale(self):
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            f=Path(tmp)
            for v in [6.,8.,3.5]:
                mic_prefs.change_gate(f,v)
                mic_prefs.store(f/'settings.json',dict(sensitivity=2.))
                self.assertEqual(mic_prefs.read_gate(f),v)

import unittest
import numpy as np
from echobat.dsp.hybrid import auto_batch
from echobat.dsp.noise import white_spectrum
from echobat.dsp.template import trim

class TestDuetField(unittest.TestCase):
    def setUp(self):
        self.t=trim(np.random.default_rng(345752).normal(0,.08,1024),48000,0,preprocessed=True)
        self.pre=65
        self.cap=1300
        self.length=self.pre+self.cap+len(self.t.samples)+30
    def signal(self,delay=241,sign=1):
        h=np.zeros(self.length-len(self.t.samples)+1)
        h[self.pre]=.022
        h[self.pre+7]=-.004
        if delay:h[self.pre+delay]=sign*.008
        return np.convolve(self.t.samples,h)
    def receive(self,arr,rms=1e-6):
        return auto_batch(np.array(arr),self.t,[0.]*len(arr),self.pre,self.cap,
                          white_spectrum(48000),rms,measured=True)
    def test_signed_delays(self):
        for delay in [87,241,810,1165]:
            for sign in (1,-1):
                beam,=self.receive([self.signal(delay,sign)])
                self.assertAlmostEqual(beam.first.lag,delay,delta=2)
    def test_gain(self):
        for gain in [.01,1.,20.]:
            beam,=self.receive([self.signal()*gain],1.e-6*gain)
            self.assertAlmostEqual(beam.first.lag,241,delta=2)
    def test_silent_and_direct(self):
        for beam in self.receive([np.zeros(self.length),self.signal(None)]):
            self.assertIsNone(beam.first)
    def test_no_cross_channel_input(self):
        test=self.signal()
        single=self.receive([test])[0].detections
        for other in [self.signal(None),self.signal(680),self.signal(100)*100]:
            self.assertEqual(self.receive([other,test])[1].detections,single)
    def test_invalid(self):
        for x in (np.zeros(5),np.full(self.length,np.nan)):
            with self.assertRaises(ValueError):self.receive([x])

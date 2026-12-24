from unittest import TestCase
from unittest.mock import patch
import numpy as np
from echobat.rune_channel import acquire,Cavity
from echobat.rune_imaging import RuneImage,View
from echobat.dsp.template import trim
from echobat.voice import load_wav,SAMPLES,ASSETS

class AcousticRune(TestCase):
    def setUp(self):
        v=load_wav(ASSETS/SAMPLES['Clap'])
        self.t=trim(v.samples,v.fs,v.floor,preprocessed=True)
    def view(self,c,j,mode='Auto'):
        return acquire(c,(.6,j*.3),(0.,0.),j,self.t,1.5,.004,None,445+j,mode)
    def test_no_reflector(self):
        from echobat.rune_channel import capture
        def empty(t,paths,*args):
            return capture(t,[() for _ in paths],*args)
        with patch('echobat.rune_channel.capture',side_effect=empty):
            for j in (0,1):
                v=self.view(Cavity(3,1.,0),j)
                self.assertFalse(RuneImage().add(v))
    def test_echo_replacement(self):
        a=Cavity(3,1.,0.)
        b=Cavity(0,1.,0.)
        # Simulate a different cavity while the nominal level stays triangular.
        with patch.object(Cavity,'record',side_effect=b.record):
            m=RuneImage()
            self.assertTrue(m.add(self.view(a,0)))
            self.assertFalse(m.label)
            self.assertTrue(m.add(self.view(a,1)))
            self.assertEqual(m.label,'RING')
    def test_move_and_measured_geometry(self):
        c=Cavity(4,.97,.1)
        m=RuneImage()
        v=self.view(c,0)
        self.assertTrue(m.add(v))
        self.assertFalse(m.add(v))
        other=RuneImage()
        self.assertTrue(other.add(View(v.position,v.origin,tuple((a,d*.8) for a,d in v.returns))))
        self.assertFalse(np.array_equal(other.pixels,m.pixels))
        self.assertTrue(m.add(self.view(c,1)))
        self.assertEqual(m.label,'DIAMOND')
        self.assertEqual(len(m.layers),2)
    def test_routing(self):
        for mode in ['Raw','T','Auto']:
            m=RuneImage()
            for j in (0,1):m.add(self.view(Cavity(3,1.,-.05),j,mode))
            self.assertEqual(m.label,'TRIANGLE')


import unittest
from unittest.mock import patch
from dataclasses import replace
from contextlib import redirect_stdout
from pathlib import Path
import tempfile,sys,json,io
import numpy as np
from scipy.io import wavfile
from echobat.dsp import pulse,hybrid
from echobat.dsp.noise import white_spectrum
from echobat.dsp.channel import capture,Path as Wall
from echobat.dsp.template import trim
from echobat.voice import load_wav, ASSETS,SAMPLES
from echobat.prism import experiment
from echobat.rune_channel import acquire,new_cavity
import measure

class PulseShared(unittest.TestCase):
    def setUp(self):
        self.v=load_wav(ASSETS/SAMPLES['Clap'])
        self.t=trim(self.v.samples,self.v.fs,self.v.floor,preprocessed=True)
        self.p=white_spectrum(48000)
        self.rec=capture(self.t,[(Wall(.8,.6),Wall(1.3,.6)),()],1.8,.004,self.p,np.random.default_rng(857))
        self.r=self.rec
    def test_same_estimate_and_no_blank_echo(self):
        r=self.r
        a,b=hybrid.calibrated_batch(r.samples,self.t,[0.,.1],r.pre,r.max_lag,self.p,.004)
        self.assertEqual(a.pulse_lag,pulse.single(r.samples[0],self.t,r.pre,r.max_lag,self.p,.004))
        self.assertEqual(a.pulse_status,'confirmed')
        self.assertEqual(len(a.detections),2)
        self.assertEqual(b.detections,())
    def test_lab_and_crystal_call_same_model(self):
        with patch.object(pulse,'rank_batch',wraps=pulse.rank_batch) as model:
            result=experiment(self.v,50)
            view=acquire(new_cavity(3),(0.,0.),(0.,0.),False,self.t,1.5,.004,self.p,113)
            self.assertIsNotNone(result.pulse_cm)
            self.assertTrue(view.returns)
            self.assertEqual([len(c.args[0]) for c in model.call_args_list],[1,23])
    def test_pulse_changes_map_weight_only_on_confirmation(self):
        r=self.r
        args=(r.samples[:1],self.t,[0.],r.pre,r.max_lag,self.p,.004)
        with patch.object(pulse,'rank_batch',return_value=[pulse.Verdict(None)]):
            a,=hybrid.calibrated_batch(*args)
        with patch.object(pulse,'rank_batch',return_value=[pulse.Verdict(round(a.first.lag),1.,0.)]):
            b,=hybrid.calibrated_batch(*args)
        self.assertGreater(b.first.confidence,a.first.confidence)
        self.assertEqual(a.first.lag,b.first.lag)
    def test_real_file_api(self):
        r=self.r
        with tempfile.TemporaryDirectory() as td:
            names=[str(Path(td)/(name+'.wav')) for name in ['x','y','bg','blank']]
            blank=capture(self.t,[()],1.8,0.,self.p,np.random.default_rng(0)).samples[0]
            for p,data in zip(names,[self.t.samples,r.samples[0],np.random.default_rng(555).normal(0,.004,48000),blank]):
                wavfile.write(p,48000,data.astype('f'))
            def run(*extra):
                f=io.StringIO()
                with patch.object(sys,'argv',['measure.py',*names[:3],'--pre',str(r.pre),'--range-m','1.8',*extra]),redirect_stdout(f):
                    measure.main()
                return json.loads(f.getvalue())
            a=run()
            with patch.object(hybrid,'capture',side_effect=AssertionError('simulator called')):
                b=run('--blank',names[-1])
            self.assertEqual(a['lag_samples'],b['first_estimate_samples'])
            np.testing.assert_allclose(b['calibrated_cm'],[80.,130.],atol=3)


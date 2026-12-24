"""Compare the native route with the preserved scalar path, without scene labels."""
import unittest
from unittest.mock import patch
import numpy as np
from echobat.dsp import pulse,hybrid
from echobat.dsp.channel import capture,Path as Wall
from echobat.dsp.noise import white_spectrum,NoiseSpectrum
from echobat.dsp.template import trim
from echobat.voice import SAMPLES,ASSETS,load_wav

class Fast(unittest.TestCase):
    def test_fallback(self):
        v=load_wav(ASSETS/SAMPLES['Clap'])
        t=trim(v.samples,v.fs,v.floor,preprocessed=True)
        p=white_spectrum(48000)
        r=capture(t,[(),(Wall(1.),)]*2,2.,.004,p,np.random.default_rng(1))
        with patch.object(pulse.native,'library',return_value=None):
            out=hybrid.calibrated_batch(r.samples,t,[0.]*4,r.pre,r.max_lag,p,.004)
        self.assertEqual([bool(b.first) for b in out],[False,True,False,True])

    @unittest.skipUnless(pulse.native.library(),'CPU accelerator unavailable')
    def test_forest(self):
        rng=np.random.default_rng(1764)
        for i,m in enumerate(pulse.models()):
            x=rng.integers(-127,128,(719,m.n_features_in_),dtype='i1')
            if i==3:
                x=x.astype('f8')/23.
                x[1]=np.nan
            np.testing.assert_array_equal(m.predict_proba(x),pulse.native.predict(m,x))

    @unittest.skipUnless(pulse.native.library(),'CPU accelerator unavailable')
    def test_all_stages(self):
        p=NoiseSpectrum(np.array([0,300,3000,24000]),np.array([2.,.3,.55,1.2]))
        rng=np.random.default_rng(3948)
        for name in SAMPLES:
            v=load_wav(ASSETS/SAMPLES[name])
            t=trim(v.samples,v.fs,v.floor,preprocessed=True)
            for reach,noise in [(1.5,0.),(3.,.021),(5.,.0012)]:
                paths=[(),(Wall(.5,.7,.04),),(Wall(.3,.4,.12),Wall(1.2,.8,.1))]
                paths.extend((Wall(rng.uniform(.2,reach),.6,.1),) for _ in range(14))
                r=capture(t,paths,reach,noise,p,rng)
                common=pulse._common(t,r.samples.shape[1],p)
                raw=pulse.batch.groups(r.samples,t,r.pre,r.max_lag,common,noise)
                scalar=[pulse.extract(y,t,r.pre,r.max_lag,p,noise,common) for y in r.samples]
                for a,b in zip(raw,scalar,strict=True):
                    if b is None:
                        self.assertIsNone(a)
                        continue
                    for left,right in zip(a,b):
                        np.testing.assert_array_equal(left[0],right[0])
                        np.testing.assert_array_equal(left[1],right[1])
                with patch.object(pulse.native,'library',return_value=None):
                    reference=pulse.rank_batch(scalar)
                self.assertEqual(reference,pulse.rank_batch(raw))
                self.assertEqual(reference[::-1],pulse.beam_votes(r.samples[::-1],t,r.pre,r.max_lag,p,noise))


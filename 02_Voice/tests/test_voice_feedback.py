import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from echobat.voice_profile import Records,stats,WORDS,fingerprint,fit
class VoiceLabTests(unittest.TestCase):
    def test_reject_and_unknown(self):
        r=Records(None)
        r.add('play','right','down')
        r.add('play','up','reject')
        r.add('play','unknown','left')
        r.add('play','left','left')
        m,c,n=stats(r.view('play'))
        self.assertEqual((m[3,1],m[0,4],m.sum(),c,n),(1,1,3,1,4))
        self.assertFalse(r.view('test'))
    def test_independent_and_persistent(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            rng=np.random.default_rng(144)
            data=[(w,rng.normal(0,.1,8000).astype('f')) for w in WORDS*10]
            r=Records(path)
            r.train(data)
            h=fingerprint(data[1][1])
            with self.assertRaises(ValueError):r.add('test','down','down','a','down',h)
            before=r.model.copy()
            r.add('test','down','reject','a','down','sample')
            r.add('play','left','right')
            r=Records(path)
            self.assertEqual(len(r.view('test','a')),1)
            with self.assertRaises(ValueError):r.add('test','down','down','b','down','sample')
            with self.assertRaises(ValueError):r.train(data)
            for k in before:np.testing.assert_array_equal(before[k],r.model[k])
            self.assertTrue((path/'train'/r.latest/'weighted.npz').exists())
            self.assertFalse((path/'train'/r.latest/'templates.npy').exists())
            with self.assertRaises(ValueError):r.add('test','up','right','x','right',next(iter(r.public)))
            self.assertEqual(len(list(path.rglob('*.wav'))),40)
            r.switch(False)
            self.assertEqual(r.view('test'),[])
            self.assertFalse(Records(path).active)
    def test_test_to_train_blocked(self):
        r=Records(None)
        data=[(w,np.array([i],'f')) for i,w in enumerate(WORDS*10)]
        r.add('test','down','up','a','up',fingerprint(data[0][1]))
        with self.assertRaises(ValueError):r.train(data)


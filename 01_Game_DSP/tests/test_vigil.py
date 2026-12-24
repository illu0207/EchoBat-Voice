import unittest
from concurrent.futures import Future
from night_dive import NightDive,pg

class VigilTests(unittest.TestCase):
    def setUp(self):
        self.a=NightDive(check=True,sound=False)
    def tearDown(self):
        self.a.team.close()
        self.a.executor.shutdown()
        pg.quit()
    def click(self,label):
        a=self.a
        a.draw()
        a.event(pg.event.Event(pg.MOUSEBUTTONDOWN,button=1,pos=a.buttons[label][0].center))
    def key(self,key):
        self.a.event(pg.event.Event(pg.KEYDOWN,key=key))
    def test_scan_and_summary(self):
        a=self.a
        a.start(True)
        self.key(pg.K_SPACE)
        a.pending_job[2].result(timeout=30)
        a.drain()
        f=a.field
        self.assertEqual(len(f.stage_images),5)
        self.assertGreater(f.earned,0)
        self.assertTrue(f.memory.any())
        earned=f.earned
        self.key(pg.K_m)
        a.draw()
        f.scan()
        self.assertEqual(f.earned,earned)
        self.key(pg.K_m)
        self.key(pg.K_TAB)
        self.click('Photo')
        start=a.game.elapsed
        a.update(.04)
        self.assertEqual(start,a.game.elapsed)
        self.key(pg.K_ESCAPE)
        self.assertFalse(f.photo)
        self.click('Advanced')
        before=a.game.filtering
        self.click('Filter')
        self.assertNotEqual(before,a.game.filtering)
        self.click('Image')
        a.draw()
        self.assertNotIn('Method',a.buttons)
        before=a.game.adaptive
        self.key(pg.K_t)
        self.assertEqual(before,a.game.adaptive)
        self.click('Echo mode')
        a.game.status='victory'
        a.last_result=a.game.report()
        a.route('result')
        self.click('DSP comparison')
        a.draw()
        self.assertTrue(f.audit_page)
        self.click('DSP comparison')
        self.assertFalse(f.audit_page)
    def test_ratings_opt_in(self):
        a=self.a
        a.start(False)
        def speak():
            a.team.pending=Future()
            a.team.pending.set_result(('up',.9))
            a.update(.02)
        speak()
        self.assertIsNone(a.voice_lab.prompt)
        self.key(pg.K_ESCAPE)
        self.assertTrue(a.pause)
        self.click('Rate commands')
        self.click('Resume')
        speak()
        self.assertEqual(a.voice_lab.prompt,'up')
    def test_voice_lab(self):
        a=self.a
        a.start(False)
        self.click('Pause')
        self.click('Voice Lab')
        self.assertTrue(a.voice_lab.mode)
        self.key(pg.K_ESCAPE)
        self.assertFalse(a.voice_lab.mode)


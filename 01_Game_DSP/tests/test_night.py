import unittest
import pygame as pg
import numpy as np
from pathlib import Path
from hashlib import sha256
from night_dive import NightDive
from echobat.abbey import classes
from echobat.night_bat import pose

class TestNight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=NightDive(check=True,sound=False)

    @classmethod
    def tearDownClass(cls):
        cls.a.team.close()
        cls.a.executor.shutdown()
        pg.quit()

    def setUp(self):
        self.a.route('menu')
        self.a.more=False
        self.a.focus=0
        self.a.mouse=(-1,-1)
        self.a.pause=False
        self.a.quest_enabled=True
        self.a.start_demo=False

    def key(self,k):
        self.a.event(pg.event.Event(pg.KEYDOWN,key=k))

    def click(self,name):
        a=self.a
        a.draw()
        rect=a.buttons[name][0]
        a.event(pg.event.Event(pg.MOUSEBUTTONDOWN,button=1,pos=rect.center))

    def test_title_and_routes(self):
        a=self.a
        for key,target in [('Settings','settings'),('DSP Lab','lab'),('How to Play','help'),
                           ('Start Game','play'),('Recorded Audio Mode','play')]:
            a.route('menu')
            self.click(key)
            self.assertEqual(a.scene,target)
            a.draw()
        self.assertTrue(a.game.offline)

    def test_mode_picker_and_editor(self):
        a=self.a
        self.key(pg.K_TAB)
        self.click('Generate maze')
        self.assertEqual(a.scene,'preview')
        self.click('Back to menu')
        self.click('Free flight')
        self.click('Demo mode')
        self.click('Offline WAV test')
        self.assertTrue(a.game.demo)
        self.assertIsNone(a.game.quest)
        self.assertFalse(a.more)
        a.draw()

    def test_keyboard_and_crystal_hud(self):
        a=self.a
        self.key(pg.K_DOWN)
        self.key(pg.K_RETURN)
        self.assertTrue(a.game.offline)
        a.draw()
        self.assertIsNone(a.chamber)
        self.click('Pulse mode')
        self.assertEqual(a.game.scan_mode,'360°')
        a.mouse=(1005,421)
        self.key(pg.K_SPACE)
        a.pending_job[2].result(timeout=30)
        a.drain()
        balance=a.game.fusion.balance.copy()
        for age in (.04,.22,.60,.79,.95,1.095,1.27,1.44):
            a.exposure.pulse.age=age
            a.draw()
        self.assertIsNotNone(a.chamber)
        self.click('Slow replay')
        a.draw()
        self.assertTrue(a.pause)
        self.click('Close replay')
        self.click('Full map')
        a.draw()
        for key,(r,_) in a.buttons.items():
            if key.startswith('WAV '):self.assertFalse(r.colliderect(a.flight_rect()))
        self.click('Full map')
        self.click('Pause')
        self.click('Resume')
        self.click('Compare')
        a.draw()
        self.key(pg.K_ESCAPE)
        np.testing.assert_array_equal(a.game.fusion.balance,balance)

    def test_animated_wing(self):
        self.assertNotEqual(pg.image.tobytes(pose(0,1),'RGB'),pg.image.tobytes(pose(11,1),'RGB'))

    def test_evidence_classes(self):
        values=np.array([[(3,7,13),(21,82,112),(109,251,235),(255,190,98),(115,176,255)]],dtype='uint8')
        self.assertEqual(classes(values).tolist(),[[0,1,3,4,5]])

    def test_core(self):
        lines=Path('core_sha256.txt').read_text().splitlines()
        self.assertEqual(len(lines),29)
        for item in lines:
            digest,path=item.split('  ')
            self.assertEqual(sha256(Path(path).read_bytes()).hexdigest(),digest,path)


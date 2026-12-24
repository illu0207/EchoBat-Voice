"""Exercise the rendered lab tab without requiring physical audio devices."""
import os
import unittest
from dataclasses import replace

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame as pg

from echobat.voice_ui import VoiceApp


class EchoLabTests(unittest.TestCase):
    def setUp(self):
        self.app = VoiceApp(check=True, sound=False)
        self.click("DSP Laboratory")
        self.click("F  Echoes")

    def tearDown(self):
        self.app.close_input()
        self.app.executor.shutdown(wait=True, cancel_futures=True)
        pg.quit()

    def click(self, button):
        self.app.draw()
        rect, _ = self.app.buttons[button]
        self.app.event(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=rect.center))
        self.app.draw()

    @property
    def trial(self):
        return self.app.lab.echo_cache[2]

    def test_default_overlap_and_no_echo_control(self):
        data = self.trial
        self.assertEqual(data.truth, (.8, 1.04))
        self.assertEqual(len(data.echoes), 2)
        np.testing.assert_allclose([e.lag*data.metres_per_sample for e in data.echoes],
                                   data.truth, atol=data.metres_per_sample)
        self.app.draw()
        self.assertIs(self.trial, data)
        self.click("Virtual echoes-")
        self.assertEqual(len(self.trial.echoes), 1)
        self.click("Virtual echoes-")
        self.assertEqual(self.trial.echoes, ())
        self.assertEqual(self.trial.truth, ())

    def test_spacing_noise_and_live_refresh(self):
        self.click("Recording+")
        self.assertEqual(self.app.lab.recording, "Tongue click")
        self.click("Virtual echoes+")
        self.click("Spacing (cm)-")
        self.assertEqual(len(self.trial.echoes), 3)
        self.assertAlmostEqual(self.trial.truth[1]-self.trial.truth[0], .12)
        before = self.trial
        self.click("Receiver noise+")
        self.assertFalse(np.array_equal(self.trial.received, before.received))
        self.app.last_heard = replace(self.app.lab.samples["Clap"], origin="Live microphone")
        self.click("Recording-")
        self.click("Recording-")
        self.assertEqual(self.app.lab.recording, "Live capture")
        self.assertIs(self.app.lab.echo_cache[1], self.app.last_heard)
        self.app.last_heard = replace(self.app.last_heard)
        self.app.draw()
        self.assertIs(self.app.lab.echo_cache[1], self.app.last_heard)


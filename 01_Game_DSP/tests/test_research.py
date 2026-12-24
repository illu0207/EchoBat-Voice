from dataclasses import replace
from math import pi
import unittest

import numpy as np
from scipy import signal
from scipy.stats import binom

from echobat import strategy
from echobat.dsp.auralize import time_expand
from echobat.dsp.binaural import itd, stereo
from echobat.dsp.calibrated import DirectCalibration
from echobat.dsp.channel import Path, capture, wall_transfer
from echobat.dsp.detect import detect_batch, statistic, threshold_scale
from echobat.dsp.noise import NoiseSpectrum, colored, welch, white_spectrum
from echobat.dsp.template import trim
from echobat.maze import routes
from echobat.vision.alignment import alignment
from echobat.vision.harris import harris
from echobat.vision.maze_photo import picture_maze
from echobat.vision.quality import evaluate
from echobat.voice_sonar import VOICE_MODES

FS = 48000


def broadband():
    rng = np.random.default_rng(96)
    short = rng.normal(0, .18, 240)*signal.windows.tukey(240, .22)
    x = rng.normal(0, .00045, FS*4//10)
    x[5000:5240] += short
    return trim(x, FS, .00045)


class DetectorTests(unittest.TestCase):
    def test_trim_locates_short_transient_and_rejects_background_energy(self):
        pulse = broadband()
        self.assertTrue(4960 <= pulse.onset <= 5060)
        self.assertTrue(8 <= pulse.seconds*1000 <= 12)
        self.assertGreaterEqual(pulse.energy_fraction, .90)

    def test_matched_noise_has_unit_complex_power(self):
        pulse = broadband()
        rng = np.random.default_rng(672)
        shape = NoiseSpectrum(np.array([0., 3000., 24000.]), np.array([2., 1., .2]))
        for spectrum in (white_spectrum(FS), shape):
            samples = colored(rng, 3000, FS, .02, spectrum, beams=128)
            z, _ = statistic(samples, pulse, spectrum, .02)
            self.assertAlmostEqual(float(np.mean(abs(z[:, 500:1900])**2)), 1., delta=.05)

    def test_colored_noise_reconstructs_welch_bands(self):
        shape = NoiseSpectrum(np.array([0., 5000., 24000.]), np.array([2., 1., .10]))
        samples = colored(np.random.default_rng(14), 180000, FS, .02, shape)[0]
        measured = welch(samples, FS)
        f = np.array([1000., 2600., 5000., 8200., 11000., 17500.])
        error = 10*np.log10(measured.at(f)/shape.at(f))
        self.assertLess(float(np.max(abs(error))), 1)

    def test_ideal_cfar_threshold_matches_nominal_cell_probability(self):
        rng = np.random.default_rng(3)
        n = 20000
        p = .01
        false = np.count_nonzero(rng.exponential(size=n) >
                                 rng.gamma(64, 1/64, n)*threshold_scale(1, 1, p))
        low, high = binom.interval(.99, n, p)
        self.assertTrue(low <= false <= high)

    def test_earliest_echo_with_fractional_sample_timing(self):
        template = broadband()
        first = 310.32*343/(2*FS)
        second = 679.13*343/(2*FS)
        profile = white_spectrum(FS)
        cap = capture(template, [(Path(first, .7, 0.), Path(second, .95, 0.))],
                      4, .00001, profile, np.random.default_rng(4), direct_gain=0)
        result = detect_batch(cap.samples, template, [0.], cap.pre, cap.max_lag,
                              profile, .00001, cancel_direct=False, trace_peaks=True)[0]
        hit = result.first
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.lag, 310.32, delta=.05)
        chosen = np.flatnonzero(result.lags == result.decision.selected_lag)[0]
        self.assertIn(result.decision.selected_lag, result.decision.peaks)
        self.assertGreater(result.decision.score[chosen], result.cfar[chosen])

    def test_measured_direct_calibration_separates_return_from_no_echo_control(self):
        pulse = broadband()
        kernel = np.zeros(84)
        kernel[[16, 28, 42, 63]] = (1., .4, -.22, .17)
        reference = signal.fftconvolve(pulse.samples, kernel)
        calibration = DirectCalibration(reference, 16, 68, 0)
        pre, delay, near = 55, 125, 78
        direct = np.zeros((3, 2400))
        start = pre-calibration.lead
        direct[:, start:start+len(reference)] = reference
        direct[0, start+delay:start+delay+len(reference)] += .5*reference
        direct[2, start+near:start+near+len(reference)] += .5*reference
        readings = detect_batch(direct, pulse, [0., 0., 0.], pre, 500, white_spectrum(FS), .001,
                                direct_calibration=calibration, trace_peaks=True)
        self.assertIsNotNone(readings[0].first)
        self.assertAlmostEqual(readings[0].first.lag, delay, delta=1.)
        self.assertIsNone(readings[1].first)
        self.assertAlmostEqual(readings[2].first.lag, near, delta=1.)
        self.assertEqual(readings[2].reason, "Calibrated dual-band first arrival")

    def test_tonal_ambiguity_and_material_dc(self):
        tone = .2*np.sin(2*pi*263*np.arange(6400)/FS)
        self.assertGreater(trim(tone, FS, .001).sidelobe, .5)
        self.assertAlmostEqual(wall_transfer(np.array([0.]), FS, .7, .3)[0].real, .7)


class VisionTests(unittest.TestCase):
    def test_connectivity_survives_tiny_flat_and_noisy_images(self):
        rng = np.random.default_rng(11)
        inputs = (np.full((1, 160, 3), 111, np.uint8), np.zeros((40, 80, 3), np.uint8),
                  rng.integers(0, 256, (160, 120, 3), dtype=np.uint8))
        for rgb in inputs:
            maze = picture_maze(harris(rgb), 17)
            reached, _ = routes(maze.walls, maze.start)
            self.assertEqual(len(reached), np.count_nonzero(~maze.walls))

    def test_vertical_line_retention_and_quality_indicators(self):
        rgb = np.zeros((190, 190, 3), np.uint8)
        rgb[:, 88:94] = 255
        maze = picture_maze(harris(rgb), 19)
        self.assertGreaterEqual(max(maze.walls[1:-1, x].mean() for x in (8, 10)), .80)
        self.assertIn("Low structure", evaluate(np.full((60, 60), .5), 0).flags)
        noisy = np.random.default_rng(1).random(size=(200, 190))
        self.assertIn("Excess texture/noise", evaluate(noisy, 100).flags)

    def test_chamfer_for_parallel_lines(self):
        a = np.zeros((2, 9, 9), bool)
        b = a.copy()
        a[0, 3, 1:8] = True
        b[0, 5, 1:8] = True
        cd, f1, _, _ = alignment(a, b, step=1.)
        self.assertEqual(cd, 2.)
        self.assertEqual(f1, 0.)


class AudioGameTests(unittest.TestCase):
    def test_itd_contralateral_shadow_and_expansion(self):
        self.assertAlmostEqual(itd(pi/2)*1000, .656, delta=.014)
        x = .2*np.sin(2*pi*6000*np.arange(3600)/FS)
        y = stereo(x, FS, pi/2)
        rms = np.sqrt(np.mean(y[120:]**2, axis=0))
        self.assertGreater(20*np.log10(rms[1]/rms[0]), 6.)
        self.assertEqual(len(time_expand(x, 12)), 12*len(x))

    def test_strategy_has_gain_invariance_and_monotonic_range(self):
        pulse = broadband()
        mode = VOICE_MODES["Directional"]
        a = strategy.describe(pulse, .002, .03, mode, .09)
        raised = replace(pulse, samples=pulse.samples*2)
        b = strategy.describe(raised, .004, .06, mode, .09)
        self.assertAlmostEqual(a.reach, b.reach)
        self.assertAlmostEqual(a.resolution, b.resolution)
        self.assertAlmostEqual(a.heard_radius, b.heard_radius)
        more = strategy.describe(raised, .002, .06, mode, .09)
        self.assertGreaterEqual(more.reach, a.reach)
        wider = strategy.describe(replace(pulse, bandwidth=pulse.bandwidth*2), .002, .03, mode, .09)
        self.assertLessEqual(wider.resolution, a.resolution)

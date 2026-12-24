import unittest
from dataclasses import replace
from math import pi
from unittest.mock import patch

import numpy as np

from echobat.acoustics import Environment
from echobat.audio import Receiver, analyze_recording
from echobat.dsp.detect import detect_batch
from echobat.dsp.noise import NoiseSpectrum
from echobat.dsp.template import Template
from echobat.game import cell_center
from echobat.imaging import harris, sample_image
from echobat.maze import generate, shortest_route
from echobat.monsters import Monster, cell, center
from echobat.spatial import footsteps, spatialize
from echobat.voice import ASSETS, FS, Microphone, SAMPLES, Segmenter, load_wav, waveform
from echobat.voice_experiments import recording_trial, walk_trial
from echobat.voice_game import VoiceGame
from echobat.voice_sonar import NOISE_RMS, VOICE_MODES, voice_sweep


class InputTests(unittest.TestCase):
    def test_calibration_callback_segmentation_and_clipping(self):
        mic = Microphone()
        mic.detector.calibrate()
        rng = np.random.default_rng(41)
        for _ in range(45):
            samples = rng.normal(0, .003, (960, 1)).astype(np.float32)
            mic.callback(samples, 960, None, None)
            self.assertEqual(mic.poll(armed=False), [])
        self.assertFalse(mic.detector.calibrating)
        self.assertAlmostEqual(mic.detector.floor, .003, places=3)
        self.assertTrue(np.any(mic.detector.noise_spectrum))
        for _ in range(4):
            self.assertIsNone(mic.detector.feed(np.zeros(960), armed=True))
        burst = np.zeros((960, 1), np.float32)
        burst[200:700, 0] = .31*np.sin(np.arange(500)*.52)
        burst[350, 0] = .99
        mic.callback(burst, 960, None, None)
        self.assertEqual(mic.poll(armed=True), [])
        for _ in range(4):
            mic.callback(np.zeros((960, 1), np.float32), 960, None, None)
        voice, = mic.poll(armed=True)
        self.assertEqual(voice.origin, "Live microphone")
        self.assertTrue(voice.clipped)
        self.assertGreater(float(voice.raw.max()), .98)
        self.assertGreater(voice.rms, .02)
        self.assertTrue(.025 <= voice.duration <= .5)
        self.assertFalse(np.array_equal(voice.samples, voice.raw))

    def test_sustained_sound_does_not_keep_triggering(self):
        detector = Segmenter()
        tone = np.asarray(.10*np.sin(2*pi*300*np.arange(960)/FS), np.float32)
        emissions = [detector.feed(tone, armed=True) for _ in range(130)]
        self.assertEqual(sum(item is not None for item in emissions), 1)
        for _ in range(25):
            self.assertIsNone(detector.feed(np.zeros_like(tone), armed=False))
        self.assertFalse(detector.overlong)

    def test_four_recordings_retain_different_measured_spectra(self):
        voices = [load_wav(ASSETS / sound) for sound in SAMPLES.values()]
        self.assertEqual(len({round(voice.bandwidth) for voice in voices}), 4)
        for voice in voices:
            self.assertAlmostEqual(voice.autocorrelation[0], 1)
            self.assertGreater(voice.centroid, 65)
            self.assertAlmostEqual(voice.rms, np.std(voice.raw), places=6)


class RecordedSonarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.click = load_wav(ASSETS / "click.wav")
        cls.clap = load_wav(ASSETS / "clap.wav")
        cls.maze = generate(harris(sample_image("Observatory")), 17)

    def test_fixed_receiver_noise_keeps_distance_and_amplitude_significant(self):
        quiet = waveform(self.click.raw*.1, FS, "WAV • quiet")
        near, n, nf = recording_trial(self.click, .42, .01)
        far, f, ff = recording_trial(self.click, 4.1, .01)
        weaker, _, _ = recording_trial(quiet, 4.1, .01)
        self.assertGreater(near.snr_db, far.snr_db)
        self.assertAlmostEqual(far.snr_db-weaker.snr_db, 20, places=4)
        self.assertAlmostEqual(nf.first.distance, .42, delta=.004)
        self.assertAlmostEqual(ff.first.distance, 4.1, delta=.004)
        np.testing.assert_array_equal(n.received, nf.received)
        self.assertFalse(np.array_equal(f.processed, ff.processed))
        np.testing.assert_array_equal(ff.transmit, self.click.samples)

    def test_recordings_drive_distinct_beams_under_repeated_conditions(self):
        noise = NOISE_RMS["Extreme"]
        weak_clap = waveform(self.clap.raw*.12, FS, "WAV • reduced clap")
        hummed = load_wav(ASSETS / "hum.wav")
        weak_hum = waveform(hummed.raw*.12, FS, "WAV • reduced hum")
        _, a, b = recording_trial(weak_clap, 3.72, noise)
        _, c, d = recording_trial(weak_hum, 3.72, noise)
        self.assertFalse(np.array_equal(a.received, c.received))
        self.assertIsNone(b.first)
        self.assertIsNotNone(d.first)

    def test_pure_noise_and_ambiguous_tone_are_rejected(self):
        tone = waveform(.2*np.sin(2*pi*263*np.arange(23040)/FS), FS, "test")
        for fs_voice in (self.clap, self.click, tone):
            for seed in range(6):
                _, raw, filtered = recording_trial(fs_voice, None, .01, seed=seed)
                self.assertIsNone(raw.first)
                self.assertIsNone(filtered.first)
        _, _, result = recording_trial(tone, 1.5, .002)
        self.assertEqual(result.reason, "Ambiguous sidelobe")
        self.assertIsNone(result.first)
        self.assertGreater(len(result.rejected), 1)

    def test_environment_truth_not_available_to_estimator(self):
        def inspect(rx, template, angles, pre, lag, profile, rms, **options):
            self.assertEqual(rx.ndim, 2)
            self.assertEqual(rx.shape[0], len(angles))
            self.assertIs(type(template), Template)
            self.assertIs(type(profile), NoiseSpectrum)
            self.assertGreater(pre, 0)
            self.assertGreater(lag, 0)
            self.assertEqual(rms, .004)
            return detect_batch(rx, template, angles, pre, lag, profile, rms, **options)

        with patch("echobat.voice_sonar.detect_batch", side_effect=inspect) as estimator:
            scan, truth = voice_sweep(Environment(self.maze.walls), self.maze.size,
                                      cell_center(self.maze.start), 0, VOICE_MODES["Directional"],
                                      self.click, .004, 1)
        self.assertEqual(estimator.call_count, 2)
        self.assertEqual(len(truth), scan.mode.count)
        np.testing.assert_array_equal(scan.raw[0].received, scan.filtered[0].received)

    def test_normal_input_is_live_only_and_demo_switch_preserves_state(self):
        game = VoiceGame(self.maze, "Easy")
        self.assertIsNone(game.begin(self.click))
        source = replace(self.click, origin="Live microphone")
        settings, job = game.begin(source)
        game.publish(job(), settings)
        saved = game.last_scan
        pixels = game.fusion.labels.copy()
        position = game.position
        self.assertIsNone(game.demo_view())
        self.assertFalse(game.replay())
        game.toggle_demo()
        self.assertIs(game.replay()[0][0], saved)
        self.assertIs(game.demo_view()[0], self.maze)
        self.assertEqual(game.position, position)
        np.testing.assert_array_equal(game.fusion.labels, pixels)
        game.toggle_demo()
        self.assertIsNone(game.demo_view())
        self.assertTrue(game.assisted)

    def test_animation_receives_only_valid_ranges_from_the_published_scan(self):
        game = VoiceGame(self.maze, "Easy", offline=True, noise="Medium")
        settings, job = game.begin(self.click)
        pulse = game.waves[-1]
        self.assertIsNone(pulse.echoes)
        game.publish(job(), settings)

        scan = game.last_scan
        self.assertIs(game.waves[-1], pulse)
        self.assertEqual(pulse.echoes,
                         tuple((beam.receiver.angle, beam.first) for beam in scan.filtered))
        farthest = scan.farthest_return(True)
        self.assertIsNotNone(farthest)
        self.assertLess(farthest, scan.mode.reach)

        for _ in range(7):
            game.tick(.05)
        quiet = waveform(self.click.raw*.001, FS, "WAV • low level")
        settings, job = game.begin(quiet)
        game.publish(job(), settings)
        self.assertIsNone(game.last_scan.farthest_return(True))
        self.assertTrue(all(hit is None for _, hit in game.waves[-1].echoes))
        self.assertEqual(game.last_scan.mode, scan.mode)

    def test_offline_recorded_flight_reaches_exit(self):
        game = VoiceGame(self.maze, "Easy", demo=True, offline=True)
        game.options.freeze_monsters = True
        walk_trial(game, shortest_route(self.maze), self.click)
        self.assertEqual(game.status, "victory")
        self.assertGreater(game.successful, 0)
        self.assertGreater(game.fusion.observed.mean(), 0)


class MazeMonsterSpatialTests(unittest.TestCase):
    def test_corners_change_edge_based_structure_with_same_seed(self):
        image = harris(sample_image("Circuit"))
        maze = generate(image)
        ablation = generate(image, use_corners=False)
        self.assertGreater(int(image.edges.sum()), 5000)
        self.assertGreater(np.count_nonzero(maze.walls != ablation.walls), 4)
        self.assertEqual(maze.metrics["connectivity"], 1)

    def test_monster_hears_strong_emissions_and_walks_in_corridor(self):
        walls = np.ones((7, 11), dtype=bool)
        walls[3, 1:10] = False
        monster = Monster(center((3, 2)), ((3, 2), (3, 3)))
        target = center((3, 7))
        monster.hear(walls, target, .0001)
        self.assertEqual(monster.state, "Patrol")
        monster.hear(walls, target, .14)
        self.assertEqual(monster.state, "Investigate")
        start = monster.position
        for _ in range(20):
            monster.update(walls, target, .04)
            self.assertFalse(walls[cell(monster.position)])
        self.assertGreater(monster.position[0], start[0])

    def test_recorded_spatial_audio_changes_pan_and_occlusion(self):
        source = footsteps()
        right = spatialize(source, 1.5, pi/3, False)
        left = spatialize(source, 1.5, -pi/3, False)
        occluded = spatialize(source, 1.5, pi/3, True)
        self.assertGreater(float(np.mean(right[:, 1]**2)), np.mean(right[:, 0]**2))
        np.testing.assert_allclose(left[:, 0], right[:, 1])
        self.assertLess(np.mean(occluded**2), .3*np.mean(right**2))
        np.testing.assert_array_equal(spatialize(source, 1.5, 0, False, pan=False)[:, 0],
                                      spatialize(source, 1.5, 0, False, pan=False)[:, 1])

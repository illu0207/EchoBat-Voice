import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from echobat.acoustics import Environment, Target, first_wall, receive
from echobat.audio import Chirp, Receiver, analyze, make_chirp
from echobat.config import DIFFICULTIES, MODES
from echobat.experiments import audio_trial, guided_finish, reconstruction_trial
from echobat.game import Game, cell_center
from echobat.imaging import HarrisOptions, SAMPLES, harris, load_rgb, sample_image
from echobat.mapping import Evidence, Fusion, denoise, morph, rasterize
from echobat.maze import generate, routes, shortest_route
from echobat.metrics import image_metrics, match_distances
from echobat.sonar import sweep


class ImageTests(unittest.TestCase):
    def test_grayscale_and_constant_rejection(self):
        rgb = np.full((24, 40, 3), [255, 0, 0], dtype=np.uint8)
        result = harris(rgb)
        np.testing.assert_allclose(result.gray, .299, atol=1e-7)
        self.assertEqual(int(result.binary.sum()), 0)
        self.assertEqual(float(result.scaled.max()), 0)

    def test_rectangle_has_four_true_corners(self):
        rgb = np.zeros((90, 125, 3), dtype=np.uint8)
        rgb[17:65, 29:92] = 230
        for gradient in ("Sobel", "Scharr"):
            with self.subTest(gradient=gradient):
                result = harris(rgb, HarrisOptions(gradient=gradient))
                self.assertEqual(len(result.corners), 4)
                self.assertEqual(result.binary.sum(), 4)
                self.assertGreater(np.abs(result.sxy).max(), .001)
                self.assertTrue(np.all(result.response[result.binary == 1] > 0))
                self.assertAlmostEqual(float(result.scaled.max()), 1000, places=3)
                for point in ((29, 17), (29, 64), (91, 17), (91, 64)):
                    self.assertLess(np.linalg.norm(result.corners-point, axis=1).min(), 4)

    def test_edges_do_not_pass_positive_corner_gate(self):
        rgb = np.zeros((50, 50, 3), np.uint8)
        rgb[:, 19:] = 200
        self.assertEqual(harris(rgb, HarrisOptions(threshold=0)).binary.sum(), 0)

    def test_image_import_preserves_ratio_and_handles_bad_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            for ext in ("png", "jpg", "jpeg"):
                image = Path(tmp, f"image_{ext}.{ext}")
                Image.new("RGB", (1472, 736), (239, 61, 40)).save(image)
                loaded = load_rgb(image)
                self.assertEqual(loaded.shape, (320, 640, 3))
                self.assertGreater(int(loaded[0, 0, 0]), 230)
            broken = Path(tmp, "broken.png")
            broken.write_bytes(b"not an image")
            with self.assertRaises(OSError):
                load_rgb(broken)

    def test_robust_corner_cap_spacing_and_tiny_fallback(self):
        image = harris(np.ones((2, 1, 3), np.uint8))
        self.assertTrue(generate(image).fallback)
        noise = np.random.default_rng(19).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        result = harris(noise, HarrisOptions(limit=15, spacing=10, threshold=0))
        self.assertEqual(len(result.corners), 15)
        separation = np.linalg.norm(result.corners[:, None, :] - result.corners, axis=-1)
        self.assertGreater(separation[np.triu_indices(15, 1)].min(), 10)


class MazeTests(unittest.TestCase):
    def test_distinct_reproducible_connected_mazes(self):
        for size in (17, 21, 31):
            patterns = set()
            for name in SAMPLES:
                data = harris(sample_image(name))
                maze = generate(data, size)
                patterns.add(maze.walls.tobytes())
                self.assertFalse(maze.fallback)
                np.testing.assert_array_equal(maze.walls, generate(data, size).walls)
                self.assertTrue(np.all(maze.walls[0]) and np.all(maze.walls[:, -1]))
                d, _ = routes(maze.walls, maze.start)
                self.assertEqual(len(d), int((~maze.walls).sum()))
                self.assertGreaterEqual(d[maze.exit], size)
            self.assertEqual(len(patterns), len(SAMPLES))

    def test_holding_pixels_and_rng_constant_moved_corners_change_walls(self):
        data = harris(sample_image("Observatory"))
        adjusted = data.corners.copy()
        adjusted[:, 0] = data.gray.shape[1]-1-adjusted[:, 0]
        generated = generate(data, seed=114)
        moved = generate(replace(data, corners=adjusted), seed=114)
        self.assertFalse(np.array_equal(generated.density, moved.density))
        self.assertFalse(np.array_equal(generated.walls, moved.walls))


class AudioTests(unittest.TestCase):
    def test_noiseless_distances_to_one_sample(self):
        spec = Chirp()
        for distance in (.14, .37, 1.37, 3.94, 5.0):
            truth, raw, filtered = audio_trial(spec, (distance,), None, max_echoes=1)
            self.assertEqual(truth.distances, (distance,))
            for result in (raw, filtered):
                self.assertIsNotNone(result.first)
                self.assertLessEqual(abs(result.first.distance-distance), 343/(2*spec.fs))

    def test_noisy_echo_uses_measured_snr(self):
        for snr in (30, 10, 0, -5):
            trace, raw, filtered = audio_trial(Chirp(), (2.27,), snr)
            self.assertAlmostEqual(trace.snr_db, snr, places=8)
            np.testing.assert_array_equal(raw.received, filtered.received)
            self.assertFalse(np.array_equal(filtered.received, filtered.processed))
            self.assertIsNotNone(filtered.first)
            self.assertLess(abs(filtered.first.distance - 2.27), .016)

    def test_no_valid_echo(self):
        for snr in (None, 10, 0, -5):
            for seed in range(12):
                _, raw, filtered = audio_trial(Chirp(), (), snr, seed=seed)
                self.assertFalse(raw.detections)
                self.assertFalse(filtered.detections)

    def test_two_echoes_and_direct_fft_equivalence(self):
        spec = Chirp()
        mixed, plain, filtered = audio_trial(spec, (.71, 3.29), 20)
        _, direct, direct_filtered = audio_trial(spec, (.71, 3.29), 20, method="direct")
        for one, two in ((plain, direct), (filtered, direct_filtered)):
            np.testing.assert_allclose(one.correlation, two.correlation, atol=5e-13)
            self.assertEqual(len(match_distances(mixed.distances, one.detections)), 2)
            self.assertEqual([hit.lag for hit in one.detections],
                             [hit.lag for hit in two.detections])

    def test_raycast_occlusion_and_out_of_reach(self):
        walls = np.zeros((9, 9), bool)
        walls[:, [4, 6]] = True
        pos = (1.25, 2.25)
        self.assertAlmostEqual(first_wall(walls, pos, 0, 3), .75)
        self.assertIsNone(first_wall(walls, pos, 0, .5))
        spec = Chirp()
        pulse = make_chirp(spec)
        capture = Environment(walls).capture(pos, 0, 3, pulse, spec.fs, None,
                                             np.random.default_rng(11))
        self.assertEqual(capture.distances, (.75,))

    def test_hum_preserves_requested_snr(self):
        spec = Chirp()
        tx = make_chirp(spec)
        result = receive(tx, spec.fs, 0, 5, (Target(1.5),), 0,
                         np.random.default_rng(13), interference=.65)
        self.assertAlmostEqual(result.snr_db, 0, places=8)


class MappingTests(unittest.TestCase):
    def test_blank_stays_unknown_and_endpoint_marks_wall(self):
        _, raw, _ = audio_trial(Chirp(), (), 0)
        empty = rasterize(21, (2, 2), [raw])
        self.assertTrue(np.all(empty.labels == -1))
        _, raw, _ = audio_trial(Chirp(), (1.0,), None)
        made = rasterize(21, (2, 2), [raw])
        self.assertEqual(made.labels[16, 24], 1)
        self.assertEqual(made.labels[16, 18], 0)
        self.assertEqual(made.labels[16, 25], -1)

    def test_filters_and_protected_free_pixel(self):
        occupied = np.zeros((9, 9), np.float32)
        free = occupied.copy()
        occupied[4, 2:7] = .84
        occupied[4, 4] = 0
        source = Evidence(occupied, free)
        for method in ("Median", "Gaussian"):
            self.assertEqual(denoise(source, method).labels[4, 3], 1)
        for kernel in (3, 5):
            self.assertEqual(morph(source, "Closing", kernel).labels[4, 4], 1)
            self.assertEqual(morph(source, "Dilation", kernel).labels[0, 0], -1)
            for method in ("Erosion", "Opening"):
                self.assertFalse(np.any(morph(source, method, kernel).labels == 1))
        free[4, 4] = .8
        self.assertEqual(morph(source).labels[4, 4], 0)

    def test_fusion_accumulates_without_replacing_confident_history(self):
        fusion = Fusion(11)
        score = np.zeros_like(fusion.balance)
        score[1, 1] = .9
        empty = np.zeros_like(score)
        for _ in range(4):
            fusion.update(Evidence(score, empty))
        fusion.update(Evidence(empty, score))
        self.assertEqual(fusion.labels[1, 1], 1)
        self.assertEqual(fusion.labels[10, 10], -1)

    def test_evaluation_uses_shared_observed_area_and_separate_coverage(self):
        maze = generate(harris(sample_image(SAMPLES[0])), 17)
        states = reconstruction_trial(maze, 0, scans=2)
        self.assertEqual(len({stats["coverage"] for _, stats in states.values()}), 1)
        state, stats = states["Combined"]
        self.assertGreater(stats["coverage"], 0)
        self.assertLess(stats["coverage"], 1)
        empty = np.zeros_like(state.observed)
        self.assertIsNone(image_metrics(maze.walls, state.labels, empty)["iou"])
        self.assertEqual(image_metrics(maze.walls, state.labels, empty)["false_negative_pixels"], 0)

    def test_ground_truth_isolation_at_dsp_interface(self):
        maze = generate(harris(sample_image(SAMPLES[0])), 17)
        answers = []

        def inspect_input(*args, **kwargs):
            self.assertEqual(len(args), 4)
            self.assertEqual(args[0].ndim, 1)
            self.assertEqual(args[1].ndim, 1)
            self.assertIs(type(args[2]), Receiver)
            self.assertEqual(args[2].__dict__.keys(),
                             {"angle", "fs", "max_lag", "pre_samples"})
            self.assertEqual(set(kwargs) - {"filtered"}, set())
            answers.append(len(args[0]))
            return analyze(*args, **kwargs)

        with patch("echobat.sonar.analyze", side_effect=inspect_input):
            scan = sweep(Environment(maze.walls), maze.size, cell_center(maze.start),
                         0, MODES["Normal"], 10, np.random.default_rng(19))
        self.assertEqual(len(answers), 2*len(scan.beams))
        merged = rasterize(maze.size, cell_center(maze.start), scan.raw)
        np.testing.assert_array_equal(merged.labels, scan.stages.maps["Raw"].labels)


class GameplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        settings = DIFFICULTIES["Easy"]
        cls.settings = settings
        cls.maze = generate(harris(sample_image(SAMPLES[0])), settings.size)

    def test_energy_recharge_and_all_sonar_modes(self):
        game = Game(self.maze, self.settings)
        self.assertTrue(np.all(game.fusion.labels == -1))
        for name in MODES:
            energy = game.energy
            self.assertIsNotNone(game.fire(name))
            self.assertEqual(energy-game.energy, MODES[name].cost)
            self.assertIsNone(game.fire(name))
            for _ in range(6):
                game.tick(.05)
            self.assertGreater(game.energy, energy-MODES[name].cost)
        self.assertEqual(game.scans, 3)
        self.assertGreater((game.fusion.labels == 1).sum(), 0)

    def test_collision_cooldown_and_game_over(self):
        game = Game(self.maze, self.settings)
        for _ in range(7):
            game.tick(.05, (-1, 0))
        self.assertEqual(game.collisions, 1)
        self.assertEqual(game.health, game.max_health-1)
        for _ in range(10):
            game.tick(.05, (-1, 0))
        self.assertEqual(game.collisions, 1)
        for _ in range(200):
            game.tick(.05, (-1, 0))
        self.assertEqual(game.status, "loss")
        self.assertEqual(game.health, 0)
        self.assertGreaterEqual(game.report()[-1], 0)

    def test_complete_flight_and_fresh_restart(self):
        game = Game(self.maze, self.settings, noise="Medium")
        with self.assertRaises(RuntimeError):
            game.report()
        self.assertEqual(guided_finish(game, shortest_route(self.maze)), "victory")
        _, evaluation, score = game.report()
        self.assertGreater(score, 0)
        self.assertGreater(game.scans, 0)
        self.assertEqual(game.collisions, 0)
        self.assertGreater(evaluation["coverage"], 0)
        restarted = Game(self.maze, self.settings)
        self.assertEqual(restarted.collisions, 0)
        self.assertEqual(restarted.position, cell_center(self.maze.start))
        self.assertTrue(np.all(restarted.fusion.labels == -1))

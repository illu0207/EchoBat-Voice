"""Controlled lab runs and reproducible CSV/JSON export."""

from dataclasses import replace
from math import hypot
from pathlib import Path
from time import perf_counter
import csv
import json
import platform
import sys

import numpy as np
import scipy

from .acoustics import Environment, Target, receive
from .audio import Chirp, analyze, make_chirp
from .config import DIFFICULTIES, MODES, NOISE_LEVELS
from .game import Game, SPEED, cell_center
from .imaging import HarrisOptions, SAMPLES, harris, sample_image
from .mapping import Fusion, bracketed_slots
from .maze import generate, shortest_route
from .metrics import AudioMetrics, image_metrics
from .sonar import sweep

SEED = 2841


def audio_trial(chirp, distances, snr, *, max_echoes=3, seed=SEED,
                interference=0, reach=5, method="fft"):
    pulse = make_chirp(chirp)
    targets = [Target(distance) for distance in distances]
    capture = receive(pulse, chirp.fs, 0, reach, targets, snr,
                      np.random.default_rng(seed), interference)
    args = (capture.samples, pulse, capture.receiver, (chirp.low, chirp.high))
    raw = analyze(*args, max_echoes=max_echoes, method=method)
    filtered = analyze(*args, filtered=True, max_echoes=max_echoes, method=method)
    return capture, raw, filtered


def reconstruction_trial(maze, snr, kernel=3, method="Closing", scans=5):
    environment = Environment(maze.walls)
    path = shortest_route(maze)
    positions = [cell_center(path[i]) for i in np.linspace(0, len(path)-1, scans, dtype=int)]
    rng = np.random.default_rng(SEED)
    fused = {}
    observation = None
    region = None
    elapsed = {}
    for position in positions:
        scan = sweep(environment, maze.size, position, 0, MODES["360°"], snr,
                     rng, kernel=kernel, morphology=method)
        raw, band = (scan.stages.maps[name] for name in ("Raw", "Band-pass"))
        endpoints = (raw.occupied > 0) | (band.occupied > 0)
        # Score all branches in the same measured area and short endpoint gaps.
        local_region = scan.stages.observed | bracketed_slots(endpoints, 2)
        if observation is None:
            observation = scan.stages.observed.copy()
            region = local_region
        else:
            observation |= scan.stages.observed
            region |= local_region
        for name, evidence in scan.stages.maps.items():
            if name not in fused:
                fused[name] = Fusion(maze.size)
                elapsed[name] = 0.0
            before = perf_counter()
            fused[name].update(evidence)
            elapsed[name] += scan.stages.stage_ms[name] + (perf_counter()-before)*1000
    return {name: (state, image_metrics(maze.walls, state.labels, observation, elapsed[name],
                                       evaluation_region=region))
            for name, state in fused.items()}


def guided_finish(game, path, scans=True):
    """Reference controller follows a supplied route through the normal game API."""
    for index, cell in enumerate(path):
        tx, ty = cell_center(cell)
        if scans and index % 6 == 0:
            game.fire(("360°", "Enhanced", "Normal")[(index//6)%3])
        for _ in range(90):
            if game.status != "playing":
                return game.status
            x, y = game.position
            dx, dy = tx - x, ty - y
            remaining = hypot(dx, dy)
            if remaining <= 1e-8:
                break
            game.tick(min(.035, remaining/SPEED), (dx/remaining, dy/remaining))
        else:
            raise RuntimeError(f"Reference route could not reach waypoint {cell}.")
    return game.status


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiments(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    base = Chirp()
    variants = (
        ("baseline", base, "fft"),
        ("bandwidth_4200", replace(base, high=5200), "fft"),
        ("bandwidth_11000", replace(base, high=12000), "fft"),
        ("fs_24000", replace(base, fs=24000), "fft"),
        ("fs_96000", replace(base, fs=96000), "fft"),
        ("direct", base, "direct"),
    )
    cases = ([()] * 24 + [(d,) for d in (.37, .71, 1.14, 1.75, 2.25, 3.01, 3.61, 4.63)] * 4
             + [(1.14, 3.01), (.71, 4.63)] * 12)
    audio_rows = []
    for variant, spec, method in variants:
        audio_trial(spec, (1.14,), 10, method=method)
        for snr in (None, 30, 20, 10, 0, -5):
            measurements = [AudioMetrics(), AudioMetrics()]
            for index, targets in enumerate(cases):
                capture, raw, enhanced = audio_trial(spec, targets, snr, method=method,
                                                     seed=SEED + index)
                measurements[0].add(capture, raw)
                measurements[1].add(capture, enhanced)
            for filtered, stats in zip((False, True), measurements):
                audio_rows.append({
                    "variant": variant, "sample_rate_hz": spec.fs,
                    "bandwidth_hz": spec.high - spec.low, "snr_setting_db": snr,
                    "filter": filtered, "correlation": method, **stats.summary(),
                })
    maze_rows, map_rows, game_rows = [], [], []
    for name in SAMPLES:
        rgb = sample_image(name)
        for gradient in ("Sobel", "Scharr"):
            image = harris(rgb, HarrisOptions(gradient=gradient))
            comparison = generate(image)
            maze_rows.append({"image": name, "gradient": gradient, **comparison.metrics})
        for difficulty, settings in DIFFICULTIES.items():
            maze = generate(harris(rgb), settings.size)
            snr = NOISE_LEVELS[settings.noise]
            for kernel in (3, 5):
                variants = reconstruction_trial(maze, snr, kernel)
                for stage, (_, stats) in variants.items():
                    map_rows.append({"image": name, "difficulty": difficulty, "snr_db": snr,
                                     "kernel": kernel, "stage": stage, **stats})
            game = Game(maze, settings)
            ended = guided_finish(game, shortest_route(maze))
            _, stats, score = game.report()
            game_rows.append({
                "image": name, "difficulty": difficulty, "result": ended,
                "elapsed_sim_s": game.elapsed, "scans": game.scans,
                "collisions": game.collisions, "health": game.health, "energy": game.energy,
                "coverage": stats["coverage"], "iou": stats["iou"], "score": score,
            })
    for name, rows in (("audio", audio_rows), ("maze", maze_rows), ("mapping", map_rows),
                       ("gameplay", game_rows)):
        write_csv(output / f"{name}.csv", rows)
    summary = {
        "python": sys.version.split()[0], "numpy": np.__version__,
        "scipy": scipy.__version__, "platform": platform.platform(),
        "base_seed": SEED, "trials_per_audio_condition": len(cases),
        "audio_match_tolerance_m": .12, "reconstruction_scan_count": 5,
        "guided_completion_rate": sum(row["result"] == "victory" for row in game_rows)/len(game_rows),
        "guided_sessions": len(game_rows),
        "baseline_audio": [row for row in audio_rows if row["variant"] == "baseline"],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

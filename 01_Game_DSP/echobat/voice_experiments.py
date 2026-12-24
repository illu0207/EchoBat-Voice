"""Reproducible measurements on licensed recordings shipped with EchoBat Voice."""

import json
from math import hypot
from pathlib import Path
import sys

import numpy as np
import scipy

from .acoustics import Capture, Environment, Target, receive
from .audio import analyze_recording
from .config import DIFFICULTIES
from .experiments import write_csv
from .game import SPEED, cell_center
from .imaging import SAMPLES as IMAGES, harris, sample_image
from .mapping import bracketed_slots
from .maze import generate, shortest_route
from .metrics import AudioMetrics, image_metrics
from .voice import ASSETS, SAMPLES, load_wav, waveform
from .voice_game import VoiceGame
from .voice_sonar import NOISE_RMS, VOICE_MODES, voice_sweep
from .audio import Receiver
from .dsp.channel import Path as AcousticPath, capture as capture_channel
from .dsp.detect import detect_batch
from .dsp.noise import white_spectrum
from .dsp.template import trim


def recording_trial(voice, distance, noise_rms, *, seed=941, fixed_snr=None):
    targets = () if distance is None else (Target(distance),)
    capture = receive(voice.samples, voice.fs, 0, 5, targets, fixed_snr,
                      np.random.default_rng(seed), noise_rms=noise_rms)
    args = (capture.samples, voice.samples, capture.receiver, voice.band)
    return capture, analyze_recording(*args), analyze_recording(*args, filtered=True)


def physical_recording_trial(voice, distance, noise_rms, *, seed=941):
    paths = [() if distance is None else (AcousticPath(distance),)]
    emission = trim(voice.samples, voice.fs, voice.floor, preprocessed=True)
    profile = voice.noise_profile or white_spectrum(voice.fs)
    shot = capture_channel(emission, paths, 5., noise_rms, profile, np.random.default_rng(seed))
    args = (shot.samples, emission, [0.], shot.pre, shot.max_lag, profile, noise_rms)
    truth = Capture(shot.samples[0], Receiver(voice.fs, 0., shot.max_lag, shot.pre),
                    () if distance is None else (distance,), shot.snr_db[0])
    return truth, detect_batch(*args, whiten=False)[0], detect_batch(*args, whiten=True)[0]


def walk_trial(game, path, voice):
    for index, point in enumerate(path):
        tx, ty = cell_center(point)
        if index % 9 == 0:
            prepared = game.begin(voice)
            if prepared:
                settings, job = prepared
                game.publish(job(), settings)
        for _ in range(90):
            if game.status != "playing":
                return
            x, y = game.position
            dx, dy = tx-x, ty-y
            remaining = hypot(dx, dy)
            if remaining < 1e-8:
                break
            game.tick(min(.035, remaining/SPEED), (dx/remaining, dy/remaining))
        else:
            raise RuntimeError(f"Reference controller blocked at {point}.")


def run_voice_experiments(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sounds = {name: load_wav(ASSETS / file, f"WAV • {name}") for name, file in SAMPLES.items()}
    audio, mazes, maps, gameplay = [], [], [], []
    distances = (None, None, .25, .72, 1.35, 2.45, 3.72, 4.8)
    for name, recording in sounds.items():
        conditions = [(1., noise, sigma) for noise, sigma in NOISE_RMS.items()]
        conditions += [(.12, "Extreme", NOISE_RMS["Extreme"])]
        for gain, noise, sigma in conditions:
            voice = recording if gain == 1 else waveform(
                recording.raw*gain, recording.fs, recording.origin)
            scores = [AudioMetrics(), AudioMetrics()]
            psrs = [[], []]
            for seed in range(941, 946):
                for distance in distances:
                    capture, raw, filtered = recording_trial(voice, distance, sigma, seed=seed)
                    for i, analysis in enumerate((raw, filtered)):
                        scores[i].add(capture, analysis)
                        if analysis.psr_db is not None:
                            psrs[i].append(analysis.psr_db)
            for i, (method, score) in enumerate(zip(("Raw", "Band-pass"), scores)):
                audio.append({
                    "sound": name, "noise": noise, "noise_rms": sigma, "filter": method,
                    "source_gain": gain,
                    "source_rms": voice.rms, "duration_ms": voice.duration*1000,
                    "bandwidth_hz": voice.bandwidth,
                    "mean_psr_db": float(np.mean(psrs[i])) if psrs[i] else None,
                    **score.summary(),
                })
    for name in IMAGES:
        image = harris(sample_image(name))
        maze = generate(image)
        ablated = generate(image, use_corners=False)
        mazes.append({"image": name, **maze.metrics,
                      "wall_cells_changed_without_corners": int((maze.walls != ablated.walls).sum()),
                      "path_without_corners": ablated.metrics["shortest_path"]})
        path = shortest_route(maze)
        for sound, voice in sounds.items():
            for noise in ("Low", "Medium", "High"):
                scan, truth = voice_sweep(Environment(maze.walls), maze.size,
                                          cell_center(path[min(6, len(path)-1)]), 0.6,
                                          VOICE_MODES["360°"], voice, NOISE_RMS[noise], 941)
                raw, filtered = scan.variants[False, False], scan.variants[True, False]
                observed = raw.observed | filtered.observed
                endpoints = (raw.occupied > 0) | (filtered.occupied > 0)
                evaluation = observed | bracketed_slots(endpoints, 2)
                for (band, image_dsp), evidence in scan.variants.items():
                    maps.append({"image": name, "sound": sound, "noise": noise,
                                 "bandpass": band, "image_dsp": image_dsp,
                                 "valid_beams": scan.hits(band), "beams": len(truth),
                                 **image_metrics(maze.walls, evidence.labels, observed,
                                                 scan.elapsed_ms, evaluation_region=evaluation)})
        for difficulty, settings in DIFFICULTIES.items():
            route_maze = generate(image, settings.size)
            game = VoiceGame(route_maze, difficulty, demo=True, offline=True)
            game.options.freeze_monsters = True
            walk_trial(game, shortest_route(route_maze), sounds["Tongue click"])
            gameplay.append({
                "image": name, "difficulty": difficulty, "result": game.status,
                "assisted": game.assisted, "elapsed_sim_s": game.elapsed, "emissions": game.scans,
                "accepted_scans": game.successful, "failed_scans": game.failed,
                "valid_beams": game.beams_accepted, "wall_collisions": game.collisions,
                "contacts": game.monster_hits, "coverage": game.fusion.observed.mean(),
            })
    for name, rows in (("audio", audio), ("maze", mazes), ("mapping", maps),
                       ("gameplay", gameplay)):
        write_csv(output / f"{name}.csv", rows)
    summary = {
        "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
        "source": "bundled licensed real recordings", "distance_tolerance_m": .12,
        "audio_cases_per_condition": len(distances)*5, "audio_rows": len(audio),
        "map_rows": len(maps), "assisted_sessions": len(gameplay),
        "assisted_completion_rate": sum(x["result"] == "victory" for x in gameplay)/len(gameplay),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

"""Randomized within-listener headphone trials with anonymous local results."""

import csv
from datetime import datetime
from uuid import uuid4

import numpy as np
from scipy.stats import binomtest

from .config import SPEED_OF_SOUND
from .dsp.auralize import time_expand
from .dsp.binaural import stereo
from .dsp.channel import phase_delay
from .dsp.template import trim
from .resources import user_data
from .voice import ASSETS, FS, load_wav

HEADINGS = ("Front", "Front-right", "Right", "Back-right", "Back",
            "Back-left", "Left", "Front-left")
METHODS = ("Panning", "ITD + shadow", "ITD + shadow + rear cue")


def plan(rng):
    compass = rng.choice(8, 4, replace=False)
    ranges = rng.permutation([1, 1, 4, 4])
    rows = [(i, int(heading), int(distance), method, scale)
            for method in METHODS for scale in (1, 12)
            for i, (heading, distance) in enumerate(zip(compass, ranges))]
    rng.shuffle(rows)
    return rows


def make_trial(template, direction, distance, method, scale):
    delay = 2*distance/SPEED_OF_SOUND*FS
    tx = template.samples
    # Fixed pulse energy and independent range cue; no angle/distance text
    # is presented until after the session.
    echo = phase_delay(tx, delay, len(tx)+round(delay)+64)
    echo *= .21/(1+distance**.5)/max(.01, np.max(abs(tx)))
    expanded = time_expand(echo, scale)
    return np.tanh(stereo(expanded, FS, direction*np.pi/4,
                          shadow=method != METHODS[0], rear=method == METHODS[2]))


def append_trial(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    first = not path.exists() or not path.stat().st_size
    with path.open("a", encoding="utf-8", newline="") as output:
        csv_file = csv.DictWriter(output, list(row))
        if first:
            csv_file.writeheader()
        csv_file.writerow(row)


def summarize(rows):
    output = []
    for method in METHODS:
        for factor in (1, 12):
            group = [r for r in rows if r["method"] == method and int(r["factor"]) == factor]
            if not group:
                continue
            directions = sum(int(r["direction"]) == int(r["answer_direction"]) for r in group)
            distances = sum(int(r["distance_m"]) == int(r["answer_distance_m"]) for r in group)
            output.append({"method": method, "factor": factor, "n": len(group),
                           "listeners": len({r["session"] for r in group}),
                           "direction_accuracy": directions/len(group),
                           "distance_accuracy": distances/len(group),
                           "direction_p": binomtest(directions, len(group), .125,
                                                    alternative="greater").pvalue,
                           "distance_p": binomtest(distances, len(group), .5,
                                                   alternative="greater").pvalue})
    for factor in (1, 12):
        selected = [r for r in rows if int(r["factor"]) == factor]
        baseline = {(r["session"], r["matched_trial"]): r for r in selected if r["method"] == METHODS[0]}
        comparison = {(r["session"], r["matched_trial"]): r for r in selected if r["method"] == METHODS[-1]}
        for actual, answer in (("direction", "answer_direction"), ("distance_m", "answer_distance_m")):
            outcomes = [(int(baseline[k][actual]) == int(baseline[k][answer]),
                         int(comparison[k][actual]) == int(comparison[k][answer]))
                        for k in baseline.keys() & comparison.keys()]
            wins = outcomes.count((False, True))
            losses = outcomes.count((True, False))
            for item in output:
                if item["method"] == METHODS[-1] and item["factor"] == factor:
                    item[f"mcnemar_{actual}_p"] = (binomtest(wins, wins+losses, .5).pvalue
                                                  if wins+losses else None)
                    item[f"mcnemar_{actual}_pairs"] = len(outcomes)
    return output


def run():
    import pygame as pg
    from .ui_draw import BG, CYAN, MUTED, text

    pg.mixer.pre_init(FS, -16, 2, 512, allowedchanges=0)
    pg.init()
    if pg.mixer.get_init() != (FS, -16, 2):
        raise RuntimeError("A 48 kHz stereo output is required.")
    screen = pg.display.set_mode((870, 560))
    pg.display.set_caption("EchoBat listening test")
    clock = pg.time.Clock()
    source = load_wav(ASSETS/"audio/click.wav")
    template = trim(source.samples, source.fs, source.floor, preprocessed=True)
    session = uuid4().hex[:12]
    trials = plan(np.random.default_rng())
    index, direction, played, running = 0, None, False, True
    out = user_data()/"listening"/f"{session}.csv"
    audio = None
    try:
        while running:
            for event in pg.event.get():
                if event.type == pg.QUIT or event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE:
                    running = False
                if event.type != pg.KEYDOWN or index >= len(trials):
                    continue
                trial, heading, metres, method, scale = trials[index]
                if event.key == pg.K_SPACE:
                    if audio is None:
                        waveform = make_trial(template, heading, metres, method, scale)
                        audio = pg.sndarray.make_sound(np.ascontiguousarray(waveform*32767, dtype=np.int16))
                    audio.stop()
                    audio.play()
                    played = True
                elif played and pg.K_1 <= event.key <= pg.K_8:
                    direction = event.key-pg.K_1
                elif played and direction is not None and event.key in (pg.K_n, pg.K_f):
                    guess = 1 if event.key == pg.K_n else 4
                    append_trial(out, {"session": session, "timestamp": datetime.now().isoformat(),
                                       "trial": index+1, "matched_trial": trial, "method": method,
                                       "factor": scale, "direction": heading, "distance_m": metres,
                                       "answer_direction": direction, "answer_distance_m": guess})
                    index, direction, played, audio = index+1, None, False, None
            screen.fill(BG)
            text(screen, "Headphone listening test", 40, 34, 38, bold=True)
            if index < len(trials):
                text(screen, f"Trial {index+1}/{len(trials)}   ·   Space plays or repeats the echo",
                     42, 104, 21, CYAN)
                for i, label in enumerate(HEADINGS):
                    x, y = 44+380*(i//4), 172+46*(i%4)
                    text(screen, f"{i+1}   {label}", x, y, 20, CYAN if i == direction else MUTED)
                text(screen, "After choosing a direction, press N for near or F for far.",
                     42, 413, 20)
            else:
                text(screen, "All 24 answers saved. Press Esc to exit.", 42, 104, 22, CYAN)
            pg.display.flip()
            clock.tick(45)
    finally:
        pg.quit()

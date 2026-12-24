"""Exercise the assets, scored range, and binaural path without external devices."""

import numpy as np

from .acoustics import Environment
from .dsp.auralize import render
from .game import cell_center
from .imaging import load_rgb
from .resources import ASSETS
from .vision.harris import harris
from .vision.maze_photo import picture_maze
from .voice import load_wav
from .voice_sonar import VOICE_MODES, voice_sweep


def run():
    picture = load_rgb(ASSETS/"images/observatory.png")
    maze = picture_maze(harris(picture), 17)
    voice = load_wav(ASSETS/"audio/clap.wav")
    sonar, truth = voice_sweep(Environment(maze),
                               maze.size, cell_center(maze.start), 0., VOICE_MODES["Directional"],
                               voice, .0012, 821)
    assert maze.metrics["connectivity"] == 1.
    assert sonar.hits(True) and any(v.distance is not None for v in truth)
    echo = render(sonar.filtered, sonar.aim, 8)
    assert echo.shape[1] == 2 and np.isfinite(echo).all() and np.max(abs(echo)) > 0

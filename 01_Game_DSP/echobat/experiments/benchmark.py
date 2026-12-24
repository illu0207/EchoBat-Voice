"""Wall-clock timing by acoustic stage, with no claims about hardware latency."""

from time import perf_counter

import numpy as np

from ..acoustics import Environment
from ..dsp.auralize import render
from ..dsp.channel import capture
from ..dsp.detect import detect_batch
from ..dsp.noise import white_spectrum
from ..game import cell_center
from ..imaging import sample_image
from ..mapping import rasterize
from ..vision.harris import harris
from ..vision.maze_photo import picture_maze
from .detection import sources


def run(cfg, rng):
    _, _, template = list(sources())[1]
    maze = picture_maze(harris(sample_image("Observatory")), 21)
    environment = Environment(maze)
    position = cell_center(maze.start)
    angles = np.linspace(0, 2*np.pi, 30, endpoint=False)
    profile = white_spectrum(template.fs)
    rows = []
    for i in range(12 if cfg.quick else 32):
        t0 = perf_counter()
        paths = [environment.paths(position, a, 3.) for a in angles]
        scan = capture(template, paths, 3., .004, profile, rng)
        t1 = perf_counter()
        readings = detect_batch(scan.samples, template, angles, scan.pre, scan.max_lag, profile, .004)
        # The normal flight keeps both analyses so Demo can replay either one.
        detect_batch(scan.samples, template, angles, scan.pre, scan.max_lag, profile, .004,
                     whiten=False)
        t2 = perf_counter()
        rasterize(maze.size, position, readings)
        t3 = perf_counter()
        render(readings, 0.)
        t4 = perf_counter()
        times = (t1-t0, t2-t1, t3-t2, t4-t3, t3-t0, t4-t0)
        rows.extend({"iteration": i, "stage": name, "ms": elapsed*1000}
                    for name, elapsed in zip(("Channel", "Detection x2", "Map", "Auralization",
                                              "Scan total", "Compute incl. sound"), times))
    return {"latency": rows}

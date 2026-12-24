"""Time a reproducible 30-beam scan and the audio rendering stages."""

import numpy as np

from .experiments.benchmark import run
from .experiments.runner import Config
from .resources import ROOT


if __name__ == "__main__":
    rows = run(Config(ROOT, True), np.random.default_rng(20261205))["latency"]
    for stage in dict.fromkeys(r["stage"] for r in rows):
        msec = [r["ms"] for r in rows if r["stage"] == stage]
        print(f"{stage:21s} median {np.median(msec):6.1f} ms   p95 {np.percentile(msec,95):6.1f} ms")

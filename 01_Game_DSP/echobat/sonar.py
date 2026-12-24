"""Application pipeline connecting simulator waveforms to a reconstructed map."""

from dataclasses import dataclass

import numpy as np

from .audio import Analysis, Chirp, analyze, make_chirp
from .config import SonarMode
from .mapping import Stages, rebuild


@dataclass
class Scan:
    raw: list[Analysis]
    filtered: list[Analysis]
    stages: Stages
    selected: str
    preferred: int

    @property
    def hits(self):
        return sum(item.first is not None for item in self.beams)

    @property
    def beams(self):
        return self.raw if self.selected == "Raw" else self.filtered


def sweep(environment, size, position, aim, mode: SonarMode, snr, rng,
          *, chirp=Chirp(), kernel=3, morphology="Closing"):
    offsets = (np.arange(0, 360, mode.step) if mode.arc == 360 else
               np.linspace(-mode.arc/2, mode.arc/2, round(mode.arc/mode.step)+1))
    pulse = make_chirp(chirp)
    raw, filtered = [], []
    for angle in aim + np.deg2rad(offsets):
        capture = environment.capture(position, float(angle), mode.reach, pulse,
                                      chirp.fs, snr, rng)
        band = (chirp.low, chirp.high)
        plain = analyze(capture.samples, pulse, capture.receiver, band)
        enhanced = analyze(capture.samples, pulse, capture.receiver, band, filtered=True)
        raw.append(plain)
        filtered.append(enhanced)
    stages = rebuild(size, position, raw, filtered, kernel, morphology)
    chosen = "Combined" if mode.enhanced else "Raw"
    beams = filtered if mode.enhanced else raw
    center = len(beams)//2 if mode.arc < 360 else 0
    preferred = min(range(len(beams)), key=lambda i: (beams[i].first is None, abs(i-center)))
    return Scan(raw, filtered, stages, chosen, preferred)

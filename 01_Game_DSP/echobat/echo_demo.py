"""Controlled overlap experiment. Truth is used only for synthesis and display."""
from dataclasses import dataclass

import numpy as np

from .config import SPEED_OF_SOUND
from .dsp.calibrated import Inverse, invert
from .dsp.channel import phase_delay
from .dsp.noise import colored, white_spectrum
from .dsp.onset import locate_direct
from .dsp.echo_peaks import Diagnostics, analyze
from .dsp.template import trim
from .dsp import echo_joint
from . import echo_spectral


@dataclass(frozen=True)
class EchoTrial:
    received: np.ndarray
    origin: int
    truth: tuple
    inverse: Inverse
    echoes: tuple
    onset_ms: float | None

    fs: int
    diagnostics: Diagnostics
    previous: Diagnostics | None = None

    @property
    def metres_per_sample(self):
        return SPEED_OF_SOUND / (2*self.fs)


def simulate(source, count, spacing, rms, *, joint=False, spectral=False):
    """Mix delayed copies of the actual sound, retaining the same noise draw."""
    fs = source.fs
    pulse = trim(source.samples, fs, source.floor, preprocessed=True).samples
    if len(pulse) < 3 or not np.any(pulse):
        return None
    step = SPEED_OF_SOUND/(2*fs)
    pre = round(.006*fs)
    stop = round(3./step)
    profile = source.noise_profile or white_spectrum(fs)
    size = 2*pre + stop + len(pulse)
    received = colored(np.random.default_rng(334), size, fs, rms, profile)[0]
    received[pre:pre+len(pulse)] += pulse
    truth = tuple(.8 + i*spacing for i in range(count))
    for distance, gain in zip(truth, (.23, .44, .16)):
        received[pre:] += gain*phase_delay(pulse, distance/step, size-pre)
    # The transmitter clock is known in this virtual experiment. No echo
    # distances, amplitudes or number of arrivals enter either estimator.
    inverse = invert(received, pulse, pre, stop, fs, profile, rms)
    args = received, pulse, pre, round(.0005*fs), stop, fs, rms
    if spectral:
        previous = echo_joint.analyze(*args)
        diagnostics = echo_spectral.verify(previous, received, pulse, pre, rms)
    else:
        original = analyze(*args)
        diagnostics = echo_joint.analyze(*args) if joint else original
        previous = original if joint else None
    onset = locate_direct(source.raw, fs)
    return EchoTrial(received, pre, truth, inverse, diagnostics.accepted,
                     None if onset is None else 1000*onset.onset/fs, fs, diagnostics,
                     previous)


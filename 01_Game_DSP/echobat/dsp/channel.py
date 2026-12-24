"""Fractional-delay virtual image-source returns with frequency-dependent walls."""

from dataclasses import dataclass

import numpy as np
from scipy import fft

from ..config import SPEED_OF_SOUND
from .noise import colored

DIRECT_GAIN = .39
MIN_DISTANCE = .09
# Initial simulated direct-component mismatch. Measured dataset residuals
# are reported separately and can supersede this fallback.
DIRECT_RESIDUAL_DB = 30.


@dataclass(frozen=True)
class Path:
    distance: float
    reflectivity: float = .85
    pole: float = .05


@dataclass(frozen=True)
class CaptureBatch:
    samples: np.ndarray
    pre: int
    max_lag: int
    snr_db: tuple


def wall_transfer(frequency, fs, reflectivity, pole):
    return reflectivity*(1-pole)/(1-pole*np.exp(-2j*np.pi*frequency/fs))


def phase_delay(samples, delay, output_count=None):
    """Zero-pad before phase rotation so the delayed tail is not wrapped."""
    x = np.asarray(samples, dtype=float)
    nout = output_count or len(x)+max(0, int(np.ceil(delay)))
    count = fft.next_fast_len(len(x)+nout+8)
    spectrum = fft.rfft(x, count)
    spectrum *= np.exp(-2j*np.pi*fft.rfftfreq(count)*delay)
    return fft.irfft(spectrum, count)[:nout]


def capture(template, paths, reach, noise_rms, profile, rng, *,
            direct_gain=DIRECT_GAIN, residual_db=DIRECT_RESIDUAL_DB):
    fs = template.fs
    pre = template.guard + 35
    max_lag = round(2*reach*fs/SPEED_OF_SOUND)
    n = fft.next_fast_len(len(template.samples)+max_lag+2*pre+10)
    f = fft.rfftfreq(n, 1/fs)
    unit_phase = -2j*np.pi*f
    tx = fft.rfft(template.samples, n)
    responses = np.zeros((len(paths), len(f)), dtype=complex)
    for i, group in enumerate(paths):
        for path in group:
            tau = 2*path.distance/SPEED_OF_SOUND
            gain = wall_transfer(f, fs, path.reflectivity, path.pole)
            responses[i] += gain*np.exp(unit_phase*tau)/(2*max(MIN_DISTANCE, path.distance))
    shifted = tx*np.exp(unit_phase*pre/fs)
    clean = fft.irfft(responses*shifted, n=n, axis=1)
    # A displaced low-level tail models uncancelled direct feedthrough.
    leakage = direct_gain*10**(-residual_db/20) * np.exp(unit_phase*.00016)
    feed = fft.irfft((direct_gain+leakage)*shifted, n=n)
    noise = colored(rng, n, fs, noise_rms, profile, beams=len(paths))
    truth_snr = []
    for group, ideal, disturbance in zip(paths, clean, noise):
        if not group or noise_rms == 0:
            truth_snr.append(None)
            continue
        a = pre+round(2*group[0].distance*fs/SPEED_OF_SOUND)
        b = a+len(template.samples)
        ratio = np.mean(ideal[a:b]**2)/max(np.mean(disturbance[a:b]**2), 1e-30)
        truth_snr.append(float(10*np.log10(max(ratio, 1e-30))))
    return CaptureBatch(clean+feed+noise, pre, max_lag, tuple(truth_snr))

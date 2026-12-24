"""Welch floor spectra and reproducible, variance-preserving colored noise."""

from dataclasses import dataclass

import numpy as np
from scipy import fft, signal

PSD_REGULARIZER = .001
PSD_SECONDS = 5.


@dataclass(frozen=True)
class NoiseSpectrum:
    frequency: np.ndarray
    shape: np.ndarray

    def at(self, frequency):
        profile = np.interp(frequency, self.frequency, self.shape)
        return profile/max(np.mean(profile), np.finfo(float).tiny)


def welch(samples, fs):
    x = np.asarray(samples).ravel()
    if len(x) < 32:
        return white_spectrum(fs)
    n = min(1024, len(x))
    f, p = signal.welch(x, fs, nperseg=n, noverlap=n//2, nfft=1024)
    if not p.mean():
        return white_spectrum(fs)
    # ±1/12 octave yields a 1/6 octave averaging window.
    a, b = 2**(-1/12), 2**(1/12)
    left = np.searchsorted(f, f*a, side="left")
    right = np.searchsorted(f, f*b, side="right")
    sums = np.r_[0., np.cumsum(p)]
    smoothed = (sums[right]-sums[left])/(right-left)
    smoothed = np.maximum(smoothed, PSD_REGULARIZER*p.mean())
    return NoiseSpectrum(f, smoothed/smoothed.mean())


def white_spectrum(fs):
    return NoiseSpectrum(np.array([0., fs/2]), np.ones(2))


def blend(previous, update, seconds):
    mix = -np.expm1(-seconds/PSD_SECONDS)
    return NoiseSpectrum(previous.frequency, (1-mix)*previous.shape+mix*update.at(previous.frequency))


def colored(rng, count, fs, rms, profile, *, beams=1):
    if rms == 0:
        return np.zeros((beams, count))
    x = rng.normal(size=(beams, count))
    spectrum = fft.rfft(x, axis=-1)
    spectrum *= np.sqrt(profile.at(fft.rfftfreq(count, 1/fs)))
    x = fft.irfft(spectrum, n=count, axis=-1)
    # Keep exact digital RMS across conditions and retain independent phases.
    return x*(rms/np.sqrt(np.mean(x*x, axis=1, keepdims=True)))

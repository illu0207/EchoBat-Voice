"""Distance, equal-power panning and optional wall occlusion filtering."""

from math import sin, sqrt

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .voice import ASSETS, FS


def footsteps(*, single=False):
    fs, data = wavfile.read(ASSETS / "steps.wav")
    if fs != FS or data.ndim != 1:
        raise ValueError("Expected the bundled 48 kHz mono footstep recording.")
    sound = data.astype(float) / 32768
    if not single:
        return sound
    # Reuse a short energetic excerpt in flight to leave time for listening.
    block = FS//100
    rms = (sound[:len(sound)//block*block]**2).reshape(-1, block).mean(axis=1)
    lengths = 26
    onset = int(np.argmax(np.convolve(rms, np.ones(lengths), mode="valid")))*block
    clip = sound[onset:onset+lengths*block].copy()
    clip *= signal.windows.tukey(len(clip), alpha=.08)
    return clip


def spatialize(samples, distance, angle, occluded, *, pan=True, lowpass=True):
    waveform = np.asarray(samples, dtype=float)
    if occluded and lowpass:
        sos = signal.butter(2, 625, "lowpass", fs=FS, output="sos")
        waveform = signal.sosfilt(sos, waveform)
    attenuation = .53 / (1 + .68*max(0., distance)**1.45)
    if occluded:
        attenuation *= .45
    balance = sin(angle) if pan else 0.
    stereo = waveform[:, None] * attenuation * np.array(
        [sqrt(.5*(1-balance)), sqrt(.5*(1+balance))])
    return np.clip(stereo, -.60, .60)

"""Accessible auditory navigation cues for the optional blind flight."""

from math import atan2, cos, pi, sin

import numpy as np
from scipy import signal

from .acoustics import first_wall
from .dsp.binaural import stereo
from .monsters import center, path_from_position

BLIND_SIZE = {"Easy": 11, "Normal": 13, "Hard": 17}
FS = 48000


def exit_cue(walls, position, exit_cell, aim):
    path = path_from_position(walls, position, exit_cell)
    if len(path) < 2:
        return None
    x, y = center(path[1])
    heading = atan2(y-position[1], x-position[0])-aim
    t = np.arange(round(FS*.29))/FS
    bell = (.59*np.sin(2*pi*780*t)+.30*np.sin(2*pi*1232*t))*np.exp(-16*t)
    return stereo(bell*.15/(1+.16*len(path)), FS, heading)


def wall_cue(walls, position, aim, rng):
    angles = aim+np.arange(12)*pi/6
    hit = [(first_wall(walls, position, a, .60), a) for a in angles]
    distance, angle = min(((d, a) for d, a in hit if d is not None), default=(None, 0.))
    if distance is None:
        return None
    proximity = np.clip(1-distance/.6, 0., 1.)
    x = rng.normal(size=round(.18*FS))
    f = np.sqrt(np.maximum(.008, np.fft.rfftfreq(len(x), 1/FS)/1000))
    x = np.fft.irfft(np.fft.rfft(x)/f, len(x))
    b, a = signal.butter(1, 240+520*proximity, fs=FS)
    x = signal.lfilter(b, a, x)
    x *= signal.windows.hann(len(x))*.055*proximity/max(1e-8, np.std(x))
    return stereo(x, FS, angle-aim)


def bump(angle):
    t = np.arange(round(.15*FS))/FS
    return stereo(.23*np.sin(2*pi*95*t)*np.exp(-30*t), FS, angle)

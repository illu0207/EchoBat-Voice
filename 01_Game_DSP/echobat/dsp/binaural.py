"""Interaural timing, head-shadow filtering, and a rear spectral cue."""

from functools import lru_cache
from math import asin, cos, pi, sin

import numpy as np
from scipy import signal

from ..config import SPEED_OF_SOUND

HEAD_RADIUS = .0875
MIN_SHADOW = .1


def itd(angle):
    folded = asin(sin(angle))
    return HEAD_RADIUS/SPEED_OF_SOUND*(folded+sin(folded))


@lru_cache(maxsize=512)
def ear_filter(fs, degrees):
    theta = np.deg2rad(degrees)
    alpha = (1+MIN_SHADOW/2)+(1-MIN_SHADOW/2)*cos(min(pi, theta*180/150))
    omega = SPEED_OF_SOUND/HEAD_RADIUS
    return signal.bilinear([alpha/(2*omega), 1.], [1/(2*omega), 1.], fs=fs)


def stereo(samples, fs, angle, *, shadow=True, rear=True):
    x = np.asarray(samples, dtype=float)
    azimuth = (angle+pi) % (2*pi)-pi
    delay = itd(azimuth)*fs
    times = np.arange(len(x))
    if rear and abs(azimuth) > pi/2:
        b, a = signal.butter(1, min(.48*fs, 4000.), fs=fs)
        x = signal.lfilter(b, a, x)
    if not shadow:
        pan = sin(azimuth)
        return x[:, None]*np.sqrt(.5*np.array([1-pan, 1+pan]))
    channels = []
    for axis, offset in ((-pi/2, max(0., delay)), (pi/2, max(0., -delay))):
        delta = abs((azimuth-axis+pi) % (2*pi)-pi)
        b, a = ear_filter(fs, round(np.rad2deg(delta)))
        shaded = signal.lfilter(b, a, x)
        # Linear fractional delay is sufficient for submillisecond ITD in
        # the already stretched audio and avoids cyclic edge artifacts.
        channels.append(np.interp(times-offset, times, shaded, left=0., right=0.))
    return np.column_stack(channels)/np.sqrt(2)

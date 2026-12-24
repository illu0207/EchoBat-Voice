"""Time expansion of physical echo buffers with TVG and binaural mixdown."""

import numpy as np
from scipy import signal

from .binaural import stereo


def time_expand(samples, factor):
    if factor < 1 or int(factor) != factor:
        raise ValueError("Use a positive integer time expansion factor.")
    return signal.resample_poly(samples, int(factor), 1, axis=-1)


def render(readings, aim, factor=12, *, head_shadow=True, rear=True):
    if not readings:
        return np.empty((0, 2))
    fs = readings[0].receiver.fs
    active = []
    for item in readings:
        meta = item.receiver
        received = item.direct_removed if item.direct_removed is not None else item.received
        # Keep the sweep response and the pulse tail. Delay zero remains anchored.
        start = meta.pre_samples
        span = received[start:start+meta.max_lag+len(item.transmit)]
        t = np.arange(len(span))/fs
        tvg = np.sqrt(np.maximum(t, .0005)/(2/343))
        active.append(span*tvg)
    length = max(map(len, active))
    expanded = time_expand(np.asarray([np.pad(x, (0, length-len(x))) for x in active]), factor)
    mix = np.zeros((expanded.shape[1], 2))
    for item, samples in zip(readings, expanded):
        mix += stereo(samples, fs, item.receiver.angle-aim, shadow=head_shadow, rear=rear)
    return np.tanh(.82*mix/np.sqrt(len(readings)))

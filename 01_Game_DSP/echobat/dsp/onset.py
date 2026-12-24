"""Audio-only direct-path onset and local peak estimation.

The input needs a short noise-only lead-in. A strong later reflection does
not set the gate. All times below are in seconds, relative to the input rate.
"""
from dataclasses import dataclass

import numpy as np
from scipy import fft, ndimage, signal


@dataclass(frozen=True)
class DirectArrival:
    index: int
    onset: int
    confidence: float


def _local_floor(level, history, guard):
    """Robust amplitude reference, omitting the current transient."""
    # Padding repeats the first estimate only until real history is available.
    padded = np.pad(level, ((history+guard-1, 0), (0, 0)), mode="edge")
    prev = np.lib.stride_tricks.sliding_window_view(padded, history, axis=0)[:len(level)]
    median = np.median(prev, axis=2)
    spread = 1.4826*np.median(abs(prev-median[:, :, None]), axis=2)
    return np.maximum(median+spread, 1e-10)


def _split(x, start, stop, minimum):
    """Gaussian variance change point within a single candidate transition."""
    energy = np.r_[0., np.cumsum(x[start:stop]**2)]
    n = len(energy)-1
    split = np.arange(minimum, n-minimum+1)
    if not split.size:
        return None
    before = energy[split]/split
    after = (energy[-1]-energy[split])/(n-split)
    # Fit only increases, so the trailing edge cannot be chosen as onset.
    cost = split*np.log(before+1e-18)+(n-split)*np.log(after+1e-18)
    cost[after <= before] = np.inf
    best = np.argmin(cost)
    if not np.isfinite(cost[best]):
        return None
    return int(start+split[best])


def locate_direct(signal_1d, fs):
    """Find the first broadband arrival or return None when evidence is weak.

    Requires mono samples at >=8 kHz with roughly 1 ms of pre-roll. The
    confidence is a bounded strength score, not a probability of correctness.
    No source, panel, path-length, or reflection annotations are used.
    """
    x = np.asarray(signal_1d, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or not np.isfinite(fs) or fs < 8000:
        raise ValueError("Expected finite mono samples and a sample rate >= 8000 Hz.")
    hop = max(1, round(fs*.000125))
    width = max(12, round(fs*.00075))
    if len(x) < 2*width:
        return None
    x = x-x[0]
    peak = np.max(abs(x))
    if not peak:
        return None
    x /= peak  # Numerical scaling only.
    sos = signal.butter(2, 180., "highpass", fs=fs, output="sos")
    y = signal.sosfilt(sos, x)
    frames = np.lib.stride_tricks.sliding_window_view(y, width)[::hop]
    nfft = fft.next_fast_len(2*width)
    spectrum = abs(fft.rfft(frames*np.hanning(width), nfft, axis=1))
    hz = fft.rfftfreq(nfft, d=1/fs)
    top = min(.46*fs, 14000.)
    edges = (min(450., top*.08), top*.20, top*.48, top)
    bands = np.column_stack([
        np.sqrt(np.mean(spectrum[:, (hz >= lo) & (hz < hi)]**2, axis=1))
        for lo, hi in zip(edges, edges[1:])
    ])
    guard = max(1, int(np.ceil(width/hop)))
    history = max(6, round(.004*fs/hop))
    floor = _local_floor(bands, history, guard)
    # Positive spectral flux relative to a disjoint preceding frame.
    # Compute flux inside each band so that an unrelated steady hum cannot
    # mask a sharp, quiet high-frequency attack.
    flux_bands = []
    for lo, hi in zip(edges, edges[1:]):
        part = spectrum[:, (hz >= lo) & (hz < hi)]
        increase = np.maximum(part[guard:]-part[:-guard], 0.)
        flux_bands.append(np.linalg.norm(increase, axis=1)/np.maximum(
            np.linalg.norm(part[guard:], axis=1), 1e-10))
    flux = np.median(flux_bands, axis=0)
    support = np.partition(bands/floor, 1, axis=1)[:, 1]
    candidates = guard+np.flatnonzero((support[guard:] >= 2.5) & (flux >= .5))
    # The first few samples of deconvolved recordings can be artificially
    # quiet. Check a candidate against the neighbouring frame as well as
    # the leading floor. This rejects slow gain ramps without requiring
    # the first arrival to be a fraction of a later (often stronger) one.
    delta = np.diff(y, prepend=y[0])
    for frame in candidates:
        centre = frame*hop+width//2
        start = max(0, centre-width)
        stop = min(len(x), centre+width)
        # First try full energy. If low-frequency interference dominates,
        # estimate a change in the slope instead.
        for series in (y, delta):
            onset = _split(series, start, stop, max(2, hop))
            if onset is None:
                continue
            prior = series[max(0, onset-history*hop):onset]
            if len(prior) < width//2:
                continue
            sigma = 1.4826*np.median(abs(prior-np.median(prior)))
            sigma = max(sigma, np.sqrt(np.mean(prior[-width:]**2)), 1e-10)
            end = min(len(x), onset+round(.0006*fs))
            ratio = float(np.max(abs(series[onset:end]))/sigma)
            if ratio < 5.5:
                continue
            attack = series[onset:end]
            after = series[end:end+width]
            if after.size >= hop:
                local = 1.4826*np.median(abs(after-np.median(after)))
                # A transient can be impulsive, or the start of sustained
                # high energy. Compare against both hypotheses.
                sustained = np.sqrt(np.mean(attack**2)) / sigma
                if np.max(abs(attack)) < 5.5*local and sustained < 5.5:
                    continue
            # Remove the slow trend for slope-only detections, preserving
            # zero-phase alignment of the selected original-waveform peak.
            if series is delta:
                window = max(3, round(.00025*fs) | 1)
                segment = x[onset:end]-ndimage.uniform_filter1d(x, window)[onset:end]
            else:
                segment = x[onset:end]-np.median(x[max(0, onset-width):onset])
            # Centre on the first resolved lobe of the attack. A louder
            # oscillation later in the same packet can move the maximum
            # by several periods, especially for an off-axis source.
            magnitude = abs(segment)
            primary = int(np.argmax(magnitude))
            half = max(magnitude[primary] / 2, 5.5*sigma)
            lobes = signal.find_peaks(np.r_[0., magnitude, 0.], height=half)[0]-1
            index = int(onset + (lobes[0] if len(lobes) else primary))
            strength = (1.-1./support[frame])*(1.-1./ratio)*flux[frame-guard]
            return DirectArrival(index, onset, float(np.clip(strength, 0., 1.)))
    return None


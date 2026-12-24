"""Energy-based segmentation and one set of physical features per emission."""

from dataclasses import dataclass

import numpy as np
from scipy import fft, ndimage, signal

ENERGY_FRACTION = .90
ONSET_DB = 10.
MAX_SECONDS = .150


@dataclass(frozen=True)
class Template:
    samples: np.ndarray
    fs: int
    start: int
    stop: int
    onset: int
    energy_fraction: float
    bandwidth: float
    rms_frequency: float
    centroid: float
    sidelobe: float
    sidelobe_lag: int

    @property
    def energy(self):
        return float(np.sum(self.samples**2))

    @property
    def seconds(self):
        return len(self.samples)/self.fs

    @property
    def guard(self):
        # A tone has no useful narrow delay mainlobe. Bound its guard by
        # available reference support, while exposing ambiguity separately.
        return min(max(2, int(np.ceil(self.fs/max(1., self.bandwidth)))),
                   max(2, len(self.samples)//3))


def trim(samples, fs, floor, *, preprocessed=False):
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or len(x) < 3 or floor < 0 or not np.isfinite(x).all():
        raise ValueError("A finite mono template and nonnegative noise floor are required.")
    if not preprocessed:
        x = x-x.mean()
        sos = signal.butter(2, 65, "highpass", fs=fs, output="sos")
        if len(x) > 16:
            x = signal.sosfiltfilt(sos, x)
    smooth = ndimage.uniform_filter1d(x*x, max(1, round(.001*fs)),
                                      mode="constant")
    gate = max(floor**2*10**(ONSET_DB/10), .01*float(smooth.max()))
    active = np.flatnonzero(smooth > gate)
    onset = int(active[0]) if active.size else int(np.argmax(smooth))
    # Remove the expected noise energy per sample before integrating. Confine
    # noise gating to the envelope so real low-energy zero crossings remain.
    support = smooth > 2*floor**2
    excess = np.where(support, np.maximum(x*x-floor**2, 0), 0)
    window = round(MAX_SECONDS*fs)
    energy = np.r_[0., np.cumsum(excess)]
    if len(excess) > window and energy[min(len(x), onset+window)]-energy[onset] < (
            ENERGY_FRACTION*energy[-1]):
        strongest = int(np.argmax(energy[window:]-energy[:-window]))
        eligible = active[active >= strongest]
        onset = int(eligible[0]) if eligible.size else strongest
    cumulative = np.cumsum(excess[onset:])
    end = (onset+int(np.searchsorted(cumulative, ENERGY_FRACTION*cumulative[-1]))+1
           if cumulative[-1] else min(len(x), onset+1))
    start = max(0, onset-round(.002*fs))
    stop = min(len(x), max(start+3, end+round(.003*fs)), start+window)
    if stop-start < 3:
        start = max(0, stop-3)
    pulse = x[start:stop]*signal.windows.tukey(stop-start, alpha=.2)
    n = fft.next_fast_len(max(1024, 2*len(pulse)))
    frequency = fft.rfftfreq(n, 1/fs)
    power = abs(fft.rfft(pulse, n))**2
    total = max(power.sum(), np.finfo(float).tiny)
    q05, q95 = np.interp([.05, .95], np.cumsum(power)/total, frequency)
    bandwidth = float(q95-q05)
    rms_frequency = float(np.sqrt(np.sum(frequency**2*power)/total))
    centroid = float(np.sum(frequency*power)/total)
    acf = signal.correlate(pulse, pulse, method="fft")[len(pulse)-1:]
    acf /= max(acf[0], np.finfo(float).tiny)
    # Find the first ACF zero crossing and count positive secondary peaks.
    zero = np.flatnonzero(acf <= 0)
    main = max(1, int(zero[0])) if zero.size else len(acf)-1
    peaks, _ = signal.find_peaks(acf)
    peaks = peaks[peaks > main]
    side = int(peaks[np.argmax(acf[peaks])]) if peaks.size else 0
    fraction = float(excess[start:stop].sum()/max(excess.sum(), np.finfo(float).tiny))
    return Template(pulse, fs, start, stop, onset, fraction, bandwidth, rms_frequency,
                    centroid, max(0., float(acf[side])) if side else 0., side)

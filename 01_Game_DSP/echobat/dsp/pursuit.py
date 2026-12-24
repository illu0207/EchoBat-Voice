"""Noise-weighted orthogonal matching pursuit for a calibrated direct path.

All times are in samples relative to the calibrated reference origin. Only
complete echoes are searched. A signed gain multiplies the reference waveform.
"""

from dataclasses import dataclass
from math import ceil, floor

import numpy as np
from scipy import fft, signal
from scipy.special import ndtri


@dataclass(frozen=True)
class Echo:
    lag: float
    gain: float
    confidence: float


_OVERSAMPLE = 8
_FALSE_ALARM = .01  # two-sided family-wise bound under Gaussian noise


def _noise_shape(received, origin, end, fs, frequency):
    """Welch estimate from noise-only guards, shrunk towards white for short guards."""
    guards = (received[:origin], received[end:])
    quiet = max(guards, key=len)
    if len(quiet) < 32:
        return np.ones_like(frequency)
    block = min(256, max(32, len(quiet) // 3))
    bins, psd = signal.welch(quiet, fs, nperseg=block, noverlap=block // 2)
    if psd.mean() <= 0:
        return np.ones_like(frequency)
    shape = np.interp(frequency, bins, psd)
    amount = len(quiet) / (len(quiet) + block)
    return (1 - amount) + amount * shape / shape.mean()


def _upsample(spectrum, length):
    """Real inverse FFT interpolated by spectral zero padding."""
    if length % 2 == 0:
        spectrum[-1] *= .5
    return fft.irfft(spectrum, length * _OVERSAMPLE) * _OVERSAMPLE


def _at(table, offset):
    """Cubic interpolation of an oversampled periodic correlation."""
    s = np.asarray(offset) * _OVERSAMPLE
    i = np.floor(s).astype(int)
    t = s - i
    a, b, c, d = table[i-1], table[i], table[i+1], table[i+2]
    return b + .5*t*(c-a + t*(2*a-5*b+4*c-d + t*(-a+3*b-3*c+d)))


def _fit(lags, cross, kernel, start, stop):
    """Refit all amplitudes and delays jointly, keeping direct time zero fixed."""
    def solve():
        gram = _at(kernel, lags[:, None] - lags)
        if np.linalg.cond(gram) > 1.e4:
            return None, None
        inv = np.linalg.inv(gram)
        return inv @ _at(cross, lags), inv

    # Refine each atom against a residual with its own contribution restored.
    # Subpixel refinement prevents a strong off-grid atom leaving a second hit.
    step = 1 / _OVERSAMPLE
    for _ in range(3):
        gains, inv = solve()
        if gains is None:
            return None, None
        grid = lags[1:, None] + np.array([-step, 0., step])
        distances = grid[:, :, None] - lags
        other = _at(kernel, distances)
        idx = np.arange(len(grid))
        other[idx, :, idx+1] = 0
        a, b, c = (_at(cross, grid) - other @ gains).T
        curvature = 2*b - a - c
        delta = np.divide(.5*(c-a), curvature, out=np.zeros_like(b), where=b*curvature > 0)
        lags[1:] = np.clip(lags[1:] + step*np.clip(delta, -1, 1), start, stop)
        if np.max(np.abs(delta)) < .001:
            break
    return solve()


def separate(received, reference, origin, start, stop, fs, noise_rms, *, max_echoes=5,
             include_ambiguous=False):
    """Resolve delayed copies, omitting the direct path and ambiguous returns.

    include_ambiguous is for diagnostic fitting only. Its results need separate
    ambiguity scoring before use. The flight detector keeps its rejection rule.
    start and stop are inclusive integer lag bounds. Confidence is a bounded
    margin above the adaptive detection threshold, not a calibrated probability.
    """
    y = np.asarray(received, dtype=float)
    x = np.asarray(reference, dtype=float)
    if (x.ndim != 1 or y.ndim != 1 or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.isfinite([origin, start, stop, fs, noise_rms]).all()
            or origin != int(origin) or origin < 0 or fs <= 0 or noise_rms < 0):
        raise ValueError("Finite mono signals, integer origin and valid noise level required.")
    origin = int(origin)
    start = max(1, ceil(start))
    stop = min(floor(stop), len(y)-origin-len(x))
    if stop < start or max_echoes < 1 or not len(x) or not np.any(x) or not np.any(y):
        return ()

    n = fft.next_fast_len(len(y)+len(x))
    frequency = fft.rfftfreq(n, 1/fs)
    ref = fft.rfft(x, n)
    power = abs(ref)**2
    raw = fft.irfft(power, n)[:len(x)]
    # Nearly periodic templates yield multiple equally plausible delays.
    side, _ = signal.find_peaks(abs(raw))
    if not include_ambiguous and len(side) and abs(raw[side]).max() > .85 * raw[0]:
        return ()

    shape = _noise_shape(y, origin, origin+stop+len(x), fs, frequency)
    # Regularize the inverse spectrum in low-energy bins. The extra power
    # term prevents narrow resonances from dominating the matching score.
    weights = 1/(shape + power/(2*power.mean()))
    matched = ref.conj() * weights
    kernel = _upsample(power*weights, n)
    energy = kernel[0]
    kernel /= energy
    cross = _upsample(fft.rfft(y[origin:], n)*matched, n) / energy
    variance = fft.irfft(abs(matched)**2 * shape, n)[0]
    sigma = noise_rms * np.sqrt(max(0., variance)) / energy
    # Correct for all searched delays and for both reflection polarities.
    critical = -ndtri(_FALSE_ALARM / (2 * (stop-start+1) * _OVERSAMPLE))
    sigma = max(sigma, 32 * np.finfo(float).eps * np.max(abs(cross)))
    decay = np.flatnonzero(abs(kernel[:len(x)*_OVERSAMPLE]) < .25)
    guard = max(1., decay[0]/_OVERSAMPLE) if len(decay) else 1.
    candidates = np.arange(start, stop+1)
    lags = np.zeros(1)
    gains = np.array([cross[0]])
    inverse = np.ones((1, 1))
    residual = cross[candidates*_OVERSAMPLE] - gains[0]*kernel[candidates*_OVERSAMPLE]
    for _ in range(min(max_echoes, len(candidates))):
        allowed = np.min(abs(candidates[:, None]-lags), axis=1) >= guard
        if not allowed.any():
            break
        # Estimate correlated clutter in gain units from off-peak residuals.
        background = residual[allowed]
        if len(background) >= 32:
            mad = np.median(abs(background-np.median(background))) / .67449
        else:
            mad = 0.
        threshold = critical*max(sigma, mad)
        # Coarse integer search followed by an oversampled local search.
        best = candidates[np.argmax(np.where(allowed, abs(residual), -np.inf))]
        if abs(residual[best-start]) < .5*threshold:
            break
        trial = np.arange(max(start, best-1)*_OVERSAMPLE,
                          min(stop, best+1)*_OVERSAMPLE+1)/_OVERSAMPLE
        trial = trial[np.min(abs(trial[:, None]-lags), axis=1) >= guard]
        values = _at(cross, trial)-_at(kernel, trial[:, None]-lags) @ gains
        chosen = trial[np.argmax(abs(values))]
        proposed = np.append(lags, chosen)
        fit, cov = _fit(proposed, cross, kernel, start, stop)
        if (fit is None or abs(fit[-1]) < threshold*np.sqrt(cov[-1, -1])
                or np.min(np.diff(np.sort(proposed))) < guard):
            break
        lags, gains, inverse = proposed, fit, cov
        residual = cross[candidates*_OVERSAMPLE] - _at(kernel, candidates[:, None]-lags) @ gains

    if len(lags) == 1:
        return ()
    # Final significance uses every jointly fitted coefficient. Reject residual
    # copies below -40 dB relative to the strongest reflection.
    uncertainty = np.sqrt(np.diag(inverse)[1:])
    floor_gain = .01 * max(abs(gains[1:]))
    hits = []
    for lag, gain, stderr in zip(lags[1:], gains[1:], uncertainty):
        gate = max(threshold*stderr, floor_gain)
        if abs(gain) >= gate and abs(gain) > 0:
            quality = 1 - .5*gate/abs(gain)
            hits.append(Echo(float(lag), float(gain), float(quality)))
    return tuple(sorted(hits, key=lambda hit: hit.lag))


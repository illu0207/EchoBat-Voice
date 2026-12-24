"""Wiener-weighted orthogonal matching pursuit for a known transmit clock.

In this mode direct leakage is at a known origin and has the same reference
waveform as the emitted pulse. A measured room response does not satisfy these
assumptions. Nothing here uses a wall location, material, or simulated truth.
"""
import numpy as np
from scipy import fft
from scipy.special import ndtri

from ..audio import Analysis, Detection, PeakDecision, Receiver
from ..config import SPEED_OF_SOUND
from .pursuit import _OVERSAMPLE, _at, _fit, _upsample


def _pursue(cross, kernel, start, stop, sigma, guard):
    """Fit nuisance taps and echoes jointly, then retain only resolved echoes."""
    grid = np.arange(stop + 1)
    trace = cross[grid * _OVERSAMPLE]
    critical = -ndtri(.001 / (2 * len(grid) * _OVERSAMPLE))
    sigma = max(sigma, np.sqrt(np.finfo(float).eps) * np.max(abs(trace)))
    lags = np.array([0.])
    gains = trace[:1]
    covariance = np.ones((1, 1))
    minimum = 0.
    for _ in range(7):
        # Fit echoes in descending order of evidence. The pulse and its entire
        # sidelobe pattern disappear together when subtracting the fitted atom.
        residual = trace - _at(kernel, grid[:, None] - lags) @ gains
        allowed = np.min(abs(grid[:, None] - lags), axis=1) >= guard
        if not allowed.any():
            break
        off = residual[allowed]
        mad = np.median(abs(off - np.median(off))) / .67449 if len(off) >= 32 else 0.
        minimum = critical * max(sigma, mad)
        best = int(np.argmax(np.where(allowed, abs(residual), -np.inf)))
        if abs(residual[best]) <= .5 * minimum:
            break
        trial = np.arange(max(1, best-1)*_OVERSAMPLE,
                          min(stop, best+1)*_OVERSAMPLE+1) / _OVERSAMPLE
        trial = trial[np.min(abs(trial[:, None] - lags), axis=1) >= guard]
        values = _at(cross, trial) - _at(kernel, trial[:, None] - lags) @ gains
        proposed = np.append(lags, trial[np.argmax(abs(values))])
        fit, cov = _fit(proposed, cross, kernel, 1, stop)
        if (fit is None or abs(fit[-1]) < minimum * np.sqrt(cov[-1, -1])
                or np.min(np.diff(np.sort(proposed))) < guard):
            break
        lags, gains, covariance = proposed, fit, cov
    # The direct component is not necessarily the strongest. Only its *time*
    # is fixed. Fits inside the hardware settling interval are nuisance paths.
    floor = max(minimum, .01 * np.max(abs(gains[1:]), initial=0.))
    hits = []
    for idx in np.argsort(lags):
        if lags[idx] < start:
            continue
        gate = floor * np.sqrt(covariance[idx, idx])
        value = abs(gains[idx])
        if value > gate:
            hits.append((float(lags[idx]), float(value), float(1 - .5 * gate / value)))
    return hits, floor


def _packets(atoms, resolution):
    """Combine nearby fitted taps of one dispersive wall into a single peak."""
    if not atoms:
        return ()
    packets = [[atoms[0]]]
    for atom in atoms[1:]:
        if atom[0] - packets[-1][-1][0] >= resolution:
            packets.append([])
        packets[-1].append(atom)
    return [max(group, key=lambda item: item[1]) for group in packets]


def clocked_batch(raw, template, angles, pre, max_lag, calibration, *,
                  trace_peaks, profile, noise_rms):
    """Use the same regularized inverse for deconvolution and dictionary fitting."""
    source = np.asarray(calibration.samples, float)
    raw = np.asarray(raw, float)
    fs = template.fs
    start = max(1, calibration.settling)
    stop = min(max_lag, raw.shape[1] - pre - len(source))
    if stop < 0 or pre < 0 or not np.any(source):
        raise ValueError("The complete direct reference must fit inside the capture.")
    n = fft.next_fast_len(raw.shape[1] + len(source))
    tx = fft.rfft(source, n)
    power = abs(tx)**2
    noise = profile.at(fft.rfftfreq(n, 1/fs))
    # Wiener inverse plus finite-reference regularization for spectral nulls.
    ridge = raw.shape[1] * noise_rms**2 * noise + power.max() / len(source)
    weights = 1 / (power + ridge)
    inverse = tx.conj() * weights
    kernel = _upsample(power * weights, n)
    norm = kernel[0]
    kernel /= norm
    variance = fft.irfft(abs(inverse)**2 * noise, n)[0]
    sigma = noise_rms * np.sqrt(max(0., variance)) / norm
    decay = np.flatnonzero(abs(kernel[:len(source)*_OVERSAMPLE]) < .25)
    guard = max(1., decay[0]/_OVERSAMPLE) if len(decay) else 1.
    lags = np.arange(stop + 1)
    rows = []
    for received, angle in zip(raw, angles):
        cross = _upsample(fft.rfft(received[pre:], n) * inverse, n) / norm
        trace = cross[lags * _OVERSAMPLE]
        ambiguous = template.sidelobe > .5
        if stop >= start and not ambiguous:
            resolved, floor = _pursue(cross, kernel, start, stop, sigma, guard)
        else:
            resolved, floor = [], sigma
        hits = tuple(Detection(t, t/fs, SPEED_OF_SOUND*t/(2*fs), value, confidence)
                     for t, value, confidence in _packets(resolved, template.guard))
        peaks = np.array([round(hit.lag) for hit in hits], dtype=int)
        score = np.zeros_like(trace)
        score[peaks] = [hit.peak for hit in hits]
        decision = (PeakDecision(score, peaks, int(peaks[0]) if len(peaks) else None)
                    if trace_peaks else None)
        reason = ("Periodic sidelobe ambiguity" if ambiguous else
                  "Clocked Wiener + sparse fit" if hits else "No resolved return")
        rows.append(Analysis(Receiver(fs, float(angle), max_lag, pre), template.samples,
                             received, trace, abs(trace), lags, hits, True, 0.,
                             reason=reason, cfar=np.full_like(trace, floor), decision=decision))
    return rows


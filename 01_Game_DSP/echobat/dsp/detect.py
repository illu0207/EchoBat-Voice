"""Analytic whitened matched filtering, CA-CFAR and fractional timing."""

from time import perf_counter

import numpy as np
from scipy import fft, signal

from ..audio import Analysis, Detection, PeakDecision, Receiver
from ..config import SPEED_OF_SOUND
from .calibrated import DirectCalibration, calibrated_batch
from .noise import PSD_REGULARIZER

TRAINING = 64
BEAM_PFA = .001
DIRECT_SEARCH = 2
MIN_DELAY_S = .00050  # Bat clearance and direct-cancellation guard.
OVERSAMPLE = 8
PRECURSOR_POWER_RATIO = 10**(-6/10)
PRECURSOR_WINDOW_S = .00125


def threshold_scale(look, guard, pfa=BEAM_PFA, training=TRAINING):
    cell_pfa = pfa/max(1., look/guard)
    return training*np.expm1(-np.log(cell_pfa)/training)


def cfar_profile(power, guard, training=TRAINING):
    """Average of two disjoint windows, excluding test cell and guard."""
    half = training//2
    pad = guard+half
    padded = np.pad(power, ((0, 0), (pad, pad)), mode="edge")
    acc = np.pad(np.cumsum(padded, axis=-1), ((0, 0), (1, 0)))
    i = np.arange(power.shape[1])+pad
    ends = (acc[:, i-guard] - acc[:, i-guard-half] +
            acc[:, i+guard+half+1] - acc[:, i+guard+1])
    return ends/training


def remove_direct(raw, pulse, pre):
    offsets = np.arange(-DIRECT_SEARCH, DIRECT_SEARCH+1)
    starts = pre+offsets
    if starts[0] < 0:
        raise ValueError("The receiver needs a direct-path guard.")
    reference_energy = max(float(np.sum(pulse**2)), 1e-20)
    projection = np.stack([np.sum(raw[:, p:p+len(pulse)]*pulse, axis=-1)
                           for p in starts], axis=1)
    positions = np.argmax(np.abs(projection), axis=1)
    clean = raw.copy()
    beams = np.arange(len(raw))
    columns = starts[positions, None]+np.arange(len(pulse))
    clean[beams[:, None], columns] -= (projection[beams, positions, None] *
                                       (pulse/reference_energy))
    return clean


def _direct_basis(pulse, pre, first, length):
    """Short multipath before the search region is transmit leakage.

    Fit only the first half of the dead time. Keep a guard between the
    nuisance subspace and the closest accepted return. An orthonormal
    basis is shared by all beams and avoids a normal-equation inversion.
    """
    before = min(pre, DIRECT_SEARCH)
    after = min(first // 2, length - pre - len(pulse))
    offset = pre - before
    support = len(pulse) + before + after
    taps = before + after + 1
    shifts = np.lib.stride_tricks.sliding_window_view(
        np.pad(pulse, taps - 1), taps)
    q, _ = np.linalg.qr(shifts)
    return slice(offset, offset + support), q


def _project_out(samples, basis):
    residual = samples.copy()
    support, q = basis
    y = residual[:, support]
    y -= (y @ q) @ q.T
    return residual


def _fitted_echo(cleaned, pulse, lags, basis):
    """Fit shifted replicas in the same space as the direct-cancelled data."""
    n = fft.next_fast_len(cleaned.shape[1] + len(pulse))
    phase = -2j * np.pi * fft.rfftfreq(n)
    echo = fft.irfft(fft.rfft(pulse, n) * np.exp(lags[:, None] * phase),
                     n, axis=1)[:, :cleaned.shape[1]]
    if basis is not None:
        echo = _project_out(echo, basis)
    norm = np.maximum(np.sum(echo * echo, axis=1), 1e-30)
    return echo * (np.sum(cleaned * echo, axis=1) / norm)[:, None]


def statistic(raw, template, profile, noise_rms, *, whiten=True):
    """Return the analytic matched filter and inverse spectrum weights."""
    count = fft.next_fast_len(raw.shape[1]+len(template.samples)-1)
    f = fft.rfftfreq(count, 1/template.fs)
    noise_shape = profile.at(f)
    weight = (1/(noise_shape+PSD_REGULARIZER) if whiten else
              np.ones_like(noise_shape))
    # Treat DC and (for even FFTs) the Nyquist bin as nonanalytic.
    ref = fft.rfft(template.samples, count)
    ref[0] = 0
    if count % 2 == 0:
        ref[-1] = 0
    product = fft.rfft(raw, count, axis=1)*np.conj(ref)*weight
    variance = 4*max(noise_rms, 1e-10)**2/count*np.sum(abs(ref)**2*weight**2*noise_shape)
    normalizer = np.sqrt(max(variance, 1e-30))
    real = fft.irfft(product, count, axis=1)
    imaginary = fft.irfft(-1j*product, count, axis=1)
    return (real+1j*imaginary)/normalizer, weight


def parabola(y, p):
    left, center, right = y[p-1:p+2]
    difference = left-2*center+right
    return float(np.clip(.5*(left-right)/difference, -.5, .5)) if difference < 0 else 0.


REFINEMENT_FIR = signal.firwin(20*OVERSAMPLE+1, 1/OVERSAMPLE, window=("kaiser", 8.6))


def refine(real, p):
    """Interpolate a small neighborhood before fitting the peak parabola."""
    radius = 16
    if p < radius or p+radius >= len(real):
        return parabola(real, p)
    local = signal.resample_poly(real[p-radius:p+radius+1], OVERSAMPLE, 1,
                                 window=REFINEMENT_FIR)
    center = radius*OVERSAMPLE
    best = center-OVERSAMPLE//2+np.argmax(
        local[center-OVERSAMPLE//2:center+OVERSAMPLE//2+1])
    return (best-center+parabola(local, best))/OVERSAMPLE


def range_crlb(rms_frequency, energy_over_n0):
    return SPEED_OF_SOUND/(4*np.pi*max(rms_frequency, 1.)*
                           np.sqrt(2*np.maximum(energy_over_n0, 1e-20)))


def detect_batch(raw, template, angles, pre, max_lag, profile, noise_rms, *,
                 whiten=True, pfa=BEAM_PFA, cancel_direct=True, trace_peaks=False, recover_precursor=True,
                 direct_calibration: DirectCalibration | None = None):
    started = perf_counter()
    if whiten and direct_calibration is not None:
        rows = calibrated_batch(raw, template, angles, pre, max_lag, direct_calibration, trace_peaks=trace_peaks, profile=profile, noise_rms=noise_rms)
        elapsed = (perf_counter()-started)*1000/max(len(rows), 1)
        for row in rows:
            row.processing_ms = elapsed
        return rows
    raw = np.asarray(raw, dtype=float)
    pulse, fs = template.samples, template.fs
    first = max(1, round(MIN_DELAY_S*fs))
    basis = None
    if cancel_direct and template.sidelobe <= .5 and template.energy > 0:
        basis = _direct_basis(pulse, pre, first, raw.shape[1])
        cleaned = _project_out(raw, basis)
    else:
        cleaned = remove_direct(raw, pulse, pre) if cancel_direct else raw.copy()
    z, weight = statistic(cleaned, template, profile, noise_rms, whiten=whiten)
    search = slice(pre+first, pre+max_lag+1)
    # The FFT result is indexed by delay from sample 0 of the capture.
    alpha = threshold_scale(max(1, max_lag-first+1), template.guard, pfa)
    stop = pre+max_lag+template.guard+TRAINING//2+1
    power = abs(z[:, :stop])**2
    # At high SNR the known waveform itself can mask the training cells.
    # Estimate that contribution from its analytic autocorrelation and use
    # the residual for the 64-cell background estimate. The CUT is measured
    # independently from the background and the unmodified score is retained.
    if basis is None:
        probe = np.zeros((1, raw.shape[1]))
        probe[0, :len(pulse)] = pulse
        autocorr = statistic(probe, template, profile, noise_rms, whiten=whiten)[0][0]
    training_values = z[:, :stop].copy()
    testing = power.copy()
    leakage_guard = np.zeros_like(testing)
    dominant_lags = search.start + np.argmax(power[:, search], axis=1)
    # A replica at a rounded delay leaves deterministic side peaks after
    # subtraction. For impulsive templates fit its continuous shift and gain.
    replicas = {}
    if basis is not None:
        strong = np.flatnonzero(power[np.arange(len(raw)), dominant_lags] >= 2*alpha)
        if strong.size:
            delays = np.array([p + refine(z[i].real, p)
                               for i, p in zip(strong, dominant_lags[strong])])
            fitted = _fitted_echo(cleaned[strong], pulse, delays, basis)
            fitted_z, _ = statistic(fitted, template, profile, noise_rms, whiten=whiten)
            replicas = dict(zip(strong, fitted_z[:, :stop]))
    for i, dominant in enumerate(dominant_lags):
        if power[i, dominant] < 2*alpha:
            continue
        if basis is not None:
            contribution = replicas[i]
        else:
            contribution = np.roll(autocorr, dominant)[:stop]*(z[i, dominant]/autocorr[0])
        training_values[i] -= contribution
        # A secondary peak must still exist after subtracting the known
        # sidelobes. Within one mainlobe, use the original amplitude.
        if basis is not None:
            # The simulated wall impulse has positive polarity. Demand
            # coherent evidence for an additional copy, not just a noise
            # fluctuation in the quadrature channel. The main peak keeps
            # the analytic detector, including arrivals with phase shifts.
            testing[i] = np.maximum(training_values[i].real, 0.)**2
        else:
            testing[i] = abs(training_values[i])**2
        left, right = max(0, dominant-template.guard), min(stop, dominant+template.guard+1)
        testing[i, left:right] = power[i, left:right]
        # The residual must be sizeable where the estimated first pulse has
        # large sidelobes. This guard derives its level from that pulse.
        leakage_guard[i] = .12**2*abs(contribution)**2
        leakage_guard[i, left:right] = 0.
    floor = cfar_profile(abs(training_values)**2, template.guard)
    threshold = alpha*np.maximum(floor, 1.) + leakage_guard
    display = slice(max(0, pre-2), pre+max_lag+2)
    lags = np.arange(display.start, display.stop)-pre
    processed = (fft.irfft(fft.rfft(cleaned, z.shape[-1], axis=1)*np.sqrt(weight),
                            z.shape[-1], axis=1)[:, :raw.shape[1]] if whiten else cleaned)
    rows = []
    for row, angle in enumerate(angles):
        envelope = power[row]
        peaks, _ = signal.find_peaks(testing[row])
        peaks = peaks[(peaks >= search.start) & (peaks < search.stop)]
        passed = peaks[testing[row, peaks] > threshold[row, peaks]]
        if recover_precursor and whiten and passed.size and template.sidelobe <= .5:
            # A confirmed return permits a second search for a weak precursor.
            # Only relax a local clutter estimate, never the known noise
            # floor. Keep the full sidelobe and mainlobe guards.
            limit = passed[0]-template.guard
            start = max(search.start, passed[0]-round(PRECURSOR_WINDOW_S*fs))
            earlier = peaks[(peaks >= start) & (peaks < limit)]
            relaxed = (alpha*np.maximum(PRECURSOR_POWER_RATIO*floor[row, earlier], 1.) +
                       leakage_guard[row, earlier])
            recovered = earlier[testing[row, earlier] > relaxed]
            if recovered.size:
                target = slice(start, limit)
                threshold[row, target] = (alpha*np.maximum(PRECURSOR_POWER_RATIO*floor[row, target], 1.) +
                                          leakage_guard[row, target])
                passed = np.r_[recovered, passed]
        selected_lag = None
        if passed.size:
            # Several resolved echoes may be valid. Merge threshold crossings
            # inside one template mainlobe before choosing the earliest one.
            end = np.searchsorted(passed, passed[0]+template.guard, side="right")
            group = passed[:end]
            p = int(group[np.argmax(testing[row, group])])
            selected_lag = p-pre
            real = z[row].real
            width = max(1, min(template.guard//2, round(fs/(3*max(1, template.centroid)))))
            lo, hi = max(search.start, p-width), min(search.stop-1, p+width)
            p = lo+int(np.argmax(real[lo:hi+1]))
            lag = float(p-pre)+refine(real, p)
            output_snr = envelope[p]/max(floor[row, p], 1.)
            confidence = float(np.clip((1-template.sidelobe)*
                               -np.expm1(-(output_snr-alpha)/alpha), 0, 1))
            hit = Detection(lag, lag/fs, SPEED_OF_SOUND*lag/(2*fs),
                            float(np.interp(lag+pre, np.arange(len(envelope)), np.sqrt(envelope))),
                            confidence)
            reason = "Periodic sidelobe ambiguity" if template.sidelobe > .5 else "Accepted"
            candidate = (hit,)
            rejected = tuple(int(i-pre) for i in peaks if i not in group) 
            psr = 20*np.log10(1/max(template.sidelobe, 1e-9))
            snr = float(10*np.log10(max(output_snr, 1e-12)))
        else:
            candidate, snr, psr = (), None, None
            reason = "No reliable return"
            rejected = tuple(int(i-pre) for i in peaks)
        if len(rejected) > 12:
            rejected = tuple(sorted(rejected,
                                    key=lambda i: envelope[i+pre], reverse=True)[:12])
        receiver = Receiver(fs, float(angle), max_lag, pre)
        matched = np.sqrt(envelope[display])
        decision = (PeakDecision(np.sqrt(testing[row, display]), peaks-pre, selected_lag)
                    if trace_peaks else None)
        rows.append(Analysis(receiver, pulse, raw[row], processed[row], matched, lags,
                             candidate, whiten, 0., psr, snr, rejected, reason,
                             np.sqrt(threshold[row, display]), cleaned[row], decision))
    elapsed = (perf_counter()-started)*1000/max(len(rows), 1)
    for row in rows:
        row.processing_ms = elapsed
    return rows

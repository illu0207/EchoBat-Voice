"""Measured-reference Wiener inversion and sparse echo association."""

from dataclasses import dataclass

import numpy as np
from scipy import fft, signal, ndimage, special

from ..audio import Analysis, Detection, PeakDecision, Receiver
from ..config import SPEED_OF_SOUND


@dataclass(frozen=True)
class DirectCalibration:
    samples: np.ndarray
    lead: int
    settling: int
    # Accepted for source compatibility only. No fixed sample advances.
    onset_advance: int | None = None
    high_onset_advance: int | None = None


@dataclass(frozen=True)
class Inverse:
    response: np.ndarray
    threshold: np.ndarray
    band: tuple[float, float]
    resolution: int
    zero: float
    ridge_fraction: float
    upper: np.ndarray
    noise_limit: np.ndarray
    kernel: np.ndarray


def _mad(x):
    return np.median(abs(x - np.median(x))) / 0.67448975 if x.size else 0.0


def _peak(y, i):
    if i == 0 or i + 1 >= len(y):
        return float(i)
    a, b, c = y[i - 1 : i + 2]
    return i + float(np.clip((a - c) / (2 * (a - 2 * b + c)), -0.5, 0.5)) if b > max(a, c) else float(i)


def invert(received, reference, origin, stop, fs, profile, rms):
    """Estimate a signed channel and calibrate delay with the same filter's response."""
    n = fft.next_fast_len(len(received) + len(reference) + stop)
    f = fft.rfftfreq(n, 1 / fs)
    tx = fft.rfft(reference, n)
    power = abs(tx) ** 2
    if power.max() <= 0:
        raise ValueError("Silent direct reference")
    # Per-bin variance of a length-N noise observation, in unnormalised FFT units.
    noise = len(received) * max(0.0, rms) ** 2 * profile.at(f)
    # Relative spectral precision of a finite reference. It limits inversion in spectral holes.
    ridge = noise + power.max() / len(reference)
    smooth = ndimage.gaussian_filter1d(power, max(1, n / len(reference)))
    energy = np.cumsum(smooth)
    lo, hi = np.interp([0.005, 0.995], energy / energy[-1], f)
    guard = max(fs / n, (hi - lo) / 15)
    band = special.expit((f - lo) / guard) * special.expit((hi - f) / guard)
    band[0] = 0
    weight = tx.conj() * band / (power + ridge)
    impulse = fft.irfft(tx * weight, n)
    y = fft.irfft(fft.rfft(received, n) * weight, n) / max(impulse[0], 1e-30)
    width = max(2, round(fs / max(hi - lo, fs / n)))
    width = min(width, max(2, stop // 4))
    left = max(0, origin - width // 2)
    zero = left + np.argmax(abs(y[left : origin + width // 2 + 1]))
    actual = _peak(abs(y), zero)
    lag = np.arange(stop + 1)
    trace = np.interp(lag + actual, np.arange(n), y)
    # Parseval variance propagation and robust off-peak floor. Guard the
    # fitted direct lobe against leakage from its own band-limited response.
    wn = abs(weight) ** 2 * noise
    sd = np.sqrt((2 * wn.sum() - wn[0] - (wn[-1] if n % 2 == 0 else 0))) / n / max(impulse[0], 1e-30)
    sigma = max(sd, _mad(trace[width:]) / np.sqrt(2), np.finfo(float).eps)
    z = special.ndtri(1 - 0.005 / max(stop, 2))
    leakage = abs(trace[0]) * abs(impulse[: stop + 1]) / max(impulse[0], 1e-30)
    radius = min(max(2, 3 * width), max(2, stop // 3))
    # Robust floor on either side of the guard, without the test bin.
    side = ndimage.uniform_filter1d(np.minimum(abs(trace), 3 * sigma), radius, mode="reflect")
    local = np.interp(lag - width - radius // 2, lag, side) + np.interp(
        lag + width + radius // 2, lag, side
    )
    limit = z * np.maximum(sigma, 0.35 * local) + leakage
    high = weight * special.expit((f - (lo + hi) / 2) / guard)
    upper = fft.irfft(fft.rfft(received, n) * high, n)
    return Inverse(
        trace,
        limit,
        (float(lo), float(hi)),
        width,
        float(actual),
        float(np.median(ridge) / power.max()),
        np.interp(lag + actual, np.arange(n), upper),
        z * sd + leakage,
        fft.irfft(tx*weight, n*4)*4/max(impulse[0], 1e-30),
    )


def compact_direct_only(received, pulse, origin, span, noise_rms):
    """Test if a short, unknown direct FIR alone explains the capture.

    This nuisance fit is separate from echo ranging. A truncated measured
    calibration may differ from the actual direct response even without echoes.
    """
    from scipy.linalg import solve_toeplitz

    y = received[origin:]
    span = min(int(span), len(pulse), len(y) - len(pulse) + 1)
    if span < 1:
        return False
    ac = signal.correlate(pulse, pulse, method="fft")[len(pulse) - 1 : len(pulse) - 1 + span]
    rhs = signal.correlate(y, pulse, mode="valid", method="fft")[:span]
    ac[0] += max(noise_rms**2, ac[0] * np.sqrt(np.finfo(float).eps))
    try:
        taps = solve_toeplitz(ac, rhs)
    except np.linalg.LinAlgError:
        return False
    fitted = signal.fftconvolve(pulse, taps)
    residual = y.copy()
    residual[: len(fitted)] -= fitted
    floor = max(noise_rms, np.sqrt(np.finfo(float).eps) * np.std(y))
    # Include the pre-window in the null hypothesis. Otherwise a real
    # but weak direct path can be discarded when the echo is stronger.
    energy = residual @ residual + received[:origin] @ received[:origin]
    return energy <= len(received)*floor**2 * (1 + 6*np.sqrt(2/len(received)))


def _single_arrival(received, pulse, pre, span, noise_rms):
    """A lone transient cannot establish an excess path without a direct wave."""
    if compact_direct_only(received, pulse, 0, pre + span, noise_rms):
        return True
    if span < 2 or len(received) <= len(pulse):
        return False
    # Test a shifted, compact FIR around the dominant correlation as well.
    # This guards against a clock derived from a different calibration take.
    cross = signal.correlate(received, pulse, mode="valid", method="fft")
    center = int(np.argmax(abs(cross)))
    start = center - span//2
    return start > 0 and compact_direct_only(received, pulse, start, span, noise_rms)


def resolved_lag(inv, p, start, component):
    """Peak for undispersed copies, leading half-height crossing for spread returns."""
    peak = _peak(abs(inv.response), p)
    width = inv.resolution
    if component is not None and abs(component.lag - peak) < 0.5 and component.confidence > 0.95:
        return peak
    # Estimate the first sustained rise of a dispersed packet, allowing at
    # most one mainlobe of movement. The analysis window scales with the
    # transmitted bandwidth. A resolved, clean replica retains its peak.
    lo = max(start, p - width)
    packet = inv.response[max(0, lo - width) : p + width + 1]
    rms = np.sqrt(np.maximum(0, ndimage.uniform_filter1d(packet**2, width)))
    k = p - max(0, lo - width)
    rise = rms[k - (p - lo) : k + 1]
    quiet = np.flatnonzero(rise <= rise[-1] / np.sqrt(2))
    return float(lo + quiet[-1] + 1 if quiet.size else lo)


def _coherence(received, reference, origin, stop, fs, profile, noise_rms):
    """Regularised smoothed coherence of residual and direct reference.

    Work on the residual so spectral structure of the direct signal does
    not produce a train of plausible early peaks. The measured reference
    includes the actual direct gain. The final taper softens the arbitrary
    cut through the late reverberant tail.
    """
    n = fft.next_fast_len(len(received) + len(reference))
    residual = received.copy()
    count = min(len(reference), len(residual) - origin)
    residual[origin:origin+count] -= reference[:count]
    taper = min(len(reference), len(received)) // 4
    if taper:
        residual[-taper:] *= np.hanning(2*taper)[taper:]
    tx = fft.rfft(reference, n)
    rx = fft.rfft(residual, n)
    noise = len(residual) * noise_rms**2 * profile.at(fft.rfftfreq(n, 1/fs))
    span = max(1., n/len(reference))
    sx = ndimage.gaussian_filter1d(abs(tx)**2, span)
    sy = ndimage.gaussian_filter1d(abs(rx)**2, span)
    ridge = noise + sx.max()/len(reference)
    w = tx.conj() / np.sqrt((sx+ridge)*(sy+ridge))
    w[0] = 0
    corr = fft.irfft(rx*w, n)[origin:origin+stop+1]
    wn = noise * abs(w)**2
    sigma = np.sqrt(max(0., 2*wn.sum()-wn[0]-(wn[-1] if n%2 == 0 else 0))) / n
    # Independent of any wall label, use the full usable spectrum
    # for a second sign check. Inverse bins below noise are attenuated.
    power = abs(tx)**2
    uncertainty = noise + power.mean()/len(reference)
    inverse = tx.conj() * np.minimum(1., power/uncertainty)/(power+uncertainty)
    broadband = fft.irfft(rx*inverse, n)[origin:origin+stop+1]
    return corr, sigma, broadband


def _packet_evidence(inv, coherence, sigma, broadband, start):
    """The inverse and coherence are correlated. Do not multiply p-values.

    The first trace is susceptible to spectral holes. The second reduces
    the influence of resonances in the received waveform. Require support
    within one resolution cell in both. Use a family-wise guard for the
    receiver noise and a separate robust floor for diffuse reverberation.
    """
    width = inv.resolution
    eps = np.finfo(float).eps
    z = special.ndtri(1 - .005/max(2, len(coherence)-start))
    noise_floor = max(eps, z*sigma, 3*_mad(coherence[start:]))
    support = ndimage.maximum_filter1d(abs(coherence), 2*(width//2)+1)
    gate = inv.threshold.copy()
    # Echo-rich tails are not noise-only training sets. Bound the
    # diffuse penalty when another spectral weighting confirms the lobe.
    polarity = ndimage.maximum_filter1d(broadband, 2*(width//2)+1)
    strong = (support >= noise_floor) & (polarity > 2*_mad(broadband[start:]))
    gate[strong] = np.maximum(inv.noise_limit[strong], gate[strong]*3/z)
    weak = (support < noise_floor/2) | (polarity < _mad(broadband[start:]))
    gate[weak] *= 2
    return gate, strong


def _confirmed_wavefront(inv, coherence, sigma, broadband, start):
    """Find signed arrivals supported by all three spectral weightings.

    In a diffuse room the direct path can be heavily low-pass filtered.
    The largest early excursion may then be a negative lobe. Require a
    same-sign extremum in both auxiliary traces within half a resolution
    cell. A one-sided direct-tail artefact alone cannot pass this check.
    """
    width = inv.resolution
    z = special.ndtri(1 - .005/max(2, len(coherence)-start))
    def signed_max(values):
        size = 2*(width//2)+1
        return np.where(inv.response >= 0,
                        ndimage.maximum_filter1d(values, size),
                        -ndimage.minimum_filter1d(values, size))
    # The two robust scales measure clutter, not calibrated probabilities.
    phase = signed_max(coherence)
    wide = signed_max(broadband)
    phase_floor = max(z*sigma, 3*_mad(coherence[start:]))
    wide_floor = 3*_mad(broadband[start:])
    return (phase > phase_floor) & (wide > wide_floor)


def _dry_reference(received, reference, pulse, origin, fs, profile, rms):
    """Spectrum and regularized inverse after subtracting the direct path."""
    y = received.copy()
    count = min(len(reference),len(y)-origin)
    y[origin:origin+count] -= reference[:count]
    n = fft.next_fast_len(len(y)+len(pulse))
    tail = min(len(pulse)//2, len(y)//4)
    if tail:
        y[-tail:] *= np.hanning(2*tail)[tail:]
    tx = fft.rfft(pulse,n)
    rx = fft.rfft(y,n)
    f = fft.rfftfreq(n, 1/fs)
    noise = len(y)*rms**2*profile.at(f)
    power = abs(tx)**2
    gain = max((y@y-len(y)*rms**2)/max(pulse@pulse,1e-30), np.finfo(float).eps)
    ridge = noise/gain + max(power.max()/len(pulse), np.finfo(float).tiny**.5)
    w = tx.conj()*power/(power+ridge)**2
    w[0] = 0
    return tx, rx, w, noise, n


def _source_arrival(received, reference, pulse, origin, pre, start, stop, fs, profile, rms):
    """Delay evidence independent of the direction-dependent direct spectrum.

    For an off-axis emitter, inversion with a muffled direct response can
    suppress the strongest frequencies of the reflection. Deconvolve the
    residual against the known dry excitation and scale the ridge by the
    measured channel gain. Down-weight unreliable bins twice (Wiener and
    spectral coherence). Compute variance of filtered noise by Parseval.
    """
    _, rx, w, noise, n = _dry_reference(received, reference, pulse, origin, fs, profile, rms)
    trace = fft.irfft(w*rx,n)[pre:pre+stop+1]
    wn = noise * abs(w)**2
    sigma = np.sqrt(max(0., 2*wn.sum()-wn[0]-(wn[-1] if n%2 == 0 else 0)))/n
    # Resolve individual wave packets, preserving either polarity.
    spread = _mad(trace[start:])
    threshold = special.ndtri(1-.005/len(trace))*max(sigma, spread)
    return trace, threshold


@dataclass(frozen=True)
class BroadbandEvidence:
    response: np.ndarray
    threshold: float
    candidates: np.ndarray


def _broadband_evidence(tx, rx, weights, noise, n, pre, start, stop):
    """Find a common wave packet in two portions of the usable spectrum."""
    inverse_psd = np.abs(weights)**2
    source_power = inverse_psd * noise
    n_bins = len(weights)
    # Split where the regularized inverse responds to half its useful energy.
    # A short transition avoids rectangular-filter ringing.
    usable = np.cumsum(np.abs(weights)*np.abs(tx))
    midpoint = int(np.searchsorted(usable, usable[-1]/2))
    transition = max(1, n_bins / 40)
    low = special.expit((midpoint-np.arange(n_bins))/transition)
    windows = np.stack((np.ones(n_bins), low, 1-low))
    traces = fft.irfft(windows*rx*weights, n, axis=1)[:,pre:pre+stop+1]
    variance = windows**2*source_power
    sigma = np.sqrt(np.maximum(0, 2*variance.sum(axis=1)-variance[:,0]
                                  -(variance[:,-1] if n%2 == 0 else 0)))/n
    # Keep the Gaussian receiver floor alongside the robust diffuse floor.
    sample_count = max(1, stop-start+1)
    family = special.ndtri(1-.005/(2*sample_count))
    clutter = np.array([_mad(row[start:]) for row in traces])
    moderate = np.maximum(family*sigma, 3*clutter)
    # Width follows the bandwidth of each filter's point-spread function.
    psf = fft.irfft(windows*np.abs(weights)*np.abs(tx), n, axis=1)
    width = []
    for row in psf:
        crossings = np.flatnonzero(np.abs(row[:max(2,n//8)]) <= abs(row[0])/2)
        width.append(max(2, 2*int(crossings[0])) if len(crossings) else 2)
    envelope = np.abs(traces[0])
    peaks = signal.find_peaks(np.r_[-1.,envelope,-1.], distance=width[0])[0]-1
    peaks = peaks[peaks>=start]
    band_support = []
    for row, radius, gate in zip(traces[1:],width[1:],moderate[1:]):
        band_support.append(ndimage.maximum_filter1d(abs(row), 2*radius+1)>gate)
    supported = band_support[0] & band_support[1]
    confirmed = peaks[(envelope[peaks]>moderate[0]) & supported[peaks]]
    return BroadbandEvidence(traces[0], moderate[0], confirmed)


def _source_evidence(received, reference, pulse, origin, pre, start, stop, fs, profile, rms):
    """Delay evidence independent of the direction-dependent direct spectrum.

    For an off-axis emitter, inversion with a muffled direct response can
    suppress the strongest frequencies of the reflection. Deconvolve the
    residual against the known dry excitation and scale the ridge by the
    measured channel gain. Down-weight unreliable bins twice (Wiener and
    spectral coherence). Compute variance of filtered noise by Parseval.
    """
    tx, rx, w, noise, n = _dry_reference(received, reference, pulse, origin, fs, profile, rms)
    return _broadband_evidence(tx, rx, w, noise, n, pre, start, stop)


def _explained(received, direct, origin, components, noise_rms):
    """Fraction of non-direct energy accounted for by the signed sparse fit.

    Evaluate on the waveform, independently of the Wiener peak score.
    Interpolate fractional-delay replicas before evaluating subtraction.
    """
    if not components:
        return 0.
    y = received[origin:].copy()
    y[:len(direct)] -= direct
    n = fft.next_fast_len(len(y)+len(direct))
    lags = np.array([c.lag for c in components])
    gains = np.array([c.gain for c in components])
    phase = np.exp(-2j*np.pi*lags[:, None]*fft.rfftfreq(n))
    fitted = fft.irfft(fft.rfft(direct, n)*(gains @ phase), n)[:len(y)]
    total = y @ y
    residual = y-fitted
    return float((total - residual @ residual)/max(total, len(y)*noise_rms**2, 1e-30))


def _without_sidelobes(inv, origin, components, width):
    """Subtract predicted interference outside each fitted main lobe."""
    n = len(inv.kernel)
    tau = np.arange(len(inv.response)) + (inv.zero-origin)
    offsets = tau[None, :] - np.asarray([0.] + [c.lag for c in components])[:, None]
    gains = np.asarray([1.] + [c.gain for c in components])[:, None]
    # Oversampled point-spread function is computed with the same Wiener
    # weights as the observation. Keep the fitted main lobes themselves.
    u = offsets*4
    j = np.floor(u).astype(int)
    fac = u-j
    psf = (1-fac)*inv.kernel[j % n] + fac*inv.kernel[(j+1) % n]
    lobes = np.where(abs(offsets) > width, psf*gains, 0.)
    return inv.response - lobes.sum(axis=0)


def calibrated_batch(
    raw, template, angles, pre, max_lag, calibration, *, trace_peaks, profile, noise_rms
):
    if calibration.lead == 0 and len(calibration.samples) == len(template.samples):
        from .clocked import clocked_batch
        return clocked_batch(raw, template, angles, pre, max_lag, calibration,
                             trace_peaks=trace_peaks, profile=profile, noise_rms=noise_rms)
    from .pursuit import separate

    fs = template.fs
    origin = pre - calibration.lead
    ref = np.asarray(calibration.samples, float)
    if origin < 0 or len(ref) < 3 or not np.any(ref):
        raise ValueError("A non-silent reference and a leading direct guard are required.")
    rows = []
    for received, angle in zip(np.asarray(raw, float), angles):
        inv = invert(received, ref, origin, max_lag, fs, profile, noise_rms)
        start = max(2, calibration.settling, inv.resolution)
        trace = inv.response
        score = abs(trace)
        peaks = signal.find_peaks(np.r_[-1, score, -1], distance=inv.resolution)[0] - 1
        peaks = peaks[peaks >= start]
        hits = []
        chosen = None
        reason = "No reliable return"
        if template.sidelobe > 0.5:
            reason = "Periodic sidelobe ambiguity"
        elif _single_arrival(received, template.samples, pre, start, noise_rms):
            reason = "Direct response alone explains capture"
        elif max_lag > start:
            components = separate(received, ref, origin, start, max_lag, fs, noise_rms, max_echoes=8)
            sparse = _explained(received, ref, origin, components, noise_rms) > .5
            if sparse:
                corrected = _without_sidelobes(inv, origin, components, inv.resolution)
                score = np.minimum(score, abs(corrected))
            # OMP supports weak lobes. A strong phase-consistent first arrival
            # can survive waveform colour changes even when sparse fitting fails.
            evidence = _coherence(received, ref, origin, max_lag, fs, profile, noise_rms)
            gate, strong = _packet_evidence(inv, *evidence, start)
            # The direct reference gives a separate measure of the residual
            # from suppressing the source. Downweight its settling tail.
            guard = inv.resolution
            settling = abs(inv.response[2 * guard : start])
            if settling.size:
                gate[: start + guard] = np.maximum(gate[: start + guard], np.median(settling) * 3)
            width = inv.resolution
            corroborated = _confirmed_wavefront(inv, *evidence, start)
            # Weak direct sound makes a single-polarity reference unreliable.
            # Compare powers on their respective supports after known noise.
            diffuse = (np.mean(received**2) - noise_rms**2
                       > np.mean(ref**2) + np.dot(ref, ref)/len(received))
            if not sparse and diffuse:
                # Keep the physical receiver-noise floor when the late
                # reverberation inflates a global background estimate.
                gate[corroborated] = np.minimum(gate[corroborated],
                    np.maximum(inv.noise_limit[corroborated], 2*_mad(inv.response[start:])))
            for p in peaks:
                partner = min(components, key=lambda c: abs(c.lag - p), default=None)
                agrees = partner is not None and abs(partner.lag - p) <= width
                if agrees:
                    # Sparse fit can confirm an isolated weak reflection,
                    # but never let it pass on diffuse noise alone.
                    gate[p] = max(inv.noise_limit[p], gate[p]*0.65)
                if sparse and not agrees:
                    # A discrepancy with a good sparse fit is only
                    # credible if it clears the full interference floor.
                    gate[p] = max(gate[p], inv.threshold[p])
                if score[p] <= gate[p]:
                    continue
                # Suppress negative leading sidelobes in a dispersive cluster.
                # Allow true polarity reversal when supported by the sparse model.
                # A sign flip just ahead of a much stronger lobe is often
                # ringing. Validate the whole local packet before an override.
                neighborhood = score[max(start,p-2*width):p+2*width+1]
                reversed_packet = (not sparse and corroborated[p]
                                   and (diffuse or (agrees and partner.gain < 0))
                                   and score[p] >= np.max(neighborhood))
                if inv.response[p] < 0 and not reversed_packet and (
                    not agrees
                    or partner.gain >= 0
                    or (not sparse and abs(partner.gain) < max(abs(c.gain) for c in components) * 0.6)
                ):
                    continue
                if hits and p - hits[-1].lag < width:
                    continue
                if not (agrees or strong[p] or corroborated[p]) and p < start + max(width, calibration.lead):
                    region = abs(inv.upper[max(start, p - width) : p + width + 1])
                    if region.max() <= 3 * _mad(inv.upper[start:]):
                        continue
                if sparse and agrees:
                    lag = partner.lag
                elif corroborated[p] and inv.response[p] < 0:
                    lag = float(_peak(score, p))
                else:
                    lag = resolved_lag(inv, p, start, partner if agrees else None)
                confidence = float(1 - gate[p] / score[p])
                if not hits:
                    chosen = int(p)
                hits.append(
                    Detection(
                        lag, lag / fs, SPEED_OF_SOUND * lag / (2 * fs), float(score[p]), confidence
                    )
                )
                if len(hits) == 5:
                    break
            inv.threshold[:] = gate
            if hits:
                reason = (
                    "Calibrated dual-band first arrival"
                    if hits[0].lag < start + max(inv.resolution, calibration.lead)
                    else "Adaptive Wiener + sparse fit"
                )

            if diffuse and not sparse:
                independent, limit = _source_arrival(
                    received, ref, template.samples, origin, pre, start, max_lag, fs, profile, noise_rms)
                local = signal.find_peaks(abs(independent), distance=template.guard)[0]
                local = local[local >= start]
                strong_lags = local[abs(independent[local]) > limit]
                # A strong dry-reference onset can rescue a missed or
                # delayed estimate. Do not discard a clearly earlier packet
                # just because a later reflection is more energetic.
                if len(strong_lags) and (not hits or
                        strong_lags[0] <= hits[0].lag + 2*max(width,template.guard)):
                    reason = "Broadband dry-reference arrival"
                    trace = independent
                    peaks = local
                    score = abs(trace)
                    inv.threshold[:] = limit
                    chosen = int(strong_lags[0])
                    hits = []
                    for p in strong_lags[:5]:
                        lag = float(_peak(score, p))
                        hits.append(Detection(lag, lag/fs, SPEED_OF_SOUND*lag/(2*fs),
                                              float(score[p]), float(1-limit/score[p])))

            # Examine an independent dry excitation only when it could
            # resolve an earlier packet. A dense tail or a lone peak in the
            # dry inverse is insufficient evidence to move the estimate.
            radius = max(width, template.guard)
            # This correction targets large timing mistakes. Leave ordinary
            # peak refinement to the primary receiver.
            coarse_gap = max(2*radius, 2*.5*fs/SPEED_OF_SOUND)
            if hits and not sparse and hits[0].lag > start + radius + coarse_gap:
                dry = _source_evidence(received, ref, template.samples, origin, pre,
                                       start, max_lag, fs, profile, noise_rms)
                earlier = dry.candidates[(dry.candidates >= start + radius)
                                         & (dry.candidates < hits[0].lag - coarse_gap)]
                if earlier.size:
                    modeled_later = [c for c in components if c.lag >= hits[0].lag-radius]
                    cleaned = _without_sidelobes(inv, origin, modeled_later, width)
                    confirmation = np.minimum(np.abs(inv.response), np.abs(cleaned))
                    check = ndimage.maximum_filter1d(
                        np.where(corroborated, confirmation, 0.), 2*radius+1)
                    for p in earlier:
                        # Require a separate early feature in the measured
                        # inverse and dry evidence in both frequency bands.
                        if check[p] <= inv.noise_limit[p]:
                            continue
                        # Preserve the initial waveform/threshold diagnostic,
                        # so the UI shows exactly the evidence used.
                        trace = dry.response
                        score = np.abs(trace)
                        peaks = dry.candidates
                        chosen = int(p)
                        inv.threshold[:] = dry.threshold
                        lag = float(_peak(score, p))
                        hit = Detection(lag, lag/fs, SPEED_OF_SOUND*lag/(2*fs),
                                        float(score[p]), float(1-dry.threshold/score[p]))
                        hits = [hit, *hits[:4]]
                        reason = "Earlier return confirmed in both bands"
                        break

        detail = PeakDecision(score, peaks, chosen) if trace_peaks else None
        rows.append(
            Analysis(
                Receiver(fs, float(angle), max_lag, pre),
                template.samples,
                received,
                trace,
                score,
                np.arange(len(score)),
                tuple(hits),
                True,
                0.0,
                reason=reason,
                cfar=inv.threshold,
                decision=detail,
            )
        )
    return rows

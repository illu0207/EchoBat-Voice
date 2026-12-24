"""Transmit and receive arrays, digital filtering, and blind range estimation."""

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy import signal

from .config import SPEED_OF_SOUND


@dataclass(frozen=True)
class Chirp:
    fs: int = 48000
    low: float = 1000
    high: float = 8000
    duration: float = .010
    amplitude: float = .9


@dataclass(frozen=True)
class Receiver:
    fs: int
    angle: float
    max_lag: int
    pre_samples: int


@dataclass(frozen=True)
class Detection:
    lag: float
    delay: float
    distance: float
    peak: float
    confidence: float


@dataclass(frozen=True)
class PeakDecision:
    score: np.ndarray
    peaks: np.ndarray
    selected_lag: int | None


@dataclass
class Analysis:
    receiver: Receiver
    transmit: np.ndarray
    received: np.ndarray
    processed: np.ndarray
    correlation: np.ndarray
    lags: np.ndarray
    detections: tuple[Detection, ...]
    filtered: bool
    processing_ms: float
    psr_db: float | None = None
    estimated_snr: float | None = None
    rejected: tuple = ()
    reason: str = ""
    cfar: np.ndarray | None = None
    direct_removed: np.ndarray | None = None
    decision: PeakDecision | None = None

    @property
    def first(self):
        """Earliest accepted return, or None for an invalid beam."""
        return self.detections[0] if self.detections else None


def make_chirp(spec: Chirp):
    count = round(spec.duration * spec.fs)
    if (not 0 < spec.low < spec.high < spec.fs/2 or count < 32
            or spec.amplitude <= 0):
        raise ValueError("Invalid chirp frequency, duration or amplitude.")
    time = np.arange(count) / spec.fs
    slope = (spec.high - spec.low) / spec.duration
    return (spec.amplitude * np.sin(2*np.pi*(spec.low*time + .5*slope*time**2))
            * signal.windows.hann(count))


@lru_cache(maxsize=16)
def bandpass(fs, low, high):
    return signal.butter(4, (low * .75, min(high * 1.12, .48 * fs)),
                         btype="bandpass", fs=fs, output="sos")


def cross_correlate(received, transmitted, method):
    """Valid, positive-start correlation with the complete transmitted chirp."""
    return signal.correlate(received, transmitted, mode="valid", method=method)


def analyze(received: np.ndarray, transmitted: np.ndarray, receiver: Receiver,
            band: tuple[float, float], *, filtered=False, method="fft",
            max_echoes=1) -> Analysis:
    """Analyze channel samples using only the transmitted pulse and sensor metadata."""
    started = perf_counter()
    fs, pre = receiver.fs, receiver.pre_samples
    reference = np.asarray(transmitted, dtype=np.float64)
    raw = np.asarray(received, dtype=np.float64)
    n = len(reference)
    if (reference.ndim != 1 or raw.ndim != 1 or pre < 1 or receiver.max_lag < 1
            or len(raw) <= n + pre + receiver.max_lag or max_echoes < 1):
        raise ValueError("Receiver buffer or lag window is invalid.")
    sos = bandpass(fs, *band) if filtered else None
    processed = signal.sosfiltfilt(sos, raw) if filtered else raw.copy()
    correlation = cross_correlate(processed, reference, method)
    lags = np.arange(len(correlation)) - pre
    search = (lags > 0) & (lags <= receiver.max_lag)
    energy = np.dot(reference, reference)
    if energy <= np.finfo(float).tiny:
        raise ValueError("Transmitted waveform must have nonzero energy.")
    bandwidth = band[1] - band[0]
    coefficient_floor = max(.155, 3.0 / np.sqrt(2 * n * bandwidth / fs))
    minimum_gap = max(3, round(fs * max(.00065, 4 / bandwidth)))
    residual = processed.copy()
    detections = []
    corr = correlation
    for _ in range(max_echoes):
        scores = corr[search]
        mad = np.median(np.abs(scores - np.median(scores))) * 1.4826
        floor = max(float(mad), float(np.max(np.abs(correlation))) * 1e-5, 1e-11)
        peaks, props = signal.find_peaks(corr, height=5.2 * floor,
                                         prominence=3.0 * floor)
        if not len(peaks):
            break
        cumulative = np.concatenate(([0.0], np.cumsum(residual**2)))
        segment_energy = np.maximum(cumulative[peaks + n] - cumulative[peaks], 1e-25)
        coefficients = corr[peaks] / np.sqrt(energy * segment_energy)
        eligible = search[peaks] & (coefficients >= coefficient_floor)
        for prior in detections:
            eligible &= np.abs(lags[peaks] - prior.lag) >= minimum_gap
        indices = np.flatnonzero(eligible)
        if not len(indices):
            break
        index = indices[np.argmax(props["peak_heights"][indices])]
        peak = int(peaks[index])
        lag = int(lags[peak])
        quality = np.clip((coefficients[index] - coefficient_floor) /
                          (1 - coefficient_floor), 0, 1)
        evidence = np.clip((corr[peak] / floor - 5.2) / 22, 0, 1)
        confidence = float(.25 + .53 * quality + .22 * evidence)
        detections.append(Detection(lag, lag/fs, SPEED_OF_SOUND*lag/(2*fs),
                                    float(correlation[peak]), confidence))
        if len(detections) == max_echoes:
            break
        # Subtract a fitted echo before searching for weaker independent returns.
        pulse = np.zeros_like(raw)
        pulse[peak:peak+n] = reference
        if filtered:
            pulse = signal.sosfiltfilt(sos, pulse)
        gain = np.dot(residual, pulse) / np.dot(pulse, pulse)
        residual -= gain * pulse
        corr = cross_correlate(residual, reference, method)
    detections.sort(key=lambda item: item.lag)
    return Analysis(receiver, reference, raw, processed, correlation, lags,
                    tuple(detections), filtered, (perf_counter() - started) * 1000)


def analyze_recording(received, transmitted, receiver, band, *, filtered=False):
    """Blind single-return estimator for arbitrary recorded waveform templates."""
    started = perf_counter()
    fs, pre = receiver.fs, receiver.pre_samples
    raw = np.asarray(received, dtype=float)
    tx = np.asarray(transmitted, dtype=float)
    bw = max(10.0, band[1]-band[0])
    n = len(tx)
    low = max(55., band[0] - max(55., .12*bw))
    high = min(.48*fs, max(low+120, band[1]+max(55., .16*bw)))
    if low >= high - 50:
        low = high-100
    if filtered:
        sos = bandpass(fs, round(low), round(high))
        processed = signal.sosfiltfilt(sos, raw)
        padded = np.pad(tx, pre)
        reference = signal.sosfiltfilt(sos, padded)[pre:pre+n]
    else:
        processed, reference = raw.copy(), tx
    corr = cross_correlate(processed, reference, "fft")
    lags = np.arange(len(corr)) - pre
    valid = (lags > 0) & (lags <= receiver.max_lag)
    energy = float(np.sum(reference**2))
    peaks, _ = signal.find_peaks(corr, prominence=max(1e-14, float(corr.max())*.025))
    peaks = peaks[valid[peaks]]
    ranked = peaks[np.argsort(corr[peaks])[::-1]]
    detections, rejected = (), tuple(int(lags[i]) for i in ranked[:8])
    psr, snr = None, None
    reason = "No correlation peak"
    if len(ranked) and energy > 1e-14:
        index = int(ranked[0])
        lag = int(lags[index])
        segment = processed[index:index+n]
        coherence = corr[index] / max(1e-15, np.sqrt(energy*np.sum(segment**2)))
        fit = corr[index]/energy * reference
        snr = float(10*np.log10(max(1e-24, np.sum(fit**2)) /
                                max(1e-24, np.sum((segment-fit)**2))))
        core = round(fs*np.clip(.65/bw, .00027, .0018))
        sidelobes = ranked[np.abs(ranked-index) > core]
        rival = max(0., float(corr[sidelobes[0]])) if len(sidelobes) else 0.
        psr = float(20*np.log10(max(1e-15, corr[index])/max(1e-15, rival)))
        minimum_ratio = 1.13 if bw < 440 else 1.10
        minimum_coherence = max(.19, min(.62, 4.3/np.sqrt(max(1, 2*n*bw/fs))))
        # Correlation is amplitude invariant. A separate gain gate rejects noise-only
        # fits; attenuation plus receiver noise still determines reliability.
        estimated_gain = corr[index]/energy
        guard_noise = max(1e-7, float(np.std(raw[:pre])))
        tx_rms = float(np.sqrt(np.mean(tx**2)))
        if (coherence < minimum_coherence or estimated_gain*tx_rms < .16*guard_noise
                or estimated_gain < .022):
            reason = "Weak or noise-only return"
        elif psr < 20*np.log10(minimum_ratio):
            reason = "Ambiguous sidelobe"
        else:
            confidence = float(.30 + .45*np.clip(coherence, 0, 1) +
                               .25*np.clip(psr/12, 0, 1))
            detections = (Detection(lag, lag/fs, SPEED_OF_SOUND*lag/(2*fs),
                                    float(corr[index]), confidence),)
            rejected = tuple(int(lags[i]) for i in ranked[1:9])
            reason = "Accepted"
    return Analysis(receiver, tx, raw, processed, corr, lags, detections, filtered,
                    (perf_counter()-started)*1000, psr, snr, rejected, reason)

"""Independent measured-RIR and image-source engine validation."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import fft, signal
from scipy.io import wavfile

from ..dsp.calibrated import DirectCalibration
from ..dsp.detect import detect_batch, remove_direct
from ..dsp.noise import welch, white_spectrum
from .detection import sources

FS = 48000
C = 343.
RIR_TOLERANCE_M = .05
SHORT_SOUNDS = ("Clap", "Tongue click")
# Fixed across all microphone channels, sounds and rain conditions.
CALIBRATION_LEAD = 16
CALIBRATION_TAIL = 68


def aligned_buffer(template, rir, direct_index, reach=5.):
    before = template.guard+35
    lag = round(2*reach*FS/C)
    # Explicit zero-padding allows direct sample zero at a known reference.
    count = before + len(template.samples) + lag + before + 10
    response = signal.fftconvolve(template.samples, rir)
    begin = int(direct_index)-before
    response = np.pad(response, (max(0, -begin), count))
    begin = max(0, begin)
    return response[begin:begin+count], before, lag


def cepstrum(samples, fs, max_lag):
    sos = signal.butter(2, 300, "highpass", fs=fs, output="sos")
    f = fft.rfft(signal.sosfilt(sos, samples))
    value = abs(fft.irfft(np.log(np.maximum(abs(f)**2, 1e-16))))
    peaks, _ = signal.find_peaks(value[round(.001*fs):max_lag])
    best = (int(peaks[np.argmax(value[peaks+round(.001*fs)])])+round(.001*fs)
            if len(peaks) else None)
    return best, value[:max_lag]


def measure(template, rx, pre, max_lag, profile, rms, whiten=True, *, trace_peaks=False,
            direct_calibration=None):
    return detect_batch(rx[None, :], template, [0.], pre, max_lag,
                        profile, rms, whiten=whiten, trace_peaks=trace_peaks,
                        direct_calibration=direct_calibration)[0]


def first_echo_diagnostic(case, result):
    decision = result.decision
    fs = result.receiver.fs
    time_ms = result.lags*1000/fs
    candidates = np.isin(result.lags, decision.peaks)
    passing = candidates & (decision.score > result.cfar)
    in_window = abs(result.lags*C/(2*fs)-case["truth_m"]) <= RIR_TOLERANCE_M
    nearby = np.flatnonzero(candidates & in_window)
    margin = (float(np.max(20*np.log10(np.maximum(decision.score[nearby], 1e-30)/
                                      result.cfar[nearby]))) if nearby.size else None)
    error = case["error_m"]
    if error is None:
        outcome = "No return"
    elif abs(error) <= RIR_TOLERANCE_M:
        outcome = "Within 5 cm"
    else:
        outcome = "Returned early" if error < 0 else "Returned late"
    if np.any(passing & in_window):
        nearby_status = "Passed threshold"
    else:
        nearby_status = "Below threshold" if nearby.size else "No local peak"
    last = (result.lags >= 0) & (result.lags <= result.receiver.max_lag)
    summary = {**case, "outcome": outcome, "nearby_peak": nearby_status,
               "nearby_peak_margin_db": margin,
               "truth_ms": case["truth_m"]*2000/C,
               "estimate_ms": result.first.delay*1000 if result.first else None,
               "selected_peak_ms": (decision.selected_lag*1000/fs
                                    if decision.selected_lag is not None else None)}
    trace = [(t, score, limit, int(pass_cfar)) for t, score, limit, pass_cfar in
             zip(time_ms[last], decision.score[last], result.cfar[last], passing[last])]
    return summary, trace


def room_real(cfg, rng):
    root = cfg.root/"real_rir"
    manifest = root/"metadata.csv"
    if not manifest.is_file():
        return [], [], [], [], []
    with manifest.open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    path = root/"noise/esc10-rain.wav"
    fs, noise = wavfile.read(path)
    if fs != FS:
        raise ValueError("The environmental recording must be at 48 kHz.")
    profile = welch(noise, FS)
    templates = list(sources())
    rows, curves, fit, diagnostics, traces = [], [], [], [], []
    for index, item in enumerate(records):
        fs, rir = wavfile.read(root/"data"/item["file"])
        if fs != FS:
            raise ValueError("The dEchorate excerpt must be at 48 kHz.")
        direct_expected = round(float(item["direct_ms"])*FS/1000)
        expected = float(item["first_wall_m"])
        first_expected = direct_expected+round(float(item["first_echo_ms"])*FS/1000)
        a, b = direct_expected-9, direct_expected+10
        direct = a + int(np.argmax(abs(rir[a:b])))
        da = float(abs(rir[direct]))
        echo_level = float(abs(rir[first_expected-8:first_expected+9]).max())
        fit.append({"file": item["file"], "partition": "calibration" if item["room"]=="000000"
                    else "holdout", "distance_m": expected, "direct_amplitude": da,
                    "echo_amplitude": echo_level})
        for name, _, template in templates:
            full, pre, cap = aligned_buffer(template, rir, direct)
            # Isolate the measured direct lobe for the no-reflection control.
            only_direct = rir.copy()
            only_direct[:max(0, direct-14)] = 0
            only_direct[direct+15:] = 0
            blank, _, _ = aligned_buffer(template, only_direct, direct)
            direct_residual = remove_direct(blank[None, :], template.samples, pre)[0]
            gamma = 10*np.log10(max(1e-24, np.sum(blank**2))/
                                max(1e-24, np.sum(direct_residual**2)))
            # Explicit receiver calibration using the direct-only impulse
            # neighborhood. No annotated reflection features enter the DSP.
            direct_kernel = rir[direct-14:direct+15]
            reference = signal.fftconvolve(template.samples, direct_kernel, mode="same")
            calibrated = replace(template, samples=reference)
            measured_direct = rir[direct-CALIBRATION_LEAD:direct+CALIBRATION_TAIL]
            window = signal.windows.tukey(len(measured_direct), .24)
            direct_reference = signal.fftconvolve(template.samples, measured_direct*window)
            calibration = DirectCalibration(direct_reference, CALIBRATION_LEAD, CALIBRATION_TAIL)
            fitted = remove_direct(blank[None, :], reference, pre)[0]
            calibrated_gamma = 10*np.log10(max(1e-24, np.sum(blank**2))/
                                           max(1e-24, np.sum(fitted**2)))
            for db in ((20,) if cfg.quick else (5, 15, 25)):
                rms = max(1e-7, np.std(template.samples)*echo_level*10**(-db/20))
                start = rng.integers(0, len(noise)-len(full))
                disturbance = noise[start:start+len(full)].astype(float)
                disturbance *= rms/max(1e-12, np.sqrt(np.mean(disturbance**2)))
                for control, samples in ((False, full), (True, blank)):
                    rx = samples+disturbance
                    if not control and db in (20, 25):
                        q, cep = cepstrum(rx, FS, cap)
                    else:
                        q, cep = None, np.empty(0)
                    for white in (False, True):
                        traced = white and not control and name in SHORT_SOUNDS
                        result = (measure(template, rx, pre, cap, profile, rms, trace_peaks=traced,
                                          direct_calibration=calibration) if white else
                                  measure(calibrated, rx, pre, cap, profile, rms, False))
                        distance = result.first.distance if result.first else None
                        case = {
                            "file": item["file"], "room": item["room"], "sound": name, "control": control,
                            "whitened": white, "noise_reference_db": db,
                            "truth_m": None if control else expected, "estimated_m": distance,
                            "error_m": (distance-expected) if distance is not None and not control else None,
                            "cepstral_m": C*q/(2*FS) if q is not None else None,
                            "accepted": bool(result.first), "direct_rejection_db": gamma,
                            "calibrated_rejection_db": calibrated_gamma,
                            "arrival_mode": result.reason,
                        }
                        if white and name in SHORT_SOUNDS:
                            previous = detect_batch(rx[None, :], calibrated, [0.], pre, cap,
                                                    profile, rms)[0].first
                            case["previous_estimated_m"] = previous.distance if previous else None
                            case["previous_error_m"] = (previous.distance-expected
                                                        if previous and not control else None)
                        rows.append(case)
                        if traced:
                            diagnostic, curve = first_echo_diagnostic(case, result)
                            case_id = f"{Path(item['file']).stem}/{name}/{db}dB"
                            diagnostics.append({"case_id": case_id, **diagnostic})
                            traces.extend({"case_id": case_id, "time_ms": t, "score": score,
                                           "cfar": limit, "peak_passed": passed}
                                          for t, score, limit, passed in curve)
                        if index == 0 and not control and name == "Clap" and len(cep) and white:
                            qpos = np.arange(0, len(cep), 4)
                            for j in qpos:
                                curves.append({"time_ms": j/FS*1000, "cepstrum": cep[j],
                                               "wave": rx[pre+j],
                                               "cfar_stat": result.correlation[j-result.lags[0]],
                                               "cfar_limit": result.cfar[j-result.lags[0]],
                                               "first_echo_ms": item["first_echo_ms"]})
    return rows, curves, fit, diagnostics, traces


def room_engine(cfg, rng):
    import pyroomacoustics as pra

    materials = {
        "Concrete": (.02, .02, .025, .03, .04, .05),
        "Wood panel": (.20, .17, .14, .10, .09, .11),
        "Carpet": (.05, .10, .26, .49, .65, .70),
        "Acoustic foam": (.10, .22, .45, .75, .90, .95),
    }
    bands = (125, 250, 500, 1000, 2000, 4000)
    sizes = ((4., 5., 2.6), (6., 8., 3.3), (10., 12., 4.))
    rows = []
    for name, absorption in materials.items():
        mat = pra.Material({"coeffs": list(absorption), "center_freqs": bands})
        for dimensions in sizes[:2] if cfg.quick else sizes:
            mic = np.array([.91, 1.64, 1.12])
            source = np.array([1.08, 1.64, 1.12])
            direct_length = np.linalg.norm(source-mic)
            images = []
            for axis, extent in enumerate(dimensions):
                for wall in (0., extent):
                    virtual = source.copy()
                    virtual[axis] = 2*wall-source[axis]
                    images.append(np.linalg.norm(virtual-mic))
            truth = float((min(images)-direct_length)/2)
            for order in ((1, 3) if cfg.quick else (1, 3, 6)):
                room = pra.ShoeBox(dimensions, fs=FS, max_order=order, materials=mat)
                room.add_source(source)
                room.add_microphone_array(mic[:, None])
                room.compute_rir()
                response = np.asarray(room.rir[0][0])
                expected = round(direct_length/room.c*FS)+pra.constants.get("frac_delay_length")//2
                valid = slice(max(0, expected-8), expected+9)
                direct = int(valid.start+np.argmax(abs(response[valid])))
                for sound, _, template in list(sources())[:2] if cfg.quick else sources():
                    rx, pre, cap = aligned_buffer(template, response, direct)
                    rms = max(1e-9, np.std(rx)*.009)
                    rx += rng.normal(0, rms, len(rx))
                    received = measure(template, rx, pre, cap, white_spectrum(FS), rms)
                    estimate = received.first.distance if received.first else None
                    rows.append({"material": name, "room": "x".join(map(str, dimensions)),
                                 "order": order, "sound": sound, "truth_m": truth,
                                 "estimated_m": estimate,
                                 "error_m": estimate-truth if estimate is not None else None,
                                 "accepted": bool(received.first)})
    return rows


def run(cfg, rng):
    real, curves, fit, diagnostics, traces = room_real(cfg, rng)
    return {"real_rir": real, "real_rir_curves": curves, "attenuation": fit,
            "real_rir_diagnostics": diagnostics, "real_rir_peak_traces": traces,
            "pyroom_validation": room_engine(cfg, rng)}

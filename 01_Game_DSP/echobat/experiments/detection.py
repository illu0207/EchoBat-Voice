"""Controlled detection, ROC, noise-only CFAR and ranging uncertainty."""

import numpy as np
from scipy.io import wavfile
from scipy.stats import binom, ncx2

from ..dsp.channel import Path, capture
from ..dsp.detect import BEAM_PFA, TRAINING, detect_batch, range_crlb, threshold_scale
from ..dsp.noise import welch, white_spectrum
from ..dsp.template import trim
from ..voice import ASSETS, SAMPLES, load_wav


def sources():
    for name, file in SAMPLES.items():
        voice = load_wav(ASSETS/file)
        yield name, voice, trim(voice.samples, voice.fs, voice.floor, preprocessed=True)


def run(cfg, rng):
    trials = 14 if cfg.quick else 200
    pfa_rows, detector_rows, trim_rows, waveform_rows = [], [], [], []
    n = 1600 if cfg.quick else 20000
    for requested in (.001, .003, .01, .03, .1):
        # This is the ideal independent cell model, useful as a separate
        # control for the correlated matched-filter output.
        background = rng.gamma(TRAINING, 1./TRAINING, n)
        samples = rng.exponential(size=n)
        hits = int(np.count_nonzero(samples > threshold_scale(1, 1, requested)*background))
        lo, hi = binom.interval(.99, n, requested)
        pfa_rows.append({"model": "ideal iid cells", "requested": requested,
                         "observed": hits/n, "trials": n, "lower99": lo/n, "upper99": hi/n})
    for name, voice, template in sources():
        trim_rows.append({"sound": name, "time_before_ms": voice.duration*1000,
                          "time_after_ms": template.seconds*1000,
                          "retained_energy": template.energy_fraction,
                          "bandwidth_hz": template.bandwidth,
                          "largest_sidelobe": template.sidelobe})
        for i in range(0, len(voice.samples), max(1, len(voice.samples)//360)):
            waveform_rows.append({"sound": name, "time_ms": i/voice.fs*1000,
                                  "sample": voice.samples[i],
                                  "trimmed": int(template.start <= i < template.stop)})
        rain = cfg.root/"real_rir/noise/esc10-rain.wav"
        profiles = {"white": white_spectrum(template.fs)}
        if rain.is_file():
            fs, samples = wavfile.read(rain)
            profiles["recorded rain PSD"] = welch(samples, fs)
        for profile_name, profile in profiles.items():
            for enr_db in (-5, 0, 5, 10, 15, 20, 25, 35):
                ranges = rng.uniform(.55, 3.4, trials)
                rms = np.sqrt(template.energy/10**(enr_db/10))
                errors_by_filter = {False: [], True: []}
                false_by_filter = {False: 0, True: 0}
                # Bound working memory independently of the number of trials.
                for start in range(0, trials, 20):
                    batch = ranges[start:start+20]
                    count = len(batch)
                    paths = [(Path(d, reflectivity=2*d, pole=0.),) for d in batch]
                    paths += [()] * count
                    shot = capture(template, paths, 4., rms, profile, rng, direct_gain=0)
                    for whitening in (False, True):
                        measured = detect_batch(shot.samples, template, np.zeros(2*count),
                                                shot.pre, shot.max_lag, profile, rms,
                                                whiten=whitening, cancel_direct=False)
                        errors_by_filter[whitening].extend(
                            m.first.distance-truth for m, truth in zip(measured[:count], batch)
                            if m.first and abs(m.first.distance-truth) <= .12)
                        false_by_filter[whitening] += sum(x.first is not None for x in measured[count:])
                for whitening in (False, True):
                    errors = errors_by_filter[whitening]
                    false = false_by_filter[whitening]
                    alpha = threshold_scale(shot.max_lag, template.guard, BEAM_PFA)
                    lo, hi = binom.interval(.99, trials, BEAM_PFA)
                    if enr_db == 5 and whitening:
                        pfa_rows.append({"model": f"{name} / {profile_name} beams",
                                         "requested": BEAM_PFA, "observed": false/trials,
                                         "trials": trials, "lower99": lo/trials,
                                         "upper99": hi/trials})
                    detector_rows.append({"sound": name, "noise": profile_name,
                                          "whitened": whitening, "enr_db": enr_db,
                                          "detect_rate": len(errors)/trials,
                                          "false_rate": false/trials,
                                          "ideal_pd": ncx2.sf(2*alpha, 2, 2*10**(enr_db/10)),
                                          "rmse_m": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                                          "crlb_m": float(range_crlb(template.rms_frequency,
                                                                     10**(enr_db/10))),
                                          "trials": trials, "matched": len(errors)})
    return {"detection": detector_rows, "pfa": pfa_rows, "template_trim": trim_rows,
            "template_waveforms": waveform_rows}

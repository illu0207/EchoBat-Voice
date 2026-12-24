"""Waveform-first scans with independently retained evaluator data."""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from .audio import Analysis
from .dsp.channel import DIRECT_GAIN, capture
from .dsp.calibrated import DirectCalibration
from .dsp.detect import MIN_DELAY_S, remove_direct
from .dsp.detect import detect_batch
from .dsp.noise import white_spectrum
from .dsp.template import Template, trim
from .mapping import Evidence, denoise, morph, rasterize
from .strategy import Strategy, describe
from .voice import Voice

NOISE_RMS = {"Silent": 0., "Low": .0012, "Medium": .004, "High": .010,
             "Extreme": .021}


@dataclass(frozen=True)
class VoiceMode:
    arc: int
    reach: float
    count: int
    cost: int


VOICE_MODES = {"Directional": VoiceMode(72, 5.0, 19, 12),
               "360°": VoiceMode(360, 3.0, 30, 27)}


@dataclass(frozen=True)
class Reflection:
    """Environment truth solely for Demo and evaluation."""
    distance: float | None
    snr_db: float | None
    echoes: tuple = ()


@dataclass
class VoiceScan:
    source: Voice
    position: tuple[float, float]
    aim: float
    mode: VoiceMode
    noise_rms: float
    raw: list[Analysis]
    filtered: list[Analysis]
    variants: dict[tuple[bool, bool], Evidence]
    elapsed_ms: float
    strategy: Strategy
    template: Template
    adaptive: bool = False
    pipeline_ms: tuple[float,float,float] | None = None

    routing: str = "Auto"
    multipath: bool = True

    def beams(self, filtering):
        return self.filtered if filtering else self.raw

    def hits(self, filtering):
        return sum(beam.first is not None for beam in self.beams(filtering))

    def farthest_return(self, filtering):
        return max((beam.first.distance for beam in self.beams(filtering)
                    if beam.first is not None), default=None)

    def preferred(self, filtering):
        beams = self.beams(filtering)
        center = 0 if self.mode.arc == 360 else len(beams)//2
        return min(range(len(beams)),
                   key=lambda i: (beams[i].first is None, abs(i-center)))


def voice_sweep(environment, size, position, aim, mode, source, noise_rms, seed,
                *, kernel=3, morphology="Closing", emission=None, adaptive=False, multipath=True, baseline=False):
    started = perf_counter()
    rng = np.random.default_rng(seed)
    offsets = (np.linspace(0, 360, mode.count, endpoint=False) if mode.arc == 360 else
               np.linspace(-mode.arc/2, mode.arc/2, mode.count))
    if emission is None:
        template = trim(source.samples, source.fs, source.floor, preprocessed=True)
        strategy = describe(template, source.floor, source.peak, mode, noise_rms)
    else:
        template, strategy = emission
    if strategy.amplitude_scale != 1:
        template = replace(template, samples=template.samples*strategy.amplitude_scale)
    angles = aim + np.deg2rad(offsets)
    profile = source.noise_profile or white_spectrum(source.fs)
    trace = getattr(environment, "multipath", environment.paths) if multipath else environment.paths
    paths = [trace(position, float(angle), strategy.reach) for angle in angles]
    recording = capture(template, paths, strategy.reach, noise_rms, profile, rng)
    args = (recording.samples, template, angles, recording.pre, recording.max_lag,
            profile, noise_rms)
    start_raw = perf_counter()
    raw = detect_batch(*args, whiten=False)
    start_filter = perf_counter()
    # The virtual transmitter provides its sample clock. Its feedthrough
    # gain is a hardware setting, independent of wall locations and echoes.
    use_inverse = adaptive and template.energy > 1e-18
    if use_inverse:
        calibration = DirectCalibration(DIRECT_GAIN*template.samples, 0, round(MIN_DELAY_S*template.fs))
        filtered = detect_batch(*args, direct_calibration=calibration)
        cleaned = remove_direct(recording.samples, template.samples, recording.pre)
        for beam, residual in zip(filtered, cleaned):
            beam.direct_removed = residual
    elif baseline:
        filtered = detect_batch(*args)
    else:
        from .dsp.hybrid import calibrated_batch
        matched = detect_batch(*args) if template.sidelobe <= .5 else None
        filtered = calibrated_batch(*args, matched=matched)
    detected = perf_counter()
    truth = tuple(Reflection(group[0].distance if group else None, snr, tuple(p.distance for p in group))
                  for group, snr in zip(paths, recording.snr_db))
    variants = {}
    times = [start_filter-start_raw, detected-start_filter]
    for filtering, readings in ((False, raw), (True, filtered)):
        start_map = perf_counter()
        points = rasterize(size, position, readings)
        variants[filtering, False] = points
        start_image = perf_counter()
        times[int(filtering)] += start_image-start_map
        cleaned = denoise(denoise(points, "Median"), "Gaussian")
        variants[filtering, True] = morph(cleaned, morphology, kernel)
        if filtering:
            times.append(times[1]+(perf_counter()-start_image))
    return (VoiceScan(source, position, aim, mode, noise_rms, raw, filtered, variants,
                      (perf_counter()-started)*1000, strategy, template, use_inverse,
                      tuple(v*1000 for v in times), "T" if use_inverse else "MF" if baseline else "Auto", multipath), truth)

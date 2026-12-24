"""Translate measured pulse energy, bandwidth, and pressure proxy into gameplay."""

from dataclasses import dataclass

import numpy as np

from .config import SPEED_OF_SOUND
from .dsp.detect import range_crlb, threshold_scale

REFERENCE_FLOOR = .0015
REFERENCE_WALL = .72
HEARING_REFERENCE_PEAK_OVER_FLOOR = 100.
HEARING_REFERENCE_METRES = 1.1
COST_REFERENCE_SECONDS = .065


@dataclass(frozen=True)
class Strategy:
    reach: float
    resolution: float
    heard_radius: float
    ambiguity_metres: float | None
    cost: float
    input_db: float
    amplitude_scale: float


def describe(template, floor, peak, mode, noise_rms):
    noise_floor = max(1e-6, floor)
    calibration = REFERENCE_FLOOR/noise_floor
    energy = template.energy*calibration**2
    receiver_variance = max(noise_rms, REFERENCE_FLOOR/6)**2
    search = round(2*mode.reach*template.fs/SPEED_OF_SOUND)
    threshold = threshold_scale(search, template.guard)
    energy_over_n0 = energy/receiver_variance
    predicted = REFERENCE_WALL/2*np.sqrt(2*energy_over_n0/threshold)
    reach = float(np.clip(predicted, .30, mode.reach))
    resolution = float(max(SPEED_OF_SOUND/(2*max(1., template.bandwidth)),
                           range_crlb(template.rms_frequency, energy_over_n0)))
    loudness = max(1e-8, peak/noise_floor)
    ears = float(np.clip(HEARING_REFERENCE_METRES*loudness/
                         HEARING_REFERENCE_PEAK_OVER_FLOOR, .14, 5.6))
    ambiguity = (SPEED_OF_SOUND*template.sidelobe_lag/(2*template.fs)
                 if template.sidelobe > .5 else None)
    cost = float(max(2., min(2*mode.cost, mode.cost*template.seconds/COST_REFERENCE_SECONDS)))
    return Strategy(reach, resolution, ears, ambiguity, cost, 20*np.log10(loudness), calibration)

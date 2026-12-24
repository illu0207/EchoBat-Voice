"""Signal-only sonar rasterization, regularization, and scan fusion."""

from dataclasses import dataclass
from math import cos, sin
from time import perf_counter

import numpy as np
from scipy import ndimage

from .audio import Analysis
from .config import MAP_RESOLUTION, METRES_PER_CELL

PIXEL_METRES = METRES_PER_CELL / MAP_RESOLUTION
MIN_EVIDENCE = .19
MORPHOLOGY = ("Closing", "Dilation", "Erosion", "Opening")


@dataclass
class Evidence:
    occupied: np.ndarray
    free: np.ndarray

    @property
    def observed(self):
        return (self.occupied > 0) | (self.free > 0)

    @property
    def score(self):
        return 1.75 * self.occupied - self.free

    @property
    def labels(self):
        return classify(self.score)


def classify(score):
    labels = np.full(score.shape, -1, np.int8)
    labels[score <= -MIN_EVIDENCE] = 0
    labels[score >= MIN_EVIDENCE] = 1
    return labels


def rasterize(size, position, analyses: list[Analysis]) -> Evidence:
    shape = (size * MAP_RESOLUTION, size * MAP_RESOLUTION)
    occupied, free = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    origin = np.asarray(position)
    for analysis in analyses:
        hit = analysis.first
        if hit is None:
            continue
        angle = analysis.receiver.angle
        unit = np.array([cos(angle), sin(angle)])
        # A return estimates the front surface. Sample just behind it for wall evidence.
        x, y = np.floor((origin + (hit.distance + .34*PIXEL_METRES) * unit) /
                        PIXEL_METRES).astype(int)
        if 0 <= y < shape[0] and 0 <= x < shape[1]:
            occupied[y, x] = max(occupied[y, x], hit.confidence)
        length = max(0, hit.distance - .65*PIXEL_METRES)
        if length > 0:
            positions = origin + np.arange(0, length, PIXEL_METRES*.36)[:, None] * unit
            xs, ys = np.floor(positions / PIXEL_METRES).astype(int).T
            keep = ((xs >= 0) & (xs < shape[1]) & (ys >= 0) & (ys < shape[0])
                    & ((xs != x) | (ys != y)))
            np.maximum.at(free, (ys[keep], xs[keep]), hit.confidence)
    return Evidence(occupied, free)


def denoise(evidence: Evidence, method="Gaussian"):
    occupied, free = evidence.occupied, evidence.free
    if method == "Median":
        # First couple samples locally so the median can see thin, sparse returns.
        pooled = ndimage.maximum_filter(occupied, size=3, mode="constant")
        support = ndimage.median_filter(pooled, size=3, mode="constant")
        neighbors = ndimage.convolve((occupied > 0).astype(np.int8),
                                    np.ones((3, 3), np.int8), mode="constant")
        support *= np.minimum(neighbors / 3, 1)
    elif method == "Gaussian":
        support = ndimage.gaussian_filter(occupied, .72, mode="constant") * 2.4
    else:
        raise ValueError("Denoising method must be Median or Gaussian.")
    combined = .75 * occupied + .32 * support
    # Threshold the confidence. Keep isolated high-confidence samples.
    occupied = np.where((occupied > 0) & ((combined >= .34) | (occupied >= .66)),
                        np.maximum(combined, .7*occupied), 0)
    return Evidence(occupied.astype(np.float32), free.copy())


def bracketed_slots(seed, radius):
    h, w = seed.shape
    padded = np.pad(seed, radius)
    result = np.zeros_like(seed)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        sides = []
        for direction in (-1, 1):
            side = np.zeros_like(seed)
            for length in range(1, radius+1):
                y, x = radius + dy*length*direction, radius + dx*length*direction
                side |= padded[y:y+h, x:x+w]
            sides.append(side)
        result |= sides[0] & sides[1]
    return result


def morph(evidence: Evidence, method="Closing", kernel=3):
    if kernel not in (3, 5) or method not in MORPHOLOGY:
        raise ValueError("Choose a supported morphology and a 3 or 5 pixel kernel.")
    seed = evidence.labels == 1
    footprint = np.ones((kernel, kernel), dtype=bool)
    operator = {
        "Closing": ndimage.binary_closing, "Dilation": ndimage.binary_dilation,
        "Erosion": ndimage.binary_erosion, "Opening": ndimage.binary_opening,
    }[method]
    transformed = operator(seed, structure=footprint)
    if method in ("Closing", "Dilation"):
        # Only add samples bracketed by consistent wall endpoints, never across strong free evidence.
        bracketed = bracketed_slots(seed, kernel // 2)
        added = transformed & bracketed & (evidence.free < .33) & ~seed
        occupied = np.where(added, .32, evidence.occupied)
    else:
        occupied = np.where(transformed, evidence.occupied, 0)
    return Evidence(occupied.astype(np.float32), evidence.free.copy())


class Fusion:
    def __init__(self, size):
        self.balance = np.zeros((size*MAP_RESOLUTION, size*MAP_RESOLUTION), np.float32)
        self.observed = np.zeros_like(self.balance, dtype=bool)

    def update(self, evidence, observed=None):
        np.clip(self.balance + evidence.score, -5, 5, out=self.balance)
        self.observed |= evidence.observed if observed is None else observed

    @property
    def labels(self):
        return classify(self.balance)


@dataclass
class Stages:
    maps: dict[str, Evidence]
    observed: np.ndarray
    stage_ms: dict[str, float]
    elapsed_ms: float


def rebuild(size, position, raw, filtered, kernel=3, method="Closing"):
    started = perf_counter()
    original = rasterize(size, position, raw)
    t_raw = perf_counter()
    bandpassed = rasterize(size, position, filtered)
    t_band = perf_counter()
    median = denoise(bandpassed, "Median")
    t_median = perf_counter()
    gaussian = denoise(median, "Gaussian")
    t_denoise = perf_counter()
    morphology = morph(bandpassed, method, kernel)
    t_morph = perf_counter()
    combined = morph(gaussian, method, kernel)
    t_combined = perf_counter()
    maps = {
        "Raw": original, "Band-pass": bandpassed, "Median": median, "Denoised": gaussian,
        "Morphology": morphology, "Combined": combined,
    }
    times = {
        "Raw": t_raw - started, "Band-pass": t_band - t_raw,
        "Median": t_median - t_raw, "Denoised": t_denoise - t_raw,
        "Morphology": t_band - t_raw + t_morph - t_denoise,
        "Combined": t_denoise - t_raw + t_combined - t_morph,
    }
    return Stages(maps, original.observed | bandpassed.observed,
                  {name: time * 1000 for name, time in times.items()},
                  (perf_counter() - started) * 1000)

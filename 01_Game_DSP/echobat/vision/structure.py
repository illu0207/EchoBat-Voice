"""Generation-only structural evidence. Never modify the reference Harris image."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.draw import line
from skimage.exposure import equalize_adapthist
from skimage.feature import canny
from skimage.measure import approximate_polygon, find_contours
from skimage.transform import probabilistic_hough_line


@dataclass(frozen=True)
class Structure:
    gray: np.ndarray
    edges: np.ndarray
    vertical: np.ndarray
    confidence: np.ndarray
    metrics: dict


def _tone(gray, weak, noisy):
    counts = np.bincount(np.rint(gray.clip(0, 1) * 255).astype(np.uint8).ravel(), minlength=256)
    p = counts[counts > 0] / gray.size
    entropy = float(-p @ np.log2(p))
    stats = dict(entropy_bits=entropy, gamma=1.0, preprocessing="Original")
    if min(gray.shape) < 8 or np.ptp(gray) < 2 / 255:
        stats["preprocessing"] = "Flat"
        return gray, stats
    # Aim at mid-gray only for severely under- or over-exposed images.
    brightness = float(gray.mean())
    if brightness < .2 or brightness > .8:
        stats["gamma"] = float(np.clip(np.log(.45) / np.log(brightness), .5, 2.0))
    contrast = float(gray.std())
    if not noisy and (weak or contrast < .08 or stats["gamma"] != 1
                      or (entropy < 3 and contrast < .16)):
        power = gray.clip(0, 1) ** stats["gamma"]
        local = equalize_adapthist(power, clip_limit=.015, nbins=256)
        stats["preprocessing"] = "Gamma + CLAHE" if stats["gamma"] != 1 else "CLAHE"
        return (.35 * power + .65 * local).astype(np.float32), stats
    stats["gamma"] = 1.0
    return gray, stats


def _tensor(gray, scale):
    # The principal eigenvector is the normal. Compare its components
    # without evaluating an angle at each pixel.
    dx = ndimage.gaussian_filter(gray, 1., order=(0, 1))
    dy = ndimage.gaussian_filter(gray, 1., order=(1, 0))
    xx, yy, xy = (ndimage.gaussian_filter(a, scale) for a in (dx * dx, dy * dy, dx * dy))
    coherence = np.hypot(xx - yy, 2 * xy) / np.maximum(xx + yy, 1e-10)
    return xx > yy, np.clip(coherence, 0, 1)


def _primitives(gray, support, cell):
    # Detect long runs with a fixed seed. Limit contour tracing to a
    # coarse luminance image to avoid tracing every grain of texture.
    lines = probabilistic_hough_line(support, threshold=max(7, round(cell)),
                                     line_length=max(12, round(1.7 * cell)),
                                     line_gap=max(2, round(cell / 4)), rng=711)
    strokes = np.zeros((2, *gray.shape), bool)

    def draw(y, x, v, u):
        rows, cols = line(y, x, v, u)
        strokes[int(abs(v - y) > abs(u - x)), rows, cols] = True

    for (x, y), (u, v) in lines:
        draw(y, x, v, u)
    stride = max(1, int(np.ceil(max(gray.shape) / 256)))
    reduced = ndimage.gaussian_filter(gray, max(1., stride / 2))[::stride, ::stride]
    traces = find_contours(reduced, level=float(reduced.mean()))
    segments = 0
    for trace in sorted(traces, key=len, reverse=True)[:48]:
        if len(trace) * stride < 2 * cell:
            break
        points = approximate_polygon(trace * stride, tolerance=max(1., cell / 8))
        for (y, x), (v, u) in zip(points[:-1], points[1:]):
            if (y - v) ** 2 + (x - u) ** 2 >= cell ** 2:
                draw(round(y), round(x), round(v), round(u))
                segments += 1
    return strokes, len(lines), segments


def extract(image, size, flags):
    weak = "Low structure" in flags
    noisy = "Excess texture/noise" in flags
    gray, stats = _tone(image.gray, weak, noisy)
    stats.update(structure_lines=0, simplified_segments=0, structure_pixels=0,
                 structure_recovered=False, segment_scale=300)
    if stats["preprocessing"] == "Flat":
        empty = np.zeros_like(gray, bool)
        return Structure(gray, empty, empty, np.zeros_like(gray), stats)
    cell = min(gray.shape) / size
    vertical, coherence = _tensor(gray, np.clip(cell / 7, 1., 3.))
    fine = canny(gray, sigma=1.6 if noisy else 1., low_threshold=.055, high_threshold=.14)
    coarse = canny(gray, sigma=3. if noisy else 2.3, low_threshold=.035, high_threshold=.095)
    agreed = fine & ndimage.maximum_filter(coarse, size=5)
    coherent = ((fine | coarse) & (coherence > (.62 if noisy else .38))) | agreed
    # Reject short speckles before fitting long lines or promoting weak inputs.
    ids, _ = ndimage.label(coherent, np.ones((3, 3)))
    lengths = np.bincount(ids.ravel())
    lengths[0] = 0
    support = lengths[ids] >= max(6, round(cell * .75))
    strokes, lines, segments = _primitives(gray, support, cell)
    near = ndimage.maximum_filter(strokes, size=(1, 3, 3))
    aligned = np.where(vertical, near[1], near[0])
    # A line may bridge a short break. Require local gradient support
    # near it, so a long Hough extrapolation cannot invent a wall.
    edges = support | ((fine | coarse) & aligned & (coherence > .25))
    confidence = edges * (.40 * coherence + .25 * agreed + .35 * aligned)
    rich = noisy or (stats["entropy_bits"] > 7 and edges.mean() > .08)
    enhanced = stats["preprocessing"] != "Original"
    recovered = weak and not noisy and lines + segments > 0 and edges.sum() >= max(24, 3 * cell)
    stats.update(structure_lines=int(lines), simplified_segments=segments,
                 structure_pixels=int(edges.sum()), structure_recovered=bool(recovered),
                 segment_scale=420 if rich else 180 if enhanced else 300)
    return Structure(gray, edges, vertical, confidence.astype(np.float32), stats)


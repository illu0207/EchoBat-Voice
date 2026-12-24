"""Directional Canny and region evidence for each candidate wall edge."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .segment import regions_on_grid, segment
from .quality import evaluate
from .structure import Structure, extract


@dataclass(frozen=True)
class Evidence:
    edge: np.ndarray
    region: np.ndarray
    corner: np.ndarray
    density: np.ndarray
    labels: np.ndarray
    regions: np.ndarray
    structure: Structure
    flags: tuple
    legacy: tuple


def photo_evidence(image, size):
    h, w = image.gray.shape
    flags = evaluate(image.gray, len(image.corners)).flags
    structure = extract(image, size, flags)
    rgb = image.rgb
    if structure.gray is not image.gray:
        # Preserve chroma when enhancing luminance for segmentation.
        change = (structure.gray - image.gray) * 255
        rgb = np.clip(rgb + change[..., None], 0, 255).astype(np.uint8)
    labels = segment(rgb, scale=structure.metrics["segment_scale"])
    zones = regions_on_grid(labels, size)
    # The frozen candidate uses the original segmentation and corner mask.
    legacy_zones = (zones if rgb is image.rgb and structure.metrics["segment_scale"] == 300
                    else regions_on_grid(segment(image.rgb), size))
    horizontal = image.edges & (abs(image.iy) >= abs(image.ix))
    vertical = image.edges & (abs(image.ix) > abs(image.iy))
    directional = (structure.confidence * ~structure.vertical,
                   structure.confidence * structure.vertical)
    both = [ndimage.maximum_filter(edge | (extra > .5), size=7)
            for edge, extra in zip((horizontal, vertical), directional)]
    original = [ndimage.maximum_filter(edge, size=7) for edge in (horizontal, vertical)]
    corners = np.zeros((size, size))
    qualify = np.zeros_like(corners)
    old_qualify = np.zeros_like(corners)
    for (x, y), strength in zip(image.corners, image.strengths):
        i, j = min(size-1, y*size//h), min(size-1, x*size//w)
        corners[i, j] += strength
        if both[0][y, x] and both[1][y, x]:
            qualify[i, j] = 1
        if original[0][y, x] and original[1][y, x]:
            old_qualify[i, j] = 1
    edge, region = np.zeros_like(corners), np.zeros_like(corners)
    structural = np.zeros_like(corners)
    old_region = np.zeros_like(corners)
    candidates = np.zeros_like(corners, dtype=bool)
    for y in range(1, size-1):
        for x in range(1, size-1):
            if y%2 == x%2:
                continue
            dy, dx = (0, 1) if y % 2 else (1, 0)
            candidates[y, x] = True
            span = vertical if dx else horizontal
            y0, x0, y1, x1 = y*h//size, x*w//size, (y+1)*h//size, (x+1)*w//size
            length = max(1, y1-y0 if dx else x1-x0)
            edge[y, x] = span[y0:y1, x0:x1].sum()/length
            structural[y, x] = directional[dx][y0:y1, x0:x1].sum()/length
            region[y, x] = zones[y-dy, x-dx] != zones[y+dy, x+dx]
            old_region[y, x] = legacy_zones[y-dy, x-dx] != legacy_zones[y+dy, x+dx]
    scale = np.percentile(edge[candidates], 95)
    edge = np.clip(edge/max(scale, .035), 0, 1)
    legacy = (edge, old_region, ndimage.maximum_filter(old_qualify, 3))
    if structural.any():
        strength = max(.25, np.percentile(structural[candidates], 95))
        share = .75 if structure.metrics["structure_recovered"] else .25
        edge = (1 - share) * edge + share * np.clip(structural / strength, 0, 1)
    protected = ndimage.maximum_filter(qualify, 3)
    return Evidence(edge, region, protected, ndimage.gaussian_filter(corners, 1.),
                    labels, zones, structure, flags, legacy)

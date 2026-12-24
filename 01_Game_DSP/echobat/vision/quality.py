"""Screen for flat inputs and fragmented, high-frequency edge fields."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.feature import canny


@dataclass(frozen=True)
class Quality:
    edges: np.ndarray
    flags: tuple[str, ...]


def evaluate(gray, corners):
    if min(gray.shape) < 3:
        return Quality(np.zeros(gray.shape, bool), ("Low structure", "Few corners"))
    edges = canny(gray, sigma=1.1, low_threshold=.065, high_threshold=.16)
    labels, _ = ndimage.label(edges, structure=np.ones((3, 3), bool))
    lengths = np.bincount(labels.ravel())[1:]
    flags = []
    noise_ratio = np.std(gray-ndimage.gaussian_filter(gray, 1.3))/max(1e-8, np.std(gray))
    if lengths.size and ((lengths.mean() < 15 and edges.mean() > .04) or noise_ratio > .84):
        flags.append("Excess texture/noise")
        edges = canny(gray, sigma=2.4, low_threshold=.055, high_threshold=.13)
    if edges.mean() < .005:
        flags.append("Low structure")
    if corners < 4:
        flags.append("Few corners")
    return Quality(edges, tuple(flags))

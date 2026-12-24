"""MST-based color segmentation followed by mapping regions onto grid cells."""

import numpy as np
from skimage.segmentation import felzenszwalb


def segment(rgb, *, scale=300):
    if min(rgb.shape[:2]) < 3:
        return np.zeros(rgb.shape[:2], dtype=np.int32)
    # Merge smaller textured regions at coarse scales. Weak, enhanced
    # scenes preserve smaller objects and use less smoothing.
    area = rgb.shape[0] * rgb.shape[1]
    minimum = max(4, int(area * scale / (150 * 300)))
    return felzenszwalb(rgb, scale=scale, sigma=.8 * np.sqrt(scale / 300), min_size=minimum)


def regions_on_grid(labels, size):
    h, w = labels.shape
    values = np.empty((size, size), dtype=np.int32)
    for y in range(size):
        for x in range(size):
            y0, x0 = y*h//size, x*w//size
            y1, x1 = max(y0+1, (y+1)*h//size), max(x0+1, (x+1)*w//size)
            observed, counts = np.unique(labels[y0:y1, x0:x1], return_counts=True)
            values[y, x] = observed[counts.argmax()]
    return values

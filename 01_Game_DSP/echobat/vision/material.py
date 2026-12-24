"""Map measured image brightness and texture to fictional cave materials."""

import numpy as np
from scipy import ndimage


def wall_materials(gray, labels, regions):
    count = int(labels.max())+1
    n = np.maximum(np.bincount(labels.ravel(), minlength=count), 1)
    mean = ndimage.gaussian_filter(gray, 2)
    texture = np.sqrt(np.maximum(0, ndimage.gaussian_filter(gray**2, 2)-mean**2))
    brightness = np.bincount(labels.ravel(), gray.ravel(), minlength=count)/n
    t = np.clip(4*np.bincount(labels.ravel(), texture.ravel(), minlength=count)/n, 0, 1)
    return np.clip(.55+.35*brightness[regions]-.35*t[regions], .30, .95), .05+.60*t[regions]

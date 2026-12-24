"""Relative-threshold Harris at three scales using the Lab 7 second moments."""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

from ..imaging import HarrisImage, HarrisOptions, gradients


@dataclass(frozen=True)
class PhotoOptions(HarrisOptions):
    threshold: float = .01


def response(gray, options):
    ix, iy = gradients(gray, options.gradient)
    xx, yy, xy = (ndimage.gaussian_filter(a, options.sigma, radius=options.kernel//2)
                  for a in (ix*ix, iy*iy, ix*iy))
    return ix, iy, xy, xx*yy-xy*xy-options.k*(xx+yy)**2


def harris(rgb, options=PhotoOptions()):
    gray = (rgb.astype(np.float32) @ np.array([.299, .587, .114], np.float32))/255
    h, w = gray.shape
    ix, iy, sxy, initial = response(gray, options)
    found = []
    for scale in (1., .71, .5):
        sh, sw = max(1, round(h*scale)), max(1, round(w*scale))
        if min(sh, sw) <= options.kernel+2:
            continue
        r = initial if scale == 1 else response(
            np.asarray(Image.fromarray(gray).resize((sw, sh), Image.Resampling.BILINEAR)),
            options)[3]
        peak = float(r.max())
        if peak <= 0:
            continue
        valid = ((r == ndimage.maximum_filter(r, options.nms)) &
                 (r > options.threshold*peak))
        margin = options.kernel//2
        valid[:margin] = valid[-margin:] = False
        valid[:, :margin] = valid[:, -margin:] = False
        yy, xx = np.nonzero(valid)
        for y, x in zip(yy, xx):
            ox = round((x+.5)*w/sw-.5)
            oy = round((y+.5)*h/sh-.5)
            found.append((float(r[y, x])/scale**4, ox, oy))
    points, strengths = [], []
    for strength, x, y in sorted(found, key=lambda item: (-item[0], item[2], item[1])):
        if any((x-px)**2+(y-py)**2 <= options.spacing**2 for px, py in points):
            continue
        points.append((x, y))
        strengths.append(strength)
        if len(points) >= options.limit:
            break
    binary = np.zeros(gray.shape, dtype=np.uint8)
    coords = np.array(points, dtype=np.int32).reshape(-1, 2)
    if len(coords):
        binary[coords[:, 1], coords[:, 0]] = 1
    normalized = np.maximum(0., initial)*1000/max(float(initial.max()), 1e-12)
    from .quality import evaluate
    quality = evaluate(gray, len(coords))
    return HarrisImage(rgb, gray, ix, iy, sxy, initial, normalized, binary,
                       quality.edges, coords, np.asarray(strengths)/max(strengths, default=1.))

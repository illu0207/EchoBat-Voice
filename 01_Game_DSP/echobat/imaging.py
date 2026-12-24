"""Lab 7 image input, Harris second moments and corner visualization."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

from .config import IMAGE_MAX_SIDE

SAMPLES = ("Observatory", "Tailwind", "Circuit")


@dataclass(frozen=True)
class HarrisOptions:
    k: float = 0.04
    sigma: float = 1.25
    kernel: int = 9
    threshold: int = 570
    nms: int = 7
    spacing: int = 8
    limit: int = 240
    gradient: str = "Sobel"


@dataclass
class HarrisImage:
    rgb: np.ndarray
    gray: np.ndarray
    ix: np.ndarray
    iy: np.ndarray
    sxy: np.ndarray
    response: np.ndarray
    scaled: np.ndarray
    binary: np.ndarray
    edges: np.ndarray
    corners: np.ndarray  # (x, y)
    strengths: np.ndarray

    def overlay(self):
        image = Image.fromarray(self.rgb)
        canvas = ImageDraw.Draw(image)
        for x, y in self.corners:
            canvas.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(251, 65, 76),
                           outline=(255, 224, 217))
        return np.asarray(image)

    def views(self):
        return {
            "Original": self.rgb, "Grayscale": self.gray, "Ix": self.ix,
            "Iy": self.iy, "Smoothed Ixy": self.sxy, "Harris 0–1000": self.scaled,
            "RBinary": self.binary, "Edges": self.edges, "Corners": self.overlay(),
        }


def load_rgb(path: str | Path) -> np.ndarray:
    """Decode with Pillow's RGB channel order and preserve aspect ratio."""
    with Image.open(path) as source:
        if source.format not in {"PNG", "JPEG"}:
            raise ValueError("Choose a PNG, JPG or JPEG image.")
        image = ImageOps.exif_transpose(source)
        image.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE), Image.Resampling.LANCZOS)
        # Composite transparent PNGs consistently so invisible RGB is ignored.
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (16, 22, 31, 255))
        return np.asarray(Image.alpha_composite(background, rgba).convert("RGB"))


def gradients(gray, name):
    if name == "Sobel":
        weights, divisor = [1, 2, 1], 8
    elif name == "Scharr":
        weights, divisor = [3, 10, 3], 32
    else:
        raise ValueError("Gradient must be Sobel or Scharr.")
    kernel = np.outer(weights, [-1, 0, 1]) / divisor
    return (ndimage.correlate(gray, kernel, mode="reflect"),
            ndimage.correlate(gray, kernel.T, mode="reflect"))


def detect_edges(gray, sigma):
    """Gaussian, Sobel, directional suppression and edge hysteresis."""
    image = ndimage.gaussian_filter(gray, max(.8, sigma))
    gx, gy = gradients(image, "Sobel")
    magnitude = np.hypot(gx, gy)
    maximum = float(magnitude.max())
    if maximum < 1e-6:
        return np.zeros(gray.shape, dtype=bool)
    row, col = np.indices(gray.shape, dtype=np.float32)
    norm = np.maximum(magnitude, 1e-8)
    dy, dx = gy/norm, gx/norm
    before = ndimage.map_coordinates(magnitude, (row-dy, col-dx), order=1)
    after = ndimage.map_coordinates(magnitude, (row+dy, col+dx), order=1)
    thin = (magnitude >= before) & (magnitude >= after)
    high = max(.031, .20*maximum)
    weak = thin & (magnitude >= .42*high)
    strong = thin & (magnitude >= high)
    return ndimage.binary_propagation(strong, mask=weak,
                                      structure=np.ones((3, 3), dtype=bool))


def harris(rgb: np.ndarray, options: HarrisOptions = HarrisOptions()) -> HarrisImage:
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size:
        raise ValueError("Expected a nonempty RGB image.")
    if (options.kernel < 3 or options.kernel % 2 == 0 or options.sigma <= 0
            or options.nms < 1 or options.nms % 2 == 0 or options.spacing < 1
            or options.limit < 1 or not 0 < options.k < 0.25
            or not 0 <= options.threshold <= 1000):
        raise ValueError("Invalid Harris parameters.")
    gray = (rgb.astype(np.float32) @ np.array([.299, .587, .114], np.float32)) / 255
    ix, iy = gradients(gray, options.gradient)
    sxx, syy, sxy = (
        ndimage.gaussian_filter(product, options.sigma, radius=options.kernel // 2,
                               mode="reflect")
        for product in (ix * ix, iy * iy, ix * iy)
    )
    response = sxx * syy - sxy * sxy - options.k * (sxx + syy) ** 2
    low, high = float(response.min()), float(response.max())
    scaled = ((response - low) / (high - low) * 1000
              if high > low else np.zeros_like(response))
    local = ndimage.maximum_filter(response, size=options.nms, mode="reflect")
    candidates = (response == local) & (scaled >= options.threshold) & (response > 0)
    margin = options.kernel // 2 + 1
    candidates[:margin] = candidates[-margin:] = False
    candidates[:, :margin] = candidates[:, -margin:] = False
    ys, xs = np.nonzero(candidates)
    order = np.lexsort((xs, ys, -response[ys, xs]))
    allowed = np.ones(gray.shape, dtype=bool)
    binary = np.zeros(gray.shape, dtype=np.uint8)
    offsets_y, offsets_x = np.ogrid[-options.spacing:options.spacing + 1,
                                   -options.spacing:options.spacing + 1]
    exclusion = offsets_y**2 + offsets_x**2 <= options.spacing**2
    corners = []
    for index in order:
        y, x = int(ys[index]), int(xs[index])
        if not allowed[y, x]:
            continue
        binary[y, x] = 1
        corners.append((x, y))
        radius = options.spacing
        top, bottom = max(0, y - radius), min(gray.shape[0], y + radius + 1)
        left, right = max(0, x - radius), min(gray.shape[1], x + radius + 1)
        allowed[top:bottom, left:right] &= ~exclusion[
            top-y+radius:bottom-y+radius, left-x+radius:right-x+radius]
        if len(corners) == options.limit:
            break
    coords = np.asarray(corners, dtype=np.int32).reshape(-1, 2)
    strengths = response[coords[:, 1], coords[:, 0]] / high if len(coords) else np.empty(0)
    return HarrisImage(rgb, gray, ix, iy, sxy, response, scaled, binary,
                       detect_edges(gray, options.sigma), coords, strengths)


def sample_image(name: str) -> np.ndarray:
    """Three original, deterministic geometric fixtures for the image lab."""
    image = Image.new("RGB", (576, 416), "#112333")
    draw = ImageDraw.Draw(image)
    if name == "Observatory":
        draw.rectangle((0, 280, 576, 416), fill="#20484d")
        draw.ellipse((397, 39, 465, 107), fill="#f8d296")
        draw.polygon([(0, 295), (106, 166), (171, 238), (271, 121), (438, 294)],
                     fill="#385f66")
        draw.polygon([(84, 236), (257, 105), (425, 236)], fill="#c78964")
        draw.rectangle((104, 234, 422, 368), fill="#e2aa7f")
        draw.rectangle((330, 141, 362, 205), fill="#b46752")
        for x in (130, 209, 319, 372):
            draw.rectangle((x, 251, x + 35, 322), fill="#284351")
            draw.rectangle((x + 15, 251, x + 18, 322), fill="#f8d296")
            draw.rectangle((x, 285, x + 35, 288), fill="#f8d296")
        draw.rectangle((263, 283, 301, 368), fill="#2c5260")
        draw.rectangle((88, 367, 438, 379), fill="#eec197")
    elif name == "Tailwind":
        draw.rectangle((0, 319, 576, 416), fill="#21475e")
        for x, y, scale in ((145, 174, 1), (399, 124, .66), (359, 261, .45)):
            points = [(x, y - 92*scale), (x + 69*scale, y - 4*scale),
                      (x + 4*scale, y + 76*scale), (x - 57*scale, y + 16*scale)]
            draw.polygon(points, fill="#eb996b", outline="#ffe2a7", width=3)
            draw.polygon((points[0], points[1], points[2], (x + 10, y)),
                         fill="#72c6bc")
            draw.line((points[0], points[2]), fill="#ffe2a7", width=3)
            draw.line((points[3], points[1]), fill="#ffe2a7", width=3)
            draw.line((points[2], (x + 55, y + 130*scale), (x + 12, y + 170*scale)),
                      fill="#bad8c5", width=3)
        for x, y, width in ((27, 88, 57), (223, 49, 102), (427, 243, 83), (213, 287, 65)):
            draw.line((x, y, x + width, y), fill="#7aa8b2", width=4)
    elif name == "Circuit":
        pixels = np.random.default_rng(19)
        for x, y, w, h in ((60, 78, 170, 216), (300, 45, 222, 109),
                           (256, 211, 112, 160), (398, 202, 124, 126)):
            draw.rounded_rectangle((x, y, x+w, y+h), radius=8, fill="#244752",
                                   outline="#8cd1a8", width=2)
            for py in range(y+13, y+h-5, 21):
                for px in range(x+15, x+w-12, 24):
                    if pixels.random() < .8:
                        color = ("#4c8884", "#e0ad70", "#9adcb9")[pixels.integers(3)]
                        draw.rectangle((px, py, px+10, py+8), fill=color)
        for y in (116, 139, 162, 185, 207):
            draw.line(((230, y), (260, y), (260, y - 39), (298, y - 39)),
                      fill="#7eae8e", width=3)
    else:
        raise ValueError(f"Unknown sample {name!r}.")
    return np.asarray(image)

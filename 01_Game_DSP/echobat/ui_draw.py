"""Pygame drawing primitives for the game and laboratory."""

from functools import lru_cache
from pathlib import Path
import os
from .dsp_locale import display
from math import cos, pi, sin

import numpy as np
import pygame as pg

WIDTH, HEIGHT = 1360, 840
BG = (7, 15, 23)
PANEL = (11, 25, 35)
RAISED = (17, 35, 48)
BORDER = (37, 68, 83)
TEXT = (232, 244, 248)
MUTED = (156, 185, 195)
FAINT = (108, 148, 163)
CYAN = (110, 240, 226)
ICE = (115, 176, 255)
AMBER = (248, 199, 124)
RED = (251, 129, 131)


@lru_cache(maxsize=48)
def font(size, bold=False, mono=False, cjk=False):
    family = ("cascadiacode,consolas,dejavusansmono" if mono else
              "segoeui,dejavusans,arial")
    if cjk:
        path=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/('msjhbd.ttc' if bold else 'msjh.ttc')
        if path.is_file():return pg.font.Font(str(path),size)
        family = "microsoftjhenghei,microsoftyahei,notosanscjktc," + family
    return pg.font.SysFont(family, size, bold=bold)


def text(screen, message, x, y, size=18, color=TEXT, *, bold=False, mono=False,
         align="left", limit=None):
    message = display(str(message),legacy=True)
    if not message:
        return
    face = font(size, bold, mono, any('\u2e80' <= char <= '\u9fff' for char in message))
    if limit and face.size(message)[0] > limit:
        while message and face.size(message + "…")[0] > limit:
            message = message[:-1]
        message += "…"
    label = face.render(message, True, color)
    if align == "right":
        x -= label.get_width()
    elif align == "center":
        x -= label.get_width()//2
    screen.blit(label, (x, y))


def box(screen, rect, fill=PANEL, border=BORDER, radius=13):
    pg.draw.rect(screen, fill, rect, border_radius=radius)
    if border:
        pg.draw.rect(screen, border, rect, 1, border_radius=radius)


def array_surface(array, style="image"):
    a = np.asarray(array)
    if a.ndim == 2:
        if style == "signed":
            scale = max(1e-10, float(np.percentile(np.abs(a), 99.75)))
            strength = np.clip(a/scale, -1, 1)
            rgb = np.broadcast_to((16, 30, 44), (*a.shape, 3)).astype(float).copy()
            rgb += np.maximum(0, strength)[:, :, None] * (84, 221, 192)
            rgb += np.maximum(0, -strength)[:, :, None] * (222, 123, 77)
        elif style == "heat":
            values = np.clip(a / max(float(a.max()), 1e-10), 0, 1)
            rgb = np.stack((12 + 224*values**1.5, 22 + 170*values,
                            39 + 104*values - 16*values**2), axis=-1)
        else:
            values = np.clip(a, 0, 1) * 255
            rgb = np.repeat(values[:, :, None], 3, axis=-1)
        a = np.uint8(rgb)
    return pg.surfarray.make_surface(np.ascontiguousarray(a.swapaxes(0, 1)))


def fit_array(screen, array, rect, *, style="image", smooth=False):
    view = array if isinstance(array, pg.Surface) else array_surface(array, style)
    target = pg.Rect(rect)
    placed = view.get_rect().fit(target)
    if placed.w < 1 or placed.h < 1:
        placed = pg.Rect(target.centerx, target.centery, max(1, placed.w), max(1, placed.h))
    scale = pg.transform.smoothscale if smooth else pg.transform.scale
    screen.blit(scale(view, placed.size), placed)


def image_style(name):
    if name in ("Ix", "Iy", "Smoothed Ixy"):
        return "signed"
    if name == "Harris 0–1000":
        return "heat"
    return "image"


def maze_rgb(maze):
    walls = maze.walls if getattr(maze, "solid", None) is None else maze.solid
    rgb = np.empty((*walls.shape, 3), np.uint8)
    rgb[walls] = (50, 80, 99)
    rgb[~walls] = (10, 24, 33)
    scale = len(walls)//maze.size
    for (y, x), color in ((maze.start, CYAN), (maze.exit, AMBER)):
        rgb[y*scale:(y+1)*scale, x*scale:(x+1)*scale] = color
    return rgb


def photo_wall_overlay(image, maze):
    """Composite the actual wall grid in the photo's coordinate system."""
    height, width = image.edges.shape
    # Same pixel-to-sample mapping as the directional Canny masks.
    solid = maze.walls if getattr(maze, "solid", None) is None else maze.solid
    rows = np.arange(height)*len(solid)//height
    cols = np.arange(width)*len(solid)//width
    walls = solid[rows[:, None], cols]
    rgb = image.rgb.astype(np.float32)*.68
    rgb[walls] = .5*rgb[walls]+.5*np.asarray(CYAN)
    rgb[image.edges] = AMBER
    return array_surface(rgb.astype(np.uint8))


def sonar_rgb(labels, strength=None):
    rgb = np.empty((*labels.shape, 3), np.uint8)
    rgb[:] = (3, 7, 13)
    if strength is None:
        strength = np.ones(labels.shape)
    alpha = .43 + .57*np.clip(np.abs(strength)/1.8, 0, 1)
    free, wall = labels == 0, labels == 1
    rgb[free] = (np.asarray((21, 82, 112)) * alpha[free, None]).astype(np.uint8)
    rgb[wall] = (np.asarray((109, 251, 235)) * alpha[wall, None]).astype(np.uint8)
    return rgb


def bat(screen, center, radius, angle=0, color=CYAN, glow=True):
    # Silhouette points face right in their local coordinate system.
    points = [(-.42, -1), (-.26, -.53), (.07, -.57), (.31, -.15),
              (.54, -.28), (.43, -.07), (.58, 0), (.43, .07), (.54, .28),
              (.31, .15), (.07, .57), (-.26, .53), (-.42, 1),
              (-.48, .65), (-.24, .43), (-.47, .23), (-.22, .09), (-.56, 0),
              (-.22, -.09), (-.47, -.23), (-.24, -.43), (-.48, -.65)]
    cx, cy = center
    c, s = cos(angle), sin(angle)
    if glow:
        diameter = max(4, int(radius*4))
        aura = pg.Surface((diameter, diameter), pg.SRCALPHA)
        for layer in range(9, 1, -1):
            pg.draw.circle(aura, (*color, 9+(9-layer)*3),
                           (diameter//2, diameter//2), int(radius*layer*.18))
        screen.blit(aura, (cx-diameter//2, cy-diameter//2))
    coords = [(round(cx + radius*(x*c-y*s)), round(cy + radius*(x*s+y*c))) for x, y in points]
    pg.draw.polygon(screen, color, coords)
    pg.draw.aalines(screen, (218, 255, 250), True, coords)


def series(screen, rect, title, x, y, suffix="", color=CYAN, peaks=(), marks=(),
           rejected=(), overlay=None):
    rect = pg.Rect(rect)
    box(screen, rect)
    text(screen, title, rect.x+13, rect.y+7, 16, TEXT, bold=True)
    chart = rect.inflate(-26, -53)
    chart.y = rect.y+38
    x, y = np.asarray(x), np.asarray(y)
    if not len(x) or chart.h < 8:
        return
    xmin, xmax = float(x[0]), max(float(x[-1]), float(x[0]) + 1e-10)
    low, high = float(y.min()), float(y.max())
    if high <= low:
        low, high = low - .001, high + .001
    margin = .055 * (high - low)
    low, high = low-margin, high+margin

    def sx(value):
        return chart.x+(value-xmin)/(xmax-xmin)*(chart.w-1)

    def sy(value):
        return chart.bottom-1-(value-low)/(high-low)*(chart.h-1)

    for fraction in (.25, .5, .75):
        gy = round(chart.y + chart.h*fraction)
        gx = round(chart.x + chart.w*fraction)
        pg.draw.line(screen, BORDER, (chart.left, gy), (chart.right, gy))
        pg.draw.line(screen, BORDER, (gx, chart.y), (gx, chart.bottom))
    if low < 0 < high:
        pg.draw.line(screen, (45, 81, 96), (chart.left, sy(0)), (chart.right, sy(0)))
    previous_clip = screen.get_clip()
    screen.set_clip(chart)
    for mark in marks:
        xx = round(sx(mark))
        pg.draw.line(screen, AMBER, (xx, chart.top), (xx, chart.bottom))
    if len(x) > chart.w * 2:
        bins = np.linspace(0, len(x), chart.w + 1, dtype=int)
        for a, b in zip(bins[:-1], bins[1:]):
            samples = y[a:b]
            xx = sx(x[(a+b-1)//2])
            pg.draw.line(screen, color, (round(xx), round(sy(samples.min()))),
                         (round(xx), round(sy(samples.max()))))
    elif len(x) > 1:
        pg.draw.aalines(screen, color, False,
                        np.column_stack((sx(x), sy(y))).tolist())
    if overlay is not None and len(x) > 1:
        pg.draw.aalines(screen, (166, 108, 181), False,
                        np.column_stack((sx(x[::2]), sy(overlay[::2]))).tolist())
    for px, py in peaks:
        pg.draw.circle(screen, AMBER, (round(sx(px)), round(sy(py))), 4)
    for px, py in rejected:
        pg.draw.circle(screen, (206, 147, 240), (round(sx(px)), round(sy(py))), 3, 1)
    screen.set_clip(previous_clip)
    text(screen, f"{xmin:.2g}{suffix}", chart.x, rect.bottom-19, 12, FAINT, mono=True)
    text(screen, f"{xmax:.3g}{suffix}", chart.right, rect.bottom-19, 12, FAINT,
         mono=True, align="right")


def acoustic_plots(screen, analysis, filtered, x, y, w, height=153, truth=(), *, voice=False, inverse=False):
    gap = 12
    unit = (w-2*gap)//3
    meta = analysis.receiver
    tx = np.arange(len(analysis.transmit))/meta.fs*1000
    rx = (np.arange(len(analysis.received))-meta.pre_samples)/meta.fs*1000
    freq = np.fft.rfftfreq(len(filtered.processed), 1/meta.fs)/1000
    spectrum = np.abs(np.fft.rfft(filtered.processed))
    db = np.maximum(-90, 20*np.log10(np.maximum(spectrum/max(spectrum.max(), 1e-12), 1e-8)))
    lags = analysis.lags/meta.fs*1000
    selected = (analysis.lags >= 0) & (analysis.lags <= meta.max_lag)
    peaks = [(hit.delay*1000, hit.peak) for hit in analysis.detections]
    lag_index = {int(lag): i for i, lag in enumerate(analysis.lags)}
    rejected = [(lag*1000/meta.fs, analysis.correlation[lag_index[lag]])
                for lag in analysis.rejected]
    marks = [distance*2000/343 for distance in truth]
    series(screen, (x, y, unit, height), "Transmitted recording" if voice else "Transmitted chirp",
           tx, analysis.transmit, " ms")
    series(screen, (x+unit+gap, y, unit, height), "Received echo", rx, analysis.received,
           " ms", ICE)
    title = "Whitened output" if voice and filtered.cfar is not None else "Band-pass output"
    series(screen, (x+2*(unit+gap), y, unit, height), "Wiener response" if inverse else title,
           filtered.lags/meta.fs*1000 if inverse else rx, filtered.processed, " ms", CYAN)
    y += height+gap
    series(screen, (x, y, unit, height), "FFT magnitude · relative dB", freq, db, " kHz", ICE)
    series(screen, (x+unit+gap, y, 2*unit+gap, height),
           "Inverse score · positive lag" if inverse and analysis.filtered else "Cross-correlation · positive lag",
           lags[selected], analysis.correlation[selected], " ms", CYAN, peaks, marks, rejected,
           analysis.cfar[selected] if analysis.cfar is not None else None)


def hero():
    size = 668, 606
    result = pg.Surface(size)
    h, w = size[1], size[0]
    yy, xx = np.mgrid[:h, :w]
    distance = np.hypot((xx-338)/1.2, (yy-285)*1.05)
    focus = np.maximum(0, 1-distance/355)
    rgb = np.stack((8+focus*6, 19+focus*28, 29+focus*29), axis=-1).astype(np.uint8)
    pg.surfarray.blit_array(result, rgb.swapaxes(0, 1))
    for xx in range(18, w, 28):
        pg.draw.line(result, (17, 43, 56), (xx, 0), (xx, h))
    for yy in range(18, h, 28):
        pg.draw.line(result, (17, 43, 56), (0, yy), (w, yy))
    cx, cy = 334, 279
    radii = (84, 131, 177, 223, 270)
    for idx, radius in enumerate(radii):
        points = []
        for theta in np.linspace(0, 2*pi, 440, endpoint=False):
            r = radius*(1 + .026*sin(theta*7+idx*.61)+.018*sin(theta*13-idx*.64))
            points.append((cx+r*cos(theta), cy+r*sin(theta)))
        pg.draw.aalines(result, (30+idx*3, 78+idx*5, 89+idx*6), True, points)
    for radius, start, end in ((84, .08, 1.03), (131, -.42, .66), (177, -.1, 1.03),
                               (223, .28, .82), (270, -.56, .27)):
        points = [(cx+radius*cos(theta), cy+radius*sin(theta))
                  for theta in np.linspace(start, end, 90)]
        pg.draw.lines(result, (46, 175, 166), False, points, 2)
    for radius, theta in ((223, .82), (270, .27), (177, 1.04), (131, -.42),
                          (223, 2.72), (270, 3.77), (177, 4.29)):
        px, py = int(cx+radius*cos(theta)), int(cy+radius*sin(theta))
        pg.draw.circle(result, (24, 75, 86), (px, py), 9)
        pg.draw.circle(result, CYAN, (px, py), 3)
    bat(result, (cx, cy), 68, -.38)
    return result

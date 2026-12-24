"""Ground-truth-facing acoustic simulation. Returns waveforms, not walls, to DSP."""

from dataclasses import dataclass
from math import cos, floor, inf, isclose, sin

import numpy as np

from .audio import Receiver
from .geometry import obstacles
from .config import METRES_PER_CELL, SPEED_OF_SOUND


@dataclass(frozen=True)
class Target:
    distance: float
    reflection: float = .85


@dataclass(frozen=True)
class Capture:
    samples: np.ndarray
    receiver: Receiver
    distances: tuple[float, ...]
    snr_db: float | None


def attenuation(distance, reflection):
    return reflection / (1 + .42 * distance**1.45)


def receive(pulse, fs, angle, reach, targets, snr, rng, interference=0.0, *, noise_rms=None):
    """Synthesize delayed overlapping copies. SNR references active echo samples."""
    if reach <= 0 or fs <= 0 or not 0 <= interference <= 1:
        raise ValueError("Invalid receiver settings.")
    cap = round(2 * reach * fs / SPEED_OF_SOUND)
    guard = max(64, round(.002 * fs))
    clean = np.zeros(len(pulse) + cap + 2*guard, dtype=float)
    active = np.zeros_like(clean, dtype=bool)
    distances = []
    for target in targets:
        if not 0 <= target.distance <= reach:
            continue
        delay = round(2 * target.distance * fs / SPEED_OF_SOUND)
        segment = slice(guard + delay, guard + delay + len(pulse))
        clean[segment] += attenuation(target.distance, target.reflection) * pulse
        active[segment] = True
        distances.append(target.distance)
    actual_snr = None
    samples = clean.copy()
    if snr is not None or (noise_rms is not None and noise_rms > 0):
        noise = rng.standard_normal(len(clean))
        if interference:
            t = np.arange(len(noise)) / fs
            noise = (1 - interference)*noise + interference*np.sqrt(2)*np.sin(2*np.pi*60*t)
        if active.any():
            ref_power = float(np.mean(clean[active]**2))
            mask = active
        else:
            ref_power = attenuation(reach, .85)**2 * float(np.mean(pulse**2))
            mask = slice(None)
        if noise_rms is None:
            noise *= np.sqrt(ref_power * 10**(-snr/10) / np.mean(noise[mask]**2))
        else:
            noise *= noise_rms / np.sqrt(np.mean(noise**2))
        samples += noise
        if active.any() and ref_power > 0:
            actual_snr = float(10 * np.log10(ref_power / np.mean(noise[active]**2)))
    return Capture(samples, Receiver(fs, angle, cap, guard), tuple(distances), actual_snr)


def first_wall(walls, position, angle, reach, *, with_cell=False):
    """Intersect the physical surface, returning logical material coordinates."""
    walls, detail = obstacles(walls)
    step = METRES_PER_CELL / detail
    px, py = np.asarray(position) / step
    x, y = floor(px), floor(py)
    dx, dy = cos(angle), sin(angle)
    step_x = 1 if dx >= 0 else -1
    step_y = 1 if dy >= 0 else -1
    delta_x = abs(1/dx) if abs(dx) > 1e-12 else inf
    delta_y = abs(1/dy) if abs(dy) > 1e-12 else inf
    next_x = ((x+1-px) if step_x == 1 else (px-x)) * delta_x if delta_x != inf else inf
    next_y = ((y+1-py) if step_y == 1 else (py-y)) * delta_y if delta_y != inf else inf
    h, w = walls.shape

    def solid(row, col):
        return not (0 <= row < h and 0 <= col < w) or walls[row, col]

    def hit(distance, row, col):
        metres = distance * step
        return (metres, row // detail, col // detail) if with_cell else metres

    if solid(y, x):
        return None
    while min(next_x, next_y) * step <= reach:
        if isclose(next_x, next_y, abs_tol=1e-10):
            if solid(y, x + step_x):
                return hit(next_x, y, x+step_x)
            if solid(y+step_y, x):
                return hit(next_y, y+step_y, x)
            x, y, distance = x + step_x, y + step_y, next_x
            next_x, next_y = next_x + delta_x, next_y + delta_y
        elif next_x < next_y:
            x, distance = x + step_x, next_x
            next_x += delta_x
        else:
            y, distance = y + step_y, next_y
            next_y += delta_y
        if solid(y, x):
            return hit(distance, y, x)
    return None


class Environment:
    def __init__(self, walls, reflectivity=None, pole=None):
        self._walls = walls
        self._reflectivity = getattr(walls, "reflectivity", None) if reflectivity is None else reflectivity
        self._pole = getattr(walls, "pole", None) if pole is None else pole

    def capture(self, position, angle, reach, pulse, fs, snr, rng, *, noise_rms=None):
        distance = first_wall(self._walls, position, angle, reach)
        targets = () if distance is None else (Target(distance),)
        return receive(pulse, fs, angle, reach, targets, snr, rng, noise_rms=noise_rms)

    def multipath(self, position, angle, reach):
        """Image paths for a reflecting corridor, distances are half-path."""
        from .dsp.channel import Path
        primary = self.paths(position, angle, reach)
        if not primary:
            return ()
        wall, = primary
        paths = [wall]
        # A wall return also reflected in the floor or ceiling.
        # Fixed bat height 0.9 m in a 2.5 m high passage.
        for height, gain in ((.9, .62), (1.6, .48)):
            d = float(np.hypot(wall.distance, height))
            if d <= reach:
                paths.append(Path(d, gain*wall.reflectivity, .5*(1+wall.pole)))
        # Retracing backscatter, followed by a second wall behind the bat.
        rear = self.paths(position, angle+np.pi, reach-wall.distance)
        if rear:
            back, = rear
            d = wall.distance+back.distance
            if d <= reach:
                paths.append(Path(d, wall.reflectivity*back.reflectivity*.65,
                                  max(wall.pole, back.pole)))
        return tuple(sorted(paths, key=lambda p:p.distance))

    def paths(self, position, angle, reach):
        from .dsp.channel import Path
        hit = first_wall(self._walls, position, angle, reach, with_cell=True)
        if hit is None:
            return ()
        distance, y, x = hit
        if (self._reflectivity is None or not 0 <= y < self._reflectivity.shape[0]
                or not 0 <= x < self._reflectivity.shape[1]):
            return (Path(distance),)
        pole = .05 if self._pole is None else float(self._pole[y, x])
        return (Path(distance, float(self._reflectivity[y, x]), pole),)

"""Game state and collision checks. The renderer draws only the public sonar state."""

from dataclasses import dataclass
from math import floor, hypot

import numpy as np

from .acoustics import Environment
from .config import METRES_PER_CELL, MODES, NOISE_LEVELS
from .geometry import obstacles
from .mapping import Fusion
from .metrics import image_metrics
from .sonar import sweep

BAT_RADIUS = .108
SPEED = 1.43
HIT_COOLDOWN = .8


def cell_center(cell):
    y, x = cell
    return (x + .5)*METRES_PER_CELL, (y + .5)*METRES_PER_CELL


def collides(walls, x, y):
    walls, detail = obstacles(walls)
    r, scale = BAT_RADIUS, METRES_PER_CELL / detail
    h, w = walls.shape
    for row in range(floor((y-r)/scale), floor((y+r)/scale)+1):
        for col in range(floor((x-r)/scale), floor((x+r)/scale)+1):
            if not (0 <= row < h and 0 <= col < w):
                return True
            if walls[row, col]:
                near_x = min(max(x, col*scale), (col+1)*scale)
                near_y = min(max(y, row*scale), (row+1)*scale)
                if hypot(x-near_x, y-near_y) <= r:
                    return True
    return False


@dataclass
class Wave:
    position: tuple
    angle: float
    arc: int
    reach: float
    mode: str
    age: float = 0
    lifetime: float = .64


class Game:
    def __init__(self, maze, difficulty, *, noise="Difficulty", seed=1042,
                 kernel=3, morphology="Closing"):
        self._maze = maze
        self._environment = Environment(maze)
        self._difficulty = difficulty
        self._noise = NOISE_LEVELS[difficulty.noise if noise == "Difficulty" else noise]
        self._rng = np.random.default_rng(seed)
        self._kernel, self._morphology = kernel, morphology
        self.size = maze.size
        self.position = cell_center(maze.start)
        self.aim = 0.0
        self.fusion = Fusion(maze.size)
        self.health = difficulty.health
        self.energy = difficulty.energy
        self.elapsed = 0.0
        self.scans = self.collisions = 0
        self.current_mode = "Normal"
        self.last_scan = None
        self.waves = []
        self.hit_cooldown = self.scan_cooldown = 0.0
        self.status = "playing"
        self.message = ""
        self.message_time = 0.0

    @property
    def max_health(self):
        return self._difficulty.health

    @property
    def max_energy(self):
        return self._difficulty.energy

    def notify(self, text, duration=1.2):
        self.message, self.message_time = text, duration

    def tick(self, dt, motion=(0, 0)):
        if self.status != "playing":
            return
        dt = min(max(dt, 0), .05)
        self.elapsed += dt
        self.energy = min(self.max_energy, self.energy + self._difficulty.regeneration*dt)
        self.hit_cooldown = max(0, self.hit_cooldown-dt)
        self.scan_cooldown = max(0, self.scan_cooldown-dt)
        self.message_time = max(0, self.message_time-dt)
        for wave in self.waves:
            wave.age += dt
        self.waves = [wave for wave in self.waves if wave.age < wave.lifetime]
        mx, my = motion
        length = hypot(mx, my)
        if length:
            x, y = self.position
            speed = SPEED * dt / max(1, length)
            blocked_x = bool(mx) and collides(self._maze, x + mx*speed, y)
            if not blocked_x:
                x += mx*speed
            blocked_y = bool(my) and collides(self._maze, x, y + my*speed)
            if not blocked_y:
                y += my*speed
            self.position = x, y
            if (blocked_x or blocked_y) and not self.hit_cooldown:
                self.health -= 1
                self.collisions += 1
                self.hit_cooldown = HIT_COOLDOWN
                self.notify("Wall impact", .7)
                if not self.health:
                    self.status = "loss"
                    return
        x, y = self.position
        if (floor(y/METRES_PER_CELL), floor(x/METRES_PER_CELL)) == self._maze.exit:
            self.status = "victory"

    def fire(self, mode_name):
        if self.status != "playing" or self.scan_cooldown:
            return None
        mode = MODES[mode_name]
        if self.energy < mode.cost:
            self.notify("Recharging sonar")
            return None
        scan = sweep(self._environment, self.size, self.position, self.aim,
                     mode, self._noise, self._rng, kernel=self._kernel,
                     morphology=self._morphology)
        self.energy -= mode.cost
        self.scans += 1
        self.current_mode, self.last_scan = mode_name, scan
        self.scan_cooldown = .24
        self.fusion.update(scan.stages.maps[scan.selected])
        self.waves.append(Wave(self.position, self.aim, mode.arc, mode.reach, mode_name))
        return scan

    def report(self):
        if self.status == "playing":
            raise RuntimeError("Results unlock only after victory or game over.")
        metrics = image_metrics(self._maze, self.fusion.labels, self.fusion.observed)
        score = round(max(0, 1000 * (self.status == "victory") + 65*self.health
                          + 100*(metrics["iou"] or 0) + 100*metrics["coverage"]
                          - 2*self.elapsed - 3*self.scans - 28*self.collisions))
        return self._maze, metrics, score

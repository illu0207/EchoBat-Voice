"""Flight state for the live-input edition with separate presentation modes."""

from collections import deque
from dataclasses import dataclass
from functools import partial
from math import atan2, hypot

import numpy as np

from .audio import Detection
from .config import DIFFICULTIES
from .dsp.template import trim
from .game import Game, HIT_COOLDOWN
from .maze import shortest_route
from .monsters import cell, center, occluded, path_from_position, spawn
from .strategy import describe
from .quest import Quest, pulse_profile
from .voice import Voice
from .voice_sonar import NOISE_RMS, VOICE_MODES, voice_sweep


@dataclass
class DemoOptions:
    walls: bool = True
    exit: bool = True
    monsters: bool = True
    hearing: bool = True
    rays: bool = True
    true_points: bool = True
    estimated_points: bool = True
    estimated_map: bool = True
    shortest: bool = False
    freeze_monsters: bool = False
    freeze_player: bool = False
    infinite_health: bool = False
    infinite_energy: bool = False
    disable_timer: bool = False


@dataclass
class VoicePulse:
    position: tuple
    angle: float
    arc: int
    rms: float
    envelope: tuple[float, ...]
    heard_radius: float
    ambiguity: float | None
    resolution: float = .03
    reach: float = 0.
    age: float = 0.
    lifetime: float = 1.1
    bandwidth: float = 0.
    duration: float = 0.
    centroid: float = 0.
    sidelobe: float = 0.
    echoes: tuple[tuple[float, Detection | None], ...] | None = None


class VoiceGame(Game):
    def __init__(self, maze, difficulty, *, demo=False, offline=False, blind=False,
                 noise="Difficulty", kernel=3, morphology="Closing", quest=False):
        super().__init__(maze, DIFFICULTIES[difficulty], kernel=kernel, morphology=morphology)
        self.noise = DIFFICULTIES[difficulty].noise if noise == "Difficulty" else noise
        self.demo = demo
        self.offline = offline
        self.blind = blind
        self.assisted = demo
        self._map_preview = False
        self.options = DemoOptions()
        self.scan_mode = "Directional"
        self.filtering = True
        self.adaptive = False
        self.multipath = True
        self.enhancement = False
        self.successful = self.failed = self.monster_hits = 0
        self.beams_accepted = self.beams_attempted = 0
        self.monsters = spawn(maze, ("Easy", "Normal", "Hard").index(difficulty)+1)
        self.attack_wait = self.burst = 0.
        self.attack_origin = self.position
        self.crystals = set(getattr(maze, "crystals", ()))
        self.collected = 0
        self.memory_seconds = {"Easy": 40., "Normal": 20., "Hard": 12.}[difficulty]
        self.last_strategy = None
        self.emission_log = []
        self._history = deque(maxlen=5)
        self._last_truth = ()
        self._route = None
        self.pending = False
        self._pending_pulse = None
        self.quest = Quest(self,difficulty) if quest and not blind else None
        self.attack_radius = 1.5
        if self.quest:
            self.crystals.clear()
            self.quest.view(self)
        self.published_settings = (self.filtering, self.enhancement)

    def toggle_demo(self):
        self.demo = not self.demo
        self._map_preview = False
        self.assisted |= self.demo

    @property
    def full_map_visible(self):
        return self.options.walls if self.demo else self._map_preview

    def toggle_full_map(self):
        if self.demo:
            self.options.walls = not self.options.walls
        else:
            self._map_preview = not self._map_preview
            self.assisted |= self._map_preview

    def full_map_view(self):
        return self._maze if self.full_map_visible else None

    def demo_view(self):
        if not self.demo:
            return None
        path = None
        if self.options.shortest:
            if self._route is None:
                self._route = shortest_route(self._maze)
            path = self._route
        return self._maze, self.monsters, self._last_truth, path

    def replay(self):
        """A cached analysis pair uses exactly the same captured receive buffers."""
        return tuple(self._history) if self.demo else ()

    def fire(self, mode_name):
        raise RuntimeError("Voice flight requires a captured Voice segment.")

    def begin(self, source: Voice):
        if self.status != "playing" or not isinstance(source, Voice):
            return None
        if source.origin != "Live microphone" and not self.offline:
            return None
        mode = VOICE_MODES[self.scan_mode]
        noise = NOISE_RMS[self.noise]
        template = trim(source.samples, source.fs, source.floor, preprocessed=True)
        strategy = (pulse_profile if self.quest else describe)(template, source.floor, source.peak, mode, noise)
        self.last_strategy = strategy
        for item in self.monsters:
            item.hear(self._maze, self.position, source.rms, strategy.heard_radius)
        if self.pending or self.scan_cooldown:
            return None
        free_charge = self.demo and self.options.infinite_energy
        if self.energy < strategy.cost and not free_charge:
            self.notify("Too little energy · creatures can still hear the sound")
            return None
        position, aim = self.position, self.aim
        self.energy = self.max_energy if free_charge else self.energy - strategy.cost
        self.emission_log.append({"time_s": self.elapsed, "mode": self.scan_mode,
                                  "adaptive": self.adaptive,
                                  "rms": source.rms, "bandwidth_hz": template.bandwidth,
                                  "duration_ms": template.seconds*1000,
                                  "sidelobe": template.sidelobe, "input_db": strategy.input_db,
                                  "shape_band": ("short broadband" if template.seconds < .06 and
                                                 template.bandwidth >= 1600 else
                                                 "narrow or periodic" if template.bandwidth < 900 or
                                                 template.sidelobe > .5 else "mixed"),
                                  "reach_m": strategy.reach})
        self.scans += 1
        self.scan_cooldown = .30
        self.pending = True
        # Snapshot all settings with the physical emission. Later UI toggles only preview it.
        choices = (self.filtering, self.enhancement)
        seed = int(self._rng.integers(0, 2**32))
        envelope = tuple(float(np.sqrt(np.mean(block**2)))
                         for block in np.array_split(template.samples, 16)
                         if block.size)
        self._pending_pulse = VoicePulse(position, aim, mode.arc, source.rms, envelope,
                                         strategy.heard_radius, strategy.ambiguity_metres,
                                         strategy.resolution, strategy.reach)
        pulse = self._pending_pulse
        pulse.lifetime = 1.52
        pulse.bandwidth = template.bandwidth
        pulse.duration = template.seconds
        pulse.centroid = template.centroid
        pulse.sidelobe = template.sidelobe
        self.target_snapshot = [m.position for m in self.monsters]
        self.waves.append(self._pending_pulse)
        job = partial(voice_sweep, self._environment, self.size, position, aim, mode,
                      source, noise, seed, kernel=self._kernel, morphology=self._morphology,
                      emission=(template, strategy), adaptive=self.adaptive, multipath=self.multipath)
        return choices, job

    def publish(self, result, settings):
        self.pending = False
        pulse, self._pending_pulse = self._pending_pulse, None
        if self.status != "playing":
            return
        scan, truth = result
        if pulse is not None:
            pulse.echoes = tuple((beam.receiver.angle, beam.first)
                                 for beam in scan.beams(settings[0]))
            pulse.age = 0.
            if not any(visible is pulse for visible in self.waves):
                self.waves.append(pulse)
        self.last_scan, self._last_truth = scan, truth
        self.published_settings = settings
        self._history.appendleft((scan, truth, settings))
        if not self.quest:
            self.fusion.update(scan.variants[settings])
        accepted = scan.hits(settings[0])
        self.beams_accepted += accepted
        self.beams_attempted += scan.mode.count
        self.successful += bool(accepted)
        self.failed += not accepted
        self.notify(f"{accepted}/{scan.mode.count} beams accepted"
                    if accepted else "No reliable return", 1.1)

        if self.quest:
            self.quest.observe(self,scan,settings[0],self.target_snapshot)
            self.quest.audit.record(scan,truth)

    def hand_attack(self):
        if self.status != "playing" or self.attack_wait > 0:
            return
        q = self.quest
        self.attack_wait, self.burst = (q.cooldown if q else 2.5), .42
        self.attack_radius = 2.6 if q and q.locks else 1.5
        shield = q and q.shock(self)
        self.attack_origin = self.position
        hits = 0
        for i, monster in enumerate(self.monsters):
            locked = q and i in q.locks
            radius = 2.6 if locked else 1.5
            if (hypot(monster.position[0]-self.position[0], monster.position[1]-self.position[1]) <= radius
                    and not occluded(self._maze, self.position, monster.position)):
                monster.stunned = 4. if locked else 2.
                if q:
                    q.stuns += 1
                    q.locks.pop(i,None)
                hits += 1
        if shield:
            self.notify("Shield broken  /  Collect the last crystal",2)
            return hits+1
        self.notify(f"Shockwave  /  {hits} stunned" if hits else "Shockwave  /  No target in reach", 1.6)
        return hits

    def tick(self, dt, motion=(0, 0)):
        if self.status != "playing":
            return
        dt = min(dt, .05)
        self.attack_wait = max(0., self.attack_wait-dt)
        self.burst = max(0., self.burst-dt)
        if not self.quest:
            self.fusion.balance *= np.exp(-dt/self.memory_seconds)
        options = self.options
        invulnerable = self.demo and options.infinite_health
        elapsed = self.elapsed
        if invulnerable:
            self.health = self.max_health
        if self.demo and options.freeze_player:
            motion = (0, 0)
        health, collisions = self.health, self.collisions
        old = self.position
        super().tick(dt, motion)
        if self.quest:
            self.quest.tick(self,dt,old)
        if self.blind and self.collisions > collisions:
            self.health = health
            self.energy = max(0, self.energy-3)
            if self.status == "loss":
                self.status = "playing"
        if self.demo and options.disable_timer:
            self.elapsed = elapsed
        if invulnerable:
            self.health = self.max_health
            if self.status == "loss":
                self.status = "playing"
        if self.demo and options.infinite_energy:
            self.energy = self.max_energy
        if self.status != "playing":
            return
        reached = cell(self.position)
        if reached in self.crystals:
            self.crystals.remove(reached)
            self.collected += 1
            self.energy = min(self.max_energy, self.energy+12)
            self.notify("Echo crystal · +12 energy")
        for monster in self.monsters:
            if monster.stunned > 0:
                monster.stunned = max(0., monster.stunned-dt)
                continue
            if not (self.demo and options.freeze_monsters):
                monster.update(self._maze, self.position, dt*(self.quest.speed if self.quest else 1.))
            distance = hypot(monster.position[0]-self.position[0],
                             monster.position[1]-self.position[1])
            if (distance <= .195 and not self.hit_cooldown
                    and not occluded(self._maze, self.position, monster.position)):
                self.health -= not invulnerable
                self.hit_cooldown = HIT_COOLDOWN
                self.monster_hits += 1
                if self.quest:
                    monster.stunned = 1.6
                    self.hit_cooldown = 1.65
                self.notify("Creature contact", .8)
                if not self.health:
                    self.status = "loss"
                    return

    def report(self):
        if self.quest and self.status != "playing":
            # Score the settings at acquisition, never a later preview.
            self.fusion = self.quest.scored
            self.quest.report_data=self.quest.audit.summary(self._maze,self.quest.maps)
        return super().report()

    def nearest_audio(self):
        if not self.monsters:
            return None
        px, py = self.position
        options = []
        for monster in self.monsters:
            if monster.stunned > 0:
                continue
            path = path_from_position(self._maze, self.position, cell(monster.position))
            if len(path) < 2:
                point = monster.position
                distance = hypot(point[0]-px, point[1]-py)
            else:
                point = center(path[1])
                distance = hypot(point[0]-px, point[1]-py)+(len(path)-2)*.5
            options.append((distance, atan2(point[1]-py, point[0]-px)-self.aim,
                            occluded(self._maze, self.position, monster.position),
                            monster.state == "Chase"))
        return min(options, default=None)

    def blind_cues(self, rng, *, beacon=False):
        from .blind import exit_cue, wall_cue
        if not self.blind:
            return None
        if beacon:
            return exit_cue(self._maze, self.position, self._maze.exit, self.aim)
        return wall_cue(self._maze, self.position, self.aim, rng)

"""Main menu, preview, settings, gameplay, and game analysis."""

from dataclasses import replace
from math import atan2, cos, degrees, pi, sin
from pathlib import Path

import numpy as np
import pygame as pg
from PIL import Image

from .config import DIFFICULTIES, METRES_PER_CELL, MODES, NOISE_LEVELS
from .game import Game
from .imaging import HarrisOptions, SAMPLES, harris, load_rgb, sample_image
from .mapping import MORPHOLOGY
from .maze import generate
from .ui_draw import (
    AMBER, BG, BORDER, CYAN, FAINT, HEIGHT, ICE, MUTED, PANEL, RAISED, RED, TEXT,
    WIDTH, acoustic_plots, array_surface, bat, box, fit_array, font, hero, image_style,
    maze_rgb, sonar_rgb, text,
)

GAME_MAP = pg.Rect(62, 146, 638, 638)


def measure(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def duration(seconds):
    return f"{int(seconds)//60:02d}:{int(seconds)%60:02d}"


class App:
    def __init__(self, *, sound=True, check=False):
        pg.display.init()
        if not pg.font.get_init():
            font.cache_clear()
        pg.font.init()
        self.window = pg.display.set_mode((WIDTH, HEIGHT), pg.RESIZABLE)
        pg.display.set_caption("EchoBat · Echolocation Maze")
        self.screen = pg.Surface((WIDTH, HEIGHT))
        self.clock = pg.time.Clock()
        self.hero = hero()
        self.running = True
        self.scene = "menu"
        self.mouse = (-1, -1)
        self.buttons = {}
        self.options = HarrisOptions()
        self.difficulty = "Normal"
        self.noise = "Difficulty"
        self.size_override = None
        self.blind = False
        self.sound = sound
        self.kernel = 3
        self.morphology = "Closing"
        self.status = ""
        self.path_entry = None
        self.entry_return = "menu"
        self.preview_view = "Corners"
        self.preview_right = "Maze"
        self.sample_index = 0
        self.image_name = SAMPLES[0]
        self.rgb = sample_image(self.image_name)
        self.result_image = None
        self.maze = None
        self.view_surfaces = {}
        self.game = None
        self.pause = False
        self.beam = 0
        self.filtered_view = False
        self.finished = self.won = 0
        self.last_result = None
        self.audio_ready = False
        self.check = check
        from .ui_lab import Laboratory
        self.lab = Laboratory(self)

    @property
    def maze_size(self):
        return self.size_override or DIFFICULTIES[self.difficulty].size

    def route(self, scene):
        self.scene = scene

    def prepare(self):
        if self.result_image is None:
            self.result_image = harris(self.rgb, self.options)
        if self.maze is None:
            self.maze = generate(self.result_image, self.maze_size)
        return self.maze

    def image_view(self, name):
        self.prepare()
        if name not in self.view_surfaces:
            record = self.result_image
            arrays = {"Original": record.rgb, "Grayscale": record.gray,
                      "Ix": record.ix, "Iy": record.iy, "Smoothed Ixy": record.sxy,
                      "Harris 0–1000": record.scaled/1000, "RBinary": record.binary,
                      "Edges": record.edges}
            data = record.overlay() if name == "Corners" else arrays[name]
            self.view_surfaces[name] = array_surface(data, image_style(name))
        return self.view_surfaces[name]

    def set_harris(self, field, value):
        self.options = replace(self.options, **{field: value})
        self.invalidate_image()

    def invalidate_image(self):
        self.result_image = self.maze = None
        self.view_surfaces.clear()
        self.lab.invalidate()

    def update_setting(self, field, value):
        setattr(self, field, value)
        if field in {"difficulty", "size_override"}:
            self.maze = None
        self.lab.invalidate()

    def use_sample(self, name):
        self.rgb, self.image_name = sample_image(name), name
        self.sample_index = SAMPLES.index(name)
        self.status = ""
        self.invalidate_image()

    def next_sample(self):
        self.use_sample(SAMPLES[(self.sample_index+1) % len(SAMPLES)])

    def import_path(self, path):
        try:
            image = load_rgb(path)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            self.status = f"Image could not open. {error}"
            return False
        self.rgb, self.image_name = image, Path(path).name
        self.status = ""
        self.invalidate_image()
        return True

    def browse(self, destination):
        if not self.check:
            try:
                import tkinter as tk
                from tkinter import filedialog
            except ImportError:
                tk = None
            try:
                if tk is None:
                    raise RuntimeError("No native file dialog.")
                root = tk.Tk()
                try:
                    root.withdraw()
                    root.attributes("-topmost", True)
                    path = filedialog.askopenfilename(
                        title="Choose an EchoBat source image",
                        filetypes=[("Image files", "*.png *.jpg *.jpeg")])
                finally:
                    root.destroy()
                if path:
                    self.import_path(path)
                    self.route(destination)
                return
            except (RuntimeError, tk.TclError if tk else RuntimeError):
                pass
        self.entry_return = destination
        self.path_entry = ""
        pg.key.start_text_input()

    def close_entry(self):
        self.path_entry = None
        pg.key.stop_text_input()

    def start(self):
        self.game = Game(self.prepare(), DIFFICULTIES[self.difficulty],
                         noise=self.noise, kernel=self.kernel, morphology=self.morphology)
        self.last_result = None
        self.pause = False
        self.route("play")

    def ping(self, mode):
        scan = self.game.fire(mode)
        if scan is None:
            return
        self.beam = scan.preferred
        self.filtered_view = MODES[mode].enhanced
        if self.sound and not self.check:
            self.play_chirp(scan.beams[0].transmit)

    def play_chirp(self, pulse):
        if not self.audio_ready:
            try:
                pg.mixer.init(frequency=48000, size=-16, channels=1, buffer=512,
                              allowedchanges=0)
            except pg.error:
                self.sound = False
                return
            self.audio_ready = True
        audio = np.asarray(pulse * 20000, dtype=np.int16)
        pg.sndarray.make_sound(audio).play()

    def button(self, label, rect, action, *, primary=False, active=False, key=None,
               size=17, align="center", hint=None):
        rect = pg.Rect(rect)
        hovered = rect.collidepoint(self.mouse) and self.path_entry is None
        fill = (154, 255, 238) if primary and hovered else CYAN if primary else (
            (31, 76, 86) if active or hovered else RAISED)
        border = CYAN if hovered or active else BORDER
        box(self.screen, rect, fill, border, 9)
        color = (6, 34, 37) if primary else TEXT
        x = rect.centerx if align == "center" else rect.x+15
        text(self.screen, label, x, rect.centery - size//2 - 2, size, color,
             bold=primary or active, align=align, limit=rect.w-22)
        if hint:
            text(self.screen, hint, rect.right-15, rect.centery-10, 14,
                 (15, 66, 63) if primary else FAINT, align="right", mono=True)
        self.buttons[key or label] = (rect, action)

    def header(self, tag, title, subtitle, *, back="menu", label="Back to menu"):
        text(self.screen, tag, 48, 23, 14, CYAN, bold=True, mono=True)
        text(self.screen, title, 48, 39, 40, bold=True)
        text(self.screen, subtitle, 50, 94, 17, MUTED, limit=1030)
        if back:
            self.button(label, (1156, 41, 156, 42), lambda: self.route(back))

    def picture(self, rect, title, array, *, note="", style="image", smooth=False):
        rect = pg.Rect(rect)
        box(self.screen, rect)
        text(self.screen, title, rect.x+15, rect.y+10, 17, bold=True)
        view = pg.Rect(rect.x+13, rect.y+41, rect.w-26, rect.h-(74 if note else 54))
        pg.draw.rect(self.screen, (5, 12, 19), view, border_radius=6)
        if array is not None:
            fit_array(self.screen, array, view, style=style, smooth=smooth)
        else:
            text(self.screen, "Preview hidden", view.centerx, view.centery-15, 23, MUTED,
                 align="center")
        if note:
            text(self.screen, note, rect.x+15, rect.bottom-25, 14, MUTED,
                 limit=rect.w-30)

    def choice(self, title, value, rect, values, change, *, identity=None):
        rect = pg.Rect(rect)
        key = identity or title
        box(self.screen, rect)
        text(self.screen, title, rect.x+11, rect.y+5, 14, MUTED, bold=True)
        right = (rect.right-38, rect.y+26, 30, rect.h-34)
        left = (rect.x+8, rect.y+26, 30, rect.h-34)
        pos = values.index(value)
        self.button("‹", left, lambda: change(values[(pos-1) % len(values)]),
                    key=key+"-", size=20)
        self.button("›", right, lambda: change(values[(pos+1) % len(values)]),
                    key=key+"+", size=20)
        if value is None:
            shown = ("Silent" if title == "SNR (dB)" else
                     "No target" if title.startswith("Target distance") else "Auto")
        else:
            shown = f"{value:g}" if isinstance(value, float) else value
        text(self.screen, shown, rect.centerx, rect.y+31, 16, TEXT, mono=True,
             align="center", limit=rect.width-82)

    def control_row(self, entries, y, x=48, width=1264, height=66):
        gap = 10
        step = (width+gap)//len(entries)
        for i, (title, value, values, change) in enumerate(entries):
            self.choice(title, value, (x+i*step, y, step-gap, height), values, change)

    def footer(self, message, color=MUTED):
        pg.draw.line(self.screen, BORDER, (48, 805), (1312, 805))
        text(self.screen, message, 48, 812, 14, color, limit=1264)

    def menu(self):
        screen = self.screen
        text(screen, "DIGITAL SIGNAL PROCESSING LAB", 62, 47, 14, CYAN, bold=True, mono=True)
        text(screen, "EchoBat", 56, 58, 105, TEXT, bold=True)
        text(screen, "An echolocation maze", 63, 178, 31, TEXT, bold=True)
        text(screen, "Turn an image into a cave. Explore it by sound.", 65, 223, 19, MUTED)
        options = (
            ("Start game", self.start, "ENTER"),
            ("Load image", lambda: self.browse("preview"), "PNG / JPG"),
            ("Generate maze", lambda: self.route("preview"), None),
            ("DSP Laboratory", lambda: self.route("lab"), None),
            ("Settings", lambda: self.route("settings"), None),
            ("How to play", lambda: self.route("help"), None),
            ("Exit", lambda: setattr(self, "running", False), "ESC"),
        )
        for i, (label, callback, hint) in enumerate(options):
            self.button(label, (64, 280+i*58, 510, 47), callback, primary=i == 0,
                        size=19, align="left", hint=hint)
        screen.blit(self.hero, (630, 82))
        pg.draw.rect(screen, BORDER, (630, 82, 668, 606), 1)
        box(screen, (654, 597, 620, 69), (7, 20, 29), BORDER)
        text(screen, "ACTIVE IMAGE", 671, 609, 12, FAINT, bold=True, mono=True)
        text(screen, self.image_name, 671, 629, 20, TEXT, bold=True, limit=342)
        text(screen, f"{self.difficulty}  /  {self.maze_size} × {self.maze_size}",
             1252, 629, 17, CYAN, align="right", mono=True)
        self.footer(self.status or "WASD  Move     •     Mouse  Aim     •     Space / Q / E  Scan")

    def harris_controls(self, advanced=False):
        values = [
            ("Threshold", "threshold", (300, 400, 500, 570, 650, 750, 850, 950, 1000)),
            ("Gaussian σ", "sigma", (.65, .9, 1.25, 1.6, 2.1, 2.7, 3.3)),
            ("Harris k", "k", (.02, .03, .04, .05, .06, .08)),
            ("Gradient", "gradient", ("Sobel", "Scharr")),
        ]
        if advanced:
            values += [
                ("Gaussian kernel", "kernel", (3, 5, 7, 9, 11, 15, 19, 25)),
                ("NMS window", "nms", (3, 5, 7, 9, 11, 15)),
                ("Min spacing", "spacing", (3, 5, 8, 12, 16, 24)),
                ("Corner cap", "limit", (20, 60, 120, 240, 400, 650)),
            ]
        return [(label, getattr(self.options, field), choices,
                 lambda value, field=field: self.set_harris(field, value))
                for label, field, choices in values]

    def preview(self):
        maze = self.prepare()
        self.header("IMAGE TO MAZE", "Generate maze",
                    "Image gradients and Harris corners change which walls survive carving.")
        self.button("Load image", (48, 131, 126, 40), lambda: self.browse("preview"))
        self.button("Next sample", (184, 131, 132, 40), self.next_sample)
        self.button("Rebuild", (326, 131, 102, 40), self.invalidate_image)
        self.button("Start game", (1145, 131, 167, 40), self.start, primary=True)
        text(self.screen, self.image_name, 448, 139, 18, CYAN, limit=550)
        self.picture((48, 186, 408, 370), "Original image", self.image_view("Original"),
                     note=f"{self.rgb.shape[1]} × {self.rgb.shape[0]} px", smooth=True)
        self.picture((476, 186, 408, 370), self.preview_view,
                     self.image_view(self.preview_view),
                     note=f"{len(self.result_image.corners)} detected corners",
                     smooth=self.preview_view != "RBinary")
        right = (maze.density if self.preview_right == "Corner density"
                 else None if self.blind else maze_rgb(maze))
        self.picture((904, 186, 408, 370), self.preview_right, right,
                     style="heat" if self.preview_right == "Corner density" else "image",
                     note=("Detected corners per neighborhood" if self.preview_right == "Corner density"
                           else "Blind play enabled" if self.blind else "Cyan  Start   •   Gold  Exit"))
        self.image_tabs(579, 48, 836, self.preview_view, self.select_preview)
        for i, label in enumerate(("Maze", "Corner density")):
            self.button(label, (904+157*i, 579, 146, 36),
                        lambda label=label: setattr(self, "preview_right", label),
                        active=self.preview_right == label, size=15)
        m = maze.metrics
        text(self.screen, f'{maze.size} × {maze.size}   /   {m["dead_ends"]} dead ends   /   '
             f'{m["shortest_path"]} steps to exit   /   {m["wall_density"]:.0%} walls   /   '
             f'{m["connectivity"]:.0%} connected', 50, 635, 18, TEXT, mono=True)
        entries = self.harris_controls() + [
            ("Maze size", self.size_override, (None, 15, 17, 21, 25, 31, 35, 41),
             lambda value: self.update_setting("size_override", value)),
            ("Blind play", "On" if self.blind else "Off", ("Off", "On"),
             lambda value: setattr(self, "blind", value == "On")),
        ]
        self.control_row(entries, 702)
        self.footer(self.status or ("Too few corners. Using seeded Prim maze."
                                     if maze.fallback else "Same image and settings reproduce this maze."),
                    AMBER if maze.fallback or self.status else MUTED)

    def select_preview(self, name):
        self.preview_view = name

    def image_tabs(self, y, x, width, selected, callback):
        labels = ("Original", "Grayscale", "Ix", "Iy", "Smoothed Ixy",
                  "Harris 0–1000", "RBinary", "Corners", "Edges")
        step = (width+7)//len(labels)
        for i, label in enumerate(labels):
            compact = {"Smoothed Ixy": "Smooth Ixy", "Harris 0–1000": "Harris R"}
            shown = compact.get(label, label) if step < 120 else label
            self.button(shown, (x+i*step, y, step-7, 36),
                        lambda label=label: callback(label), active=selected == label,
                        key=f"Image:{label}", size=14)

    def settings(self):
        self.header("PREFERENCES", "Settings", "These settings apply to the next game or maze preview.")
        for i, (name, difficulty) in enumerate(DIFFICULTIES.items()):
            x = 48 + i*428
            box(self.screen, (x, 145, 408, 207), PANEL,
                CYAN if self.difficulty == name else BORDER)
            text(self.screen, name, x+21, 164, 26, bold=True)
            text(self.screen, f"{difficulty.size} × {difficulty.size}   •   {difficulty.noise} noise",
                 x+21, 212, 20, MUTED)
            text(self.screen, f"{difficulty.health} health   •   {difficulty.energy:g} energy",
                 x+21, 246, 17)
            self.button("Selected" if self.difficulty == name else "Select", (x+21, 289, 126, 40),
                        lambda name=name: self.update_setting("difficulty", name),
                        primary=self.difficulty == name, key=f"Difficulty:{name}")
        entries = [
            ("Noise override", self.noise, ("Difficulty", *NOISE_LEVELS),
             lambda value: self.update_setting("noise", value)),
            ("Guide visibility", "Blind" if self.blind else "Preview", ("Preview", "Blind"),
             lambda value: setattr(self, "blind", value == "Blind")),
            ("Chirp sound", "On" if self.sound else "Off", ("Off", "On"),
             lambda value: setattr(self, "sound", value == "On")),
            ("Morphology", self.morphology, MORPHOLOGY,
             lambda value: self.update_setting("morphology", value)),
            ("Morphology kernel", self.kernel, (3, 5),
             lambda value: self.update_setting("kernel", value)),
        ]
        self.control_row(entries, 407)
        box(self.screen, (48, 509, 1264, 154))
        text(self.screen, "Noise and difficulty", 70, 526, 24, bold=True)
        text(self.screen, "Silent removes noise. Low is 30 dB, Medium is 10 dB, and High is 0 dB.",
             70, 568, 18, MUTED)
        text(self.screen, "A manual maze size in Generate maze overrides the difficulty's grid size.",
             70, 604, 18, MUTED)
        self.footer("All ranging runs locally on simulated samples.")

    def help(self):
        self.header("FLIGHT MANUAL", "How to play",
                    "Find the exit before you run out of health. Use echoes to chart a route.")
        box(self.screen, (48, 151, 578, 570))
        controls = (("W / A / S / D", "Fly through the cave"),
                    ("Mouse", "Aim the bat and sonar"),
                    ("Space", "Send a directional scan"),
                    ("Q", "Send a filtered directional scan"),
                    ("E", "Send an all-around scan"),
                    ("Tab", "Inspect the most recent scan"),
                    ("R", "Restart the current maze"),
                    ("Esc", "Pause or resume"))
        for i, (key, action) in enumerate(controls):
            y = 172 + i*66
            box(self.screen, (66, y, 172, 43), RAISED)
            text(self.screen, key, 152, y+10, 15, CYAN, bold=True, align="center", mono=True)
            text(self.screen, action, 260, y+10, 19, TEXT)
        for i, (name, mode) in enumerate(MODES.items()):
            x, y = 650, 151 + i*133
            box(self.screen, (x, y, 662, 113))
            text(self.screen, name, x+18, y+13, 24, bold=True)
            text(self.screen, f"{mode.arc}° sweep  /  {mode.reach:g} m  /  {mode.cost} energy",
                 x+18, y+61, 19, CYAN, mono=True)
        text(self.screen, "Cyan marks returned wall points. Blue marks the path of a valid echo.",
             650, 571, 17, MUTED)
        text(self.screen, "Dark areas are still unknown. Energy recharges while you fly.",
             650, 609, 17, MUTED)
        self.footer("Start with E to see nearby walls, then use Space to look down a corridor.")

    def game_position(self, position):
        scale = GAME_MAP.w/(self.game.size*METRES_PER_CELL)
        return GAME_MAP.x + position[0]*scale, GAME_MAP.y + position[1]*scale

    def gameplay(self):
        game, screen = self.game, self.screen
        self.header("FLIGHT", self.image_name, f"{self.difficulty}  /  Fused sonar map",
                    back=None)
        self.button("DSP analysis", (1028, 43, 140, 40), self.open_analysis)
        self.button("Pause", (1181, 43, 131, 40), self.toggle_pause)
        box(screen, (48, 132, 666, 666))
        fit_array(screen, sonar_rgb(game.fusion.labels, game.fusion.balance), GAME_MAP)
        saved = screen.get_clip()
        screen.set_clip(GAME_MAP)
        for wave in game.waves:
            ox, oy = self.game_position(wave.position)
            progress = np.clip(wave.age/.64, .015, 1)
            scale = GAME_MAP.w/(game.size*METRES_PER_CELL)
            reach = scale*wave.reach*progress
            for ripple, dim in ((1., 1.), (.86, .55)):
                theta = np.linspace(wave.angle-pi*wave.arc/360, wave.angle+pi*wave.arc/360, 92)
                points = [(ox+reach*ripple*cos(a), oy+reach*ripple*sin(a)) for a in theta]
                tint = np.array((88, 209, 198) if wave.mode != "Enhanced" else ICE)
                color = (tint*((1-progress)*.7+.27)*dim).astype(int).tolist()
                pg.draw.aalines(screen, color, False, points)
        x, y = self.game_position(game.position)
        pg.draw.line(screen, (73, 152, 154), (x, y),
                     (x+43*cos(game.aim), y+43*sin(game.aim)), width=1)
        bat(screen, (x, y), 15, game.aim, RED if game.hit_cooldown > .58 else CYAN)
        screen.set_clip(saved)
        self.legend(750, 711)
        box(screen, (735, 132, 577, 225))
        text(screen, "Flight status", 755, 147, 24, bold=True)
        self.bar("HEALTH", game.health, game.max_health, 755, 197, RED, integers=True)
        self.bar("SONAR ENERGY", game.energy, game.max_energy, 755, 269, CYAN)
        box(screen, (735, 371, 577, 122))
        readings = (("TIME", duration(game.elapsed)), ("SCANS", game.scans),
                    ("COLLISIONS", game.collisions),
                    ("RETURNS", game.last_scan.hits if game.last_scan else 0))
        for i, (name, value) in enumerate(readings):
            left = 756+136*i
            text(screen, name, left, 389, 13, MUTED, bold=True, mono=True)
            text(screen, value, left, 416, 31, CYAN if i == 3 else TEXT, mono=True)
        box(screen, (735, 508, 577, 170))
        text(screen, f"Sonar  /  {game.current_mode}", 755, 522, 23, bold=True)
        for i, (name, mode) in enumerate(MODES.items()):
            y = 564+29*i
            text(screen, mode.key, 755, y, 14, CYAN, mono=True)
            text(screen, name, 845, y, 16)
            text(screen, f"{mode.arc}° · {mode.reach:g} m · {mode.cost} energy", 1288, y,
                 15, MUTED, mono=True, align="right")
        if game.message_time > 0:
            text(screen, game.message, 751, 758, 18, AMBER, bold=True)
        self.footer("WASD  Move   •   Tab  Analyze   •   R  Restart   •   Esc  Pause")
        if self.pause:
            self.overlay()

    def legend(self, x, y):
        for offset, color, name in ((0, (3, 7, 13), "Unknown"), (164, (29, 105, 139), "Estimated free"),
                                    (351, CYAN, "Estimated wall")):
            pg.draw.rect(self.screen, color, (x+offset, y+3, 13, 13), border_radius=3)
            pg.draw.rect(self.screen, BORDER, (x+offset, y+3, 13, 13), 1, border_radius=3)
            text(self.screen, name, x+offset+21, y-1, 15, MUTED)

    def bar(self, name, value, maximum, x, y, color, integers=False):
        text(self.screen, name, x, y, 14, MUTED, bold=True, mono=True)
        text(self.screen, f"{int(value) if integers else round(value)} / {int(maximum)}",
             x+529, y, 15, TEXT, mono=True, align="right")
        box(self.screen, (x, y+28, 529, 11), RAISED, None, 5)
        width = round(529*value/maximum)
        if width:
            pg.draw.rect(self.screen, color, (x, y+28, width, 11), border_radius=5)

    def toggle_pause(self):
        self.pause = not self.pause

    def shade(self, alpha=170):
        dim = pg.Surface((WIDTH, HEIGHT), pg.SRCALPHA)
        dim.fill((4, 9, 14, alpha))
        self.screen.blit(dim, (0, 0))
        self.buttons.clear()

    def overlay(self):
        self.shade()
        box(self.screen, (442, 234, 476, 350), PANEL, CYAN, 16)
        text(self.screen, "Paused", 680, 257, 43, bold=True, align="center")
        self.button("Resume", (507, 329, 346, 51), self.toggle_pause, primary=True)
        self.button("Restart", (507, 393, 346, 51), self.start)
        self.button("Main menu", (507, 457, 346, 51), lambda: self.route("menu"))

    def open_analysis(self):
        if not self.pause:
            self.route("analysis")

    def beam_change(self, amount, scan):
        self.beam = (self.beam + amount) % len(scan.raw)

    def beam_strip(self, scan, y, view):
        self.button("‹", (48, y, 41, 38), lambda: self.beam_change(-1, scan), key="Beam-")
        self.button("›", (95, y, 41, 38), lambda: self.beam_change(1, scan), key="Beam+")
        self.button("Raw", (924, y, 107, 38), lambda: setattr(self, "filtered_view", False),
                    active=not self.filtered_view)
        self.button("Band-pass", (1041, y, 136, 38),
                    lambda: setattr(self, "filtered_view", True), active=self.filtered_view)
        hit = view.first
        estimated = (f"{hit.distance:.3f} m  /  {hit.delay*1000:.2f} ms  /  "
                     f"{hit.confidence:.0%} confidence" if hit else "No valid echo")
        text(self.screen, f"Beam {self.beam+1:02d}/{len(scan.raw)}  ·  "
             f"{degrees(view.receiver.angle)%360:.1f}°  ·  {estimated}",
             151, y+8, 17, ICE, mono=True, limit=762)

    def analysis(self):
        game = self.game
        self.header("SIGNAL INSPECTOR", "DSP analysis",
                    "Compare two filters on the same received samples. Left / Right selects a beam.",
                    back="play", label="Resume  ·  Tab")
        scan = game.last_scan
        if scan is None:
            box(self.screen, (48, 150, 1264, 383))
            text(self.screen, "Send a sonar pulse to begin", 680, 301, 28, MUTED, align="center")
            return
        view = (scan.filtered if self.filtered_view else scan.raw)[self.beam]
        self.beam_strip(scan, 127, view)
        acoustic_plots(self.screen, view, scan.filtered[self.beam], 48, 180, 1264, 151)
        cards = ("Raw", "Band-pass", "Denoised", "Morphology", "Fused")
        for i, name in enumerate(cards):
            labels = game.fusion.labels if name == "Fused" else scan.stages.maps[name].labels
            self.picture((48+i*255, 511, 244, 278), name, sonar_rgb(labels))
        self.footer(f"{game.current_mode} scan   •   {scan.hits}/{len(scan.raw)} valid beams"
                    f"   •   Reconstruction {scan.stages.elapsed_ms:.2f} ms")

    def results(self):
        game = self.game
        maze, metrics, score = self.last_result
        won = game.status == "victory"
        self.header("FLIGHT REPORT", "Exit reached" if won else "Game over",
                    f"{self.image_name}  /  {self.difficulty}  /  Score {score:,}")
        self.picture((48, 143, 421, 523), "Fused sonar map",
                     sonar_rgb(game.fusion.labels, game.fusion.balance),
                     note="Final observations")
        self.picture((485, 143, 421, 523), "Reference maze",
                     maze_rgb(maze), note="Cyan  Start   •   Gold  Exit")
        box(self.screen, (922, 143, 390, 523))
        rows = (
            ("Elapsed time", duration(game.elapsed)), ("Sonar scans", game.scans),
            ("Collisions", game.collisions), ("Health", f"{game.health}/{game.max_health}"),
            ("Energy", f"{game.energy:.0f}/{game.max_energy:.0f}"),
            ("Wall IoU (observed)", measure(metrics["iou"], 3)),
            ("Precision / recall", f'{measure(metrics["precision"])} / {measure(metrics["recall"])}'),
            ("Exploration coverage", f'{metrics["coverage"]:.1%}'),
            ("Session completion", f"{self.won}/{self.finished}"),
        )
        for i, (name, value) in enumerate(rows):
            y = 167 + i*51
            text(self.screen, name, 941, y, 18, MUTED)
            text(self.screen, value, 1289, y, 19, CYAN, align="right", mono=True)
            pg.draw.line(self.screen, BORDER, (941, y+33), (1289, y+33))
        self.button("Play again", (48, 690, 198, 46), self.start, primary=True)
        self.button("New maze", (258, 690, 156, 46), lambda: self.route("preview"))
        self.footer("Coverage uses the whole raster. Wall metrics use the observed area.")

    def entry_draw(self):
        self.shade()
        box(self.screen, (280, 268, 800, 314), PANEL, CYAN, 16)
        text(self.screen, "Load image by path", 308, 291, 32, bold=True)
        text(self.screen, "Enter the full path of a PNG, JPG or JPEG file.", 310, 346, 18, MUTED)
        box(self.screen, (309, 390, 740, 48), BG, BORDER)
        text(self.screen, self.path_entry[-92:] + "▏", 321, 404, 16, TEXT, limit=716)
        text(self.screen, self.status, 310, 446, 15, AMBER, limit=738)
        self.button("Open", (309, 500, 130, 43), self.submit_entry, primary=True)
        self.button("Cancel", (451, 500, 120, 43), self.close_entry)

    def submit_entry(self):
        if self.import_path(self.path_entry.strip().strip('"')):
            self.close_entry()
            self.route(self.entry_return)

    def draw(self):
        self.screen.fill(BG)
        self.buttons.clear()
        views = {"menu": self.menu, "preview": self.preview, "settings": self.settings,
                 "help": self.help, "play": self.gameplay, "analysis": self.analysis,
                 "lab": self.lab.draw, "result": self.results}
        views[self.scene]()
        if self.path_entry is not None:
            self.entry_draw()

    def viewport(self):
        w, h = self.window.get_size()
        scale = min(w/WIDTH, h/HEIGHT)
        rect = pg.Rect(0, 0, max(1, round(WIDTH*scale)), max(1, round(HEIGHT*scale)))
        rect.center = w//2, h//2
        return rect

    def logical_pos(self, position):
        rect = self.viewport()
        return ((position[0]-rect.x)*WIDTH/rect.w, (position[1]-rect.y)*HEIGHT/rect.h)

    def event(self, event):
        if event.type == pg.QUIT:
            self.running = False
        elif event.type == pg.MOUSEMOTION:
            self.mouse = self.logical_pos(event.pos)
        elif event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
            self.mouse = self.logical_pos(event.pos)
            for rect, action in reversed(list(self.buttons.values())):
                if rect.collidepoint(self.mouse):
                    action()
                    break
        elif event.type == pg.TEXTINPUT and self.path_entry is not None:
            self.path_entry += event.text
        elif event.type == pg.KEYDOWN:
            self.key(event)
        elif event.type == pg.WINDOWFOCUSLOST and self.scene == "play":
            self.pause = True

    def key(self, event):
        key = event.key
        if self.path_entry is not None:
            if key == pg.K_ESCAPE:
                self.close_entry()
            elif key == pg.K_BACKSPACE:
                self.path_entry = self.path_entry[:-1]
            elif key in (pg.K_RETURN, pg.K_KP_ENTER):
                self.submit_entry()
            return
        if self.scene == "play":
            if key == pg.K_ESCAPE:
                self.toggle_pause()
            elif key == pg.K_r:
                self.start()
            elif not self.pause:
                if key == pg.K_TAB:
                    self.open_analysis()
                elif key in (pg.K_SPACE, pg.K_q, pg.K_e):
                    self.aim_from_mouse()
                    self.ping({pg.K_SPACE: "Normal", pg.K_q: "Enhanced", pg.K_e: "360°"}[key])
        elif self.scene == "analysis":
            if key in (pg.K_TAB, pg.K_ESCAPE):
                self.route("play")
            elif self.game.last_scan and key in (pg.K_LEFT, pg.K_RIGHT):
                self.beam_change(-1 if key == pg.K_LEFT else 1, self.game.last_scan)
        elif key == pg.K_ESCAPE:
            if self.scene == "menu":
                self.running = False
            else:
                self.route("menu")
        elif self.scene in ("menu", "result") and key == pg.K_RETURN:
            self.start()

    def aim_from_mouse(self):
        if GAME_MAP.collidepoint(self.mouse):
            x, y = self.game_position(self.game.position)
            self.game.aim = atan2(self.mouse[1]-y, self.mouse[0]-x)

    def update(self, seconds):
        if self.scene == "play" and not self.pause:
            keys = pg.key.get_pressed()
            self.aim_from_mouse()
            self.game.tick(seconds, (keys[pg.K_d]-keys[pg.K_a], keys[pg.K_s]-keys[pg.K_w]))
            if self.game.status != "playing":
                self.last_result = self.game.report()
                self.finished += 1
                self.won += self.game.status == "victory"
                self.route("result")

    def present(self):
        viewport = self.viewport()
        self.window.fill(BG)
        image = self.screen if viewport.size == self.screen.get_size() else (
            pg.transform.smoothscale(self.screen, viewport.size))
        self.window.blit(image, viewport.topleft)
        pg.display.flip()

    def loop(self):
        try:
            self.draw()
            self.present()
            while self.running:
                elapsed = self.clock.tick(60)/1000
                for event in pg.event.get():
                    self.event(event)
                self.update(elapsed)
                self.draw()
                self.present()
        finally:
            pg.quit()

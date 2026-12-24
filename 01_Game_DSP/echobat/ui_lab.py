"""Interactive controlled experiments using the same DSP as flight mode."""

from dataclasses import replace

import numpy as np

from .acoustics import Environment
from .audio import Chirp
from .config import MODES
from .experiments import SEED, audio_trial, reconstruction_trial
from .game import cell_center
from .imaging import SAMPLES, harris, sample_image
from .mapping import MORPHOLOGY
from .maze import generate
from .metrics import match_distances
from .sonar import sweep
from .ui import measure
from .ui_draw import (AMBER, CYAN, ICE, MUTED, TEXT, acoustic_plots, box, maze_rgb,
                      sonar_rgb, text)


class Laboratory:
    def __init__(self, app):
        self.app = app
        self.page = "A  Corners"
        self.view = "Smoothed Ixy"
        self.batch = None
        self.chirp = Chirp()
        self.targets = (1.2, 3.4, 4.5)
        self.target_count = 2
        self.snr = 10
        self.filter = True
        self.method = "fft"
        self.hum = "Off"
        self.cache_audio = None
        self.cache_reconstruction = None
        self.pipeline = None
        self.pipeline_page = "Image"
        self.pipeline_mode = "Enhanced"

    def invalidate(self):
        self.batch = self.cache_reconstruction = self.pipeline = None

    def audio_option(self, field, value):
        setattr(self, field, value)
        self.cache_audio = None

    def chirp_option(self, field, value):
        self.chirp = replace(self.chirp, **{field: value})
        self.cache_audio = None

    def target_option(self, index, value):
        values = list(self.targets)
        values[index] = value
        self.audio_option("targets", tuple(values))

    def run_pipeline(self):
        app = self.app
        maze = app.prepare()
        self.pipeline = sweep(Environment(maze.walls), maze.size, cell_center(maze.start),
                              0, MODES[self.pipeline_mode], self.snr,
                              np.random.default_rng(SEED), kernel=app.kernel,
                              morphology=app.morphology)
        app.beam = self.pipeline.preferred
        app.filtered_view = MODES[self.pipeline_mode].enhanced

    def draw(self):
        app = self.app
        app.header("ECHO BAT / LAB", "DSP Laboratory",
                   "Inspect a signal, change a parameter, and compare the measured result.")
        pages = {"A  Corners": self.corners, "B  Ranging": self.ranging,
                 "C  Reconstruction": self.reconstruction, "D  Pipeline": self.complete}
        for i, name in enumerate(pages):
            app.button(name, (48+i*234, 129, 222, 41),
                       lambda name=name: setattr(self, "page", name),
                       active=self.page == name)
        pages[self.page]()

    def corners(self):
        app = self.app
        screen = app.screen
        maze = app.prepare()
        if self.batch is None:
            self.batch = [(name, generate(harris(sample_image(name), app.options), app.maze_size))
                          for name in SAMPLES]
        for index, name in enumerate(SAMPLES):
            app.button(name, (48+150*index, 184, 139, 35),
                       lambda name=name: app.use_sample(name), active=app.image_name == name,
                       size=15)
        app.button("Load image", (499, 184, 124, 35), lambda: app.browse("lab"), size=15)
        text(screen, app.image_name, 640, 189, 18, CYAN, limit=646)
        app.picture((48, 232, 380, 270), self.view, app.image_view(self.view),
                    smooth=self.view != "RBinary")
        app.picture((444, 232, 308, 270), "Corner density", maze.density, style="heat")
        app.picture((768, 232, 258, 270), "Generated maze", maze_rgb(maze))
        box(screen, (1042, 232, 270, 270))
        text(screen, "Built-in comparison", 1057, 243, 18, bold=True)
        for i, (name, item) in enumerate(self.batch):
            mn = item.metrics
            y = 285+64*i
            text(screen, name, 1057, y, 18, CYAN, bold=True)
            text(screen, f'{mn["corners"]} corners · {mn["shortest_path"]} steps',
                 1057, y+26, 15, MUTED, mono=True)
        app.image_tabs(516, 48, 1264, self.view, self.select_view)
        settings = app.harris_controls(advanced=True)
        app.control_row(settings[:4], 571)
        app.control_row(settings[4:], 648)
        m = maze.metrics
        text(screen, f'{m["corners"]} corners   /   {m["dead_ends"]} dead ends   /   '
             f'{m["shortest_path"]} steps   /   {m["loops"]} loops   /   '
             f'{m["generation_ms"]:.1f} ms generation', 50, 745, 17, ICE, mono=True)
        app.footer(app.status or ("Too few corners. Using seeded Prim maze." if maze.fallback else
                                  "Signed gradient maps show positive values in cyan and negative values in amber."),
                   AMBER if maze.fallback or app.status else MUTED)

    def select_view(self, view):
        self.view = view

    def ranging(self):
        app, spec = self.app, self.chirp
        if self.cache_audio is None:
            self.cache_audio = audio_trial(spec, self.targets[:self.target_count], self.snr,
                                           interference=.65 if self.hum == "On" else 0,
                                           method=self.method)
        capture, raw, enhanced = self.cache_audio
        analysis = enhanced if self.filter else raw
        ranges = (
            ("Target count", self.target_count, (0, 1, 2, 3),
             lambda value: self.audio_option("target_count", value)),
            ("Target 1 (m)", self.targets[0], (.25, .5, 1.2, 1.8, 2.4),
             lambda value: self.target_option(0, value)),
            ("Target 2 (m)", self.targets[1], (1.65, 2.5, 3.4, 3.8, 4.2),
             lambda value: self.target_option(1, value)),
            ("Target 3 (m)", self.targets[2], (3.5, 4., 4.5, 5.),
             lambda value: self.target_option(2, value)),
            ("SNR (dB)", self.snr, (None, 30, 20, 10, 0, -5),
             self.set_snr),
            ("60 Hz hum", self.hum, ("Off", "On"),
             lambda value: self.audio_option("hum", value)),
        )
        controls = (
            ("Amplitude", spec.amplitude, (.25, .5, .9, 1.2),
             lambda value: self.chirp_option("amplitude", value)),
            ("Duration (ms)", round(spec.duration*1000), (5, 8, 10, 15, 20),
             lambda value: self.chirp_option("duration", value/1000)),
            ("Bandwidth (Hz)", round(spec.high-spec.low), (2200, 4200, 7000, 11000),
             lambda value: self.chirp_option("high", spec.low+value)),
            ("Sample rate (Hz)", spec.fs, (32000, 48000, 96000),
             lambda value: self.chirp_option("fs", value)),
            ("Use band-pass", "On" if self.filter else "Off", ("Off", "On"),
             lambda value: setattr(self, "filter", value == "On")),
            ("Correlation", self.method, ("fft", "direct"),
             lambda value: self.audio_option("method", value)),
        )
        app.control_row(ranges, 184, height=62)
        app.control_row(controls, 253, height=62)
        acoustic_plots(app.screen, analysis, enhanced, 48, 329, 1264, 135, capture.distances)
        box(app.screen, (48, 623, 1264, 169))
        headings = ("Target truth", "Estimated", "Absolute error", "Relative error")
        columns = (66, 253, 474, 680)
        for head, x in zip(headings, columns):
            text(app.screen, head, x, 634, 15, MUTED, bold=True)
        associations = match_distances(capture.distances, analysis.detections)
        for index, distance in enumerate(capture.distances):
            y = 663 + 34*index
            found = index in associations
            estimated = analysis.detections[associations[index]].distance if found else None
            error = abs(distance-estimated) if found else None
            row = (f"{distance:.3f} m", f"{estimated:.3f} m" if found else "No matched return",
                   f"{error*100:.2f} cm" if found else "—",
                   f"{error/distance:.2%}" if found else "—")
            for value, x in zip(row, columns):
                text(app.screen, value, x, y, 16, ICE, mono=True)
        if not capture.distances:
            text(app.screen, "Noise-only receiver. Any accepted estimate is a false return.",
                 65, 674, 17, MUTED)
        text(app.screen, f'SNR measured  {measure(capture.snr_db)} dB',
             934, 641, 16, CYAN, mono=True)
        text(app.screen, f"Raw {raw.processing_ms:.2f} ms   /   Filtered {enhanced.processing_ms:.2f} ms",
             934, 667, 15, TEXT, mono=True)
        returns = ", ".join(f"{hit.distance:.3f}" for hit in analysis.detections)
        text(app.screen, "Returns (m): " + (returns or "none"), 934, 693, 15, TEXT,
             mono=True, limit=358)
        text(app.screen, f"Unmatched returns: {len(analysis.detections)-len(associations)}",
             934, 719, 15, MUTED, mono=True)
        app.footer("Gold lines mark simulated delays. Gold dots mark accepted correlation peaks.")

    def reconstruction(self):
        app = self.app
        if self.cache_reconstruction is None:
            self.cache_reconstruction = reconstruction_trial(app.prepare(), self.snr,
                                                              app.kernel, app.morphology)
        self.treatments(185)
        for index, (label, (state, stats)) in enumerate(self.cache_reconstruction.items()):
            x, y = 48+428*(index%3), 264+265*(index//3)
            app.picture((x, y, 408, 245), label, sonar_rgb(state.labels, state.balance),
                        note=f'IoU {measure(stats["iou"], 3)}  ·  '
                             f'Precision {measure(stats["precision"])}  ·  '
                             f'Recall {measure(stats["recall"])}')
            text(app.screen, f'F1 {measure(stats["f1"])}    FP {stats["false_positive_pixels"]}'
                 f'    FN {stats["false_negative_pixels"]}    {stats["reconstruction_ms"]:.1f} ms',
                 x+12, y+245, 13, ICE, mono=True)
        stats = self.cache_reconstruction["Raw"][1]
        app.footer(f"Five shared poses  •  Observed coverage {stats['coverage']:.1%}"
                   f"  •  Evaluation area incl. endpoint gaps {stats['evaluation_region_coverage']:.1%}")

    def treatments(self, y):
        app = self.app
        app.control_row((
            ("SNR (dB)", self.snr, (None, 30, 20, 10, 0, -5), self.set_snr),
            ("Morphology", app.morphology, MORPHOLOGY,
             lambda value: app.update_setting("morphology", value)),
            ("Kernel (pixels)", app.kernel, (3, 5),
             lambda value: app.update_setting("kernel", value)),
        ), y, width=735, height=63)
        app.button("Load image", (799, y+9, 133, 40), lambda: app.browse("lab"))
        app.button("Next sample", (944, y+9, 135, 40), app.next_sample)
        text(app.screen, app.image_name, 1097, y+17, 16, CYAN, limit=215)

    def set_snr(self, value):
        self.audio_option("snr", value)
        self.invalidate()

    def set_mode(self, value):
        self.pipeline_mode = value
        self.pipeline = None

    def complete(self):
        app = self.app
        maze = app.prepare()
        app.button("Load image", (48, 189, 120, 39), lambda: app.browse("lab"))
        app.button("Next sample", (179, 189, 135, 39), app.next_sample)
        app.choice("Scan mode", self.pipeline_mode, (325, 179, 196, 61), tuple(MODES),
                   self.set_mode)
        app.button("Run from start", (535, 189, 150, 39), self.run_pipeline, primary=True)
        text(app.screen, app.image_name, 708, 196, 18, CYAN, limit=474)
        for i, label in enumerate(("Image", "Maze", "Echo", "Maps")):
            app.button(label, (48+148*i, 251, 138, 38),
                       lambda label=label: setattr(self, "pipeline_page", label),
                       active=self.pipeline_page == label, key=f"Pipeline:{label}")
        if self.pipeline_page == "Image":
            app.picture((48, 304, 408, 416), "Original", app.image_view("Original"), smooth=True)
            app.picture((476, 304, 408, 416), self.view, app.image_view(self.view),
                        smooth=self.view != "RBinary")
            app.picture((904, 304, 408, 416), "Corner overlay", app.image_view("Corners"),
                        smooth=True)
            app.image_tabs(737, 48, 1264, self.view, self.select_view)
        elif self.pipeline_page == "Maze":
            app.picture((48, 304, 408, 444), "Corner density", maze.density, style="heat")
            app.picture((476, 304, 428, 444), "Reference maze", maze_rgb(maze),
                        note="Cyan  Start   •   Gold  Exit")
            box(app.screen, (924, 304, 388, 444))
            for index, (label, value) in enumerate(maze.metrics.items()):
                y = 326+48*index
                text(app.screen, label.replace("_", " ").title(), 944, y, 17, MUTED)
                text(app.screen, measure(value) if isinstance(value, float) else value,
                     1289, y, 17, ICE, mono=True, align="right")
        elif self.pipeline is None:
            box(app.screen, (48, 309, 1264, 428))
            text(app.screen, "Run a scan to inspect the echoes and reconstructed map.",
                 680, 493, 25, MUTED, align="center")
        elif self.pipeline_page == "Echo":
            scan = self.pipeline
            current = (scan.filtered if app.filtered_view else scan.raw)[app.beam]
            app.beam_strip(scan, 307, current)
            acoustic_plots(app.screen, current, scan.filtered[app.beam], 48, 358, 1264, 195)
        else:
            scan = self.pipeline
            for index, label in enumerate(scan.stages.maps):
                app.picture((48+428*(index%3), 306+244*(index//3), 408, 230), label,
                            sonar_rgb(scan.stages.maps[label].labels))
        app.footer(("Start-position sweep complete. " +
                    f"{self.pipeline.hits}/{len(self.pipeline.raw)} beams accepted.")
                   if self.pipeline else "Image and maze stages are ready. Run a sweep to create waveforms and maps.")

"""Image ablation, recorded waveforms, fixed-noise and spatial audio lab tabs."""

from math import radians

import numpy as np

from .acoustics import Environment
from .game import cell_center
from .imaging import SAMPLES as IMAGE_SAMPLES, sample_image
from .metrics import image_metrics
from .spatial import footsteps, spatialize
from .ui import measure
from .ui_draw import (AMBER, CYAN, ICE, MUTED, TEXT, acoustic_plots, box, maze_rgb,
                      series, sonar_rgb, text)
from .ui_lab import Laboratory
from .voice import ASSETS, FS, SAMPLES, load_wav, waveform
from .voice_experiments import physical_recording_trial as recording_trial
from .voice_sonar import NOISE_RMS, VOICE_MODES, voice_sweep
from .vision.harris import harris
from .vision.maze_photo import picture_maze


class VoiceLaboratory(Laboratory):
    def __init__(self, app):
        super().__init__(app)
        self.page = "A  Image"
        self.echo_count = 2
        self.echo_gap = 24
        self.echo_cache = None
        self.compare_echoes = False
        self.use_joint = True
        self.spectral = True
        self.comparison = None
        self.recording = "Clap"
        self.distance = 2.0
        self.noise_label = "Medium"
        self.gain = 1.
        self.cache_cases = {}
        self.no_corners = False
        self.ablation = None
        self.noise_maps = None
        self.pan = "On"
        self.lowpass = "On"
        self.wall = "Open"
        self.monster_distance = 2.0
        self.angle = 40
        self.samples = {}
        self.scaled = {}
        self.spatial_clip = None

    def invalidate(self):
        super().invalidate()
        self.ablation = self.noise_maps = None

    def draw(self):
        app = self.app
        if not getattr(app,'lab_advanced',True):
            from .prism import lab
            lab(app,False)
            return
        if hasattr(app,'lab_advanced'):
            from . import gothic,lumen
            app.screen.blit(lumen.scenery('undercroft'),(0,0))
            gothic.label(app.screen,'DSP 實驗室',49,61,34,gothic.GOLD,'left',True)
            gothic.action(app,'Two echoes','Two echoes',(377,41,193,42),lambda:setattr(app,'lab_advanced',False))
            gothic.action(app,'Back to menu','Back to menu',(1156,41,156,42),lambda:app.route('menu'))
        else:
            app.header("DSP LABORATORY", "Controlled experiments",
                       "Compare source images, captured recordings, echo processing and stereo playback.")
        pages = {"A  Image": self.image, "B  Recordings": self.recordings,
                 "C  Filtering": self.filters, "D  Noise": self.noise_trials,
                 "E  Spatial audio": self.spatial, "F  Echoes": self.echoes}
        for i, label in enumerate(pages):
            choose=lambda label=label: setattr(self, "page", label)
            rect=(48+212*i, 128, 204, 40)
            if hasattr(app,'lab_advanced'):
                gothic.action(app,label,label,rect,choose,self.page==label,18)
            else:app.button(label,rect,choose,active=self.page==label)
        pages[self.page]()

    def image(self):
        app = self.app
        if self.batch is None:
            self.batch = [(name, picture_maze(harris(sample_image(name), app.options), app.maze_size))
                          for name in IMAGE_SAMPLES]
        super().corners()
        app.button("Enable corners" if self.no_corners else "Remove corners from maze",
                   (1038, 183, 274, 37), self.toggle_corners, active=self.no_corners)
        if self.no_corners and self.ablation is None:
            self.ablation = picture_maze(app.result_image, app.maze_size, use_corners=False)
        if self.no_corners:
            app.picture((768, 232, 258, 270), "Edges only", maze_rgb(self.ablation))
            changed = int((self.ablation.walls != app.maze.walls).sum())
            app.footer(f"{changed} wall cells changed. Input, edge data, grid and random seed are identical.")

    def toggle_corners(self):
        self.no_corners = not self.no_corners

    def options(self):
        names = tuple(SAMPLES)
        if self.app.last_heard and self.app.last_heard.origin == "Live microphone":
            names = (*names, "Live capture")
        if self.recording not in names:
            self.recording = names[0]
        return names

    def get_recording(self, name):
        if name == "Live capture":
            base = self.app.last_heard
        else:
            if name not in self.samples:
                self.samples[name] = load_wav(ASSETS / SAMPLES[name], "WAV • " + name)
            base = self.samples[name]
        if self.gain == 1:
            return base
        key = (id(base), self.gain)
        if key not in self.scaled:
            if len(self.scaled) >= 20:
                del self.scaled[next(iter(self.scaled))]
            self.scaled[key] = (base, waveform(base.raw*self.gain, base.fs, base.origin))
        return self.scaled[key][1]

    def controls(self, *, comparison=False):
        app = self.app
        choices = self.options()
        recording = ("Recording", self.recording, choices,
                     lambda v: setattr(self, "recording", v))
        gain = ("Source gain", self.gain, (.07, .12, .25, .5, 1.),
                lambda v: setattr(self, "gain", v))
        entries = (recording,
            ("Target distance (m)", self.distance, (None, .25, .7, 1.2, 2., 3., 4., 4.8),
             lambda v: setattr(self, "distance", v)),
            ("Receiver noise", self.noise_label, tuple(NOISE_RMS),
             lambda v: setattr(self, "noise_label", v)), gain,
        )
        app.control_row((recording, gain) if comparison else entries, 185,
                        width=470 if comparison else 970, height=64)
        if comparison:
            text(app.screen, "Four noise levels, same scan position", 539, 208,
                 17, MUTED)
        app.button("Capture live", (1030, 197, 132, 39), app.calibrate, size=15)
        app.button("Mic off", (1174, 197, 137, 39), app.close_input, size=15)

    def trial(self, name):
        source = self.get_recording(name)
        # Keep one small LRU of user-selected conditions. Live takes use identity, not labels.
        key = (name, id(source), self.distance, self.noise_label)
        if key not in self.cache_cases:
            if len(self.cache_cases) >= 20:
                del self.cache_cases[next(iter(self.cache_cases))]
            trial = recording_trial(source, self.distance, NOISE_RMS[self.noise_label])
            self.cache_cases[key] = (source, trial)
        return self.cache_cases[key][1]

    def recordings(self):
        app = self.app
        self.controls()
        source = self.get_recording(self.recording)
        capture, raw, filtered = self.trial(self.recording)
        plots = (
            ("Captured waveform", np.arange(len(source.raw))/source.fs*1000, source.raw, " ms"),
            ("FFT magnitude", source.frequencies/1000, source.magnitude, " kHz"),
            ("Autocorrelation", np.arange(len(source.raw))/source.fs*1000,
             source.autocorrelation, " ms"),
        )
        for i, (label, x, y, unit) in enumerate(plots):
            series(app.screen, (48+424*i, 264, 414, 147), label, x, y, unit, ICE)
        self.correlation((48, 426, 1264, 133), filtered, capture.distances)
        box(app.screen, (48, 574, 1264, 219))
        columns = (65, 271, 421, 578, 760, 936, 1127)
        headers = ("Recording", "RMS", "Bandwidth", "Estimated", "Error", "Confidence", "SNR")
        for x, label in zip(columns, headers):
            text(app.screen, label, x, 585, 15, MUTED, bold=True)
        for i, name in enumerate(dict.fromkeys((*SAMPLES, self.recording))):
            wave = self.get_recording(name)
            recorded, _, estimate = self.trial(name)
            hit = estimate.first
            error = abs(hit.distance-self.distance) if hit and self.distance is not None else None
            values = (name, f"{wave.rms:.3f}", f"{wave.bandwidth:.0f} Hz",
                      f"{hit.distance:.3f} m" if hit else "Rejected",
                      f"{error*1000:.1f} mm" if error is not None else "—",
                      f"{hit.confidence:.0%}" if hit else "—", measure(recorded.snr_db, 1))
            for x, value in zip(columns, values):
                text(app.screen, value, x, 616+31*i, 15, CYAN if name == self.recording else TEXT,
                     mono=True)
        app.footer(self.mic_footer("Shared distance and reused noise sequence. Each waveform retains its amplitude."))

    def mic_footer(self, fallback):
        mic = self.app.microphone
        if mic.stream:
            if mic.detector.calibrating:
                return "Calibrating · stay quiet for one second."
            return f"Live input ready · RMS {mic.detector.level:.4f} · select Live capture after recording."
        return mic.status if mic.status != "Microphone off" else fallback

    def correlation(self, rect, record, distances):
        fs = record.receiver.fs
        status = (record.lags >= 0) & (record.lags <= record.receiver.max_lag)
        hits = [(peak.delay*1000, peak.peak) for peak in record.detections]
        rejected = [(lag/fs*1000, record.correlation[int(lag-record.lags[0])])
                    for lag in record.rejected]
        series(self.app.screen, rect, "Whitened correlation" if record.filtered else
               "Raw correlation", record.lags[status]/fs*1000, record.correlation[status],
               " ms", CYAN if record.filtered else ICE, hits,
               [d*2000/343 for d in distances], rejected,
               record.cfar[status] if record.cfar is not None else None)

    def filters(self):
        app = self.app
        self.controls()
        capture, raw, enhanced = self.trial(self.recording)
        for i, record in enumerate((raw, enhanced)):
            x = 48+638*i
            t = (np.arange(len(record.received))-record.receiver.pre_samples)/record.receiver.fs*1000
            series(app.screen, (x, 267, 626, 151), "Whitened echo" if i else "Direct-cancelled echo",
                   t, record.processed, " ms", CYAN if i else ICE)
            frequency = np.fft.rfftfreq(len(record.processed), 1/record.receiver.fs)/1000
            spectrum = np.abs(np.fft.rfft(record.processed))
            series(app.screen, (x, 431, 626, 135), "Echo spectrum", frequency, spectrum,
                   " kHz", CYAN if i else ICE)
            self.correlation((x, 579, 626, 145), record, capture.distances)
            hit = record.first
            err = (abs(hit.distance-self.distance)*1000 if hit and self.distance is not None else None)
            result = (f"{hit.distance:.3f} m  ·  Error {measure(err, 1)} mm  ·  "
                      f"Confidence {hit.confidence:.0%}" if hit else record.reason)
            text(app.screen, result, x+12, 745, 17, CYAN if i else ICE, mono=True)
        app.footer("Both filters analyze exactly the same captured buffer. Gold marks true delay.")

    def cycle_estimator(self):
        if self.spectral:
            self.spectral = False
        elif self.use_joint:
            self.use_joint = False
        else:
            self.spectral = self.use_joint = True

    def echoes(self):
        """Controlled overlapping copies of the selected microphone or WAV take."""
        from .echo_demo import simulate
        app = self.app
        from . import echo_panel
        choices = self.options()
        mode = "Spectral" if self.spectral else ("Joint fit" if self.use_joint else "Original")
        app.button(mode,(659,41,157,42), self.cycle_estimator,
                   active=self.use_joint,key="Estimator")
        app.button("6 cm demo",(830,41,144,42),lambda:echo_panel.preset(self))
        app.button("Single view" if self.compare_echoes else "Compare 4",(986,41,155,42),
                   lambda:setattr(self,"compare_echoes",not self.compare_echoes),
                   active=self.compare_echoes,key="Compare 4")
        rows=(
            ("Virtual echoes", self.echo_count, (0, 1, 2, 3), lambda v: setattr(self, "echo_count", v)),
            ("Spacing (cm)", self.echo_gap, (3, 6, 12, 24, 48, 90), lambda v: setattr(self, "echo_gap", v)),
            ("Receiver noise", self.noise_label, tuple(NOISE_RMS), lambda v: setattr(self, "noise_label", v)))
        if self.compare_echoes:
            gain=("Source gain", self.gain, (.07,.12,.25,.5,1.),lambda v:setattr(self,"gain",v))
            app.control_row((gain,*rows),185,width=1264,height=64)
            echo_panel.compare(self)
            return
        record=("Recording", self.recording, choices, lambda v: setattr(self, "recording", v))
        app.control_row((record,*rows),185,width=970,height=64)
        app.button("Capture live", (1030, 197, 132, 39), app.calibrate, size=15)
        app.button("Mic off", (1174, 197, 137, 39), app.close_input, size=15)
        source = self.get_recording(self.recording)
        key = (id(source), self.echo_count, self.echo_gap, self.noise_label, self.use_joint, self.spectral)
        if self.echo_cache is None or self.echo_cache[0] != key:
            trial = simulate(source, self.echo_count, self.echo_gap/100, NOISE_RMS[self.noise_label], joint=self.use_joint, spectral=self.spectral)
            self.echo_cache = (key, source, trial)
        trial = self.echo_cache[2]
        if trial is None:
            app.footer("No usable pulse. Try a short clap or tongue click.", AMBER)
            return
        echo_panel.detail(self,source,trial)

    def noise_trials(self):
        app = self.app
        self.controls(comparison=True)
        maze = app.prepare()
        source = self.get_recording(self.recording)
        key = (id(maze), id(source), app.kernel, app.morphology)
        if self.noise_maps is None or self.noise_maps[0] != key:
            rows = []
            for label in ("Silent", "Low", "Medium", "High"):
                scan, truth = voice_sweep(Environment(maze), maze.size,
                                          cell_center(maze.start), 0, VOICE_MODES["360°"],
                                          source, NOISE_RMS[label], 941, kernel=app.kernel,
                                          morphology=app.morphology)
                raw_test = recording_trial(source, None, NOISE_RMS[label])
                evidence = scan.variants[True, False]
                score = image_metrics(maze, evidence.labels, evidence.observed)
                true_count = sum(item.distance is not None for item in truth)
                hits = [(reading.first, actual.distance)
                        for reading, actual in zip(scan.filtered, truth) if reading.first]
                errors = [abs(peak.distance-distance) for peak, distance in hits
                          if distance is not None and abs(peak.distance-distance) <= .12]
                rows.append((label, evidence, score, len(errors), true_count, errors,
                             len(hits)-len(errors), bool(raw_test[2].first)))
            self.noise_maps = (key, rows)
        for i, (label, evidence, score, correct, targets, errs, false, blank) in enumerate(
                self.noise_maps[1]):
            x = 48+i*319
            app.picture((x, 265, 307, 394), label, sonar_rgb(evidence.labels, evidence.score),
                        note=f'IoU {measure(score["iou"], 3)} · Coverage {score["coverage"]:.1%}')
            text(app.screen, f"Matched {correct}/{targets} · False {false}",
                 x+12, 677, 15, CYAN, mono=True)
            text(app.screen, f"MAE {measure(np.mean(errs)*1000 if errs else None, 1)} mm",
                 x+12, 707, 15, ICE, mono=True)
            text(app.screen, "Blank accepted" if blank else "Blank rejected",
                 x+12, 737, 15, AMBER if blank else MUTED, mono=True)
        app.footer("Same recording, spawn position and angular samples. Receiver noise RMS changes.")

    def spatial(self):
        app = self.app
        if self.spatial_clip is None:
            self.spatial_clip = footsteps()
        app.control_row((
            ("Distance (m)", self.monster_distance, (.35, .7, 1.2, 2., 3., 4.5),
             lambda v: setattr(self, "monster_distance", v)),
            ("Angle (degrees)", self.angle, (-90, -65, -40, -15, 0, 15, 40, 65, 90),
             lambda v: setattr(self, "angle", v)),
            ("Occlusion", self.wall, ("Open", "Wall"), lambda v: setattr(self, "wall", v)),
            ("Stereo pan", self.pan, ("Off", "On"), lambda v: setattr(self, "pan", v)),
            ("Low-pass", self.lowpass, ("Off", "On"), lambda v: setattr(self, "lowpass", v)),
        ), 185)
        sound = spatialize(self.spatial_clip, self.monster_distance, radians(self.angle),
                           self.wall == "Wall", pan=self.pan == "On", lowpass=self.lowpass == "On")
        time = np.arange(len(sound))/FS*1000
        series(app.screen, (48, 278, 626, 224), "Left channel", time, sound[:, 0], " ms", ICE)
        series(app.screen, (686, 278, 626, 224), "Right channel", time, sound[:, 1], " ms", CYAN)
        app.button("Play recorded sample", (48, 529, 229, 47),
                   lambda: app.play_samples(np.column_stack((self.spatial_clip, self.spatial_clip))*.46))
        app.button("Play spatial output", (289, 529, 230, 47),
                   lambda: app.play_samples(sound), primary=True)
        left, right = np.sqrt(np.mean(sound**2, axis=0))
        text(app.screen, f"Left RMS {left:.4f}     Right RMS {right:.4f}",
             49, 605, 22, ICE, mono=True)
        app.footer("Play with headphones or ordinary stereo output. Wall occlusion adds attenuation and optional low-pass.")

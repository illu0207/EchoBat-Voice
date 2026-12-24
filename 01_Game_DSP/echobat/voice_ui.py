"""Playable microphone edition and its isolated demonstration display."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from math import atan2, cos, degrees, pi, sin
import json
from datetime import datetime
from time import perf_counter
from uuid import uuid4

import numpy as np
import pygame as pg

from .config import DIFFICULTIES, MAP_RESOLUTION, METRES_PER_CELL, SPEED_OF_SOUND
from .controls import Controls,tick_flight
from . import quest_ui, showcase, flight_effects
from .blind import BLIND_SIZE, bump
from .dsp.auralize import render as render_echo
from .dsp.binaural import stereo as binaural
from .monsters import center
from . import aurora
from .resources import user_data
from .spatial import footsteps, spatialize
from .ui import App, GAME_MAP, duration, measure
from .ui_draw import (AMBER, BG, BORDER, CYAN, FAINT, ICE, MUTED, PANEL, RED, TEXT,
                      acoustic_plots, bat, box, fit_array, maze_rgb, photo_wall_overlay,
                      series, sonar_rgb, text)
from .voice import ASSETS, FS, Microphone, SAMPLES, load_wav
from .voice_game import DemoOptions, VoiceGame
from .ember import EmberGame
from .voice_sonar import NOISE_RMS, VOICE_MODES
from .vision.harris import PhotoOptions, harris as photo_harris
from .vision.maze_photo import picture_maze

PURPLE = (204, 149, 242)
GREEN = (157, 241, 155)
DEMO_LABELS = (
    "Ground truth walls", "Exit marker", "Monsters and patrols", "Hearing radii",
    "Ray paths and scan cone", "True reflections", "Estimated reflections",
    "Estimated map", "Shortest path", "Freeze monsters", "Freeze player",
    "Infinite health", "Infinite energy", "Disable timer",
)


def spark(screen, rect, waveform, color=CYAN, extent=None):
    rect = pg.Rect(rect)
    box(screen, rect, BG, BORDER, 6)
    if len(waveform) < 2:
        return
    view = waveform[np.linspace(0, len(waveform)-1, max(2, rect.w-12), dtype=int)]
    scale = extent or max(1e-8, float(np.max(np.abs(waveform))))
    y = rect.centery - np.clip(view/scale, -1, 1) * (rect.h/2-5)
    pg.draw.line(screen, BORDER, (rect.x+6, rect.centery), (rect.right-6, rect.centery))
    pg.draw.aalines(screen, color, False,
                    list(zip(range(rect.x+6, rect.x+6+len(y)), y)))


from . import lumen, replay_view, abbey, gothic

from .mic_router import RoutedMicrophone
from . import mic_prefs

class VoiceApp(App):
    def __init__(self, *, sound=True, check=False, offline=None):
        gothic.face.cache_clear()
        super().__init__(sound=sound, check=check)
        from .voice_lab import VoiceLaboratory
        self.lab = VoiceLaboratory(self)
        self.microphone = RoutedMicrophone()
        self.team = Controls()
        self.options = PhotoOptions()
        self.wall_overlay = None
        self.device = None
        self.sensitivity = 6.0
        self.listen = "Automatic"
        self.output_style = "Speakers"
        self.expansion = 12
        self.practice = "Off"
        self.blind_preview_until = 0.
        self.ack_time = 0.
        self.next_cue = self.next_beacon = 0.
        self.pending_audio = None
        self.cue_rng = np.random.default_rng()
        self.data_path = user_data()
        self.device_list = []
        self.start_demo = False
        self.quest_enabled = True
        self.comparing = False
        self.image_until = 0.
        self.show_audit = True
        self.demo_menu = False
        self.inline_dsp = True
        self.offline_name = next(iter(SAMPLES))
        self.offline_voice = load_wav(offline) if offline else None
        self.pending_job = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sonar")
        self.replay_index = None
        self.step_audio = None
        self.last_heard = None
        self.next_step = self.mute_until = 0.
        self.camera = np.array([0., 0.])
        self.zoom = 1.
        self.zoom_goal = 1.
        self.movie=self.exposure=None
        pg.display.set_caption("EchoBat Replay  /  回聲之境")
        if not check:
            self.load_preferences()
            self.sensitivity = mic_prefs.read_gate(self.data_path)
        self.microphone.detector.sensitivity = self.sensitivity

    def load_preferences(self):
        try:
            data = json.loads((self.data_path/"settings.json").read_text(encoding="utf-8"))
            if data.get("listen") in ("Automatic", "Hold V"):
                self.listen = data["listen"]
            if data.get("output") in ("Speakers", "Headphones"):
                self.output_style = data["output"]
            if data.get("expansion") in (8, 10, 12, 14, 16):
                self.expansion = data["expansion"]
            self.sensitivity = mic_prefs.read_gate(self.data_path)
            if isinstance(data.get("sound"), bool):
                self.sound = self.sound and data["sound"]
            if isinstance(data.get("device"), int):
                self.device = data["device"]
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    def save_preferences(self):
        if not self.check:
            try:
                self.data_path.mkdir(parents=True, exist_ok=True)
                path = self.data_path/"settings.json"
                mic_prefs.store(path,dict(mic_prefs.load(path),output=self.output_style,
                    listen=self.listen,expansion=self.expansion,sound=self.sound,
                    device=self.device,sensitivity=mic_prefs.read_gate(self.data_path)))
            except OSError:
                pass

    def prepare(self):
        if self.result_image is None:
            self.result_image = photo_harris(self.rgb, self.options)
        if self.maze is None:
            self.maze = picture_maze(self.result_image, self.maze_size)
        return self.maze

    def harris_controls(self, advanced=False):
        rows = super().harris_controls(advanced)
        rows[0] = ("Harris α", self.options.threshold, (.004, .007, .01, .02, .04, .08, .15),
                   lambda value: self.set_harris("threshold", value))
        return rows

    def button(self, label, rect, action, **kwargs):
        if not kwargs.get("key"):
            kwargs["key"]=label
        super().button(label,rect,action,**kwargs)

    def header(self,tag,title,subtitle,**kwargs):
        if self.scene in ("settings","lab","result","analysis","preview"):
            self.screen.blit(lumen.scenery("undercroft"),(0,0))
        if tag=="DSP LABORATORY":
            title="DSP Lab"
            subtitle="用同一段訊號比較濾波、回波與影像處理效果。"
        elif title=="One pulse, two images":
            title="Image Comparison"
        super().header(tag,title,subtitle,**kwargs)

    def menu(self):
        lumen.menu(self)

    def overlay(self):
        gothic.pause(self)

    def open_settings(self):
        self.device_list = self.microphone.devices()
        self.route("settings")

    def settings(self):
        self.header("INPUT SETUP", "Microphone",
                    "Stay quiet for one second to calibrate. Then speak and watch the input meter.")
        device_order = [None, *(i for i, _ in self.device_list)]
        title = dict(self.device_list).get(self.device, "Default input device")
        self.choice("Device index • Auto uses default", self.device if self.device in device_order else None,
                    (48, 137, 422, 66), device_order, self.select_device)
        text(self.screen, title, 485, 156, 19, CYAN, limit=812)
        self.control_row((
            ("Sensitivity gate", self.sensitivity, (2., 2.7, 3.5, 4.5, 6., 8.),
             self.set_sensitivity),
            ("Listen", self.listen, ("Automatic", "Hold V"), lambda v: setattr(self, "listen", v)),
            ("Master audio", "On" if self.sound else "Off", ("Off", "On"),
             lambda v: setattr(self, "sound", v == "On")),
            ("Cave noise", self.noise, ("Difficulty", *NOISE_RMS),
             lambda v: self.update_setting("noise", v)),
        ), 220)
        self.button("Enable & calibrate", (48, 306, 215, 47), self.calibrate, primary=True)
        self.button("Stop microphone", (274, 306, 183, 47), self.close_input)
        self.listen_card((48, 369, 817, 207))
        box(self.screen, (888, 369, 424, 207))
        text(self.screen, "Difficulty", 905, 388, 23, bold=True)
        for i, name in enumerate(DIFFICULTIES):
            self.button(name, (905+130*i, 441, 120, 41),
                        lambda name=name: self.update_setting("difficulty", name),
                        active=self.difficulty == name)
        text(self.screen, "Easy is clearest for a first live run.", 905, 507, 16, MUTED)
        self.control_row((
            ("Recording", self.offline_name, tuple(SAMPLES), self.select_sample),
            ("Morphology", self.morphology, ("Closing", "Dilation", "Erosion", "Opening"),
             lambda v: self.update_setting("morphology", v)),
            ("Kernel", self.kernel, (3, 5), lambda v: self.update_setting("kernel", v)),
            ("Echo playback", self.output_style, ("Speakers", "Headphones"),
             lambda v: setattr(self, "output_style", v)),
            ("Time expansion", self.expansion, (8, 10, 12, 14, 16),
             lambda v: setattr(self, "expansion", v)),
        ), 602)
        self.button("Recorded Audio Mode", (48, 697, 197, 45), lambda: self.start(True))
        self.choice("Blind map practice", self.practice, (256, 685, 235, 64),
                    ("Off", "5 seconds"),
                    lambda v: setattr(self, "practice", v))
        self.footer("Windows microphone access must be enabled for desktop apps. Recorded Audio Mode runs without input hardware.")

    def select_device(self, device):
        self.device = device
        self.close_input()

    def close_input(self):
        self.microphone.close()
        self.microphone.status = "Microphone off"

    @staticmethod
    def automatic_pulse(capture,sensitivity):
        """Extra confirmation only for hands-free scans. Preserve strong clicks."""
        hop=round(.010*capture.fs)
        raw=capture.raw
        frames=raw[:len(raw)//hop*hop].reshape(-1,hop)
        levels=np.std(frames,axis=1)
        gate=max(.006*sensitivity/4.5,capture.floor*sensitivity)
        hot=levels>=gate
        # Ignore isolated low-energy bumps. A clear impulse such as a
        # tongue click need not last as long as a sustained vocal signal.
        strong = np.any(levels >= 2.5*gate)
        sustained = np.any(hot[:-3] & hot[1:-2] & hot[2:-1] & hot[3:])
        return bool(strong or sustained)

    def set_sensitivity(self, value):
        if not self.check:
            try:
                mic_prefs.change_gate(self.data_path,value)
            except OSError:
                self.status="Could not save input sensitivity"
                return
        self.sensitivity = self.microphone.detector.sensitivity = value

    def calibrate(self):
        if hasattr(self,'mix'):self.mix.quiet()
        if self.microphone.stream is None:
            self.microphone.open(self.device, sensitivity=self.sensitivity)
        else:
            self.microphone.detector.calibrate()
        self.last_heard = None

    def select_sample(self, name):
        self.offline_name = name
        self.offline_voice = None

    def sample_source(self):
        if self.offline_voice is None:
            self.offline_voice = load_wav(ASSETS / SAMPLES[self.offline_name],
                                          "WAV • " + self.offline_name)
        return self.offline_voice

    def preview(self):
        maze = self.prepare()
        overlay = self.preview_right == "Photo overlay"
        self.header("IMAGE TO MAZE", "Photo Maze",
                    "Compare photo edges and the wall grid on the same image." if overlay else
                    "Corners on connected edges increase the cost of carving through those walls.")
        self.button("Load image", (48, 131, 128, 40), lambda: self.browse("preview"))
        self.button("Next sample", (185, 131, 131, 40), self.next_sample)
        self.button("Rebuild", (325, 131, 100, 40), self.invalidate_image)
        self.button("Start game", (1145, 131, 167, 40), lambda: self.start(False), primary=True)
        text(self.screen, self.image_name, 449, 139, 18, CYAN, limit=550)
        map_data = (None if self.blind else maze_rgb(maze) if self.preview_right == "Maze"
                    else maze.influence)
        cards = [
            ("Original", self.image_view("Original"), "Input image", "image"),
            (self.preview_view, self.image_view(self.preview_view),
             f"{len(self.result_image.corners)} retained corners", "image"),
        ]
        if not overlay:
            cards.extend([
                ("Edges", self.image_view("Edges"), f'{maze.metrics["edge_pixels"]:,} edge pixels', "image"),
                (self.preview_right, map_data,
                 "Cyan start · Gold exit" if self.preview_right == "Maze" else "Wall protection weights",
                 "image" if self.preview_right == "Maze" else "heat"),
            ])
        for i, (heading, data, note, style) in enumerate(cards):
            self.picture((48+319*i, 184, 307, 339), heading, data, note=note,
                         style=style, smooth=i < 2 and heading != "RBinary")
        if overlay:
            if not self.blind and (self.wall_overlay is None or self.wall_overlay[0] is not maze):
                self.wall_overlay = maze, photo_wall_overlay(self.result_image, maze)
            self.picture((686, 184, 626, 339), "Photo overlay",
                         None if self.blind else self.wall_overlay[1],
                         note="Cyan = maze wall     Gold = Canny photo edge", smooth=True)
        self.image_tabs(545, 48, 1264, self.preview_view, self.select_preview)
        for i, mode in enumerate(("Maze", "Influence", "Photo overlay")):
            self.button(mode, (48+131*i, 602, 121, 36),
                        lambda mode=mode: setattr(self, "preview_right", mode),
                        active=self.preview_right == mode, size=15)
        m = maze.metrics
        text(self.screen, f'{m["shortest_path"]} steps to exit  ·  {m["dead_ends"]} dead ends  ·  '
             f'{m["connectivity"]:.0%} reachable', 455, 609, 17, ICE, mono=True)
        self.control_row(self.harris_controls() + [
            ("Maze size", self.size_override, (None, 13, 15, 17, 21, 25, 31, 35, 41),
             lambda v: self.update_setting("size_override", v)),
            ("Hide maze", "On" if self.blind else "Off", ("Off", "On"),
             lambda v: setattr(self, "blind", v == "On")),
        ], 683)
        structure = (f"{m['preprocessing']}  ·  {m['structure_lines']} Hough lines  ·  "
                     f"{m['simplified_segments']} contour segments  ·  {m['structure_pixels']:,} structure pixels"
                     f"  ·  {m['geometry_source'].title()} maze")
        self.footer(self.status or structure, AMBER if maze.fallback or self.status else MUTED)

    def help(self):
        lumen.help_screen(self)

    def start(self, offline=None, *, blind=None):
        if getattr(self,'warm',False) and not blind:
            self.team.cancel_voice()
            self.team.fist_until=0.
            if self.team.cam:self.team.cam.poll()
        else:self.team.cancel()
        self.warm=False
        self.team.hand_error = ''
        previous = self.game
        if offline is None:
            offline = previous.offline if previous else False
        if blind is None:
            blind = bool(previous and previous.blind and self.scene in ("play", "result"))
        demo = previous.demo if previous and self.scene in ("play", "result") else self.start_demo
        if offline:
            try:
                self.sample_source()
            except (OSError, ValueError) as error:
                self.status = f"WAV unavailable. {error}"
                return
            self.close_input()
        elif not self.check and self.microphone.stream is None:
            self.calibrate()
        base = self.prepare()
        maze = picture_maze(self.result_image, BLIND_SIZE[self.difficulty]) if blind else base
        self._stone_key = None
        self._stones = None
        self.game = EmberGame(maze, self.difficulty, demo=demo and not blind, offline=offline,
                              noise=self.noise, kernel=self.kernel, morphology=self.morphology,
                              blind=blind, quest=self.quest_enabled)
        self.inline_dsp = True
        self.movie=self.exposure=None
        self.tail=[]
        self.wing_time=0.
        self.meter_refresh=0.
        self.heading=self.game.aim
        self.comparing = False
        self.image_until = 0.
        self.show_audit = True
        self.source_preview = self.image_view("Corners")
        self.source_edges = self.image_view("Edges")
        self.camera = np.array(self.game.position)
        self.zoom = self.zoom_goal = 1. if blind else 2.05
        self.last_result = None
        self.pause = self.demo_menu = False
        self.replay_index = None
        self.pending_job = None
        self.pending_audio = None
        self.last_heard = None
        self.next_step = perf_counter()+1.5
        self.next_cue, self.next_beacon = self.next_step, self.next_step
        self.blind_preview_until = perf_counter()+5 if blind and self.practice == "5 seconds" else 0.
        if self.blind_preview_until:
            self.game.toggle_full_map()
        self.session_id = uuid4().hex[:12]
        self.route("play")

    def submit(self, captured):
        game = self.game
        self.last_heard = captured
        prepared = game.begin(captured)
        if prepared is None:
            if getattr(self,'field',None) and (game.pending or game.scan_cooldown):
                self.field.cues.note('Wait for the previous scan')
            return
        settings, job = prepared
        self.pending_job = (game, settings, self.executor.submit(job))

    def drain(self):
        if self.pending_job is None or not self.pending_job[2].done():
            return
        game, settings, future = self.pending_job
        self.pending_job = None
        if game is self.game:
            try:
                result=future.result()
                pulse=game._pending_pulse
                if not game.blind:
                    before=replay_view.map_rgb(game)
                game.publish(result, settings)
                if not game.blind and pulse is not None and game.last_scan is result[0]:
                    self.exposure=replay_view.Exposure(game,before,pulse)
                self.image_until=perf_counter()+3
                self.beam = game.last_scan.preferred(settings[0]) if game.last_scan else 0
                self.filtered_view = settings[0]
                if game.last_scan and self.sound and not self.check:
                    scan = game.last_scan
                    self.pending_audio = (game, scan.source.fs, self.executor.submit(
                        render_echo, scan.beams(settings[0]), scan.aim, self.expansion))
            except (OSError, RuntimeError, ValueError) as error:
                game.pending = False
                game.notify(f"Scan failed. {error}", 2)

    def update(self, seconds):
        if self.movie:
            self.movie.advance(seconds)
        active = self.scene == "play" and not self.pause and not self.demo_menu
        if active:
            self.team.update_hand(self.game)
        elif getattr(self,'warm',False) and self.scene in ('menu','preview','settings'):
            self.team.update_hand(None)
            self.team.fist_until=0.
            if self.team.hand_error:self.warm=False
        elif self.comparing or self.movie:
            if self.team.cam:
                self.team.cam.poll()
        else:
            self.warm=False
            self.team.cancel()
        self.drain()
        if self.pending_audio and self.pending_audio[2].done():
            game, fs, future = self.pending_audio
            self.pending_audio = None
            if game is self.game and self.scene == "play" and not self.pause:
                try:
                    echo = future.result()
                    if fs != FS:
                        from scipy.signal import resample_poly
                        from math import gcd
                        divisor = gcd(FS, fs)
                        echo = resample_poly(echo, FS//divisor, fs//divisor, axis=0)
                    if echo.size and self.team.blocks is None:
                        self.play_samples(echo,'Echo')
                except (ValueError, OSError, pg.error) as error:
                    self.status = f"Echo audio unavailable. {error}"
        if self.scene not in ("play", "analysis", "settings", "lab") and self.microphone.stream:
            self.close_input()
        if self.scene == "play" and not self.pause and not self.demo_menu:
            pressed = pg.key.get_pressed()
            motion = pressed[pg.K_d]-pressed[pg.K_a], pressed[pg.K_s]-pressed[pg.K_w]
            if self.game.demo and self.game.options.freeze_player:
                self.team.cancel_voice()
            manual = any(motion)
            motion = self.team.move(seconds, motion, self.game, self.mouse)
            if self.game.blind:
                if any(motion):
                    self.game.aim = atan2(motion[1], motion[0])
            else:
                self.aim_from_mouse()
            collisions = self.game.collisions
            tick_flight(self.game,seconds,motion,voice_motion=not manual)
            flight_effects.flight_motion(self,seconds)
            q = self.game.quest
            if q and (q.chime or self.game.status != "playing"):
                kind = q.chime if self.game.status == "playing" else self.game.status
                q.chime = ""
                if self.sound and self.team.blocks is None and not (hasattr(self,'mix') and self.mix.cue(self.game,kind)):
                    cue=quest_ui.cue(kind)
                    self.play_samples(aurora.pan(self.game,cue) if kind=='danger' else cue)
            if self.game.collisions != collisions:
                self.team.remaining = 0.
            if self.game.blind and self.sound and collisions < self.game.collisions:
                self.play_samples(bump(0.))
            if self.game.status != "playing":
                self.last_result = self.game.report()
                self.save_session()
                self.finished += 1
                self.won += self.game.status == "victory"
                self.route("result")
            else:
                self.camera += (np.array(self.game.position)-self.camera) * min(1., seconds*7)
                self.zoom += (self.zoom_goal-self.zoom)*min(1., seconds*9)
                if self.blind_preview_until and perf_counter() >= self.blind_preview_until:
                    self.game.toggle_full_map()
                    self.blind_preview_until = 0.
                if self.team.blocks is None:
                    self.play_blind_cues()
                    self.creature_audio()
        now = perf_counter()
        armed = ((self.listen == "Automatic" or pg.key.get_pressed()[pg.K_v])
                 and now >= self.mute_until and not self.pause and not self.demo_menu)
        if self.microphone.stream:
            automatic=self.listen=="Automatic"
            self.microphone.detector.confirm_automatic=automatic
            command = self.team.blocks is not None
            listening=(armed and not command and now >= self.team.silent_until and
                self.team.pending is None and self.team.waiting is None and (
                self.scene in ("settings", "lab") or
                (self.scene == "play" and not self.game.offline and not getattr(self.game,'scan_muted',False)
                 and not getattr(self.game.quest,'opened',False))))
            hints=self.field.cues if self.scene=='play' and getattr(self,'field',None) and not self.game.offline else None
            if hints and not self.game.scan_muted:
                captures=self.microphone.poll(armed=listening,sink=hints.observe)
                hints.listen(listening,bool(captures))
            else:captures=self.microphone.poll(armed=listening)
            if command and len(self.team.blocks) >= 300:
                self.team.release(self.microphone)
            for captured in captures:
                if automatic and hasattr(self,'mix') and self.mix.playback_only(captured):
                    if hints:hints.note("Game audio detected   /   Music reduced")
                    continue
                if automatic and not self.automatic_pulse(captured,self.sensitivity):
                    if hints:hints.note("Weak or brief sound   /   Clap closer")
                    continue
                self.last_heard = captured
                if self.scene == "play":
                    self.ack_time = now
                    self.submit(captured)

    def play_samples(self, stereo, bus='SFX'):
        if hasattr(self,'mix'):
            if self.mix.muted() or self.mix.panel or not self.mix.values[bus] or not self.mix.init():return False
            stereo=stereo*(self.mix.values[bus]/100)
        if (self.check or self.team.blocks is not None or
                self.team.pending is not None or perf_counter()<self.team.silent_until):
            return False
        if not self.audio_ready:
            try:
                pg.mixer.init(frequency=FS, size=-16, channels=2, buffer=512,
                              allowedchanges=0)
                self.audio_ready = True
            except pg.error:
                self.status = "Audio output unavailable. DSP remains active."
                return False
        if pg.mixer.get_init() != (FS, -16, 2):
            return False
        pcm = np.ascontiguousarray(np.clip(stereo, -.92, .92)*32767, dtype=np.int16)
        sample = pg.sndarray.make_sound(pcm)
        if self.output_style == "Speakers":
            self.mute_until = max(self.mute_until, perf_counter()+sample.get_length()+.15)
            self.microphone.cut(self.mute_until)
        return sample.play() is not None

    def save_session(self):
        if self.check:
            return
        game = self.game
        score = self.last_result[2]*(2 if game.blind else 1)
        bonus=self.field.earned if getattr(self,'field',None) and not game.blind else 0
        score+=bonus
        directory = self.data_path/"sessions"
        try:
            directory.mkdir(parents=True, exist_ok=True)
            event = {"id": self.session_id, "timestamp": datetime.now().isoformat(),
                     "blind": game.blind, "offline": game.offline, "assisted": game.assisted,
                     "dsp_comparison": game.quest.report_data if game.quest else None,
                     "quest": bool(game.quest),
                     "glyph": game.quest.glyph.label if game.quest else "",
                     "stuns": game.quest.stuns if game.quest else 0, "kills":getattr(game,"kills",0),
                     "score": score, "exploration_bonus": bonus, "result": game.status, "time_s": game.elapsed,
                     "crystals": game.collected, "wall_impacts": game.collisions,
                     "creature_contacts": game.monster_hits, "emissions": game.emission_log}
            (directory/f"{self.session_id}.json").write_text(json.dumps(event, indent=2),
                                                             encoding="utf-8")
            if game.status == "victory" and not (game.assisted or game.offline):
                ladder = self.data_path/("leaderboard-blind.jsonl" if game.blind
                                         else "leaderboard-quest.jsonl" if game.quest else "leaderboard-normal.jsonl")
                with ladder.open("a", encoding="utf-8") as output:
                    output.write(json.dumps({k: event[k] for k in ("id", "score", "time_s")})+"\n")
        except OSError:
            self.status = "Session storage unavailable."

    def play_blind_cues(self):
        game, now = self.game, perf_counter()
        if (not game.blind or not self.sound or self.check or game.pending
                or now < self.mute_until or self.microphone.detector.active):
            return
        if now >= self.next_beacon:
            cue = game.blind_cues(self.cue_rng, beacon=True)
            self.next_beacon = now+3.
        elif now >= self.next_cue:
            cue = game.blind_cues(self.cue_rng)
            self.next_cue = now+.25
        else:
            return
        if cue is not None:
            self.play_samples(cue)

    def creature_audio(self):
        if getattr(self.game.quest,"active",False):return
        game = self.game
        now = perf_counter()
        if (not self.sound or self.check or now < self.next_step or game.pending
                or self.microphone.detector.calibrating or self.microphone.detector.active
                or self.listen == "Hold V" and pg.key.get_pressed()[pg.K_v]):
            return
        source = game.nearest_audio()
        if source is not None and source[0] < 4.4:
            distance, angle, blocked, chasing = source
            try:
                if self.step_audio is None:
                    self.step_audio = footsteps(single=True)
                # Route around walls acoustically, then apply the binaural stage.
                mono = spatialize(self.step_audio, distance, angle, blocked, pan=False)[:, 0]
                self.play_samples(binaural(mono, FS, angle))
            except (OSError, ValueError):
                self.sound = False
        self.next_step = now+(.60 if source and source[3] else 1.65)

    def review_toggle(self):
        if not self.comparing:
            if self.game.pending or not self.game.last_scan:
                self.game.notify("Finish one scan to compare images",2)
                return
            if self.team.pending or self.team.blocks is not None:
                self.game.notify("Finish the voice command first",2)
                return
        self.comparing=not self.comparing
        self.pause=self.comparing
        if self.team.cam:
            self.team.cam.poll()
        self.team.fist_until=0.

    def event(self, event):
        if event.type==pg.KEYDOWN and event.key==pg.K_F11 and not self.check:
            if not getattr(self,'fullscreen',False):
                self.previous_size=self.window.get_size()
                self.window=pg.display.set_mode((0,0),pg.FULLSCREEN)
                self.fullscreen=True
            else:
                self.window=pg.display.set_mode(self.previous_size,pg.RESIZABLE)
                self.fullscreen=False
            return
        if self.movie:
            self.movie.event(self,event)
            return
        if self.comparing:
            if event.type==pg.KEYDOWN and event.key==pg.K_ESCAPE:
                self.review_toggle()
            elif event.type in (pg.QUIT,pg.MOUSEBUTTONDOWN,pg.MOUSEMOTION):
                super().event(event)
            elif event.type==pg.WINDOWFOCUSLOST:
                self.comparing=False
                self.pause=True
                self.team.cancel()
            return
        if event.type == pg.KEYUP and event.key == pg.K_o and self.team.blocks is not None:
            if self.scene == "play" and not self.pause and not self.demo_menu:
                self.team.release(self.microphone)
            else:
                self.team.cancel()
        elif event.type == pg.MOUSEWHEEL and self.scene == "play":
            if not self.game.full_map_visible:
                self.zoom_goal = float(np.clip(self.zoom_goal + .24*event.y, 1, 2.15))
        else:
            super().event(event)

    def key(self, event):
        key = event.key
        if self.path_entry is not None or self.scene not in ("play", "analysis"):
            if self.scene == "menu" and key == pg.K_RETURN:
                self.start(False)
            elif self.scene == "settings" and key == pg.K_ESCAPE:
                self.close_input()
                self.route("menu")
            else:
                super().key(event)
            return
        game = self.game
        if key == pg.K_F1 and not game.blind:
            game.toggle_demo()
            self.inline_dsp = True
            self.demo_menu = False
            self.replay_index = None
        elif key == pg.K_F2 and game.demo:
            game.options.freeze_monsters = not game.options.freeze_monsters
        elif self.scene == "analysis":
            if key in (pg.K_TAB, pg.K_ESCAPE):
                self.replay_index = None
                self.route("play")
            elif key in (pg.K_LEFT, pg.K_RIGHT):
                self.change_beam(-1 if key == pg.K_LEFT else 1)
        elif key == pg.K_ESCAPE:
            if self.demo_menu:
                self.demo_menu = False
            else:
                self.toggle_pause()
        elif key == pg.K_r:
            self.start()
        elif not self.pause and not self.demo_menu:
            if key == pg.K_b and not getattr(event,"repeat",False):
                replay_view.toggle(self)
            elif game.offline and pg.K_1 <= key <= pg.K_4:
                self.select_sample(list(SAMPLES)[key-pg.K_1])
                game.notify("Selected "+self.offline_name+"   /   Space to transmit")
            elif game.quest and key == pg.K_h:
                game.quest.guide = not game.quest.guide
                game.assisted |= game.quest.guide
                game.notify("Route assist on" if game.quest.guide else "Route hidden")
            elif game.quest and key == pg.K_j and not getattr(event,"repeat",False):
                if game.attack_wait<=0:
                    game.assisted = True
                    game.hand_attack()
            elif key == pg.K_o and not getattr(event, "repeat", False):
                self.team.begin(self.microphone)
                if self.team.blocks is not None:
                    self.pending_audio=None
                    if hasattr(self,'mix'):self.mix.begin_command()
                    elif self.audio_ready and pg.mixer.get_init():pg.mixer.stop()
            elif key == pg.K_g:
                self.team.toggle()
            elif key == pg.K_F3:
                if self.team.cam or self.team.camera_start or self.team.hand_error:
                    methods = ["mediapipe", "mp_gesture", "skin"]
                    self.team.toggle(methods[(methods.index(self.team.method)+1) % 3])
                else:
                    game.notify("Press G to enable camera first")
            elif key == pg.K_c and self.team.cam and self.team.method == "skin":
                ok = self.team.cam.calibrate_skin()
                game.notify("Skin sample updated" if ok is not None else "Waiting for camera")
            elif key == pg.K_q:
                game.scan_mode = "360°" if game.scan_mode == "Directional" else "Directional"
            elif key == pg.K_y:
                game.multipath = not game.multipath
                game.notify("Next scan: " + ("Multipath" if game.multipath else "Single echo"), 1.4)
            elif key == pg.K_e:
                if not getattr(event,'repeat',False) and self.inline_dsp and game.quest and not self.movie and not self.comparing:
                    started=game.interact()
                    if started:
                        self.microphone.cut(perf_counter())
                        self.team.fist_until=0.
                        if self.team.cam:self.team.cam.poll()
                        if getattr(self,'field',None):self.field.cues.until=0
            elif key == pg.K_F4 and not self.inline_dsp:
                game.filtering = not game.filtering
                if game.quest: game.quest.view(game)
            elif key == pg.K_f:
                if game.quest:
                    game.quest.stage = (game.quest.stage+1)%4
                    game.quest.view(game)
                else:
                    game.enhancement = not game.enhancement
            elif key == pg.K_m and not game.blind:
                game.toggle_full_map()
            elif key == pg.K_TAB:
                self.inline_dsp = not self.inline_dsp
            elif key == pg.K_SPACE and game.offline:
                self.aim_from_mouse()
                self.submit(self.sample_source())

    def listen_card(self, rect, game=None):
        rect = pg.Rect(rect)
        detector = self.microphone.detector
        offline = game is not None and game.offline
        source = self.last_heard
        live = self.microphone.stream is not None
        state = (self.sample_source().origin if offline else "Calibrating noise floor…" if
                 live and detector.calibrating else self.microphone.status)
        title = "Recorded WAV input" if offline else "Live microphone"
        box(self.screen, rect)
        text(self.screen, title, rect.x+15, rect.y+8, 20, bold=True)
        text(self.screen, state, rect.x+15, rect.y+36, 15,
             CYAN if offline or live else AMBER, limit=rect.w-30)
        empty = np.empty(0)
        if offline:
            spark(self.screen, (rect.x+15, rect.y+63, rect.w-30, rect.h-99),
                  source.raw if source else empty)
        else:
            width = (rect.w-43)//2
            traces = (("Live input · 100 ms", detector.tail if live else empty),
                      ("Last captured sound", source.raw if source else empty))
            for i, (label, trace) in enumerate(traces):
                x = rect.x+15+i*(width+13)
                text(self.screen, label, x, rect.y+60, 13, MUTED)
                spark(self.screen, (x, rect.y+80, width, rect.h-116), trace,
                      extent=.23 if i == 0 else None)
        message = (
            f"Captured RMS {source.rms:.3f}  ·  Peak {source.peak:.3f}" if offline and source else
            "Press Space to transmit the selected WAV" if offline else
            "Playback gate active" if self.mute_until > perf_counter() else
            f"RMS {detector.level:.4f}   Gate {detector.threshold:.4f}   Floor {detector.floor:.4f}")
        if source and source.clipped:
            message += "   CLIPPED"
        text(self.screen, message, rect.x+15, rect.bottom-28, 14,
             AMBER if source and source.clipped else MUTED, mono=True, limit=rect.w-30)

    def game_position(self, position):
        if lumen.compact(self):
            return lumen.waypoint(self,position)
        view = self.flight_rect()
        extent = self.game.size*METRES_PER_CELL
        zoom = self.flight_zoom()
        scale = view.w/extent*zoom
        margin = extent/(2*zoom)
        center_x, center_y = np.clip(self.camera, margin, extent-margin)
        return (view.centerx+(position[0]-center_x)*scale,
                view.centery+(position[1]-center_y)*scale)

    def flight_rect(self):
        if lumen.compact(self):
            return lumen.bounds(self)
        return GAME_MAP if self.inline_dsp else pg.Rect(38, 119, 675, 675)

    def flight_zoom(self):
        return 1. if self.game.full_map_visible else self.zoom

    def toggle_pause(self):
        super().toggle_pause()
        if self.pause:
            self.team.cancel_voice()

    def aim_from_mouse(self):
        team=self.team
        if team.voice_heading is not None:
            if team.remaining>0 or team.mouse_anchor is None or sum(
                    (x-y)**2 for x,y in zip(team.mouse_anchor,self.mouse))<=16:
                self.game.aim=team.voice_heading
                if team.remaining>0:team.mouse_anchor=tuple(self.mouse)
                return
            team.voice_heading=None
        if lumen.compact(self) and (self.mouse[1]<110 or self.mouse[1]>689):
            return
        if self.flight_rect().collidepoint(self.mouse):
            x, y = self.game_position(self.game.position)
            self.game.aim = atan2(self.mouse[1]-y, self.mouse[0]-x)

    def world_rect(self):
        x, y = self.game_position((0, 0))
        size = round(self.flight_rect().w*self.flight_zoom())
        return pg.Rect(round(x), round(y), size, size)

    def draw_map(self):
        screen, game = self.screen, self.game
        view = self.flight_rect()
        if not lumen.compact(self):
            box(screen, view.inflate(22, 22))
        saved = screen.get_clip()
        screen.set_clip(view)
        if game.blind and not game.full_map_visible:
            pg.draw.rect(screen, (3, 7, 13), view)
            screen.set_clip(saved)
            return
        demo = game.demo_view()
        full_maze = game.full_map_view()
        labels = game.fusion.labels
        raster = sonar_rgb(labels, game.fusion.balance)
        if game.quest:
            raster = quest_ui.terrain(game,labels,raster)
        if full_maze is not None or (demo and not game.options.estimated_map):
            background = np.full(raster.shape, (3, 7, 13), dtype=np.uint8)
            if full_maze is not None:
                fine = getattr(full_maze, "solid", None)
                if fine is None:
                    walls = full_maze.walls.repeat(MAP_RESOLUTION, 0).repeat(MAP_RESOLUTION, 1)
                else:
                    walls = fine
                    background = np.full((*fine.shape, 3), (3, 7, 13), dtype=np.uint8)
                detail = len(walls)//full_maze.size
                rho = getattr(full_maze, "reflectivity", None)
                if rho is None:
                    background[walls] = (56, 68, 82)
                else:
                    levels = rho.repeat(detail, 0).repeat(detail, 1)
                    color = np.column_stack((35+39*levels[walls], 46+42*levels[walls],
                                             62+40*levels[walls]))
                    background[walls] = color
            if full_maze is not None:
                background_map=background.copy()
            if not demo or game.options.estimated_map:
                seen = labels >= 0
                if game.quest: seen |= raster[:,:,0]>60
                if len(background) != len(raster):
                    ij = ((np.arange(len(background))+.5)*len(raster)/len(background)).astype(int)
                    seen = seen[ij[:, None], ij]
                    raster = raster[ij[:, None], ij]
                background[seen] = raster[seen]
            raster = background
        if not game.blind:
            if (self.exposure and full_maze is None and not demo
                    and self.exposure.scan is game.last_scan and game.filtering==self.exposure.filtering
                    and game.enhancement==self.exposure.enhanced):
                if not lumen.compact(self):
                    raster=self.exposure.flight(raster)
            if lumen.compact(self):
                # Render solid material from settled evidence only. Stage
                # colours are annotations, never new physical walls.
                stable=sonar_rgb(labels,game.fusion.balance)
                if full_maze is not None:
                    stable=background_map
                elif demo and not game.options.estimated_map:
                    stable=raster
                abbey.draw(self,stable)
                if getattr(self,'field',None):self.field.traces()
                if game.quest and full_maze is None and not demo:
                    abbey.overlay(self,raster,stable)
            else:lumen.rocks(self,raster)
        else:
            fit_array(screen,raster,self.world_rect())
        scale = view.w/(game.size*METRES_PER_CELL)*self.flight_zoom()
        if demo:
            self.draw_debug(*demo, scale)
        elif full_maze is not None:
            self.draw_maze_markers(full_maze)
        for row, col in game.crystals:
            y, x = row*MAP_RESOLUTION, col*MAP_RESOLUTION
            if full_maze is not None or np.any(labels[y:y+MAP_RESOLUTION, x:x+MAP_RESOLUTION] == 0):
                px, py = self.game_position(center((row, col)))
                lumen.crystal(screen,(px,py),game.elapsed,9)
        if game.quest:
            lumen.markers(self,scale)
        for wave in game.waves:
            self.draw_pulse(wave, scale)
        x, y = self.game_position(game.position)
        from .ember import inside
        guided=game.scan_mode=='Directional' and inside(game) and game.quest.active and not game.quest.opened
        aim=game.aim
        if guided:
            tx,ty=game.quest.target
            aim=atan2(ty-game.position[1],tx-game.position[0])
        pg.draw.line(screen, (116,245,236) if guided else (76,147,154), (x, y),
                     (x+39*cos(aim), y+39*sin(aim)))
        flight_effects.flyer(screen,(x,y),game,self)
        if game.burst > 0:
            origin = self.game_position(game.attack_origin)
            progress = 1-game.burst/.42
            if game.quest:
                flight_effects.shock(screen,origin,game.attack_radius*scale,progress)
            for offset in (() if game.quest else (0., .13)):
                radius = round(game.attack_radius*scale*(progress-offset))
                if radius > 2:
                    pg.draw.circle(screen, PURPLE, origin, radius, 2)
        for mob in game.monsters:
            if mob.stunned > 0:
                pos = self.game_position(mob.position)
                since=4.-mob.stunned if mob.stunned>2 else 2.-mob.stunned
                impact=game.burst>0 and abs(since-(.42-game.burst))<.06
                if impact:flight_effects.impact(screen,pos,since/.42)
                wobble=sin(game.elapsed*23)*(.45 if impact else .14)
                lumen.warden.draw(screen,pos,game.elapsed,small=game.full_map_visible,recoil=impact)
                pg.draw.circle(screen, PURPLE, pos, 20, 2)
                text(screen, "Z", pos[0]+10, pos[1]-19, 14, PURPLE, bold=True)
        onset_age = perf_counter()-self.ack_time
        if 0 <= onset_age < .23:
            pg.draw.circle(screen, CYAN, (x, y), round(13+58*onset_age), 1)
        screen.set_clip(saved)

    def draw_pulse(self, wave, scale):
        flight_effects.pulse(self,wave,scale)

    def draw_maze_markers(self, maze, show_exit=True):
        screen = self.screen
        start = self.game_position(center(maze.start))
        pg.draw.circle(screen, ICE, start, 6, 2)
        if show_exit:
            x, y = self.game_position(center(maze.exit))
            lumen.crystal(screen,(x,y),self.game.elapsed,12,True,True)

    def draw_debug(self, maze, monsters, truth, path, scale):
        screen, game, opt = self.screen, self.game, self.game.options
        self.draw_maze_markers(maze, show_exit=opt.exit)
        if path:
            pg.draw.lines(screen, (126, 181, 128), False,
                          [self.game_position(center(cell)) for cell in path], 2)
        if opt.rays:
            px, py = game.position
            mode = VOICE_MODES[game.scan_mode]
            angles = np.linspace(game.aim-mode.arc*pi/360, game.aim+mode.arc*pi/360, 72)
            r = game.last_scan.strategy.reach if game.quest and game.last_scan and game.last_scan.mode.arc==mode.arc else mode.reach
            outline = [self.game_position((px+r*cos(a), py+r*sin(a)))
                       for a in angles]
            if mode.arc < 360:
                outline = [self.game_position(game.position), *outline,
                           self.game_position(game.position)]
            pg.draw.aalines(screen, (137, 117, 72), False, outline)
        scan = game.last_scan
        history = game.replay()
        if scan and history:
            x, y = scan.position
            origin = self.game_position(scan.position)
            beams = scan.beams(history[0][2][0])
            for reading, reference in zip(beams, truth):
                heading = reading.receiver.angle

                def endpoint(distance):
                    return self.game_position((x+distance*cos(heading), y+distance*sin(heading)))

                true_end = endpoint(reference.distance if reference.distance is not None else scan.strategy.reach)
                if opt.rays:
                    pg.draw.line(screen, (146, 120, 68), origin, true_end)
                if opt.true_points and reference.distance is not None:
                    pg.draw.circle(screen, AMBER, true_end, 3)
                hit = reading.first
                if opt.estimated_points and hit:
                    good = reference.distance is not None and abs(hit.distance-reference.distance) <= .12
                    pg.draw.circle(screen, CYAN if good else PURPLE, endpoint(hit.distance), 5, 2)
                elif opt.estimated_points and reference.distance is not None:
                    px, py = true_end
                    pg.draw.line(screen, PURPLE, (px-4, py-4), (px+4, py+4))
        for monster in monsters:
            pos = self.game_position(monster.position)
            if opt.hearing:
                pg.draw.circle(screen, (125, 61, 79), pos,
                               max(1, round(max(.65, monster.hearing_radius)*scale)), 1)
            if opt.monsters:
                route = [self.game_position(center(item)) for item in monster.patrol_trace]
                if len(route) > 1:
                    pg.draw.lines(screen, (122, 69, 80), True, route, 1)
                lumen.warden.draw(screen,pos,game.elapsed,small=True)
                if monster.path:
                    pg.draw.line(screen, RED, pos, self.game_position(monster.path[0]), 2)
                text(screen, monster.state, pos[0]+9, pos[1]-8, 13, RED, bold=True)

    def input_status(self):
        t = self.team
        command = t.message or ("O   /   Voice needs live mode" if self.game.offline else "Hold O  /  Say a direction")
        text(self.screen, command, 712, 93, 15, AMBER if t.blocks is not None else CYAN,
             bold=True, limit=270)
        cam = t.hand_error or ("Starting camera..." if t.camera_start else
            ("G  Camera on   /   F3  Method" if t.cam else "G  Camera off   /   Gesture attack"))
        text(self.screen, cam, 1000, 93, 15, PURPLE, bold=True, limit=308)

    def hand_panel(self, y):
        t = self.team
        box(self.screen, (735, y, 577, 103))
        if t.frame is not None:
            fit_array(self.screen, t.frame[:, :, ::-1].copy(), (746, y+5, 124, 93))
        name = {"mediapipe":"21 landmarks", "mp_gesture":"Gesture model", "skin":"Skin mask"}[t.method]
        text(self.screen, name + "   /   " + (t.hand or "WAITING"), 885, y+8, 16, PURPLE, bold=True, limit=415)
        wait = self.game.attack_wait
        hint = f"Recharging   {wait:.1f} s" if wait else "Fist, then open your palm within 1 s"
        text(self.screen, hint, 885, y+38, 17, CYAN, bold=True)
        text(self.screen, "G off   /   F3 method   /   " + ("C calibrate" if t.method=="skin" else "Stun within 1.5 m"),
             885, y+70, 14, MUTED)

    def gameplay(self):
        if self.movie:
            self.movie.draw(self)
            return
        if self.comparing:
            showcase.compare(self)
            return
        screen, game = self.screen, self.game
        source = "RECORDED AUDIO MODE" if game.offline else "LIVE MICROPHONE"
        if game.blind:
            self.draw_blind_flight(source)
            return
        screen.blit(lumen.scenery('undercroft'),(0,0))
        light_x,light_y=self.game_position(game.position)
        lumen.light(screen,light_x,light_y,227,(4,13,19))
        lumen.spores(screen,game.elapsed)
        if lumen.compact(self):
            self.draw_map()
            gothic.hud(self)
            return
        mode = ("DEMO" if game.demo else "MAP DEMO" if game.full_map_visible else
                "ASSISTED" if game.assisted else "QUEST" if game.quest else "FREE FLIGHT")
        self.header(f"{source}  /  {mode}", self.image_name,
                    f"{self.difficulty}  ·  {game.scan_mode}  ·  {game.noise} cave noise  ·  "
                    "回波測距",
                    back=None)
        lumen.btn(self,"Return view","F1   Return" if game.demo else "Tab   Return",(555,42,140,40),
                  lambda:self.key(pg.event.Event(pg.KEYDOWN,key=pg.K_F1 if game.demo else pg.K_TAB)),size=15)
        self.button("Hide map · M" if game.full_map_visible else "Full map · M",
                    (708, 42, 147, 40), game.toggle_full_map, active=game.full_map_visible,
                    key="Full map")
        if game.demo:
            self.button("Demo options", (868, 42, 147, 40),
                        lambda: setattr(self, "demo_menu", True))
        elif game.quest:
            self.button("Compare", (868,42,147,40),self.review_toggle)
        self.button("Inspect scan", (1028, 42, 140, 40), self.open_analysis)
        self.button("Pause", (1181, 42, 131, 40), self.toggle_pause)
        self.draw_map()
        lumen.btn(self,'Slow replay','B   Replay',(422,42,121,40),lambda:replay_view.toggle(self),size=15)
        box(screen, (735, 132, 577, 121))
        for i, (tag, value, max_value, color) in enumerate((
            ("HEALTH", game.health, game.max_health, RED),
            ("ENERGY", game.energy, game.max_energy, CYAN),
        )):
            x = 750+i*277
            text(screen, f"{tag} {value:.0f}/{max_value:.0f}", x, 143, 14, color, mono=True)
            box(screen, (x, 168, 261, 9), BORDER, None, 4)
            if value:
                pg.draw.rect(screen, color, (x, 168, round(261*value/max_value), 9),
                             border_radius=4)
        for i, (label, value) in enumerate((
            ("TIME", duration(game.elapsed)), ("EMISSIONS", game.scans),
            ("ACCEPTED", game.successful), ("IMPACTS", game.collisions+game.monster_hits),
        )):
            x = 750+139*i
            text(screen, label, x, 190, 12, MUTED, mono=True)
            text(screen, value, x, 210, 23, TEXT, bold=True, mono=True)
        if game.quest:
            quest_ui.instruments(self,spark)
            if self.pause:
                self.overlay()
            if self.demo_menu and game.demo:
                self.demo_controls()
            return
        self.listen_card((735, 264, 577, 165), game)
        if self.inline_dsp:
            self.flight_signals((735, 440, 577, 235))
        else:
            box(screen, (735, 440, 577, 143))
            text(screen, "Sonar controls", 750, 452, 19, bold=True)
            text(screen, f"Q  {game.scan_mode}   ·   Filter {'on' if game.filtering else 'off'}   "
                 f"·   F  Image {'on' if game.enhancement else 'off'}",
                 750, 487, 16, CYAN, mono=True)
            text(screen, "Tab restores the DSP panel.", 750, 528, 16, MUTED)
        self.input_status()
        if self.team.cam or self.team.camera_start:
            self.hand_panel(686 if self.inline_dsp else 600)
        else:
            self.flight_image(688 if self.inline_dsp else 600)
        if game.message_time > 0:
            if self.team.cam or self.team.camera_start:
                text(screen, game.message, 710, 15, 15, AMBER, bold=True, limit=545)
            else:
                text(screen, game.message, 751, 779, 15, AMBER, bold=True, limit=545)
        self.footer(
            ("Space  Transmit WAV" if game.offline else
             "Hold V and make a sound" if self.listen == "Hold V" else "Make a sound to scan") +
            "   ·   Q  Scan mode   ·   E  Whiten   ·   F  Image   ·   M  Full map   ·   Tab  DSP   ·   F1  Demo   ·   Esc  Pause")
        if self.pause:
            self.overlay()
        if self.demo_menu and game.demo:
            self.demo_controls()

    def draw_blind_flight(self, source):
        game = self.game
        self.header(source, "Blind flight", "WASD moves and turns. Follow the repeating exit bell.",
                    back=None)
        self.button("Pause", (1181, 42, 131, 40), self.toggle_pause)
        self.draw_map()
        box(self.screen, (735, 132, 577, 121))
        text(self.screen, f"Health  {game.health}/{game.max_health}",
             752, 151, 23, RED, mono=True)
        text(self.screen, f"Energy  {game.energy:.0f}/{game.max_energy:.0f}",
             752, 197, 23, CYAN, mono=True)
        box(self.screen, (735, 267, 577, 172))
        text(self.screen, "Last transmitted sound", 752, 280, 23, bold=True)
        strategy = game.last_strategy
        message = (f"Range {strategy.reach:.2f} m  ·  Resolution {strategy.resolution*100:.0f} cm"
                   if strategy else "Make a short sound to hear the echo.")
        text(self.screen, message, 752, 329, 17, CYAN, mono=True)
        if strategy:
            text(self.screen, f"Creature hearing radius {strategy.heard_radius:.1f} m",
                 752, 367, 17, AMBER, mono=True)
        self.input_status()
        if self.team.cam or self.team.camera_start:
            self.hand_panel(460)
        if game.message_time:
            text(self.screen, game.message, 750, 580, 17, AMBER, limit=545)
        self.footer("WASD  Fly and face   ·   Q  Scan mode   ·   R  Restart   ·   Esc  Pause"
                    + ("   ·   Space  Transmit WAV" if game.offline else ""))
        if self.pause:
            self.overlay()

    def flight_image(self, y):
        screen = self.screen
        box(screen, (735, y, 577, 84))
        for i, frame in enumerate((self.source_preview, self.source_edges)):
            fit_array(screen, frame, (750+88*i, y+11, 82, 62), smooth=i == 0)
        text(screen, "Photo → Harris corners and edges → maze", 928, y+12, 17, bold=True)
        text(screen, f'{len(self.result_image.corners)} corners   ·   '
             f'{self.maze.metrics["edge_pixels"]:,} edge pixels', 928, y+43, 15, CYAN,
             mono=True, limit=368)

    def flight_signals(self, rect):
        rect = pg.Rect(rect)
        screen, game = self.screen, self.game
        box(screen, rect)
        text(screen, "Echo → delay → distance", rect.x+15, rect.y+8, 20, bold=True)
        text(screen, f"Filter {'ON' if game.filtering else 'OFF'}  ·  "
             f"F  Image {'ON' if game.enhancement else 'OFF'}",
             rect.right-12, rect.y+11, 13, CYAN, align="right", mono=True)
        scan = game.last_scan
        if scan is None:
            text(screen, "Scanning…" if game.pending else "Transmit a pulse to see its measured return.",
                 rect.x+16, rect.y+54, 16, MUTED)
            return
        filtering = game.filtering if game.quest else game.published_settings[0]
        beam = scan.beams(filtering)[scan.preferred(filtering)]
        hit = beam.first
        value = (f"{hit.distance:.3f} m  ·  {hit.delay*1000:.2f} ms  ·  {hit.confidence:.0%} confidence"
                 if hit else beam.reason)
        text(screen, value, rect.x+15, rect.y+39, 17, CYAN if hit else AMBER, mono=True)
        signals = (("FFT", scan.source.magnitude),
                   ("Echo", beam.processed), ("Inverse" if (scan.adaptive or beam.reason.startswith("OMP /")) and filtering else "Correlation", beam.correlation))
        for i, (label, waveform) in enumerate(signals):
            x = rect.x+15+184*i
            text(screen, label, x, rect.y+77, 14, MUTED)
            spark(screen, (x, rect.y+102, 174, 44 if game.quest else 75), waveform)
        if game.quest:
            return
        farthest = scan.farthest_return(filtering)
        summary = f"Farthest return {farthest:.2f} m" if farthest is not None else "No usable return"
        text(screen, f"{summary}  ·  {scan.hits(filtering)}/{scan.mode.count} beams",
             rect.x+15, rect.y+185, 15, ICE if farthest is not None else AMBER, mono=True)
        text(screen, f"Range {scan.strategy.reach:.2f} m  ·  {scan.strategy.resolution*100:.0f} cm resolution"
             f"  ·  {scan.strategy.heard_radius:.1f} m audible",
             rect.x+15, rect.y+209, 13, MUTED, mono=True, limit=550)

    def demo_controls(self):
        self.shade()
        box(self.screen, (292, 106, 776, 624), PANEL, CYAN, 16)
        text(self.screen, "Demo overlay", 318, 126, 36, bold=True)
        text(self.screen, "Settings apply to this flight. F1 returns to Normal mode.",
             320, 182, 17, MUTED)
        for i, item in enumerate(fields(DemoOptions)):
            x, y = 318+368*(i//7), 229+59*(i%7)
            enabled = getattr(self.game.options, item.name)
            self.button(("●  " if enabled else "○  ") + DEMO_LABELS[i], (x, y, 349, 44),
                        lambda name=item.name: self.toggle_assist(name), active=enabled,
                        align="left", key=f"Assist:{item.name}")
        self.button("Resume flight", (318, 657, 177, 43),
                    lambda: setattr(self, "demo_menu", False), primary=True)
        self.choice("Cave noise", self.game.noise, (516, 647, 238, 61),
                    tuple(NOISE_RMS), lambda v: setattr(self.game, "noise", v),
                    identity="Demo noise")

    def toggle_assist(self, name):
        options = self.game.options
        setattr(options, name, not getattr(options, name))

    def open_analysis(self):
        if not self.pause:
            self.replay_index = None
            self.filtered_view, self.analysis_image = self.game.published_settings
            self.route("analysis")

    def viewed_scan(self):
        if self.replay_index is not None and self.game.demo:
            history = self.game.replay()
            if history:
                return history[min(self.replay_index, len(history)-1)][:2]
        scan = self.game.last_scan
        return scan, self.game.demo_view()[2] if self.game.demo else ()

    def change_beam(self, change):
        scan, _ = self.viewed_scan()
        if scan:
            self.beam = (self.beam+change) % scan.mode.count

    def change_replay(self, change=0):
        history = self.game.replay()
        if history:
            self.replay_index = (max(0, (self.replay_index or 0)+change)) % len(history)
            scan, _, settings = history[self.replay_index]
            self.beam = scan.preferred(settings[0])
            self.filtered_view, self.analysis_image = settings

    def analysis(self):
        replay = self.replay_index is not None
        self.header("REPLAY MODE" if replay else "SIGNAL INSPECTOR", "Signal Inspector",
                    ("Same stored recording, received samples and noise on both filters." if replay else
                     "Inspect the captured input and both analyses of the last received waveform."),
                    back="play", label="Resume flight")
        scan, truth = self.viewed_scan()
        if scan is None:
            self.listen_card((48, 148, 1264, 320), self.game)
            self.footer("Transmit a pulse to populate the echo and range charts.")
            return
        beam_index = self.beam % scan.mode.count
        beam = scan.beams(self.filtered_view)[beam_index]
        ref = truth[beam_index] if truth else None
        actual = () if ref is None or ref.distance is None else (getattr(ref,"echoes",()) or (ref.distance,))
        self.button("‹", (48, 129, 42, 37), lambda: self.change_beam(-1), key="Beam-")
        self.button("›", (98, 129, 42, 37), lambda: self.change_beam(1), key="Beam+")
        text(self.screen, f"{beam_index+1:02d}/{scan.mode.count} · {degrees(beam.receiver.angle)%360:.1f}°"
             f"  ·  {scan.routing}  ·  {beam.reason}  ·  {len(beam.detections)} peaks", 155, 136, 17, CYAN, mono=True, limit=548)
        self.button("Raw", (684, 129, 83, 37), lambda: setattr(self, "filtered_view", False),
                    active=not self.filtered_view)
        self.button("Wiener" if scan.adaptive or scan.filtered[beam_index].reason.startswith("OMP /") else "Matched", (775, 129, 113, 37),
                    lambda: setattr(self, "filtered_view", True), active=self.filtered_view,
                    key="Band-pass")
        self.button("Image DSP", (896, 129, 118, 37),
                    lambda: setattr(self, "analysis_image", not self.analysis_image),
                    active=self.analysis_image)
        if self.game.demo:
            if replay:
                self.button("Newer", (1022, 129, 80, 37), lambda: self.change_replay(-1))
                self.button("Older", (1110, 129, 80, 37), lambda: self.change_replay(1))
                self.button("Latest scan", (1198, 129, 114, 37),
                            lambda: setattr(self, "replay_index", None))
            else:
                self.button("Replay scans", (1152, 129, 160, 37), self.change_replay)
        acoustic_plots(self.screen, beam, scan.filtered[beam_index], 48, 181, 1264,
                       137, actual, voice=True, inverse=scan.adaptive or scan.filtered[beam_index].reason.startswith("OMP /"))
        voice = scan.source
        series(self.screen, (48, 479, 307, 146), "Captured microphone / WAV",
               np.arange(len(voice.raw))/voice.fs*1000, voice.raw, " ms")
        series(self.screen, (369, 479, 307, 146), "Autocorrelation",
               np.arange(len(voice.autocorrelation))/voice.fs*1000,
               voice.autocorrelation, " ms", ICE)
        series(self.screen, (690, 479, 307, 146), "Input FFT magnitude",
               voice.frequencies/1000, voice.magnitude, " kHz", ICE)
        evidence = scan.variants[self.filtered_view, self.analysis_image]
        self.picture((1010, 479, 302, 299), "Comparison map",
                     sonar_rgb(evidence.labels, evidence.score))
        box(self.screen, (48, 640, 949, 138))
        text(self.screen, f"RMS {voice.rms:.4f}  ·  Peak {voice.peak:.4f}  ·  "
             f"{voice.duration*1000:.0f} ms  ·  {'Clipped' if voice.clipped else 'No clipping'}",
             63, 650, 16, CYAN, mono=True)
        text(self.screen, f"Dominant {voice.dominant:.0f} Hz  ·  Centroid {voice.centroid:.0f} Hz  ·  "
             f"90% bandwidth {voice.bandwidth:.0f} Hz", 63, 677, 16, ICE, mono=True)
        hit = beam.first
        value = (f"{hit.distance:.3f} m  ·  {hit.delay*1000:.2f} ms  ·  {hit.confidence:.0%}"
                 if hit else beam.reason)
        if hit:
            value += f"  ·  Peak {hit.peak:.2g}"
        text(self.screen, f"{value}  ·  PSR {measure(beam.psr_db, 1)} dB  ·  "
             f"Estimated SNR {measure(beam.estimated_snr, 1)} dB", 63, 705, 16, TEXT, mono=True)
        if ref:
            error = abs(ref.distance-hit.distance) if hit and ref.distance is not None else None
            text(self.screen, f"Truth {measure(ref.distance, 3)} m  ·  Error {measure(error, 3)} m  ·  "
                 f"Measured SNR {measure(ref.snr_db, 1)} dB", 63, 732, 16, AMBER, mono=True)
        self.footer("Gold dot  Accepted peak  ·  Purple ring  Rejected peak"
                    + ("  ·  Gold line  True delay" if ref else ""))

    def results(self):
        game = self.game
        maze, stats, score = self.last_result
        if game.quest and game.quest.report_data and self.show_audit:
            showcase.dsp_report(self)
            return
        caption = ("Assisted Demo" if game.assisted else "Blind flight" if game.blind else "Normal flight")
        if game.quest:
            caption = "Crystal quest" + ("  ·  Assisted" if game.assisted else "")
        caption += "  ·  Recorded Audio Mode" if game.offline else "  ·  Microphone"
        self.header("FLIGHT REPORT", "Exit reached" if game.status == "victory" else "Game over",
                    f"{caption}  ·  {self.image_name}  ·  Score {score*(2 if game.blind else 1)}")
        self.picture((48, 143, 421, 526), "Fused estimate",
                     sonar_rgb(game.fusion.labels, game.fusion.balance), note="From detected echoes")
        if game.quest:
            q = game.quest
            restored,percent = q.photograph(self.rgb,game.status=="victory")
            self.picture((485,143,421,526),f"Photograph restored  /  {percent:.0%}",
                         restored, note=f"Glyph  {q.glyph.label or 'Unsolved'}    /    Stuns  {q.stuns}    /    Crystals  {q.progress}/3")
        else:
            self.picture((485, 143, 421, 526), "Reference maze",
                         maze_rgb(maze), note="Cyan start  ·  Gold exit")
        box(self.screen, (922, 143, 390, 526))
        readings = (
            ("Time", duration(game.elapsed)), ("Sound emissions", game.scans),
            ("Successful / failed scans", f"{game.successful} / {game.failed}"),
            ("Valid beams", f"{game.beams_accepted} / {game.beams_attempted}"),
            ("Wall collisions", game.collisions), ("Creature contacts", game.monster_hits),
            ("Health / Energy", f"{game.health} / {game.energy:.0f}"),
            ("Observed wall IoU", measure(stats["iou"], 3)),
            ("Exploration coverage", f'{stats["coverage"]:.1%}'),
            ("Echo crystals", game.collected),
        )
        for i, (label, value) in enumerate(readings):
            y = 160+49*i
            text(self.screen, label, 942, y, 16, MUTED)
            text(self.screen, value, 1290, y, 18, CYAN, mono=True, align="right")
            pg.draw.line(self.screen, BORDER, (942, y+29), (1290, y+29))
        self.button("Play again", (48, 690, 167, 46), self.start, primary=True)
        self.button("New maze", (226, 690, 141, 46), lambda: self.route("preview"))
        if game.quest:
            self.button("DSP comparison",(380,690,192,46),lambda:setattr(self,"show_audit",True))
        self.footer("Accuracy is evaluated within observations. Coverage uses the entire map.")

    def loop(self):
        try:
            super().loop()
        finally:
            self.team.close()
            self.save_preferences()
            self.close_input()
            self.executor.shutdown(wait=True, cancel_futures=True)

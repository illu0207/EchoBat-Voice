"""Acquisition, calibrated sound segmentation and real-waveform features."""

from collections import deque
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from queue import Empty, Full, Queue

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .dsp.noise import NoiseSpectrum, blend, welch, white_spectrum
from .resources import ASSETS as ROOT_ASSETS
FS = 48000
ASSETS = ROOT_ASSETS / "audio"
SAMPLES = {"Clap": "clap.wav", "Tongue click": "click.wav",
           "Whistle": "whistle.wav", "Hum": "hum.wav"}


@dataclass
class Voice:
    raw: np.ndarray
    samples: np.ndarray
    fs: int
    rms: float
    peak: float
    clipped: bool
    frequencies: np.ndarray
    magnitude: np.ndarray
    dominant: float
    centroid: float
    band: tuple[float, float]
    autocorrelation: np.ndarray
    origin: str
    floor: float = .0015
    noise_profile: NoiseSpectrum | None = None

    @property
    def bandwidth(self):
        return self.band[1] - self.band[0]

    @property
    def duration(self):
        return len(self.raw) / self.fs


def waveform(raw, fs, origin, *, highpass=True):
    """Keep calibrated digital amplitude and the untouched recording."""
    raw = np.asarray(raw, dtype=np.float32).copy()
    if (raw.ndim != 1 or not np.all(np.isfinite(raw)) or not 8000 <= fs <= 192000
            or not round(.025 * fs) <= len(raw) <= round(.50 * fs)):
        raise ValueError("Provide 25–500 ms of finite mono audio at 8–192 kHz.")
    peak = float(np.max(np.abs(raw)))
    centered = raw.astype(float) - float(raw.mean())
    rms = float(np.sqrt(np.mean(centered**2)))
    if rms < 1e-6:
        raise ValueError("The recorded segment is silent.")
    processed = (signal.sosfiltfilt(signal.butter(2, 65, "highpass", fs=fs, output="sos"),
                                   centered) if highpass else centered)
    # A short edge taper avoids suppressing transient waveforms in the segment center.
    processed *= signal.windows.tukey(len(raw), alpha=min(.25, .007*fs/len(raw)))
    nfft = max(4096, 1 << (len(raw)-1).bit_length())
    frequency = np.fft.rfftfreq(nfft, 1/fs)
    magnitude = np.abs(np.fft.rfft(processed, n=nfft))
    power = magnitude**2
    total = power.sum()
    if total <= 1e-12:
        raise ValueError("No usable energy remains in the captured segment.")
    cdf = np.cumsum(power) / total
    limits = np.interp([.05, .95], cdf, frequency)
    acf = signal.correlate(processed, processed, method="fft")[len(processed)-1:]
    return Voice(raw, processed, fs, rms, peak, peak >= .98, frequency, magnitude,
                 float(frequency[np.argmax(magnitude[1:])+1]),
                 float(np.dot(frequency, power)/total), tuple(limits),
                 acf/max(acf[0], 1e-15), origin)


def load_wav(path, origin=None):
    fs, data = wavfile.read(path)
    if not 8000 <= fs <= 192000 or len(data) < fs*.025:
        raise ValueError("WAV must be at least 25 ms at 8–192 kHz.")
    if data.dtype == np.uint8:
        data = (data.astype(np.float32) - 128) / 128
    elif np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32) / float(-np.iinfo(data.dtype).min)
    else:
        data = data.astype(np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    fs = int(fs)
    if fs != FS:
        common = gcd(fs, FS)
        data = signal.resample_poly(data, FS//common, fs//common)
    # For longer files, pick the strongest 400 ms segment using a block energy sum.
    if len(data) > FS//2:
        block = FS//100
        powers = (data[:len(data)//block*block]**2).reshape(-1, block).mean(axis=1)
        sums = np.convolve(powers, np.ones(40), mode="valid")
        onset = int(np.argmax(sums)) * block
        data = data[onset:onset+40*block]
    return waveform(data, FS, origin or f"WAV • {Path(path).name}")


class Segmenter:
    """Frame-level RMS onset/offset FSM with pre-roll and a maximum segment size."""

    def __init__(self, fs=FS, sensitivity=3.5):
        self.fs = fs
        self.sensitivity = sensitivity
        self.confirm_automatic = False
        self.hot_samples = 0
        self.floor = .0015
        self.noise_spectrum = np.zeros(round(.01*fs)+1)
        self.level = 0.0
        self.calibration = []
        self.calibration_count = 0
        self.profile = white_spectrum(fs)
        self.quiet = []
        self.onsets = 0
        self.cooldown = 0
        self.preroll = deque(maxlen=3)
        self.active = []
        self.silent = 0
        self.overlong = False
        self.tail = np.zeros(round(.1*fs), dtype=np.float32)

    @property
    def threshold(self):
        minimum = .006*self.sensitivity/4.5 if self.confirm_automatic else .003
        return max(.003, minimum, self.floor*self.sensitivity)

    @property
    def calibrating(self):
        return bool(self.calibration_count)

    def calibrate(self):
        self.calibration.clear()
        self.quiet.clear()
        self.calibration_count = round(.9*self.fs)
        self.reset()

    def reset(self):
        self.hot_samples = 0
        self.preroll.clear()
        self.active.clear()
        self.silent = 0
        self.overlong = False

    def feed(self, frame, *, armed):
        frame = np.asarray(frame, dtype=np.float32)
        samples = len(frame)
        self.tail = np.concatenate((self.tail[samples:], frame))[-len(self.tail):]
        self.level = float(np.sqrt(np.mean((frame - frame.mean())**2)))
        self.cooldown = max(0, self.cooldown-samples)
        if self.calibrating:
            self.calibration.append(frame.copy())
            self.calibration_count = max(0, self.calibration_count-samples)
            if not self.calibrating:
                frames = np.stack(self.calibration)
                frames -= frames.mean(axis=1, keepdims=True)
                self.floor = max(.00015, float(np.percentile(
                    np.sqrt(np.mean(frames**2, axis=1)), 80)))
                self.profile = welch(frames, self.fs)
                self.noise_spectrum = self.profile.shape
                self.calibration.clear()
            return None
        if not armed:
            self.reset()
            return None
        active_frame = self.level >= self.threshold
        if self.overlong:
            self.silent = 0 if active_frame else self.silent + 1
            if self.silent*samples >= .04*self.fs:
                self.reset()
            return None
        if not self.active:
            # Confirm the attack before arming a segment. Weak taps should
            # not start the refractory period or hide a following clap.
            self.hot_samples = self.hot_samples+samples if active_frame and not self.cooldown else 0
            confirmed = (not self.confirm_automatic or self.level >= 2.5*self.threshold
                         or self.hot_samples >= round(.040*self.fs))
            if active_frame and not self.cooldown and confirmed:
                self.hot_samples = 0
                self.onsets += 1
                self.active = [*self.preroll, frame.copy()]
                self.preroll.clear()
            else:
                self.preroll.append(frame.copy())
                if not self.cooldown and not active_frame:
                    self.floor = max(.00015, .998*self.floor + .002*self.level)
                    self.quiet.append(frame.copy())
                    if len(self.quiet)*samples >= .50*self.fs:
                        quiet = np.concatenate(self.quiet)
                        self.profile = blend(self.profile, welch(quiet, self.fs), len(quiet)/self.fs)
                        self.noise_spectrum = self.profile.shape
                        self.quiet.clear()
            return None
        self.active.append(frame.copy())
        self.silent = 0 if self.level >= self.threshold*.60 else self.silent+1
        maximum = len(self.active) * samples >= round(.15*self.fs)
        if self.silent*samples < .030*self.fs and not maximum:
            return None
        segment = np.concatenate(self.active[:-1] if self.silent else self.active)
        self.reset()
        self.overlong = maximum
        self.cooldown = round(.27*self.fs)
        captured = waveform(segment, self.fs, "Live microphone")
        captured.floor, captured.noise_profile = self.floor, self.profile
        return captured


class Microphone:
    """PortAudio callback only enqueues fixed-size blocks. UI drains the queue."""

    def __init__(self):
        self.queue = Queue(maxsize=20)
        self.stream = None
        self.device = None
        self.detector = Segmenter()
        self.status = "Microphone off"
        self.warning = ""

    @staticmethod
    def devices():
        try:
            import sounddevice as sd
        except (ImportError, OSError):
            return []
        try:
            return [(i, d["name"]) for i, d in enumerate(sd.query_devices())
                    if d["max_input_channels"] > 0]
        except (sd.PortAudioError, OSError, RuntimeError, ValueError):
            return []

    def callback(self, indata, frames, time, status):
        if status:
            self.warning = str(status)
        try:
            self.queue.put_nowait(indata[:, 0].copy())
        except Full:
            self.warning = "Input dropped. Try a lower device sample rate."

    def open(self, device=None, *, sensitivity=3.5):
        self.close()
        try:
            import sounddevice as sd
        except (ImportError, OSError):
            self.status = "Install sounddevice with requirements.txt for live input."
            return False
        try:
            defaults = sd.query_devices(device, "input")
            rates = dict.fromkeys((FS, int(defaults["default_samplerate"]), 44100, 32000))
            failures = []
            for fs in rates:
                if not 8000 <= fs <= 192000:
                    continue
                try:
                    stream = sd.InputStream(device=device, channels=1, dtype="float32",
                                            samplerate=fs, blocksize=round(fs*.01),
                                            callback=self.callback)
                    try:
                        stream.start()
                    except Exception:
                        stream.close()
                        raise
                    self.stream = stream
                    self.device = device
                    self.detector = Segmenter(fs, sensitivity)
                    self.detector.calibrate()
                    self.warning = ""
                    self.status = f"{defaults['name']} · {fs/1000:g} kHz"
                    return True
                except (sd.PortAudioError, ValueError) as error:
                    failures.append(str(error))
            self.status = "Cannot open microphone. " + (failures[-1] if failures else "No supported rate.")
        except (sd.PortAudioError, OSError, RuntimeError, ValueError) as error:
            self.status = f"Microphone unavailable. {error}"
        return False

    def close(self):
        stream, self.stream = self.stream, None
        if stream is not None:
            try:
                stream.close()
            except (RuntimeError, OSError):
                pass
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except Empty:
                break

    def poll(self, *, armed, sink=None):
        captures = []
        for _ in range(self.queue.maxsize):
            try:
                block = self.queue.get_nowait()
            except Empty:
                break
            if sink is not None:
                sink(block)
            try:
                value = self.detector.feed(block, armed=armed)
            except ValueError as error:
                self.warning = str(error)
                continue
            if value is not None:
                captures.append(value)
        return captures

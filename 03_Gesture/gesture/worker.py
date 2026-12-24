"""給遊戲用的背景執行緒。

用法（遊戲端）：
    worker = GestureWorker(GestureConfig(method="mediapipe")).start()
    ...每幀...
    for ev in worker.poll():          # 不會卡住
        if ev.kind == "attack": ...
    worker.stop()
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque
from typing import List, Optional

import numpy as np

from .camera import Camera
from .config import GestureConfig
from .draw import draw_result
from .pipeline import GesturePipeline, StepOutput
from .types import GestureEvent


class GestureWorker:
    def __init__(self, cfg: Optional[GestureConfig] = None):
        self.cfg = cfg or GestureConfig()
        self.events: "queue.Queue[GestureEvent]" = queue.Queue()
        self._lock = threading.Lock()
        self._last_out: Optional[StepOutput] = None
        self._last_frame: Optional[np.ndarray] = None
        self._last_raw_frame: Optional[np.ndarray] = None
        self._flash_until = 0.0
        self._times = deque(maxlen=30)
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.camera: Optional[Camera] = None
        self.pipeline: Optional[GesturePipeline] = None
        self.error: Optional[BaseException] = None

    # ---------- 生命週期 ----------
    def start(self) -> "GestureWorker":
        c = self.cfg
        self.pipeline = GesturePipeline(c)   # 先建模型，失敗就直接丟例外
        self.camera = Camera(c.camera_index, c.width, c.height, c.fps, c.mirror).start()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="gesture", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self.camera:
            self.camera.stop()
        if self.pipeline:
            self.pipeline.close()

    # ---------- 主迴圈 ----------
    def _loop(self):
        seq = -1
        try:
            while self._running:
                frame, t, seq = self.camera.read(seq)
                if frame is None:
                    continue
                out = self.pipeline.step(frame, t)
                now = time.perf_counter()
                self._times.append(now)
                if out.attack:
                    self.events.put(GestureEvent("attack", t, now, self.cfg.method))
                    self._flash_until = now + 0.3
                vis = None
                if self.cfg.keep_debug_frame:
                    vis = draw_result(frame.copy(), out, self.cfg.method, self.fps,
                                      flash=now < self._flash_until,
                                      calib_box=self.cfg.calib_box if self.cfg.method == "skin" else None,
                                      skin_roi=self.cfg.skin_roi if self.cfg.method == "skin" else None)
                with self._lock:
                    self._last_out, self._last_frame, self._last_raw_frame = out, vis, frame
        except BaseException as e:      # 讓主執行緒看得到錯誤
            self.error = e
            self._running = False

    # ---------- 給遊戲呼叫 ----------
    def poll(self) -> List[GestureEvent]:
        """取出目前所有事件，不阻塞。"""
        evs = []
        while True:
            try:
                evs.append(self.events.get_nowait())
            except queue.Empty:
                return evs

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0] + 1e-9)

    def latest(self):
        """(StepOutput, 畫好骨架的 BGR 影像)；遊戲可以把影像縮小貼在角落。"""
        with self._lock:
            return self._last_out, self._last_frame

    def calibrate_skin(self):
        """膚色法專用：用最新一幀的校正框重新設定 Cr/Cb 門檻。"""
        with self._lock:
            frame = self._last_raw_frame
        if frame is None or self.cfg.method != "skin":
            return None
        return self.pipeline.detector.calibrate(frame)

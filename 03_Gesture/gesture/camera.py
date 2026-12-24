"""鏡頭擷取執行緒：永遠只保留最新一幀，避免 buffer 累積造成延遲。"""
from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class Camera:
    def __init__(self, index=0, width: int = 640, height: int = 480,
                 fps: int = 30, mirror: bool = True):
        self.index, self.width, self.height, self.fps = index, width, height, fps
        self.mirror = mirror
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frame: Optional[np.ndarray] = None
        self._t: float = 0.0
        self._seq: int = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "Camera":
        # index 可以是鏡頭編號，也可以是影片檔路徑（方便沒有鏡頭時測試）
        self._is_file = isinstance(self.index, str) and not self.index.isdigit()
        src = self.index if self._is_file else int(self.index)
        self._cap = cv2.VideoCapture(src)
        if not self._cap.isOpened():
            raise RuntimeError(f"打不開鏡頭 index={self.index}，試試 --camera 1，"
                               "或檢查系統的相機權限")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        while self._running:
            ok, frame = self._cap.read()
            t = time.perf_counter()          # 和遊戲、聲音模組共用同一個時鐘
            if not ok:
                if self._is_file:            # 影片播完就重頭播
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.005)
                continue
            if self._is_file:                # 影片檔照 fps 播放，模擬真的鏡頭
                time.sleep(1.0 / self.fps)
            if frame.shape[1] != self.width:
                frame = cv2.resize(frame, (self.width, self.height))
            if self.mirror and not self._is_file:   # 影片檔通常已經是鏡像，不再翻
                frame = cv2.flip(frame, 1)
            with self._cond:
                self._frame, self._t = frame, t
                self._seq += 1
                self._cond.notify_all()

    def read(self, last_seq: int = -1, timeout: float = 1.0) -> Tuple[Optional[np.ndarray], float, int]:
        """等到有比 last_seq 新的一幀才回傳 (frame, t_capture, seq)。"""
        with self._cond:
            self._cond.wait_for(lambda: self._seq != last_seq or not self._running, timeout)
            if self._frame is None or self._seq == last_seq or not self._running:
                return None, 0.0, self._seq
            return self._frame.copy(), self._t, self._seq

    def stop(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._cap:
            self._cap.release()

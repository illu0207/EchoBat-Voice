"""主要方法：MediaPipe HandLandmarker 取 21 個關鍵點，再用距離比例判斷手指是否伸直。

關鍵點編號（MediaPipe 定義）：
    0 手腕
    拇指 1 CMC, 2 MCP, 3 IP, 4 TIP
    食指 5 MCP, 6 PIP, 7 DIP, 8 TIP
    中指 9..12   無名指 13..16   小指 17..20
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .config import GestureConfig
from .types import FrameResult, HandState

WRIST = 0
FINGERS = {  # 名稱: (MCP, TIP)
    "index": (5, 8),
    "middle": (9, 12),
    "ring": (13, 16),
    "pinky": (17, 20),
}
THUMB_TIP, INDEX_MCP, MIDDLE_MCP = 4, 5, 9


def count_extended(pts: np.ndarray, cfg: GestureConfig) -> tuple[int, dict]:
    """pts: (21, 2 或 3)。回傳 (伸直手指數, 每根手指是否伸直)。

    全部用「距離比例」判斷，所以和手離鏡頭遠近、手掌旋轉無關。
    """
    pts = np.asarray(pts, dtype=np.float64)
    d = lambda a, b: float(np.linalg.norm(pts[a] - pts[b]))
    palm = d(WRIST, MIDDLE_MCP) + 1e-9
    ext = {}
    for name, (mcp, tip) in FINGERS.items():
        ext[name] = d(tip, WRIST) / (d(mcp, WRIST) + 1e-9) > cfg.finger_extend_ratio
    ext["thumb"] = d(THUMB_TIP, INDEX_MCP) / palm > cfg.thumb_extend_ratio
    return sum(ext.values()), ext


def classify(n: int, ext: dict, cfg: GestureConfig) -> HandState:
    """OPEN：伸直手指 >= open_min_fingers。
    FIST：食指到小指四指全部彎曲（不管拇指，因為握拳時拇指位置因人而異）。
    比「1」(只伸食指) 不算握拳，避免「比 1 -> 張開」誤觸發。"""
    if n >= cfg.open_min_fingers:
        return HandState.OPEN
    if not any(ext[f] for f in FINGERS):
        return HandState.FIST
    return HandState.UNKNOWN


def _check_model(path: str, url_hint: str):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"找不到模型檔 {path}\n請先執行：python tools/download_models.py\n（來源：{url_hint}）")


class LandmarkDetector:
    """VIDEO 模式：每幀給遞增的時間戳，MediaPipe 會在幀間做追蹤，比 IMAGE 模式快。"""

    name = "mediapipe"

    def __init__(self, cfg: GestureConfig):
        from mediapipe.tasks.python import BaseOptions, vision
        _check_model(cfg.hand_model, "hand_landmarker.task")
        self.cfg = cfg
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=cfg.hand_model),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=cfg.min_detection_conf,
            min_hand_presence_confidence=cfg.min_detection_conf,
            min_tracking_confidence=cfg.min_tracking_conf,
        )
        self._lm = vision.HandLandmarker.create_from_options(opts)
        self._last_ts = -1

    def _timestamp_ms(self, t: float) -> int:
        ts = int(t * 1000)
        if ts <= self._last_ts:          # MediaPipe 要求嚴格遞增
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def process(self, frame_bgr: np.ndarray, t_frame: float) -> FrameResult:
        import mediapipe as mp
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._lm.detect_for_video(img, self._timestamp_ms(t_frame))
        if not res.hand_landmarks:
            return FrameResult(HandState.NONE, t_frame=t_frame,
                               proc_ms=(time.perf_counter() - t0) * 1e3)
        h, w = frame_bgr.shape[:2]
        lm = res.hand_landmarks[0]
        px = np.array([[p.x * w, p.y * h] for p in lm])
        # 優先用 3D 世界座標（公尺），手掌轉向時比 2D 更穩；沒有就用像素座標
        if res.hand_world_landmarks:
            pts = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[0]])
        else:
            pts = px
        n, ext = count_extended(pts, self.cfg)
        return FrameResult(classify(n, ext, self.cfg), n_fingers=n, t_frame=t_frame,
                           proc_ms=(time.perf_counter() - t0) * 1e3, landmarks_px=px)

    def close(self):
        self._lm.close()


class GestureRecognizerDetector:
    """對照組：MediaPipe 內建 Gesture Recognizer，直接輸出 Closed_Fist / Open_Palm。"""

    name = "mp_gesture"

    def __init__(self, cfg: GestureConfig, min_score: float = 0.5):
        from mediapipe.tasks.python import BaseOptions, vision
        _check_model(cfg.gesture_model, "gesture_recognizer.task")
        self.cfg, self.min_score = cfg, min_score
        opts = vision.GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=cfg.gesture_model),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=cfg.min_detection_conf,
            min_tracking_confidence=cfg.min_tracking_conf,
        )
        self._rec = vision.GestureRecognizer.create_from_options(opts)
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, t_frame: float) -> FrameResult:
        import mediapipe as mp
        t0 = time.perf_counter()
        ts = max(int(t_frame * 1000), self._last_ts + 1)
        self._last_ts = ts
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._rec.recognize_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        if not res.hand_landmarks:
            return FrameResult(HandState.NONE, t_frame=t_frame,
                               proc_ms=(time.perf_counter() - t0) * 1e3)
        h, w = frame_bgr.shape[:2]
        px = np.array([[p.x * w, p.y * h] for p in res.hand_landmarks[0]])
        state = HandState.UNKNOWN
        if res.gestures and res.gestures[0]:
            top = res.gestures[0][0]
            if top.score >= self.min_score:
                state = {"Closed_Fist": HandState.FIST,
                         "Open_Palm": HandState.OPEN}.get(top.category_name, HandState.UNKNOWN)
        return FrameResult(state, t_frame=t_frame,
                           proc_ms=(time.perf_counter() - t0) * 1e3, landmarks_px=px)

    def close(self):
        self._rec.close()

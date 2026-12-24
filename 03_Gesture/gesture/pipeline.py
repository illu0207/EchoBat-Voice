"""把「偵測器 + 多幀投票 + 狀態機」包成一個物件；即時（worker）和離線評估共用。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import GestureConfig
from .temporal import AttackStateMachine, MajorityVoter
from .types import FrameResult, HandState


def make_detector(cfg: GestureConfig):
    if cfg.method == "mediapipe":
        from .landmark_detector import LandmarkDetector
        return LandmarkDetector(cfg)
    if cfg.method == "mp_gesture":
        from .landmark_detector import GestureRecognizerDetector
        return GestureRecognizerDetector(cfg)
    if cfg.method == "skin":
        from .skin_detector import SkinDetector
        return SkinDetector(cfg)
    raise ValueError(f"未知的方法：{cfg.method}（可用 mediapipe / mp_gesture / skin）")


@dataclass
class StepOutput:
    raw: FrameResult          # 單幀結果
    smooth: HandState         # 投票後狀態
    phase: str                # 狀態機階段
    attack: bool              # 這一幀是否觸發攻擊


class GesturePipeline:
    def __init__(self, cfg: GestureConfig, detector=None):
        self.cfg = cfg
        self.detector = detector if detector is not None else make_detector(cfg)
        self.voter = MajorityVoter(cfg.vote_window, cfg.vote_min_count)
        self.fsm = AttackStateMachine(cfg)

    def step(self, frame_bgr: np.ndarray, t_frame: float) -> StepOutput:
        raw = self.detector.process(frame_bgr, t_frame)
        smooth = self.voter.update(raw.state)
        attack = self.fsm.update(smooth, t_frame)
        return StepOutput(raw, smooth, self.fsm.phase, attack)

    def reset(self):
        self.voter.reset()
        self.fsm.reset()

    def close(self):
        self.detector.close()

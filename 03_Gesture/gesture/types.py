"""共用的資料型別。"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


class HandState(str, enum.Enum):
    NONE = "none"        # 畫面中沒有手
    FIST = "fist"        # 握拳（0~1 指伸直）
    OPEN = "open"        # 張開手掌（4~5 指伸直）
    UNKNOWN = "unknown"  # 有手，但介於兩者之間


@dataclass
class FrameResult:
    """單一影格的偵測結果（還沒做時間平滑）。"""
    state: HandState
    n_fingers: int = -1                     # 伸直手指數，-1 = 無法判斷
    t_frame: float = 0.0                    # 影格擷取時間（time.perf_counter）
    proc_ms: float = 0.0                    # 這一幀的處理時間
    landmarks_px: Optional[np.ndarray] = None   # (21, 2) 像素座標，只有 MediaPipe 有
    contour: Optional[np.ndarray] = None        # 手的輪廓，只有膚色法有
    hull_pts: Optional[np.ndarray] = None
    defect_pts: list = field(default_factory=list)
    mask: Optional[np.ndarray] = None           # 膚色遮罩，除錯用


@dataclass
class GestureEvent:
    """觸發攻擊時送給遊戲的事件。"""
    kind: str            # 目前只有 "attack"
    t_frame: float       # 完成手勢那一幀的擷取時間（perf_counter）
    t_emit: float        # 事件送出的時間（perf_counter）
    method: str          # "mediapipe" / "mp_gesture" / "skin"

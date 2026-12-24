"""時間平滑（多幀投票）與「握拳 -> 張開」狀態機。和偵測方法無關，兩種方法共用。"""
from __future__ import annotations

from collections import Counter, deque
from typing import Optional

from .config import GestureConfig
from .types import HandState


class MajorityVoter:
    """最近 N 幀多數決；最高票不到 min_count 就回傳 UNKNOWN。"""

    def __init__(self, window: int = 5, min_count: int = 3):
        self.buf: deque = deque(maxlen=window)
        self.min_count = min_count

    def update(self, s: HandState) -> HandState:
        self.buf.append(s)
        state, cnt = Counter(self.buf).most_common(1)[0]
        return state if cnt >= self.min_count else HandState.UNKNOWN

    def reset(self):
        self.buf.clear()


class AttackStateMachine:
    """
    IDLE    --握拳連續 fist_min_frames 幀-->  ARMED
    ARMED   --open_window_s 內出現張開-->     觸發攻擊，進入 COOLDOWN
    ARMED   --最後一次握拳後超過 open_window_s--> IDLE
    COOLDOWN--過了 cooldown_s-->               IDLE（必須重新握拳才能再觸發）

    只張開不先握拳不會觸發；一直張著手也不會連發。
    """

    IDLE, ARMED, COOLDOWN = "IDLE", "ARMED", "COOLDOWN"

    def __init__(self, cfg: GestureConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.phase = self.IDLE
        self.fist_count = 0
        self.t_last_fist: Optional[float] = None
        self.t_cool_end = 0.0

    def update(self, s: HandState, t: float) -> bool:
        """輸入平滑後狀態與時間，回傳這一幀是否觸發攻擊。"""
        cfg = self.cfg
        if self.phase == self.COOLDOWN:
            if t < self.t_cool_end:
                return False
            self.phase, self.fist_count = self.IDLE, 0

        if self.phase == self.IDLE:
            if s == HandState.FIST:
                self.fist_count += 1
                self.t_last_fist = t
                if self.fist_count >= cfg.fist_min_frames:
                    self.phase = self.ARMED
            else:
                self.fist_count = 0
            return False

        # ARMED
        if s == HandState.FIST:
            self.t_last_fist = t
            return False
        if t - self.t_last_fist > cfg.open_window_s:
            self.phase, self.fist_count = self.IDLE, 0
            return False
        if s == HandState.OPEN:
            self.phase = self.COOLDOWN
            self.t_cool_end = t + cfg.cooldown_s
            self.fist_count = 0
            return True
        return False

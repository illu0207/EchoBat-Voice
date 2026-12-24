"""不需要鏡頭的單元測試：python -m pytest tests -q"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gesture.config import GestureConfig
from gesture.skin_detector import SkinDetector
from gesture.temporal import AttackStateMachine, MajorityVoter
from gesture.types import HandState as H

DT = 1 / 30


def run_fsm(seq, cfg=None):
    cfg = cfg or GestureConfig()
    fsm = AttackStateMachine(cfg)
    return [i for i, s in enumerate(seq) if fsm.update(s, i * DT)]


def test_voter_majority_and_unknown():
    v = MajorityVoter(5, 3)
    out = [v.update(s) for s in [H.FIST, H.OPEN, H.FIST, H.OPEN, H.FIST]]
    assert out[-1] == H.FIST
    v.reset()
    out = [v.update(s) for s in [H.FIST, H.OPEN, H.NONE, H.UNKNOWN]]
    assert out[-1] == H.UNKNOWN


def test_fist_then_open_triggers_once():
    seq = [H.FIST] * 10 + [H.OPEN] * 30
    assert run_fsm(seq) == [10]


def test_open_without_fist_never_triggers():
    assert run_fsm([H.NONE] * 5 + [H.OPEN] * 60) == []


def test_short_fist_does_not_arm():
    assert run_fsm([H.FIST] * 2 + [H.OPEN] * 10) == []


def test_too_slow_open_does_not_trigger():
    seq = [H.FIST] * 10 + [H.UNKNOWN] * 40 + [H.OPEN] * 10   # 40 幀 ≈ 1.33 s > 1 s
    assert run_fsm(seq) == []


def test_transition_frames_allowed():
    seq = [H.FIST] * 10 + [H.UNKNOWN] * 5 + [H.OPEN] * 5
    assert run_fsm(seq) == [15]


def test_cooldown_and_repeat():
    one = [H.FIST] * 8 + [H.OPEN] * 20
    assert run_fsm(one * 3) == [8, 36, 64]


def test_cooldown_blocks_quick_retrigger():
    cfg = GestureConfig(cooldown_s=2.0)
    seq = [H.FIST] * 5 + [H.OPEN] * 3 + [H.FIST] * 5 + [H.OPEN] * 3
    assert run_fsm(seq, cfg) == [5]


def _synthetic_hand(open_hand: bool):
    img = np.full((480, 640, 3), (40, 90, 40), np.uint8)       # 綠色背景
    skin = (120, 150, 210)                                       # BGR 膚色
    cx, cy = 480, 300
    cv2.ellipse(img, (cx, cy), (70, 85), 0, 0, 360, skin, -1)
    if open_hand:
        for ang in (-60, -25, 0, 25, 55):
            a = np.radians(ang - 90)
            p0 = (int(cx + 60 * np.cos(a)), int(cy + 70 * np.sin(a)))
            p1 = (int(cx + 170 * np.cos(a)), int(cy + 190 * np.sin(a)))
            cv2.line(img, p0, p1, skin, 26)
    return img


def test_skin_detector_counts_fingers():
    det = SkinDetector(GestureConfig())
    r_open = det.process(_synthetic_hand(True), 0.0)
    r_fist = det.process(_synthetic_hand(False), 0.0)
    assert r_open.state == H.OPEN, r_open.n_fingers
    assert r_fist.state == H.FIST, r_fist.n_fingers


def test_skin_calibration_changes_range():
    cfg = GestureConfig()
    det = SkinDetector(cfg)
    img = np.zeros((480, 640, 3), np.uint8)
    img[:] = (120, 150, 210)
    cr, cb = det.calibrate(img)
    assert cr[0] < cr[1] and cb[0] < cb[1]


def test_landmark_rules_on_synthetic_hand():
    """用手刻的 21 點：張開手 5 指、握拳 0 指、比 1 不算握拳。"""
    from gesture.landmark_detector import classify, count_extended
    cfg = GestureConfig()

    def hand(ext_flags):
        pts = np.zeros((21, 2))
        mcps = {1: (-0.5, -0.3), 5: (-0.3, -1.0), 9: (0.0, -1.0), 13: (0.3, -0.95), 17: (0.55, -0.85)}
        for k, (base, flag) in enumerate(zip([1, 5, 9, 13, 17], ext_flags)):
            mx, my = mcps[base]
            for j in range(4):
                if base == 1:
                    pts[base + j] = (mx - 0.3 * j, my - 0.2 * j) if flag else (mx + 0.15 * j, my - 0.15 * j)
                elif flag:
                    pts[base + j] = (mx * (1 + 0.2 * j), my * (1 + 0.3 * j))
                else:
                    pts[base + j] = (mx, my * (1 - 0.15 * j))   # 往手腕彎回去
        return pts

    n, ext = count_extended(hand([1, 1, 1, 1, 1]), cfg)
    assert classify(n, ext, cfg) == H.OPEN
    n, ext = count_extended(hand([0, 0, 0, 0, 0]), cfg)
    assert classify(n, ext, cfg) == H.FIST
    n, ext = count_extended(hand([0, 1, 0, 0, 0]), cfg)
    assert classify(n, ext, cfg) == H.UNKNOWN

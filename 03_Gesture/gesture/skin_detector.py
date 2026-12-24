"""比較基準：YCrCb 膚色分割 + 形態學 + 輪廓凸包缺陷數手指。

流程：
    BGR -> YCrCb -> 只看 Cr、Cb（亮度 Y 不用，對光線比較不敏感）
    -> inRange 二值化 -> 高斯模糊 + 開運算去雜點 + 閉運算補洞
    -> 取 ROI 內面積最大的輪廓當作手
    -> convexHull + convexityDefects，深度夠深且夾角夠小的缺陷 = 兩指之間的凹陷
    -> 手指數 ≈ 凹陷數 + 1
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from .config import GestureConfig
from .types import FrameResult, HandState


def _roi_px(rel, w, h):
    x0, y0, x1, y1 = rel
    return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)


class SkinDetector:
    name = "skin"

    def __init__(self, cfg: GestureConfig):
        self.cfg = cfg
        self.cr = tuple(cfg.cr_range)
        self.cb = tuple(cfg.cb_range)
        self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.open_kernel,) * 2)
        self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.close_kernel,) * 2)

    # ---------- 膚色校正 ----------
    def calibrate(self, frame_bgr: np.ndarray) -> tuple:
        """玩家把手掌放滿校正框後呼叫。用框內 Cr、Cb 的平均 ± k·std 當新門檻。"""
        h, w = frame_bgr.shape[:2]
        x0, y0, x1, y1 = _roi_px(self.cfg.calib_box, w, h)
        ycc = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2YCrCb)
        cr, cb = ycc[..., 1].astype(np.float64), ycc[..., 2].astype(np.float64)
        # 去掉極端值（可能框到背景），只用中間 80% 的像素
        def rng(ch):
            lo, hi = np.percentile(ch, [10, 90])
            core = ch[(ch >= lo) & (ch <= hi)]
            m, s = core.mean(), max(core.std(), 2.0)
            k = self.cfg.calib_k
            return int(max(0, m - k * s)), int(min(255, m + k * s))
        self.cr, self.cb = rng(cr), rng(cb)
        return self.cr, self.cb

    # ---------- 分割 ----------
    def segment(self, frame_bgr: np.ndarray) -> np.ndarray:
        ycc = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        lo = np.array([0, self.cr[0], self.cb[0]], np.uint8)
        hi = np.array([255, self.cr[1], self.cb[1]], np.uint8)
        mask = cv2.inRange(ycc, lo, hi)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._k_close)
        return mask

    # ---------- 數手指 ----------
    def count_fingers(self, cnt: np.ndarray):
        cfg = self.cfg
        hull_idx = cv2.convexHull(cnt, returnPoints=False)
        hull_pts = cv2.convexHull(cnt)
        area = cv2.contourArea(cnt)
        hull_area = cv2.contourArea(hull_pts) + 1e-9
        solidity = area / hull_area
        (_, _), radius = cv2.minEnclosingCircle(cnt)
        defect_pts = []
        if hull_idx is not None and len(hull_idx) > 3:
            hull_idx = np.sort(hull_idx.reshape(-1)).reshape(-1, 1)  # convexityDefects 需要單調的索引
            try:
                defects = cv2.convexityDefects(cnt, hull_idx)
            except cv2.error:
                defects = None
            if defects is not None:
                for s, e, f, depth in defects.reshape(-1, 4):  # OpenCV 4 是 (N,1,4)，5 是 (N,4)
                    pts = cnt.reshape(-1, 2)
                    start, end, far = pts[s].astype(float), pts[e].astype(float), pts[f]
                    if depth / 256.0 < cfg.defect_min_depth * radius:
                        continue
                    a = np.linalg.norm(end - start)
                    b = np.linalg.norm(far - start)
                    c = np.linalg.norm(end - far)
                    if b * c == 0:
                        continue
                    ang = math.degrees(math.acos(np.clip((b * b + c * c - a * a) / (2 * b * c), -1, 1)))
                    if ang <= cfg.defect_max_angle_deg:
                        defect_pts.append(tuple(int(v) for v in far))
        n_def = len(defect_pts)
        if n_def > 0:
            n = min(n_def + 1, 5)
        else:
            # 沒有凹陷：握拳（很飽滿）或只伸一指（凸包裡空了一塊）
            n = 0 if solidity >= cfg.fist_solidity else 1
        return n, hull_pts, defect_pts, solidity

    def process(self, frame_bgr: np.ndarray, t_frame: float) -> FrameResult:
        t0 = time.perf_counter()
        cfg = self.cfg
        h, w = frame_bgr.shape[:2]
        x0, y0, x1, y1 = _roi_px(cfg.skin_roi, w, h)
        mask_full = np.zeros((h, w), np.uint8)
        mask = self.segment(frame_bgr[y0:y1, x0:x1])
        mask_full[y0:y1, x0:x1] = mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        res = FrameResult(HandState.NONE, t_frame=t_frame, mask=mask_full)
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            if cv2.contourArea(cnt) >= cfg.min_hand_area * mask.size:
                n, hull, defects, _ = self.count_fingers(cnt)
                off = np.array([x0, y0])
                res.contour = cnt + off
                res.hull_pts = hull + off
                res.defect_pts = [(p[0] + x0, p[1] + y0) for p in defects]
                res.n_fingers = n
                if n >= cfg.open_min_fingers:
                    res.state = HandState.OPEN
                elif n <= cfg.fist_max_fingers:
                    res.state = HandState.FIST
                else:
                    res.state = HandState.UNKNOWN
        res.proc_ms = (time.perf_counter() - t0) * 1e3
        return res

    def close(self):
        pass

"""把偵測結果畫在影像上（Demo 用）。不依賴 mediapipe.solutions，新版 MediaPipe 也能用。"""
from __future__ import annotations

import cv2
import numpy as np

from .types import HandState

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]
COLORS = {
    HandState.NONE: (128, 128, 128),
    HandState.FIST: (0, 140, 255),
    HandState.OPEN: (0, 220, 0),
    HandState.UNKNOWN: (200, 200, 0),
}


def draw_result(img: np.ndarray, out, method: str, fps: float = 0.0,
                flash: bool = False, calib_box=None, skin_roi=None) -> np.ndarray:
    raw = out.raw
    h, w = img.shape[:2]
    if raw.landmarks_px is not None:
        p = raw.landmarks_px.astype(int)
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, tuple(p[a]), tuple(p[b]), (255, 255, 255), 2)
        for q in p:
            cv2.circle(img, tuple(q), 4, COLORS[raw.state], -1)
    if raw.contour is not None:
        cv2.drawContours(img, [raw.contour], -1, (255, 0, 255), 2)
        cv2.drawContours(img, [raw.hull_pts], -1, (0, 255, 255), 1)
        for q in raw.defect_pts:
            cv2.circle(img, (int(q[0]), int(q[1])), 6, (0, 0, 255), -1)
    if skin_roi is not None:
        x0, y0, x1, y1 = (int(skin_roi[0] * w), int(skin_roi[1] * h),
                          int(skin_roi[2] * w), int(skin_roi[3] * h))
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (90, 90, 90), 1)
    if calib_box is not None:
        x0, y0, x1, y1 = (int(calib_box[0] * w), int(calib_box[1] * h),
                          int(calib_box[2] * w), int(calib_box[3] * h))
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 2)
        cv2.putText(img, "put palm here, press C", (x0, y0 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    lines = [
        f"method: {method}",
        f"raw: {raw.state.value} ({raw.n_fingers} fingers)" if raw.n_fingers >= 0 else f"raw: {raw.state.value}",
        f"smooth: {out.smooth.value}   phase: {out.phase}",
        f"proc: {raw.proc_ms:.1f} ms   fps: {fps:.1f}",
    ]
    for i, s in enumerate(lines):
        cv2.putText(img, s, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(img, s, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[out.smooth], 1)
    if flash:
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)
        cv2.putText(img, "ATTACK!", (w // 2 - 110, h // 2), cv2.FONT_HERSHEY_DUPLEX, 2.0, (0, 0, 255), 4)
    return img

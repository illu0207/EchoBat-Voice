"""所有可調參數集中在這裡。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"


@dataclass
class GestureConfig:
    # ---- 鏡頭 ----
    camera_index: object = 0             # 鏡頭編號（int）或影片檔路徑（str）
    width: int = 640
    height: int = 480
    fps: int = 30
    mirror: bool = True                  # 水平翻轉成鏡像，玩家比較直覺

    # ---- 方法 ----
    # "mediapipe"  : HandLandmarker 關鍵點 + 自己寫的手指伸直規則（主要方法）
    # "mp_gesture" : MediaPipe 內建 Gesture Recognizer（Closed_Fist / Open_Palm），對照用
    # "skin"       : YCrCb 膚色分割 + 凸包缺陷（比較基準）
    method: str = "mediapipe"
    hand_model: str = str(MODEL_DIR / "hand_landmarker.task")
    gesture_model: str = str(MODEL_DIR / "gesture_recognizer.task")
    min_detection_conf: float = 0.5
    min_tracking_conf: float = 0.5

    # ---- MediaPipe 手指規則 ----
    # 指尖到手腕距離 / 指根(MCP)到手腕距離 > 這個值 => 該指伸直
    finger_extend_ratio: float = 1.45
    # 拇指尖到食指根距離 / 手掌大小(手腕到中指根) > 這個值 => 拇指伸直
    thumb_extend_ratio: float = 0.65
    open_min_fingers: int = 4            # >= 這個數 => OPEN（兩種方法共用）
    # MediaPipe 的 FIST = 食指~小指四指都彎曲（見 landmark_detector.classify）
    fist_max_fingers: int = 1            # 膚色法：<= 這個數 => FIST

    # ---- 膚色分割 ----
    cr_range: tuple = (133, 173)         # 預設門檻，校正後會被覆寫
    cb_range: tuple = (77, 127)
    calib_k: float = 2.5                 # 校正：平均 ± k 倍標準差
    calib_box: tuple = (0.55, 0.25, 0.85, 0.75)  # 校正框（相對座標 x0,y0,x1,y1）
    # 只在這個區域找手，避開臉（相對座標）；設成 (0,0,1,1) 就是全畫面
    skin_roi: tuple = (0.45, 0.0, 1.0, 1.0)
    open_kernel: int = 5
    close_kernel: int = 9
    min_hand_area: float = 0.02          # 輪廓面積至少佔 ROI 的比例
    defect_min_depth: float = 0.12       # 缺陷深度 / 手的外接圓半徑
    defect_max_angle_deg: float = 95.0   # 手指間凹陷的夾角上限
    fist_solidity: float = 0.85          # 沒有缺陷時，solidity 高於此 => 握拳

    # ---- 時間平滑與觸發 ----
    vote_window: int = 5                 # 多數決的幀數
    vote_min_count: int = 3              # 至少要幾票才算數
    fist_min_frames: int = 3             # 平滑後握拳要維持幾幀才「上膛」
    open_window_s: float = 1.0           # 上膛後多久內張開才算
    cooldown_s: float = 0.5              # 觸發後冷卻時間

    # ---- 其他 ----
    keep_debug_frame: bool = True        # 是否保留畫好骨架的影像給遊戲顯示
    extra: dict = field(default_factory=dict)

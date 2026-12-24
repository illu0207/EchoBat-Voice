"""EchoBat Voice - 鏡頭手勢攻擊偵測模組。

對外主要介面：
    GestureWorker : 背景執行緒，讀鏡頭 -> 偵測手勢 -> 把攻擊事件放進 queue
    GestureEvent  : 攻擊事件（含影格時間戳，可算延遲）
"""
from .types import HandState, GestureEvent, FrameResult
from .config import GestureConfig
from .worker import GestureWorker

__all__ = ["HandState", "GestureEvent", "FrameResult", "GestureConfig", "GestureWorker"]

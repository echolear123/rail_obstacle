"""算法层数据结构（不依赖具体视频源/显示/落盘实现）。"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Alarm:
    track_id: int
    bbox: tuple  # (x1, y1, x2, y2)
    frame_index: int
    timestamp: float
    score: float = 0.0


@dataclass
class FrameResult:
    frame_index: int
    timestamp: float
    frame: np.ndarray            # 防抖对齐后的原始帧（BGR）
    ann: np.ndarray              # 极简可视化后的帧（红框 + 报警横幅）
    detections: list             # YOLO 框 xyxy 列表
    tracks: list = field(default_factory=list)
    alarms: list = field(default_factory=list)  # 当前帧 Confirmed 的 Alarm 列表
    has_alarm: bool = False

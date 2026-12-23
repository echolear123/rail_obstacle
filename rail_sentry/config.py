"""配置定义与读写（dataclass + JSON）。

时间类参数（confirm_sec 等）以「秒」定义，运行时按 proc_fps 换算成推理帧数，
这样无论 3fps 跳帧还是 25fps 逐帧，确认/遮挡/丢失的物理时长保持一致。
"""

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

PKG_ROOT = Path(__file__).resolve().parent


def resolve_pkg_path(p: str) -> str:
    """相对路径按包根目录 rail_sentry/ 解析，绝对路径原样返回"""
    path = Path(p)
    return str(path if path.is_absolute() else (PKG_ROOT / path))


@dataclass
class ModelConfig:
    yolo_model: str = "weights/yolo26n.pt"
    yolo_classes: list = field(default_factory=lambda: [0, 1, 2, 3, 5, 6, 7])
    conf: float = 0.25
    device: str = ""  # 留空自动选择


@dataclass
class BackgroundConfig:
    init_sample_frames: int = 10
    init_sample_step: int = 2
    bg_slow_alpha: float = 0.002
    diff_thresh: int = 18
    min_debris_area: int = 40
    yolo_dilate_px: int = 20
    # 候选框与车辆/行人掩码重叠比例超过该阈值时，视为被动态目标遮挡：丢弃候选/冻结轨迹
    occ_overlap_thresh: float = 0.3
    # 二阶段 DINOv3 复核模型配置
    dinov3_model: str = "weights/dinov3/vit_small_patch16_dinov3_lvd1689m/model.safetensors"
    dinov3_layer_idx: int = 8
    dinov3_thresh: float = 0.15


@dataclass
class TemporalConfig:
    confirm_sec: float = 1.0
    max_occlusion_sec: float = 15.0
    max_miss_sec: float = 1.2
    verify_recheck_sec: float = 1.0


@dataclass
class AlarmConfig:
    enabled: bool = True
    save_dir: str = "data/alarms"
    cooldown_sec: float = 30.0
    save_crop: bool = True
    save_raw: bool = False
    # 报警滑动窗口：同一 track id 需持续存在满 min_duration_sec 秒，
    # 且窗口内命中比例 >= window_hit_ratio，才触发报警
    min_duration_sec: float = 10.0
    window_hit_ratio: float = 0.8


@dataclass
class RuntimeConfig:
    proc_fps: float = 3.0
    show: bool = True
    max_frames: int = 0
    record_path: str = ""  # 非空则保存标注视频


@dataclass
class RtspConfig:
    transport: str = "tcp"
    reconnect_attempts: int = 5
    reconnect_backoff_sec: float = 2.0


@dataclass
class AppConfig:
    source: str = ""
    model: ModelConfig = field(default_factory=ModelConfig)
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    alarm: AlarmConfig = field(default_factory=AlarmConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    rtsp: RtspConfig = field(default_factory=RtspConfig)

    @classmethod
    def load(cls, path: str | None = None) -> "AppConfig":
        cfg = cls()
        if path:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            _apply_dict(cfg, data)
        return cfg

    @classmethod
    def from_dict(cls, data: dict | None) -> "AppConfig":
        cfg = cls()
        if data:
            _apply_dict(cfg, data)
        return cfg

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)


def _apply_dict(obj: Any, data: dict) -> None:
    for f in fields(obj):
        if f.name not in data:
            continue
        cur = getattr(obj, f.name)
        val = data[f.name]
        if is_dataclass(cur) and isinstance(val, dict):
            _apply_dict(cur, val)
        else:
            setattr(obj, f.name, val)

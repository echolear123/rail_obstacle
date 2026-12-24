"""极简 4 段式流水线配置。"""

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
    device: str = ""


@dataclass
class BackgroundConfig:
    init_sample_frames: int = 10
    init_sample_step: int = 2
    bg_slow_alpha: float = 0.002
    diff_thresh: int = 9
    min_debris_area: int = 8
    yolo_dilate_px: int = 20
    occ_overlap_thresh: float = 0.3
    global_shift_ratio: float = 0.55
    overexp_luma: float = 245.0
    patch_shift_px: int = 2


@dataclass
class TemporalConfig:
    short_win_frames: int = 4
    short_hit_ratio: float = 0.25
    short_exit_ratio: float = 0.0
    grid_inst_pos_frac: float = 0.06
    track_fg_hit_ratio: float = 0.08
    consec_miss_reset: int = 5
    dormant_ttl_sec: float = 25.0
    match_dist_px: float = 28.0
    occ_guard_ratio: float = 0.15


@dataclass
class AlarmConfig:
    enabled: bool = True
    save_dir: str = "data/alarms"
    cooldown_sec: float = 30.0
    save_crop: bool = True
    save_raw: bool = False
    min_duration_sec: float = 2.5
    window_hit_ratio: float = 0.40


@dataclass
class RuntimeConfig:
    proc_fps: float = 3.0
    show: bool = True
    max_frames: int = 0
    record_path: str = ""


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

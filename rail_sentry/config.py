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
    # 背景模型：全局光度对齐 / 结构校验
    global_shift_ratio: float = 0.35
    zncc_thresh: float = 0.72
    # 二阶段 DINOv3 复核模型配置
    dino_verify_enabled: bool = False  # 当前默认关闭 DINO 复核（置 True 恢复）
    dinov3_model: str = "weights/dinov3/vit_small_patch16_dinov3_lvd1689m/model.safetensors"
    dinov3_layer_idx: int = 8
    dinov3_thresh: float = 0.15


@dataclass
class TemporalConfig:
    confirm_sec: float = 1.0
    max_occlusion_sec: float = 15.0
    max_miss_sec: float = 1.2
    verify_recheck_sec: float = 1.0
    confirm_verify_hits: int = 1  # DINOv3 单次通过即 Confirmed（连续拒识 2 次才允许背景吸收）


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
class NoiseFilterConfig:
    """空间持久化轨迹记忆与闪烁/形变噪点过滤器配置（候选框级 CPU 逻辑）。"""
    enabled: bool = True
    dormant_ttl_sec: float = 25.0
    window_sec: float = 15.0
    mute_sec: float = 20.0
    match_dist_px: float = 28.0
    occ_guard_ratio: float = 0.15
    small_area_max_px: float = 900.0
    quant_area_tol_px: float = 32.0
    flicker_revivals_thresh: int = 3
    area_jump_ratio: float = 0.35
    size_reversal_thresh: int = 3
    area_cv_thresh: float = 0.45
    y_only_luma_min: float = 12.0
    y_only_chroma_max: float = 6.0
    chroma_protect_thresh: float = 12.0


@dataclass
class BayesConfig:
    """粗格子光质置信度 + 自适应快慢双背景 + 贝叶斯后验分级（L0~L3）参数。"""
    tile_px: int = 16
    overexp_luma: float = 242.0
    underexp_luma: float = 18.0
    tile_instab_thresh: float = 10.0
    global_heal_ratio: float = 0.25
    alpha_fast: float = 0.15
    alpha_slow_min: float = 0.0005
    alpha_slow_max: float = 0.015
    alpha_heal: float = 0.25
    z_fast_stable: float = 2.4
    lane_a_area_px: float = 1600.0
    prior_L_a: float = -1.10
    prior_L_b: float = -2.44
    dino_llr_gain: float = 8.0
    flicker_llr: float = -1.10
    size_rev_llr: float = -0.75
    p_l1: float = 0.30
    p_l2: float = 0.70
    p_l3: float = 0.92
    min_sec_l2_a: float = 2.5
    min_sec_l2_b: float = 5.0
    min_sec_l3_a: float = 5.0
    min_sec_l3_b: float = 10.0
    min_tile_conf_b: float = 0.55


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
    noise_filter: NoiseFilterConfig = field(default_factory=NoiseFilterConfig)
    bayes: BayesConfig = field(default_factory=BayesConfig)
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

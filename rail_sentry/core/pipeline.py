"""基于四大数学工具的极简 4 段式异物检测流水线：
YOLO 动态掩码 → 异方差背景/马氏距离 → 成像物理证据 → Log-Odds 网格累积 + DINOv3 按需复核。
"""

import time

import cv2
import numpy as np

from ..config import AppConfig, resolve_pkg_path
from .detector import YoloDetector
from .math_tools import (
    HeteroscedasticBackground,
    LogOddsEvidenceGrid,
    PerspectiveScaleField,
    compute_physical_evidence,
)
from .types import Alarm, FrameResult
from .verifier import DinoVerifier


class DebrisPipeline:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        proc_fps = cfg.runtime.proc_fps or 3.0

        # 物理秒数换算为 Log-Odds 证据门槛（按 0.75 净累积系数折算）
        self.confirm_L = max(1.5, float(cfg.temporal.confirm_sec) * proc_fps * 0.75)
        self.alarm_L = max(self.confirm_L + 1.0, float(cfg.alarm.min_duration_sec) * proc_fps * 0.75)
        self.recheck_steps = max(1, int(round(cfg.temporal.verify_recheck_sec * proc_fps)))
        # 将网页的 diff_thresh (默认 18) 线性映射为马氏距离阈值 (18 -> 3.2)
        self.z_thresh = max(2.2, float(cfg.background.diff_thresh) / 5.6)

        self.detector = YoloDetector(
            resolve_pkg_path(cfg.model.yolo_model),
            classes=cfg.model.yolo_classes,
            conf=cfg.model.conf,
            device=cfg.model.device,
        )
        self.verifier = self._build_verifier()

        self.roi_polygon = None
        self.roi_mask = None
        self.perspective = None
        self.bg = None
        self.grid = None
        self.confirmed_ids = set()
        self._frame_count = 0
        self._prev_yolo_mask = None
        self._prev_frame_f32 = None
        self.last_timings = {}
        self.last_events = []

    def _build_verifier(self):
        bg_cfg = self.cfg.background
        return DinoVerifier(
            model_path=resolve_pkg_path(bg_cfg.dinov3_model),
            device=self.cfg.model.device,
            layer_idx=bg_cfg.dinov3_layer_idx,
            thresh=bg_cfg.dinov3_thresh,
        )

    def set_roi(self, roi_polygon, init_bg=None):
        """设置/更新 ROI。init_bg 为空时沿用当前背景均值（仅限已初始化过的场景）。"""
        poly = np.asarray(roi_polygon, dtype=np.int32)
        if init_bg is None:
            if self.bg is None:
                raise ValueError("首次设置 ROI 必须提供初始化背景 init_bg")
            init_bg = self.bg.mean.copy()

        h, w = init_bg.shape[:2]
        self.roi_polygon = poly
        self.roi_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(self.roi_mask, [poly], 255)

        self.perspective = PerspectiveScaleField(poly)
        self.bg = HeteroscedasticBackground(init_bg, init_stable_frames=3)
        self.grid = LogOddsEvidenceGrid(
            h, w, cell_px=4, confirm_L=self.confirm_L, alarm_L=self.alarm_L
        )
        self.confirmed_ids = set()
        self._prev_yolo_mask = None
        self._prev_frame_f32 = None
        self.last_events = []

    def process(self, frame) -> FrameResult:
        if self.roi_mask is None:
            raise RuntimeError("请先调用 set_roi()")
        self._frame_count += 1
        h, w = frame.shape[:2]
        frame_f32 = frame.astype(np.float32)
        t0 = time.perf_counter()

        # 1) YOLO 纯检测 + 车框下方非对称扩展掩码
        boxes = self.detector.detect(frame)
        yolo_mask = self.detector.build_mask(boxes, h, w, self.cfg.background.yolo_dilate_px)
        guard_mask = yolo_mask if self._prev_yolo_mask is None else cv2.bitwise_or(yolo_mask, self._prev_yolo_mask)
        self._prev_yolo_mask = yolo_mask.copy()
        valid_mask = cv2.bitwise_and(self.roi_mask, cv2.bitwise_not(yolo_mask))
        t1 = time.perf_counter()

        # 2) 异方差背景：延迟初始化 + 马氏距离计算
        self.bg.feed_init(frame_f32, self._prev_frame_f32, valid_mask)
        detect_mask = cv2.bitwise_and(valid_mask, self.bg.ready_mask)
        bg_u8 = self.bg.mean_u8()
        z_map = self.bg.mahalanobis_map(frame_f32)
        t2 = time.perf_counter()

        # 3) 成像物理分解：输出软证据增量图 delta_map
        delta_map = compute_physical_evidence(
            frame, bg_u8, z_map, detect_mask, z_thresh=self.z_thresh
        )
        t3 = time.perf_counter()

        # 4) Log-Odds 网格累积 + 透视尺度提取 + DINOv3 按需批量仲裁
        self.grid.update_grid(delta_map, detect_mask, guard_mask)
        tracks = self.grid.extract_and_verify(
            perspective=self.perspective,
            base_min_area=self.cfg.background.min_debris_area,
            curr_frame=frame,
            bg_u8=bg_u8,
            verifier=self.verifier,
            recheck_steps=self.recheck_steps,
        )
        t4 = time.perf_counter()

        # 5) 收集报警 & 仅在非候选/非确认区更新异方差背景
        now = time.time()
        alarms = []
        bg_update_mask = valid_mask.copy()
        for tr in tracks:
            if tr.status != "Rejected":
                x1, y1, x2, y2 = tr.bbox
                cv2.rectangle(bg_update_mask, (x1, y1), (x2, y2), 0, -1)
            if tr.status == "Confirmed":
                self.confirmed_ids.add(tr.id)
                if tr.alarm_ready:
                    alarms.append(Alarm(
                        track_id=tr.id, bbox=tuple(tr.bbox),
                        frame_index=self._frame_count, timestamp=now,
                    ))

        self.bg.update(frame_f32, bg_update_mask, alpha=self.cfg.background.bg_slow_alpha)
        self._prev_frame_f32 = frame_f32
        t5 = time.perf_counter()

        self.last_timings = {
            "yolo_ms": round((t1 - t0) * 1000.0, 1),
            "bg_ms": round((t2 - t1) * 1000.0, 1),
            "evidence_ms": round((t3 - t2) * 1000.0, 1),
            "grid_dino_ms": round((t4 - t3) * 1000.0, 1),
            "update_ms": round((t5 - t4) * 1000.0, 1),
        }

        return FrameResult(
            frame_index=self._frame_count,
            timestamp=now,
            frame=frame,
            ann=frame,  # 远程纯推理不画图，由 local_web 本地绘制
            detections=boxes,
            tracks=tracks,
            alarms=alarms,
            has_alarm=bool(alarms),
        )

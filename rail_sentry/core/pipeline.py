"""极简 3+ 段式主流水线（GPU 张量，CPU fallback）：
YOLO 整帧掩码 → ROI 裁剪上传
→ SimpleSlowBackground（单慢背景 + 冷启动就绪 + 全局亮度平移 + ±2px 抗微抖）
→ SlidingGrid（GPU 5 帧细网格真滑窗，无 L 惯性）
→ SlidingWindowTracker（CPU 空间持久化 ID + 短/长真滑窗）。
"""

import time

import cv2
import numpy as np
import torch

from ..config import AppConfig, resolve_pkg_path
from .detector import YoloDetector
from .math_tools import PerspectiveScaleField, SimpleSlowBackground, SlidingGrid
from .noise_filter import SlidingWindowTracker
from .types import Alarm, FrameResult


class DebrisPipeline:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        proc_fps = cfg.runtime.proc_fps or 3.0
        self.proc_fps = max(float(proc_fps), 1e-6)
        bg_cfg = cfg.background
        self.z_thresh = max(1.6, float(bg_cfg.diff_thresh) / 5.6)

        self.device = self._resolve_torch_device()
        self.detector = YoloDetector(
            resolve_pkg_path(cfg.model.yolo_model),
            classes=cfg.model.yolo_classes,
            conf=cfg.model.conf,
            device=cfg.model.device,
        )

        self.roi_polygon = None
        self.roi_mask = None
        self.roi_bbox = None
        self.rx1 = self.ry1 = self.rx2 = self.ry2 = 0
        self.rh = self.rw = 0
        self._base_bg_u8 = None
        self.perspective = None
        self.bg = None
        self.grid = None
        self.tracker = None
        self.confirmed_ids = set()
        self._frame_count = 0
        self._prev_yolo_mask = None
        self.last_timings = {}
        self.last_events = []

    def _resolve_torch_device(self) -> torch.device:
        dev = str(self.cfg.model.device or "").strip()
        if not dev:
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        if dev.startswith("cuda") and not torch.cuda.is_available():
            dev = "cpu"
        return torch.device(dev)

    def set_roi(self, roi_polygon, init_bg=None):
        poly = np.asarray(roi_polygon, dtype=np.int32)
        if init_bg is None:
            if self._base_bg_u8 is None:
                raise ValueError("首次设置 ROI 必须提供初始化背景 init_bg")
            init_bg = self._base_bg_u8.astype(np.float32)

        h, w = init_bg.shape[:2]
        xs, ys = poly[:, 0], poly[:, 1]
        rx1 = int(max(0, np.floor(xs.min())))
        ry1 = int(max(0, np.floor(ys.min())))
        rx2 = int(min(w, np.ceil(xs.max()) + 1))
        ry2 = int(min(h, np.ceil(ys.max()) + 1))
        if rx2 <= rx1 or ry2 <= ry1:
            raise ValueError("ROI 外接矩形无效")

        self.roi_polygon = poly
        self.roi_bbox = (rx1, ry1, rx2, ry2)
        self.rx1, self.ry1, self.rx2, self.ry2 = rx1, ry1, rx2, ry2
        self.rh, self.rw = ry2 - ry1, rx2 - rx1
        self._base_bg_u8 = np.clip(init_bg, 0, 255).astype(np.uint8)

        self.roi_mask = np.zeros((self.rh, self.rw), dtype=np.uint8)
        poly_local = poly - np.array([rx1, ry1], dtype=np.int32)
        cv2.fillPoly(self.roi_mask, [poly_local], 255)
        self.perspective = PerspectiveScaleField(poly)

        bg_cfg = self.cfg.background
        self.bg = SimpleSlowBackground(
            init_bg[ry1:ry2, rx1:rx2],
            bg_slow_alpha=bg_cfg.bg_slow_alpha,
            overexp_luma=bg_cfg.overexp_luma,
            patch_shift_px=bg_cfg.patch_shift_px,
            diff_thresh=bg_cfg.diff_thresh,
            global_shift_ratio=bg_cfg.global_shift_ratio,
            init_stable_frames=3,
            device=self.device,
        )
        tcfg = self.cfg.temporal
        self.grid = SlidingGrid(
            self.rh, self.rw, cell_px=4,
            short_win_frames=tcfg.short_win_frames,
            short_hit_ratio=tcfg.short_hit_ratio,
            short_exit_ratio=tcfg.short_exit_ratio,
            grid_inst_pos_frac=tcfg.grid_inst_pos_frac,
            device=self.device,
        )
        self.tracker = SlidingWindowTracker(
            short_win_frames=tcfg.short_win_frames,
            short_hit_ratio=tcfg.short_hit_ratio,
            short_exit_ratio=tcfg.short_exit_ratio,
            track_fg_hit_ratio=tcfg.track_fg_hit_ratio,
            consec_miss_reset=tcfg.consec_miss_reset,
            dormant_ttl_sec=tcfg.dormant_ttl_sec,
            match_dist_px=tcfg.match_dist_px,
            occ_guard_ratio=tcfg.occ_guard_ratio,
            min_duration_sec=self.cfg.alarm.min_duration_sec,
            window_hit_ratio=self.cfg.alarm.window_hit_ratio,
            proc_fps=self.proc_fps,
        )
        self.confirmed_ids = set()
        self._prev_yolo_mask = None
        self.last_events = []

    def process(self, frame) -> FrameResult:
        if self.roi_mask is None or self.roi_bbox is None:
            raise RuntimeError("请先调用 set_roi()")
        self._frame_count += 1
        h, w = frame.shape[:2]
        rx1, ry1, rx2, ry2 = self.roi_bbox
        device = self.device
        t0 = time.perf_counter()

        # 1) YOLO 整帧检测 + 动态掩码（原逻辑），立即裁剪 ROI
        boxes = self.detector.detect(frame)
        yolo_mask = self.detector.build_mask(boxes, h, w, self.cfg.background.yolo_dilate_px)
        guard_mask = yolo_mask if self._prev_yolo_mask is None else cv2.bitwise_or(yolo_mask, self._prev_yolo_mask)
        self._prev_yolo_mask = yolo_mask.copy()

        frame_crop = np.ascontiguousarray(frame[ry1:ry2, rx1:rx2])
        yolo_crop = np.ascontiguousarray(yolo_mask[ry1:ry2, rx1:rx2])
        guard_crop = np.ascontiguousarray(guard_mask[ry1:ry2, rx1:rx2])
        valid_crop = cv2.bitwise_and(self.roi_mask, cv2.bitwise_not(yolo_crop))
        t1 = time.perf_counter()

        # 2) 上传 ROI 帧与掩码，单慢背景冷启动/全局平移/±2px 抗微抖前景
        frame_t = torch.from_numpy(frame_crop).to(device=device, non_blocking=True)
        frame_t = frame_t.permute(2, 0, 1).to(torch.float32).contiguous()
        valid_t = torch.from_numpy(valid_crop).to(device=device, non_blocking=True)
        valid_t = valid_t.to(torch.float32).div_(255.0).unsqueeze(0)
        guard_t = torch.from_numpy(guard_crop).to(device=device, non_blocking=True)
        guard_t = guard_t.to(torch.float32).div_(255.0).unsqueeze(0)
        # 人和车动态掩码（当前帧 + 上一帧 union）同时用于前景检测与背景更新保护
        valid_safe = valid_t * (1.0 - guard_t)

        self.bg.feed_init(frame_t, valid_safe)
        fg_mask, _, is_global_shift = self.bg.detect_fg(frame_t, valid_safe, self.z_thresh)
        t2 = time.perf_counter()

        # 3) GPU 细网格真滑窗 + CPU 持久化双层滑窗
        self.grid.update(fg_mask, valid_safe, guard_t)
        regions = self.grid.extract(
            self.perspective, self.cfg.background.min_debris_area, origin=(rx1, ry1)
        )
        logical_now = float(self._frame_count) / self.proc_fps
        self.tracker.assign_and_update(
            regions, guard_mask=guard_mask, now_ts=logical_now, perspective=self.perspective
        )
        tracks = self.tracker.active_tracks()
        t4 = time.perf_counter()

        # 4) 报警收集 + 慢背景更新（Candidate/Confirmed 冻结，Rejected 放行吸收）
        now = time.time()
        alarms = []
        freeze_boxes = self.tracker.collect_freeze_boxes()
        bg_update = valid_safe.clone()
        for bbox in freeze_boxes:
            lx1 = max(0, int(bbox[0]) - rx1)
            ly1 = max(0, int(bbox[1]) - ry1)
            lx2 = min(self.rw, int(bbox[2]) - rx1)
            ly2 = min(self.rh, int(bbox[3]) - ry1)
            if lx2 > lx1 and ly2 > ly1:
                bg_update[:, ly1:ly2, lx1:lx2] = 0.0
        for tr in tracks:
            if tr.status == "Confirmed":
                self.confirmed_ids.add(tr.id)
                if tr.alarm_ready:
                    alarms.append(Alarm(
                        track_id=tr.id, bbox=tuple(tr.bbox),
                        frame_index=self._frame_count, timestamp=now,
                        score=float(tr.score),
                    ))
        self.bg.update(frame_t, bg_update, is_global_shift)
        t5 = time.perf_counter()

        self.last_timings = {
            "yolo_ms": round((t1 - t0) * 1000.0, 1),
            "bg_ms": round((t2 - t1) * 1000.0, 1),
            "evidence_ms": 0.0,
            "grid_dino_ms": round((t4 - t2) * 1000.0, 1),
            "update_ms": round((t5 - t4) * 1000.0, 1),
        }

        return FrameResult(
            frame_index=self._frame_count,
            timestamp=now,
            frame=frame,
            ann=frame,
            detections=boxes,
            tracks=tracks,
            alarms=alarms,
            has_alarm=bool(alarms),
        )

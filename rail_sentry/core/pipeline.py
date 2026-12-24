"""统一概率框架主流水线（ROI 裁剪 + GPU 张量）：
YOLO 整帧掩码 → ROI 裁剪上传 GPU → AdaptiveDualBackground(粗格子光质置信度 + 区域自适应快慢双背景)
→ compute_physical_llr(物理/YCrCb 似然场) → LogOddsEvidenceGrid(贝叶斯细网格)
→ 对象级贝叶斯分级 L0~L3（SpatialNoiseFilter）→ status/alarm_ready 兼容输出。
"""

import time

import cv2
import numpy as np
import torch

from ..config import AppConfig, resolve_pkg_path
from .detector import YoloDetector
from .math_tools import (
    AdaptiveDualBackground,
    LogOddsEvidenceGrid,
    PerspectiveScaleField,
    compute_physical_llr,
)
from .noise_filter import SpatialNoiseFilter
from .types import Alarm, FrameResult
from .verifier import DinoVerifier


class DebrisPipeline:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        proc_fps = cfg.runtime.proc_fps or 3.0
        self.proc_fps = max(float(proc_fps), 1e-6)
        self.llr_scale = 3.0 / self.proc_fps
        bg_cfg = cfg.background

        # 物理秒数换算为旧网格告警门槛（兼容关闭对象级贝叶斯时的旧分支）
        self.confirm_L = max(1.5, float(cfg.temporal.confirm_sec) * proc_fps * 0.75)
        self.alarm_L = max(self.confirm_L + 1.0, float(cfg.alarm.min_duration_sec) * proc_fps * 0.75)
        self.recheck_steps = max(1, int(round(cfg.temporal.verify_recheck_sec * proc_fps)))
        self.z_thresh = max(2.2, float(bg_cfg.diff_thresh) / 5.6)
        self.global_shift_ratio = float(getattr(bg_cfg, "global_shift_ratio", 0.35))
        self.zncc_thresh = float(getattr(bg_cfg, "zncc_thresh", 0.72))
        self.confirm_verify_hits = max(1, int(getattr(cfg.temporal, "confirm_verify_hits", 1)))

        self.device = self._resolve_torch_device()

        self.detector = YoloDetector(
            resolve_pkg_path(cfg.model.yolo_model),
            classes=cfg.model.yolo_classes,
            conf=cfg.model.conf,
            device=cfg.model.device,
        )
        self.verifier = self._build_verifier()
        self.noise_filter = self._build_noise_filter()

        self.roi_polygon = None
        self.roi_mask = None
        self.roi_bbox = None
        self.rx1 = self.ry1 = self.rx2 = self.ry2 = 0
        self.rh = self.rw = 0
        self._base_bg_u8 = None
        self.perspective = None
        self.bg = None
        self.grid = None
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

    def _build_verifier(self):
        bg_cfg = self.cfg.background
        if not bool(getattr(bg_cfg, "dino_verify_enabled", False)):
            print("[INFO] DINO 复核已关闭（dino_verify_enabled=false）")
            return None
        return DinoVerifier(
            model_path=resolve_pkg_path(bg_cfg.dinov3_model),
            device=self.cfg.model.device,
            layer_idx=bg_cfg.dinov3_layer_idx,
            thresh=bg_cfg.dinov3_thresh,
        )

    def _build_noise_filter(self):
        return SpatialNoiseFilter(
            self.cfg.noise_filter,
            bayes_cfg=self.cfg.bayes,
            dinov3_thresh=self.cfg.background.dinov3_thresh,
            proc_fps=self.proc_fps,
            dino_enabled=(self.verifier is not None),
        )

    def set_roi(self, roi_polygon, init_bg=None):
        """设置/更新 ROI：只在外接矩形裁剪尺寸上初始化背景/掩码/网格/滤波器。"""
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
        init_bg_crop = init_bg[ry1:ry2, rx1:rx2]
        self.bg = AdaptiveDualBackground(
            init_bg_crop,
            bayes_cfg=self.cfg.bayes,
            proc_fps=self.proc_fps,
            init_stable_frames=3,
            device=self.device,
        )
        self.noise_filter = self._build_noise_filter()
        grid_confirm = 0.10 if self.noise_filter.enabled else self.confirm_L
        self.grid = LogOddsEvidenceGrid(
            self.rh, self.rw, cell_px=4, confirm_L=grid_confirm, alarm_L=self.alarm_L,
            device=self.device, max_L=6.0,
        )
        self.confirmed_ids = set()
        self._prev_yolo_mask = None
        self.last_events = []

    def _bg_patch_u8(self, rect_full):
        """仅 DINOv3 复核时：从 GPU 慢背景按候选框并集外扩区域切片转 uint8。"""
        fx1, fy1, fx2, fy2 = [int(v) for v in rect_full]
        h, w = self._base_bg_u8.shape[:2]
        fx1 = max(0, min(w - 1, fx1))
        fy1 = max(0, min(h - 1, fy1))
        fx2 = max(fx1 + 1, min(w, fx2))
        fy2 = max(fy1 + 1, min(h, fy2))

        patch = self._base_bg_u8[fy1:fy2, fx1:fx2].copy()
        ix1, iy1 = max(fx1, self.rx1), max(fy1, self.ry1)
        ix2, iy2 = min(fx2, self.rx2), min(fy2, self.ry2)
        if ix2 > ix1 and iy2 > iy1:
            local_u8 = self.bg.mean_crop_u8(
                ix1 - self.rx1, iy1 - self.ry1, ix2 - self.rx1, iy2 - self.ry1
            )
            local_np = local_u8.permute(1, 2, 0).contiguous().cpu().numpy()
            patch[iy1 - fy1:iy2 - fy1, ix1 - fx1:ix2 - fx1] = local_np
        return patch, (fx1, fy1)

    def _bg_crop_u8(self, bbox):
        patch, _ = self._bg_patch_u8(bbox)
        return patch

    def process(self, frame) -> FrameResult:
        if self.roi_mask is None or self.roi_bbox is None:
            raise RuntimeError("请先调用 set_roi()")
        self._frame_count += 1
        h, w = frame.shape[:2]
        rx1, ry1, rx2, ry2 = self.roi_bbox
        device = self.device
        t0 = time.perf_counter()

        # 1) YOLO 整帧检测 + 动态掩码，随后立即裁剪 ROI 外接矩形
        boxes = self.detector.detect(frame)
        yolo_mask = self.detector.build_mask(boxes, h, w, self.cfg.background.yolo_dilate_px)
        guard_mask = yolo_mask if self._prev_yolo_mask is None else cv2.bitwise_or(yolo_mask, self._prev_yolo_mask)
        self._prev_yolo_mask = yolo_mask.copy()

        frame_crop = np.ascontiguousarray(frame[ry1:ry2, rx1:rx2])
        yolo_crop = np.ascontiguousarray(yolo_mask[ry1:ry2, rx1:rx2])
        guard_crop = np.ascontiguousarray(guard_mask[ry1:ry2, rx1:rx2])
        valid_crop = cv2.bitwise_and(self.roi_mask, cv2.bitwise_not(yolo_crop))
        t1 = time.perf_counter()

        # 每帧一次性上传 ROI 裁剪帧与掩码到 GPU
        frame_t = torch.from_numpy(np.ascontiguousarray(frame_crop)).to(device=device, non_blocking=True)
        frame_t = frame_t.permute(2, 0, 1).to(torch.float32).contiguous()
        valid_t = torch.from_numpy(np.ascontiguousarray(valid_crop)).to(device=device, non_blocking=True)
        valid_t = valid_t.to(torch.float32).div_(255.0).unsqueeze(0)
        guard_t = torch.from_numpy(np.ascontiguousarray(guard_crop)).to(device=device, non_blocking=True)
        guard_t = guard_t.to(torch.float32).div_(255.0).unsqueeze(0)

        # 2) GPU 自适应双背景 + 粗格子光质置信度 + 挂起/自愈 + 四象限
        state = self.bg.analyze(frame_t, valid_t, z_thresh=self.z_thresh)
        t2 = time.perf_counter()

        # 3) GPU 物理/YCrCb 似然场
        llr_map, weighted_llr = compute_physical_llr(
            frame_t, state, zncc_thresh=self.zncc_thresh,
        )
        t3 = time.perf_counter()

        # 4) GPU 贝叶斯细网格累积 + 对象级分级（DINOv3 按级别调度）
        self.grid.update_grid(
            weighted_llr, valid_t, guard_t,
            tile_conf_map=state.tile_conf_map, llr_map=llr_map, llr_scale=self.llr_scale,
        )
        logical_now = float(self._frame_count) / self.proc_fps
        tracks = self.grid.extract_and_verify(
            perspective=self.perspective,
            base_min_area=self.cfg.background.min_debris_area,
            curr_frame=frame,
            bg_u8=None,
            verifier=self.verifier,
            recheck_steps=self.recheck_steps,
            confirm_verify_hits=self.confirm_verify_hits,
            origin=(rx1, ry1),
            frame_shape=frame.shape[:2],
            bg_patch_fn=self._bg_patch_u8,
            guard_mask=guard_mask,
            noise_filter=self.noise_filter,
            bg_crop_fn=self._bg_crop_u8,
            now_ts=logical_now,
        )
        t4 = time.perf_counter()

        # 5) 报警收集 + 背景冻结/吸收掩码 + GPU 双速率更新
        now = time.time()
        alarms = []
        if self.noise_filter.enabled:
            freeze_boxes, absorb_boxes = self.noise_filter.collect_background_regions()
        else:
            freeze_boxes = [list(tr.bbox) for tr in tracks if getattr(tr, "status", "") != "Rejected"]
            absorb_boxes = []

        bg_update = valid_t.clone()
        absorb_mask = torch.zeros_like(valid_t)
        for bbox in freeze_boxes:
            lx1 = max(0, int(bbox[0]) - rx1)
            ly1 = max(0, int(bbox[1]) - ry1)
            lx2 = min(self.rw, int(bbox[2]) - rx1)
            ly2 = min(self.rh, int(bbox[3]) - ry1)
            if lx2 > lx1 and ly2 > ly1:
                bg_update[:, ly1:ly2, lx1:lx2] = 0.0
        for bbox in absorb_boxes:
            lx1 = max(0, int(bbox[0]) - rx1)
            ly1 = max(0, int(bbox[1]) - ry1)
            lx2 = min(self.rw, int(bbox[2]) - rx1)
            ly2 = min(self.rh, int(bbox[3]) - ry1)
            if lx2 > lx1 and ly2 > ly1:
                absorb_mask[:, ly1:ly2, lx1:lx2] = 1.0

        for tr in tracks:
            if tr.status == "Confirmed":
                self.confirmed_ids.add(tr.id)
                if getattr(tr, "alarm_ready", False):
                    alarms.append(Alarm(
                        track_id=tr.id, bbox=tuple(tr.bbox),
                        frame_index=self._frame_count, timestamp=now,
                        score=float(getattr(tr, "prob", 0.0)),
                    ))

        self.bg.update(frame_t, state, valid_t, bg_update, absorb_mask_t=absorb_mask)
        t5 = time.perf_counter()

        metrics = torch.stack([
            state.healing.to(torch.float32),
            state.mean_tile_conf.to(torch.float32),
        ]).tolist()
        self.last_timings = {
            "yolo_ms": round((t1 - t0) * 1000.0, 1),
            "bg_ms": round((t2 - t1) * 1000.0, 1),
            "evidence_ms": round((t3 - t2) * 1000.0, 1),
            "grid_dino_ms": round((t4 - t3) * 1000.0, 1),
            "update_ms": round((t5 - t4) * 1000.0, 1),
            "healing": int(metrics[0] >= 0.5),
            "mean_tile_conf": round(float(metrics[1]), 3),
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

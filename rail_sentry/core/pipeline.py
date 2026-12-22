"""主流水线：Step0~Step6 纯算法处理，输入 BGR 帧，输出 FrameResult（不涉及视频源/落盘/显示）。"""

import math
import time

import cv2
import numpy as np

from ..config import AppConfig, resolve_pkg_path
from .background import DualBackground
from .detector import YoloByteTrackDetector
from .diff import diff_dual_backgrounds
from .stabilizer import ORBStabilizer
from .state_machine import DebrisStateMachine
from .types import Alarm, FrameResult
from .verifier import TextureVerifier


class DebrisPipeline:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        proc_fps = cfg.runtime.proc_fps or 3.0

        # 秒 -> 推理帧数（与跳帧后的物理时长保持一致）
        t = cfg.temporal
        self.confirm_frames = max(1, int(round(t.confirm_sec * proc_fps)))
        self.max_occlusion_frames = max(1, int(round(t.max_occlusion_sec * proc_fps)))
        self.max_miss_frames = max(1, int(round(t.max_miss_sec * proc_fps)))
        self.recheck_frames = max(1, int(round(t.verify_recheck_sec * proc_fps)))

        # 报警滑窗：同一 track id 需持续存在满 alarm.min_duration_sec 秒，且窗口命中率达标
        a = cfg.alarm
        self.alarm_window_frames = max(1, int(round(max(0.0, a.min_duration_sec) * proc_fps)))
        ratio = min(1.0, max(0.0, float(a.window_hit_ratio)))
        self.alarm_min_hits = max(1, int(math.ceil(self.alarm_window_frames * ratio)))
        self.alarm_max_count = max(1, int(getattr(a, "max_count", 3)))
        self.absorb_alpha = min(0.99, max(1e-4, float(getattr(cfg.background, "absorb_alpha", 0.05))))
        self.occ_overlap_thresh = min(1.0, max(0.0, float(getattr(cfg.background, "occ_overlap_thresh", 0.3))))

        self.verifier = self._build_verifier()

        # 差分后端：dinov2/dinov3 时加载语义差分器（classic 保持 Lab+Sobel）
        self.dino_differ = None
        if (cfg.background.diff_backend or "classic").lower() == "dinov2":
            from .dinov2_diff import DinoV2BackgroundDiffer

            self.dino_differ = DinoV2BackgroundDiffer(
                resolve_pkg_path(cfg.background.dinov2_model),
                device=cfg.model.device,
                infer_size=cfg.background.dinov2_infer_size,
                layer_idx=cfg.background.dinov2_layer_idx,
            )

        self.dinov3_differ = None
        if (cfg.background.diff_backend or "classic").lower() == "dinov3":
            from .dinov3_diff import DinoV3BackgroundDiffer

            self.dinov3_differ = DinoV3BackgroundDiffer(
                resolve_pkg_path(cfg.background.dinov3_model),
                device=cfg.model.device,
                infer_size=cfg.background.dinov3_infer_size,
                layer_idx=cfg.background.dinov3_layer_idx,
            )

        model_path = resolve_pkg_path(cfg.model.yolo_model)
        self.detector = YoloByteTrackDetector(
            model_path,
            classes=cfg.model.yolo_classes,
            tracker=cfg.model.tracker,
            conf=cfg.model.conf,
            device=cfg.model.device,
        )

        self.roi_polygon = None
        self.roi_mask = None
        self.bg = None
        self.stabilizer = None
        self.state_machine = None
        self.confirmed_ids = set()
        self._frame_count = 0
        self.last_timings = {}
        self.last_events = []
        self.bg_records = []       # 已报警障碍物的原背景记录（含原背景 patch）
        self._next_record_id = 1
        self._prev_yolo_mask = None

    def _build_verifier(self):
        backend = (self.cfg.verifier.backend or "none").lower()
        if backend == "none":
            return None
        dirs = [resolve_pkg_path(d) for d in self.cfg.verifier.xfeat_dirs]
        return TextureVerifier(
            backend=backend,
            inlier_ratio=self.cfg.verifier.inlier_ratio,
            xfeat_dirs=dirs,
            allow_remote=self.cfg.verifier.allow_remote,
        )

    def _invalidate_dino_cache(self):
        for differ in (self.dino_differ, self.dinov3_differ):
            if differ is not None and hasattr(differ, "invalidate_bg_cache"):
                differ.invalidate_bg_cache()

    @staticmethod
    def _boxes_overlap(a, b, overlap_ratio=0.3):
        ax1, ay1, ax2, ay2 = map(float, a)
        bx1, by1, bx2, by2 = map(float, b)
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0:
            return False
        area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
        return (inter / min(area_a, area_b)) >= overlap_ratio

    def _filter_occluded_candidates(self, candidate_bboxes, yolo_mask):
        """车辆/行人掩码重叠比例超阈值的候选框直接丢弃，避免车体经过时误报警。"""
        if not candidate_bboxes:
            return candidate_bboxes
        h, w = yolo_mask.shape[:2]
        kept = []
        for box in candidate_bboxes:
            x1, y1, x2, y2 = [int(v) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            roi = yolo_mask[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            overlap = float(np.count_nonzero(roi)) / float(roi.size)
            if overlap > self.occ_overlap_thresh:
                continue
            kept.append(box)
        return kept

    def _get_record(self, record_id):
        for rec in self.bg_records:
            if rec["id"] == record_id:
                return rec
        return None

    def _obstacle_still_present(self, frame, record):
        """用复核器比较当前帧区域与记录的原始背景 patch：True=当前仍与背景不同（障碍物仍在）。"""
        x1, y1, x2, y2 = record["bbox"]
        curr = frame[y1:y2, x1:x2]
        orig = record["orig_patch"]
        if curr is None or orig is None or curr.size == 0 or orig.size == 0:
            return True
        if curr.shape[:2] != orig.shape[:2]:
            return True
        if self.verifier is not None:
            try:
                return bool(self.verifier.is_real_obstacle(
                    curr, orig, (0, 0, curr.shape[1], curr.shape[0])
                ))
            except Exception:
                pass
        diff = cv2.absdiff(curr, orig)
        return float(diff.mean()) >= 18.0

    def _restore_slow_from_record(self, record):
        x1, y1, x2, y2 = record["bbox"]
        self.bg.slow[y1:y2, x1:x2] = record["orig_patch"].astype(np.float32)
        self._invalidate_dino_cache()

    def _filter_candidates_with_records(self, candidate_bboxes, frame):
        """对已吸收障碍物区域做消失判断：与保存的原背景比对，匹配则判定为障碍物消失并恢复慢背景。"""
        if not candidate_bboxes or not self.bg_records:
            return candidate_bboxes
        kept = []
        cleared_ids = set()
        for box in candidate_bboxes:
            hit_rec = None
            for rec in self.bg_records:
                if rec["state"] == "absorbing" and self._boxes_overlap(box, rec["bbox"]):
                    hit_rec = rec
                    break
            if hit_rec is None:
                kept.append(box)
                continue
            # 落在已吸收区域内的差分候选：不再作为新障碍物报警
            if hit_rec["id"] not in cleared_ids and not self._obstacle_still_present(frame, hit_rec):
                cleared_ids.add(hit_rec["id"])
                self._restore_slow_from_record(hit_rec)
                self.last_events.append({
                    "type": "obstacle_cleared",
                    "record_id": int(hit_rec["id"]),
                    "track_id": int(hit_rec["track_id"]),
                    "bbox": [int(v) for v in hit_rec["bbox"]],
                    "frame_index": int(self._frame_count),
                })
        if cleared_ids:
            self.bg_records = [r for r in self.bg_records if r["id"] not in cleared_ids]
        return kept

    def _create_bg_record(self, track, bg_slow_u8, h, w):
        x1, y1, x2, y2 = [int(v) for v in track.bbox]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad_x = max(8, int(bw * 0.25))
        pad_y = max(8, int(bh * 0.25))
        rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        rx2, ry2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        if rx2 <= rx1 or ry2 <= ry1:
            return None
        patch = bg_slow_u8[ry1:ry2, rx1:rx2].copy()
        rec = {
            "id": int(self._next_record_id),
            "track_id": int(track.id),
            "bbox": [int(rx1), int(ry1), int(rx2), int(ry2)],
            "orig_patch": patch,
            "state": "active",
            "created_frame": int(self._frame_count),
        }
        self._next_record_id += 1
        self.bg_records.append(rec)
        track.record_id = rec["id"]
        self.last_events.append({
            "type": "ref_saved",
            "record_id": rec["id"],
            "track_id": int(track.id),
            "bbox": list(rec["bbox"]),
            "frame_index": int(self._frame_count),
            "patch": patch.copy(),
        })
        return rec

    def _collect_alarms_and_records(self, tracks, bg_slow_u8, now, h, w):
        """报警门控 + 单障碍物最多连续报警 max_count 次；首次报警保存原背景，达到上限开始吸收背景。"""
        alarms = []
        for t in tracks:
            if t.status != "Confirmed" or not getattr(t, "alarm_ready", False):
                continue
            if t.alarm_count >= self.alarm_max_count:
                continue
            t.alarm_count += 1
            rec = None
            if getattr(t, "record_id", None) is None:
                rec = self._create_bg_record(t, bg_slow_u8, h, w)
            else:
                rec = self._get_record(t.record_id)
            if t.alarm_count >= self.alarm_max_count and rec is not None:
                rec["state"] = "absorbing"

            x1, y1, x2, y2 = map(int, t.bbox)
            self.confirmed_ids.add(t.id)
            alarms.append(Alarm(track_id=t.id, bbox=(x1, y1, x2, y2),
                                frame_index=self._frame_count, timestamp=now))
        return alarms

    def set_roi(self, roi_polygon, init_bg=None):
        """设置/更新 ROI。init_bg 不为空时重置双背景与防抖基准；状态机总会重置。"""
        poly = np.asarray(roi_polygon, dtype=np.int32)
        if init_bg is not None:
            self.bg = DualBackground(init_bg)
            h, w = init_bg.shape[:2]
            self.roi_mask = np.zeros((h, w), dtype=np.uint8)
            self.bg_records = []
            self._next_record_id = 1
            self.last_events = []
            self._prev_yolo_mask = None
        elif self.roi_mask is None or self.bg is None:
            raise ValueError("首次设置 ROI 必须提供初始化背景 init_bg")

        self.roi_polygon = poly
        cv2.fillPoly(self.roi_mask, [poly], 255)

        ref = self.bg.slow_u8()
        self.stabilizer = (
            ORBStabilizer(ref, self.roi_mask, self.cfg.stab.max_shift_px)
            if self.cfg.stab.enabled else None
        )
        self.state_machine = DebrisStateMachine(
            verifier=self.verifier,
            confirm_frames=self.confirm_frames,
            max_occlusion_frames=self.max_occlusion_frames,
            max_miss_frames=self.max_miss_frames,
            recheck_frames=self.recheck_frames,
            alarm_window_frames=self.alarm_window_frames,
            alarm_min_hits=self.alarm_min_hits,
            occlusion_overlap_thresh=self.occ_overlap_thresh,
        )
        self._invalidate_dino_cache()

    def process(self, frame) -> FrameResult:
        if self.roi_mask is None:
            raise RuntimeError("请先调用 set_roi()")
        self._frame_count += 1
        self.last_events = []
        cfg_bg = self.cfg.background
        t_start = time.perf_counter()

        # Step 0: ORB 前置防抖
        if self.stabilizer is not None:
            frame = self.stabilizer.stabilize(frame)
        t_stab = time.perf_counter()
        h, w = frame.shape[:2]
        frame_f32 = frame.astype(np.float32)

        # Step 1/2: YOLO + ByteTrack -> 动态目标掩码
        boxes = self.detector.detect(frame)
        t_yolo = time.perf_counter()
        yolo_mask = self.detector.build_mask(boxes, h, w, cfg_bg.yolo_dilate_px)
        # 当前帧 + 上一帧车辆掩码并集：车尾刚离开时也覆盖残留区域，防止车体候选漏网
        guard_mask = yolo_mask if self._prev_yolo_mask is None else cv2.bitwise_or(yolo_mask, self._prev_yolo_mask)
        self._prev_yolo_mask = yolo_mask.copy()
        valid_mask = cv2.bitwise_and(self.roi_mask, cv2.bitwise_not(yolo_mask))

        # Step 3: 更新快背景（仅无车有效区）
        self.bg.update_fast(frame_f32, valid_mask, cfg_bg.bg_fast_alpha)
        t_fast = time.perf_counter()

        # Step 4: 背景差分 + 状态机（含二阶段纹理复核）
        bg_slow_u8 = self.bg.slow_u8()
        t_bg_slow_u8 = time.perf_counter()
        if self.dinov3_differ is not None:
            # DINOv3 语义差分：当前帧 vs 慢背景
            candidate_bboxes, _ = self.dinov3_differ.diff(
                frame, bg_slow_u8, valid_mask,
                thresh=cfg_bg.dinov3_thresh, min_area=cfg_bg.min_debris_area,
                roi_mask=self.roi_mask,
            )
        elif self.dino_differ is not None:
            if (cfg_bg.dinov2_input or "current").lower() in ("bg_fast", "fast", "fast_slow"):
                # 快慢双背景语义差分：两张输入均为无车背景，按固定 ROI 裁剪，避免逐帧有效区抖动
                fast_u8 = self.bg.fast_u8()
                candidate_bboxes, _ = self.dino_differ.diff(
                    fast_u8, bg_slow_u8, self.roi_mask,
                    thresh=cfg_bg.dinov2_thresh, min_area=cfg_bg.min_debris_area,
                    roi_mask=self.roi_mask,
                )
            else:
                # DINOv2 语义差分：当前帧 vs 慢背景，只在 valid_mask（ROI 且非车辆/行人）内统计
                candidate_bboxes, _ = self.dino_differ.diff(
                    frame, bg_slow_u8, valid_mask,
                    thresh=cfg_bg.dinov2_thresh, min_area=cfg_bg.min_debris_area,
                    roi_mask=self.roi_mask,
                )
        else:
            candidate_bboxes, _ = diff_dual_backgrounds(
                self.bg.fast, self.bg.slow, valid_mask,
                diff_thresh=cfg_bg.diff_thresh, min_area=cfg_bg.min_debris_area,
            )
        t_diff = time.perf_counter()
        candidate_bboxes = self._filter_occluded_candidates(candidate_bboxes, guard_mask)
        candidate_bboxes = self._filter_candidates_with_records(candidate_bboxes, frame)
        t_filter = time.perf_counter()
        tracks = self.state_machine.update(candidate_bboxes, guard_mask, frame, bg_slow_u8)
        t_state = time.perf_counter()

        # 报警门控：进入滑窗 + 单障碍物最多连续报警 max_count 次；首次报警保存原背景
        now = time.time()
        alarms = self._collect_alarms_and_records(tracks, bg_slow_u8, now, h, w)
        t_alarm = time.perf_counter()

        # Step 5: 更新慢背景
        # - 普通有效区：极慢更新；Rejected 光影区允许更新；未达报警上限的疑似/确认区冻结
        # - 达到报警上限的区域：从冻结中释放出来，用 absorb_alpha 慢慢吸收进慢背景
        slow_update_mask = valid_mask.copy()
        absorb_mask = np.zeros_like(valid_mask)
        for t in tracks:
            x1, y1, x2, y2 = map(int, t.bbox)
            if t.alarm_count >= self.alarm_max_count:
                cv2.rectangle(slow_update_mask, (x1, y1), (x2, y2), 0, -1)
                cv2.rectangle(absorb_mask, (x1, y1), (x2, y2), 255, -1)
            elif t.status != "Rejected":
                cv2.rectangle(slow_update_mask, (x1, y1), (x2, y2), 0, -1)
        for rec in self.bg_records:
            if rec["state"] == "absorbing":
                rx1, ry1, rx2, ry2 = rec["bbox"]
                cv2.rectangle(slow_update_mask, (rx1, ry1), (rx2, ry2), 0, -1)
                cv2.rectangle(absorb_mask, (rx1, ry1), (rx2, ry2), 255, -1)
        absorb_mask = cv2.bitwise_and(absorb_mask, valid_mask)
        if slow_update_mask.any():
            self.bg.update_slow(frame_f32, slow_update_mask, cfg_bg.bg_slow_alpha)
        if absorb_mask.any():
            self.bg.update_slow(frame_f32, absorb_mask, self.absorb_alpha)
        t_slow_bg = time.perf_counter()

        # Step 6: 极简可视化（红框=已报警，橙框=滑窗等待，灰框=已报满上限吸收背景中）
        vis = frame.copy()
        cv2.polylines(vis, [self.roi_polygon], True, (255, 255, 0), 1)

        alarm_ids = {a.track_id for a in alarms}
        for t in tracks:
            if t.status != "Confirmed":
                continue
            x1, y1, x2, y2 = map(int, t.bbox)
            if t.id in alarm_ids:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(vis, f"OBSTACLE #{t.id}", (x1, max(25, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            elif t.alarm_count >= self.alarm_max_count:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (128, 128, 128), 2)
                cv2.putText(vis, f"ABSORB #{t.id}", (x1, max(25, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)
            else:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(vis, f"TRACK #{t.id}", (x1, max(25, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        if alarms:
            cv2.rectangle(vis, (0, 0), (w, 55), (0, 0, 255), -1)
            cv2.putText(vis, "ALARM: OBSTACLE DETECTED ON ROAD!", (20, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)

        t_vis = time.perf_counter()
        self.last_timings = {
            "stab_ms": round((t_stab - t_start) * 1000.0, 1),
            "yolo_ms": round((t_yolo - t_stab) * 1000.0, 1),
            "bg_fast_ms": round((t_fast - t_yolo) * 1000.0, 1),
            "bg_prep_ms": round((t_bg_slow_u8 - t_fast) * 1000.0, 1),
            "diff_ms": round((t_diff - t_bg_slow_u8) * 1000.0, 1),
            "filter_ms": round((t_filter - t_diff) * 1000.0, 1),
            "state_ms": round((t_state - t_filter) * 1000.0, 1),
            "alarm_ms": round((t_alarm - t_state) * 1000.0, 1),
            "bg_slow_ms": round((t_slow_bg - t_alarm) * 1000.0, 1),
            "vis_ms": round((t_vis - t_slow_bg) * 1000.0, 1),
        }

        return FrameResult(
            frame_index=self._frame_count,
            timestamp=now,
            frame=frame,
            ann=vis,
            detections=boxes,
            tracks=tracks,
            alarms=alarms,
            has_alarm=bool(alarms),
        )

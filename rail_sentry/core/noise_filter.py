"""CPU 空间持久化 ID + 双层真滑窗（极简，无贝叶斯 / 无 YCrCb / 无面积统计）。"""

from collections import deque
from dataclasses import dataclass, field
import math
import time

import numpy as np

from .math_tools import GridTrack


@dataclass
class SpotRecord:
    track_id: int
    bbox: list
    center: tuple
    state: str = "active"  # active / dormant
    last_seen_ts: float = 0.0
    occluded_while_dormant: bool = False
    short_win: deque = field(default_factory=deque)
    long_win: deque = field(default_factory=deque)
    short_stable: bool = False
    consec_misses: int = 0
    status: str = "Rejected"
    alarm_ready: bool = False
    guard_occ: bool = False
    track: GridTrack = None

    def update_bbox(self, bbox):
        self.bbox = [int(v) for v in bbox]
        self.center = (
            0.5 * (self.bbox[0] + self.bbox[2]),
            0.5 * (self.bbox[1] + self.bbox[3]),
        )


class SlidingWindowTracker:
    def __init__(self, short_win_frames: int = 5, short_hit_ratio: float = 0.80,
                 short_exit_ratio: float = 0.40, track_fg_hit_ratio: float = 0.30,
                 consec_miss_reset: int = 2, dormant_ttl_sec: float = 25.0,
                 match_dist_px: float = 28.0, occ_guard_ratio: float = 0.15,
                 min_duration_sec: float = 10.0, window_hit_ratio: float = 0.8,
                 proc_fps: float = 3.0):
        self.W_short = max(1, int(short_win_frames))
        self.short_hit_ratio = float(short_hit_ratio)
        self.short_exit_ratio = float(short_exit_ratio)
        self.min_hits = int(math.ceil(self.W_short * self.short_hit_ratio))
        self.track_fg_hit_ratio = float(track_fg_hit_ratio)
        self.consec_miss_reset = max(1, int(consec_miss_reset))
        self.dormant_ttl_sec = float(dormant_ttl_sec)
        self.match_dist_px = float(match_dist_px)
        self.occ_guard_ratio = float(occ_guard_ratio)
        self.window_hit_ratio = float(window_hit_ratio)
        self.proc_fps = max(float(proc_fps), 1e-6)
        self.W_long = max(self.W_short, int(round(float(min_duration_sec) * self.proc_fps)))
        self.records: dict[int, SpotRecord] = {}
        self._next_id = 1

    def reset(self):
        self.records = {}
        self._next_id = 1

    @staticmethod
    def _center(bbox):
        return (0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3]))

    @staticmethod
    def _guard_ratio(bbox, guard_mask):
        if guard_mask is None:
            return 0.0
        h, w = guard_mask.shape[:2]
        x1 = max(0, min(w, int(bbox[0])))
        x2 = max(0, min(w, int(bbox[2])))
        y1 = max(0, min(h, int(bbox[1])))
        y2 = max(0, min(h, int(bbox[3])))
        if x2 <= x1 or y2 <= y1:
            return 0.0
        roi = guard_mask[y1:y2, x1:x2]
        if roi.size == 0:
            return 0.0
        return float(np.count_nonzero(roi)) / float(roi.size)

    def _match_score(self, rec_bbox, bbox, max_dist):
        ax1, ay1, ax2, ay2 = rec_bbox
        bx1, by1, bx2, by2 = bbox
        if ax1 < bx2 and bx1 < ax2 and ay1 < by2 and by1 < ay2:
            inter = float(min(ax2, bx2) - max(ax1, bx1)) * float(min(ay2, by2) - max(ay1, by1))
            area_a = max(1.0, float((ax2 - ax1) * (ay2 - ay1)))
            area_b = max(1.0, float((bx2 - bx1) * (by2 - by1)))
            iou = inter / (area_a + area_b - inter)
            iomin = inter / min(area_a, area_b)
            overlap = iou if iou >= iomin else iomin
            if overlap > 0.0:
                return 1.0 + overlap
        dist = math.hypot(0.5 * (ax1 + ax2) - 0.5 * (bx1 + bx2),
                          0.5 * (ay1 + ay2) - 0.5 * (by1 + by2))
        if dist <= max_dist:
            return max(1e-6, 1.0 - dist / max_dist)
        return 0.0

    def _update_short_stable(self, rec: SpotRecord):
        W = self.W_short
        if len(rec.short_win) < W:
            return
        s_rate = sum(rec.short_win) / float(W)
        if not rec.short_stable:
            if s_rate >= self.short_hit_ratio:
                rec.short_stable = True
        else:
            if s_rate <= self.short_exit_ratio or rec.consec_misses >= self.consec_miss_reset:
                rec.short_stable = False

    def _refresh_statuses(self):
        for rec in self.records.values():
            long_full = len(rec.long_win) >= self.W_long
            long_rate = (sum(rec.long_win) / float(self.W_long)) if long_full else 0.0
            long_passed = long_full and long_rate >= self.window_hit_ratio
            if rec.state != "active":
                rec.status, rec.alarm_ready = "Rejected", False
            elif rec.short_stable and long_passed:
                rec.status, rec.alarm_ready = "Confirmed", True
            elif rec.short_stable and not long_passed:
                rec.status, rec.alarm_ready = "Confirmed", False
            else:
                rec.status, rec.alarm_ready = "Rejected", False
            tr = rec.track
            if tr is not None:
                tr.bbox = list(rec.bbox)
                tr.status = rec.status
                tr.alarm_ready = bool(rec.alarm_ready)
                tr.score = float(long_rate) if rec.state == "active" else 0.0

    def assign_and_update(self, regions, guard_mask=None, now_ts=None, perspective=None):
        now = float(now_ts) if now_ts is not None else time.time()
        parsed = []
        for item in regions or []:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                bbox = [int(v) for v in item[0]]
                fg_ratio = float(item[1])
            else:
                bbox = [int(v) for v in item]
                fg_ratio = 0.0
            parsed.append((bbox, fg_ratio))

        # 清理过期 dormant
        for tid, rec in list(self.records.items()):
            if rec.state == "dormant" and (now - rec.last_seen_ts) > self.dormant_ttl_sec:
                del self.records[tid]

        prev_active_ids = [tid for tid, r in self.records.items() if r.state == "active"]
        matched_ids = set()
        current_active = []
        fg_by_id = {}

        # 两阶段空间匹配：先 active 再 dormant
        for bbox, fg_ratio in parsed:
            s = perspective.scale_at(0.5 * (bbox[1] + bbox[3])) if perspective is not None else 1.0
            max_dist = max(18.0, self.match_dist_px * float(s))
            best_a_rec, best_a_score = None, 0.0
            best_d_rec, best_d_score = None, 0.0
            for rec in self.records.values():
                if rec.track_id in matched_ids:
                    continue
                sc = self._match_score(rec.bbox, bbox, max_dist)
                if sc <= 0.0:
                    continue
                if rec.state == "active":
                    if sc > best_a_score:
                        best_a_score, best_a_rec = sc, rec
                elif rec.state == "dormant":
                    if sc > best_d_score:
                        best_d_score, best_d_rec = sc, rec
            rec = None
            if best_a_rec is not None and best_a_score > 0.0:
                rec = best_a_rec
            elif best_d_rec is not None and best_d_score > 0.0:
                rec = best_d_rec

            if rec is not None:
                matched_ids.add(rec.track_id)
                if rec.state == "dormant":
                    rec.state = "active"
                    rec.occluded_while_dormant = False
                rec.update_bbox(bbox)
                rec.last_seen_ts = now
                current_active.append(rec)
                fg_by_id[rec.track_id] = fg_ratio
            else:
                tid = self._next_id
                self._next_id += 1
                tr = GridTrack(id=tid, bbox=list(bbox))
                pre_ones = max(0, self.min_hits - 1)
                zeros_n = max(0, self.W_short - self.min_hits)
                rec = SpotRecord(
                    track_id=tid,
                    bbox=list(bbox),
                    center=self._center(bbox),
                    state="active",
                    last_seen_ts=now,
                    short_win=deque(([0] * zeros_n + [1] * pre_ones)[:max(0, self.W_short - 1)],
                                    maxlen=self.W_short),
                    long_win=deque([1] * pre_ones, maxlen=self.W_long),
                    track=tr,
                )
                self.records[tid] = rec
                matched_ids.add(tid)
                current_active.append(rec)
                fg_by_id[tid] = fg_ratio

        # 未命中原 active -> dormant
        for tid in prev_active_ids:
            rec = self.records.get(tid)
            if rec is not None and rec.state == "active" and tid not in matched_ids:
                rec.state = "dormant"
                rec.occluded_while_dormant = False

        # 每帧检查 dormant 是否被车辆/行人遮挡
        if guard_mask is not None:
            for rec in self.records.values():
                if rec.state == "dormant":
                    if self._guard_ratio(rec.bbox, guard_mask) >= self.occ_guard_ratio:
                        rec.occluded_while_dormant = True

        # 活跃记录真滑窗更新（遮挡完全冻结）
        for rec in current_active:
            guard_occ = self._guard_ratio(rec.bbox, guard_mask) >= self.occ_guard_ratio
            rec.guard_occ = guard_occ
            if guard_occ:
                continue
            fg_ratio = fg_by_id.get(rec.track_id, 0.0)
            hit = 1 if fg_ratio >= self.track_fg_hit_ratio else 0
            rec.short_win.append(hit)
            rec.long_win.append(hit)
            if hit == 1:
                rec.consec_misses = 0
            else:
                rec.consec_misses += 1
            self._update_short_stable(rec)

        # 休眠记录：遮挡冻结；否则追加 0
        for rec in self.records.values():
            if rec.state != "dormant":
                continue
            if rec.occluded_while_dormant:
                continue
            rec.short_win.append(0)
            rec.long_win.append(0)
            rec.consec_misses += 1
            self._update_short_stable(rec)

        self._refresh_statuses()
        return [rec.track for rec in current_active]

    def active_tracks(self):
        self._refresh_statuses()
        return [rec.track for rec in self.records.values() if rec.state == "active"]

    def collect_freeze_boxes(self):
        return [list(rec.bbox) for rec in self.records.values()
                if rec.state == "active" and rec.status in ("Candidate", "Confirmed")]

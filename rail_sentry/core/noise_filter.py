"""空间持久化轨迹记忆 + 对象级贝叶斯后验分级器（L0~L3，候选框级 CPU）。

保留：
- Active / Dormant 25s 空间 ID 维持、无车闪烁/面积翻转/静音统计、YCrCb 亮色特征；
新增：
- 赛道 A/B（透视归一化面积）+ 先验 obj_L；
- 帧级观测似然、闪烁/形变似然、Dormant 衰减、DINOv3 连续似然注入；
- L0/L1/L2/L3 分级并映射 status / alarm_ready，向 pipeline 提供冻结/吸收框列表。
"""

from collections import deque
from dataclasses import dataclass, field
import math
import time

import cv2
import numpy as np

from .math_tools import GridTrack


@dataclass
class SpotRecord:
    track_id: int
    bbox: list
    center: tuple
    state: str = "active"  # "active" / "dormant"
    last_seen_ts: float = 0.0
    dormant_since_ts: float = 0.0
    occluded_while_dormant: bool = False
    revival_times: deque = field(default_factory=deque)
    area_history: deque = field(default_factory=deque)
    area_sum: float = 0.0
    area_sq_sum: float = 0.0
    size_reversal_times: deque = field(default_factory=deque)
    last_jump_dir: int = 0
    chroma_history: deque = field(default_factory=lambda: deque(maxlen=5))
    luma_history: deque = field(default_factory=lambda: deque(maxlen=5))
    muted_until_ts: float = 0.0
    is_muted: bool = False
    is_luma_only: bool = False
    is_chroma_protected: bool = False

    # 对象级贝叶斯状态
    lane: str = "B"
    obj_L: float = 0.0
    prob: float = 0.0
    level: int = 0
    static_dur: float = 0.0
    dino_pos_hits: int = 0
    dino_reject_streak: int = 0
    last_verify_ts: float = -1e9
    mean_tile_conf: float = 1.0
    mean_llr: float = 0.0
    forced_reject: bool = False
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


class SpatialNoiseFilter:
    """空间持久化轨迹池 + 闪烁/形变噪点过滤 + 对象级贝叶斯 L0~L3 分级（CPU）。"""

    def __init__(self, cfg=None, bayes_cfg=None, dinov3_thresh: float = 0.15,
                 proc_fps: float = 3.0, dino_enabled: bool = True):
        if cfg is None:
            from ..config import NoiseFilterConfig
            cfg = NoiseFilterConfig()
        if bayes_cfg is None:
            from ..config import BayesConfig
            bayes_cfg = BayesConfig()
        self.cfg = cfg
        self.bayes = bayes_cfg
        self.enabled = bool(getattr(cfg, "enabled", True))
        self.dinov3_thresh = float(dinov3_thresh)
        self.proc_fps = max(float(proc_fps), 1e-6)
        self.scale3 = 3.0 / self.proc_fps
        self.dino_enabled = bool(dino_enabled)
        self.records: dict[int, SpotRecord] = {}
        self._next_id = 1

    def reset(self):
        self.records = {}
        self._next_id = 1

    # ------------------------------------------------------------------
    # 基础几何 / 掩码 / 特征工具
    # ------------------------------------------------------------------
    @staticmethod
    def _center(bbox):
        return (0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3]))

    @staticmethod
    def _area(bbox):
        return max(0.0, float(bbox[2] - bbox[0])) * max(0.0, float(bbox[3] - bbox[1]))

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

    def _match_score(self, rec_bbox, bbox, perspective=None, max_dist=None):
        """空间匹配打分：框有交集（IoU/最小面积重叠 > 0）或中心距 <= max(18, match_dist_px * s(y))。"""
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
        if max_dist is None:
            s = perspective.scale_at(0.5 * (by1 + by2)) if perspective is not None else 1.0
            max_dist = max(18.0, float(self.cfg.match_dist_px) * float(s))
        if dist <= max_dist:
            return max(1e-6, 1.0 - dist / max_dist)
        return 0.0

    @staticmethod
    def _parse_regions(regions):
        """接受 [(bbox, peak_L, mean_tile_conf, mean_llr), ...] 或 [(bbox, peak_L), ...] 或 [bbox, ...]"""
        out = []
        for item in regions or []:
            if isinstance(item, (tuple, list)) and len(item) >= 2 and np.isscalar(item[1]):
                bbox = [int(v) for v in item[0]]
                peak = float(item[1])
                tc = float(item[2]) if len(item) > 2 else 1.0
                ml = float(item[3]) if len(item) > 3 else 0.0
            else:
                bbox = [int(v) for v in item]
                peak, tc, ml = 0.0, 1.0, 0.0
            out.append((bbox, peak, tc, ml))
        return out

    @staticmethod
    def _ycrcb_features(curr_frame, bg_crop_fn, bbox):
        """对单个候选框小切片计算 YCrCb 中位亮度差与中位色度差。"""
        if curr_frame is None or bg_crop_fn is None:
            return None
        h, w = curr_frame.shape[:2]
        x1 = max(0, min(w, int(bbox[0])))
        x2 = max(0, min(w, int(bbox[2])))
        y1 = max(0, min(h, int(bbox[1])))
        y2 = max(0, min(h, int(bbox[3])))
        if x2 <= x1 or y2 <= y1:
            return None
        crop = curr_frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        bg_patch = bg_crop_fn(bbox)
        if isinstance(bg_patch, tuple):
            bg_patch = bg_patch[0]
        if bg_patch is None or getattr(bg_patch, "size", 0) == 0:
            return None
        bh, bw = crop.shape[:2]
        if bg_patch.shape[:2] != (bh, bw):
            bg_patch = cv2.resize(bg_patch, (bw, bh), interpolation=cv2.INTER_LINEAR)

        pair = np.empty((bh * 2, bw, 3), dtype=np.uint8)
        pair[:bh] = crop
        pair[bh:] = bg_patch
        ycc = cv2.cvtColor(pair, cv2.COLOR_BGR2YCrCb)
        a = ycc[:bh]
        b = ycc[bh:]

        n = bh * bw
        k = n // 2
        d0 = a[:, :, 0].astype(np.int16)
        d0 -= b[:, :, 0].astype(np.int16)
        np.abs(d0, out=d0)
        d0 = d0.reshape(-1)
        if n % 2 == 1:
            p0 = np.partition(d0, k)
            dy = float(p0[k])
        else:
            p0 = np.partition(d0, (k - 1, k))
            dy = 0.5 * (float(p0[k - 1]) + float(p0[k]))

        d1 = a[:, :, 1].astype(np.float32)
        d1 -= b[:, :, 1].astype(np.float32)
        d2 = a[:, :, 2].astype(np.float32)
        d2 -= b[:, :, 2].astype(np.float32)
        d1 *= d1
        d2 *= d2
        d1 += d2
        np.sqrt(d1, out=d1)
        d1 = d1.reshape(-1)
        if n % 2 == 1:
            p1 = np.partition(d1, k)
            dchroma = float(p1[k])
        else:
            p1 = np.partition(d1, (k - 1, k))
            dchroma = 0.5 * (float(p1[k - 1]) + float(p1[k]))
        return dy, dchroma

    # ------------------------------------------------------------------
    # 赛道 / 贝叶斯分级
    # ------------------------------------------------------------------
    def _norm_area(self, bbox, perspective):
        area = self._area(bbox)
        s = perspective.scale_at(0.5 * (bbox[1] + bbox[3])) if perspective is not None else 1.0
        return area / max(float(s) * float(s), 0.25), float(s)

    def _init_lane_prior(self, rec, perspective):
        norm_area, _ = self._norm_area(rec.bbox, perspective)
        if norm_area >= float(self.bayes.lane_a_area_px):
            rec.lane = "A"
            rec.obj_L = float(self.bayes.prior_L_a)
        else:
            rec.lane = "B"
            rec.obj_L = float(self.bayes.prior_L_b)

    def _refresh_level(self, rec: SpotRecord, is_active: bool = True):
        b = self.bayes
        rec.prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, rec.obj_L))))
        hits = rec.dino_pos_hits if self.dino_enabled else 2
        level = 0
        if (not rec.is_muted) and rec.prob >= float(b.p_l1):
            level = 1
            lane_a = rec.lane == "A"
            dur_l2 = float(b.min_sec_l2_a) if lane_a else float(b.min_sec_l2_b)
            dur_l3 = float(b.min_sec_l3_a) if lane_a else float(b.min_sec_l3_b)
            if is_active and rec.prob >= float(b.p_l2) and rec.static_dur >= dur_l2 and hits >= 1:
                level = 2
                if (rec.prob >= float(b.p_l3) and rec.static_dur >= dur_l3 and hits >= 2
                        and (lane_a or rec.mean_tile_conf >= float(b.min_tile_conf_b))):
                    level = 3
        rec.level = level
        if level == 3:
            rec.status, rec.alarm_ready = "Confirmed", True
        elif level == 2:
            rec.status, rec.alarm_ready = "Confirmed", False
        elif level == 1:
            rec.status, rec.alarm_ready = "Candidate", False
        else:
            rec.status, rec.alarm_ready = "Rejected", False

        tr = rec.track
        if tr is not None:
            tr.bbox = list(rec.bbox)
            tr.level = int(level)
            tr.prob = float(rec.prob)
            tr.lane = rec.lane
            tr.tile_conf = float(rec.mean_tile_conf)
            tr.mean_llr = float(rec.mean_llr)
            tr.status = rec.status
            tr.alarm_ready = bool(rec.alarm_ready)

    # ------------------------------------------------------------------
    # 活跃记录统计与噪点判定
    # ------------------------------------------------------------------
    def _update_active_stats(self, rec, now, guard_mask, perspective, curr_frame, bg_crop_fn):
        cfg = self.cfg
        horizon = now - float(cfg.window_sec)
        for dq in (rec.revival_times, rec.size_reversal_times):
            while dq and dq[0] < horizon:
                dq.popleft()
        while rec.area_history and rec.area_history[0][0] < horizon:
            _, old_area = rec.area_history.popleft()
            rec.area_sum -= old_area
            rec.area_sq_sum -= old_area * old_area

        guard_now = self._guard_ratio(rec.bbox, guard_mask)
        if guard_now >= float(cfg.occ_guard_ratio):
            rec.is_muted = now < rec.muted_until_ts
            return False, False

        area = self._area(rec.bbox)
        size_rev_added = False
        prev_area = float(rec.area_history[-1][1]) if rec.area_history else None
        if prev_area is not None:
            delta = area - prev_area
            abs_d = abs(delta)
            if abs_d >= float(cfg.quant_area_tol_px) and abs_d / max(prev_area, 1.0) >= float(cfg.area_jump_ratio):
                cur_dir = 1 if delta > 0 else -1
                if rec.last_jump_dir != 0 and cur_dir != rec.last_jump_dir:
                    rec.size_reversal_times.append(now)
                    size_rev_added = True
                rec.last_jump_dir = cur_dir
        rec.area_history.append((now, area))
        rec.area_sum += area
        rec.area_sq_sum += area * area

        feat = self._ycrcb_features(curr_frame, bg_crop_fn, rec.bbox)
        if feat is not None:
            dy, dchroma = feat
            rec.luma_history.append(dy)
            rec.chroma_history.append(dchroma)

        if rec.luma_history and rec.chroma_history:
            luma_sorted = sorted(rec.luma_history)
            chroma_sorted = sorted(rec.chroma_history)
            nl = len(luma_sorted)
            nc = len(chroma_sorted)
            med_y = float(luma_sorted[nl // 2] if nl % 2 else 0.5 * (luma_sorted[nl // 2 - 1] + luma_sorted[nl // 2]))
            med_c = float(chroma_sorted[nc // 2] if nc % 2 else 0.5 * (chroma_sorted[nc // 2 - 1] + chroma_sorted[nc // 2]))
        else:
            med_y, med_c = 0.0, 0.0
        is_luma_only = (med_y >= float(cfg.y_only_luma_min) and med_c <= float(cfg.y_only_chroma_max))
        is_chroma_protected = (med_c >= float(cfg.chroma_protect_thresh))
        rec.is_luma_only = is_luma_only
        rec.is_chroma_protected = is_chroma_protected

        s = perspective.scale_at(0.5 * (rec.bbox[1] + rec.bbox[3])) if perspective is not None else 1.0
        small_limit = float(cfg.small_area_max_px) * (float(s) ** 2)
        is_large = area > small_limit

        rev_th = int(cfg.flicker_revivals_thresh)
        size_th = int(cfg.size_reversal_thresh)
        if is_large:
            rev_th += 2
            size_th += 2
        if is_chroma_protected:
            rev_th += 2
            size_th += 2
        elif is_luma_only and not is_large:
            rev_th = max(2, rev_th - 1)
            size_th = max(2, size_th - 1)

        triggered = False
        if len(rec.revival_times) >= rev_th:
            triggered = True
        if len(rec.size_reversal_times) >= size_th:
            triggered = True
        if len(rec.area_history) >= 6:
            na = len(rec.area_history)
            mean_a = rec.area_sum / float(na)
            if mean_a > 0.0:
                var_a = rec.area_sq_sum / float(na) - mean_a * mean_a
                cv = math.sqrt(var_a if var_a > 0.0 else 0.0) / mean_a
                if (cv >= float(cfg.area_cv_thresh)
                        and len(rec.size_reversal_times) >= 1
                        and (not is_large)
                        and (not is_chroma_protected)):
                    triggered = True

        if triggered:
            rec.muted_until_ts = max(rec.muted_until_ts, now + float(cfg.mute_sec))
            rec.is_muted = True
        else:
            rec.is_muted = (now < rec.muted_until_ts)
        return triggered, size_rev_added

    # ------------------------------------------------------------------
    # 主入口：持久化 ID 映射 + 噪点过滤 + 贝叶斯递推
    # ------------------------------------------------------------------
    def assign_and_filter(
        self,
        regions,
        guard_mask=None,
        now_ts=None,
        perspective=None,
        curr_frame=None,
        bg_crop_fn=None,
        origin=(0, 0),
    ):
        now = float(now_ts) if now_ts is not None else time.time()
        cfg = self.cfg
        parsed = self._parse_regions(regions)
        dt = 1.0 / self.proc_fps

        # 1) 过期清理：dormant 超过 dormant_ttl_sec 且已过静音期
        for tid, rec in list(self.records.items()):
            if (rec.state == "dormant"
                    and (now - rec.last_seen_ts) > float(cfg.dormant_ttl_sec)
                    and now >= rec.muted_until_ts):
                del self.records[tid]

        prev_active_ids = [tid for tid, r in self.records.items() if r.state == "active"]
        matched_ids = set()
        current_active = []
        revived_ids = set()
        max_dist_px = float(cfg.match_dist_px)

        # 2) 两阶段空间匹配（先 active 再 dormant），续用原 track_id / GridTrack
        for bbox, peak_L, mean_tc, mean_llr in parsed:
            s = perspective.scale_at(0.5 * (bbox[1] + bbox[3])) if perspective is not None else 1.0
            max_dist = max(18.0, max_dist_px * float(s))
            best_a_rec, best_a_score = None, 0.0
            best_d_rec, best_d_score = None, 0.0
            for rec in self.records.values():
                if rec.track_id in matched_ids:
                    continue
                sc = self._match_score(rec.bbox, bbox, max_dist=max_dist)
                if sc <= 0.0:
                    continue
                if rec.state == "active":
                    if sc > best_a_score:
                        best_a_score, best_a_rec = sc, rec
                elif rec.state == "dormant":
                    if sc > best_d_score:
                        best_d_score, best_d_rec = sc, rec

            if best_a_rec is not None and best_a_score > 0.0:
                rec = best_a_rec
            elif best_d_rec is not None and best_d_score > 0.0:
                rec = best_d_rec
            else:
                rec = None

            if rec is not None:
                matched_ids.add(rec.track_id)
                if rec.state == "dormant":
                    guard_now = self._guard_ratio(bbox, guard_mask)
                    if (not rec.occluded_while_dormant) and guard_now < float(cfg.occ_guard_ratio):
                        rec.revival_times.append(now)
                        revived_ids.add(rec.track_id)
                    rec.occluded_while_dormant = False
                    rec.state = "active"
                    rec.dormant_since_ts = 0.0
                rec.update_bbox(bbox)
                rec.last_seen_ts = now
                rec.mean_tile_conf = float(mean_tc)
                rec.mean_llr = float(mean_llr)
                # 稳定后允许 B→A 升级
                if rec.lane == "B":
                    norm_area, _ = self._norm_area(bbox, perspective)
                    if norm_area >= float(self.bayes.lane_a_area_px):
                        rec.lane = "A"
                rec.track.bbox = list(bbox)
                rec.track.peak_L = float(peak_L)
                current_active.append(rec)
            else:
                tid = self._next_id
                self._next_id += 1
                tr = GridTrack(id=tid, bbox=list(bbox), peak_L=float(peak_L),
                               tile_conf=float(mean_tc), mean_llr=float(mean_llr))
                rec = SpotRecord(
                    track_id=tid,
                    bbox=list(bbox),
                    center=self._center(bbox),
                    state="active",
                    last_seen_ts=now,
                    dormant_since_ts=0.0,
                    occluded_while_dormant=False,
                    mean_tile_conf=float(mean_tc),
                    mean_llr=float(mean_llr),
                    track=tr,
                )
                self._init_lane_prior(rec, perspective)
                self.records[tid] = rec
                matched_ids.add(tid)
                current_active.append(rec)

        # 3) 本帧消失的原 active -> dormant
        for tid in prev_active_ids:
            rec = self.records.get(tid)
            if rec is not None and rec.state == "active" and tid not in matched_ids:
                rec.state = "dormant"
                rec.dormant_since_ts = now
                rec.occluded_while_dormant = False

        # 4) 每帧检查 dormant 是否被车辆/行人遮挡
        if guard_mask is not None:
            for rec in self.records.values():
                if rec.state == "dormant":
                    if self._guard_ratio(rec.bbox, guard_mask) >= float(cfg.occ_guard_ratio):
                        rec.occluded_while_dormant = True

        # 5) 活跃记录：统计 + 对象级贝叶斯递推
        for rec in current_active:
            guard_occ = self._guard_ratio(rec.bbox, guard_mask) >= float(cfg.occ_guard_ratio)
            rec.guard_occ = guard_occ
            triggered, size_rev_added = self._update_active_stats(
                rec, now, guard_mask, perspective, curr_frame, bg_crop_fn
            )
            if not guard_occ:
                rec.static_dur += dt
                if rec.mean_llr > 0.0:
                    pos = rec.mean_llr
                    if rec.is_luma_only and rec.lane == "B":
                        pos *= 0.5
                    elif rec.is_chroma_protected:
                        pos *= 1.2
                    rec.obj_L += rec.mean_tile_conf * pos * self.scale3
                else:
                    # 无正观测（含细致网格似然为 0/负，目标搬走/回到慢背景）：按消警速率衰减
                    rec.obj_L -= 1.20 * self.scale3
                if rec.track_id in revived_ids:
                    rec.obj_L += float(self.bayes.flicker_llr)
                if size_rev_added:
                    rec.obj_L += float(self.bayes.size_rev_llr)
                rec.obj_L = max(-4.5, min(4.5, rec.obj_L))
                if rec.is_muted:
                    rec.obj_L = -4.5
            self._refresh_level(rec, is_active=True)

        # 6) Dormant 衰减（过车遮挡引起则冻结）
        for rec in self.records.values():
            if rec.state != "dormant":
                continue
            if not rec.occluded_while_dormant:
                rec.obj_L = max(-4.5, rec.obj_L - 1.20 * self.scale3)
                rec.static_dur = 0.0
            rec.guard_occ = rec.occluded_while_dormant
            self._refresh_level(rec, is_active=False)

        return [rec.track for rec in current_active]

    # ------------------------------------------------------------------
    # DINOv3 复核调度与连续似然注入
    # ------------------------------------------------------------------
    def select_to_verify(self, now_ts: float):
        if not self.dino_enabled:
            return []
        cands = []
        for rec in self.records.values():
            if rec.state != "active" or rec.level < 1 or rec.is_muted or rec.guard_occ:
                continue
            if rec.mean_llr <= 0.0:
                continue
            interval = 1.5 if rec.level == 1 else (1.0 if rec.level == 2 else 2.5)
            if rec.last_verify_ts < 0.0 or (now_ts - rec.last_verify_ts) >= interval:
                cands.append(rec)
        cands.sort(key=lambda r: (r.last_verify_ts >= 0.0, r.level, -r.prob))
        return [r.track for r in cands]

    def inject_dino_result(self, track_id: int, ok: bool, score: float, now_ts: float) -> bool:
        """注入连续分数似然；返回是否触发连续 2 次拒识强制降 L0（供网格压低证据）。"""
        rec = self.records.get(int(track_id))
        if rec is None:
            return False
        score = float(score)
        val = float(self.bayes.dino_llr_gain) * (score - self.dinov3_thresh)
        val = max(-1.8, min(1.5, val))
        rec.obj_L = max(-4.5, min(4.5, rec.obj_L + rec.mean_tile_conf * val))
        rec.last_verify_ts = float(now_ts)
        forced = False
        if ok:
            rec.dino_pos_hits += 1
            rec.dino_reject_streak = 0
            rec.forced_reject = False
        else:
            rec.dino_pos_hits = max(0, rec.dino_pos_hits - 1)
            rec.dino_reject_streak += 1
            if rec.dino_reject_streak >= 2:
                rec.obj_L = -4.5
                rec.forced_reject = True
                forced = True
        if rec.track is not None:
            rec.track.score = score
        self._refresh_level(rec, is_active=(rec.state == "active"))
        return forced

    def collect_background_regions(self):
        """返回 (冻结框列表, 允许吸收框列表)，均全幅坐标。"""
        freeze, absorb = [], []
        for rec in self.records.values():
            if rec.state != "active":
                continue
            if rec.level >= 1:
                freeze.append(list(rec.bbox))
            if rec.forced_reject:
                absorb.append(list(rec.bbox))
        return freeze, absorb

    # 便于测试/排查
    def active_records(self):
        return [r for r in self.records.values() if r.state == "active"]

    def dormant_records(self):
        return [r for r in self.records.values() if r.state == "dormant"]

"""极简 4 段式核心数学工具（纯 GPU Tensor / CPU fallback）：
1. PerspectiveScaleField : 透视尺度场
2. SimpleSlowBackground  : 单慢背景均值+方差 + 冷启动就绪 + 全局亮度平移 + ±2px 抗微抖块差
3. SlidingGrid           : GPU 细网格 5 帧真滑动短窗（无 L 惯性累加）
4. median_background     : 多帧中值初始化底图
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def median_background(frames):
    assert len(frames) > 0, "初始化背景失败：没有可用帧"
    return np.median(frames, axis=0).astype(np.float32)


class PerspectiveScaleField:
    def __init__(self, roi_polygon: np.ndarray, far_scale: float = 0.55, near_scale: float = 1.45):
        pts = np.asarray(roi_polygon, dtype=np.float32)
        self.y_top = float(pts[:, 1].min())
        self.y_bot = float(pts[:, 1].max())
        self.far_scale = float(far_scale)
        self.near_scale = float(near_scale)
        self._span = max(1.0, self.y_bot - self.y_top)

    def scale_at(self, y: float) -> float:
        t = (float(y) - self.y_top) / self._span
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        return self.far_scale + t * (self.near_scale - self.far_scale)

    def min_area_at(self, y: float, base_min_area: float) -> float:
        s = self.scale_at(y)
        return max(4.0, float(base_min_area) * (s * s))

    def crop_pad_at(self, y: float, bw: float, bh: float, base_ratio: float = 0.85) -> int:
        s = self.scale_at(y)
        min_pad = int(round(16.0 * s))
        return max(min_pad, int(round(max(bw, bh) * base_ratio)))


def _box3_t(x: torch.Tensor) -> torch.Tensor:
    x4 = F.pad(x.unsqueeze(0), (1, 1, 1, 1), mode="replicate")
    return F.avg_pool2d(x4, kernel_size=3, stride=1)[0]


def _shift_min_z(curr_c: torch.Tensor, bg_c: torch.Tensor,
                 std_map: torch.Tensor, radius: int) -> torch.Tensor:
    """±radius 局部块匹配马氏距离（标准差固定取目标像素位置）。"""
    r = int(radius)
    if r <= 0:
        return ((curr_c - bg_c).abs() / std_map).amax(dim=0, keepdim=True)
    h, w = curr_c.shape[1:]
    inv_std = 1.0 / std_map
    b_pad = F.pad(bg_c.unsqueeze(0), (r, r, r, r), mode="replicate")[0]
    z_min = torch.full((1, h, w), float("inf"), dtype=curr_c.dtype, device=curr_c.device)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            sb = b_pad[:, dy:dy + h, dx:dx + w]
            z_d = ((curr_c - sb).abs() * inv_std).amax(dim=0, keepdim=True)
            z_min = torch.minimum(z_min, z_d)
    return z_min


# =====================================================================
# 第 1 & 2 段：GPU 极简抗微抖单慢背景
# =====================================================================
class SimpleSlowBackground:
    def __init__(self, init_bg, bg_slow_alpha: float = 0.002, overexp_luma: float = 245.0,
                 patch_shift_px: int = 2, diff_thresh: float = 18.0,
                 global_shift_ratio: float = 0.35, init_stable_frames: int = 3,
                 stable_diff_thresh: float = 10.0, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if isinstance(init_bg, torch.Tensor):
            mean = init_bg.to(device=self.device, dtype=torch.float32)
        else:
            mean = torch.as_tensor(np.ascontiguousarray(init_bg), dtype=torch.float32, device=self.device)
        if mean.ndim == 3 and mean.shape[-1] == 3:
            mean = mean.permute(2, 0, 1).contiguous()
        self.mean = mean.contiguous()
        c, h, w = self.mean.shape
        self.var = torch.full((1, h, w), 25.0, dtype=torch.float32, device=self.device)
        self.ready_mask = torch.zeros((1, h, w), dtype=torch.float32, device=self.device)
        self._prev_frame = self.mean.clone()

        self.bg_slow_alpha = float(bg_slow_alpha)
        self.overexp_luma = float(overexp_luma)
        self.patch_shift_px = max(0, int(patch_shift_px))
        self.diff_thresh = float(diff_thresh)
        self.global_shift_ratio = float(global_shift_ratio)
        self.init_stable_frames = max(1, int(init_stable_frames))
        self.stable_diff_thresh = float(stable_diff_thresh)
        self._init_sq_sum = torch.zeros((c, h, w), dtype=torch.float32, device=self.device)
        self._init_cnt = torch.zeros((1, h, w), dtype=torch.float32, device=self.device)

    def _prep(self, frame_t):
        if frame_t.ndim == 3 and frame_t.shape[-1] == 3:
            frame_t = frame_t.permute(2, 0, 1)
        return frame_t.to(self.device, dtype=torch.float32)

    def _prep_mask(self, m):
        m = m.to(self.device, dtype=torch.float32)
        if m.ndim == 2:
            m = m.unsqueeze(0)
        return m

    @staticmethod
    def _luma(frame_t):
        return frame_t[0:1] * 0.114 + frame_t[1:2] * 0.587 + frame_t[2:3] * 0.299

    def feed_init(self, frame_t, valid_t):
        """无车且相邻帧最大差 <= 10 的像素累计满 3 帧后就绪；不覆盖中值 mean。"""
        frame_t = self._prep(frame_t)
        valid_t = self._prep_mask(valid_t)
        frame_diff = (frame_t - self._prev_frame).abs().amax(dim=0, keepdim=True)
        quiet = (valid_t > 0.5) & (self.ready_mask < 0.5) & (frame_diff <= self.stable_diff_thresh)
        qf = quiet.to(frame_t.dtype)
        dev = frame_t - self.mean
        self._init_sq_sum.add_(dev * dev * qf)
        self._init_cnt.add_(qf)
        newly = quiet & (self._init_cnt >= float(self.init_stable_frames))
        cnt = self._init_cnt.clamp_min(1.0)
        var_new = (self._init_sq_sum / cnt).amax(dim=0, keepdim=True).clamp(16.0, 900.0)
        self.var.copy_(torch.where(newly, var_new, self.var))
        self.ready_mask.copy_(torch.where(newly, torch.ones_like(self.ready_mask), self.ready_mask))

    def detect_fg(self, frame_t, valid_t, z_thresh: float = 3.2):
        """返回 (fg_mask, z_map, is_global_shift)。"""
        frame_t = self._prep(frame_t)
        valid_t = self._prep_mask(valid_t)
        Y = self._luma(frame_t)
        overexp = Y >= self.overexp_luma
        mask = (valid_t > 0.5) & (self.ready_mask > 0.5) & (~overexp)
        mf = mask.to(frame_t.dtype)

        # 轻量全局亮度平移（只平移均值，不拉伸方差）
        sub_f = frame_t[:, ::4, ::4]
        sub_m = mf[:, ::4, ::4]
        sub_b = self.mean[:, ::4, ::4]
        cnt_s = sub_m.sum()
        if float(cnt_s) >= 16.0:
            den = cnt_s.clamp_min(1.0)
            mean_c = (sub_f * sub_m).sum(dim=(1, 2)) / den
            mean_b = (sub_b * sub_m).sum(dim=(1, 2)) / den
            shift = (mean_b - mean_c).clamp(-35.0, 35.0)
        else:
            shift = torch.zeros((3,), dtype=frame_t.dtype, device=self.device)
        aligned_t = (frame_t + shift[:, None, None]).clamp(0.0, 255.0)

        # 全局突变兜底
        raw_dev = (aligned_t - self.mean).abs().amax(dim=0, keepdim=True)
        z_raw = raw_dev / torch.sqrt(self.var + 30.25)
        degenerate = (raw_dev > self.diff_thresh) | (z_raw >= z_thresh)
        total = mf.sum().clamp_min(1.0)
        shift_ratio = (degenerate.to(frame_t.dtype) * mf).sum() / total
        is_global_shift = shift_ratio >= self.global_shift_ratio

        # ±r px 抗微抖块差
        c_blur = _box3_t(aligned_t)
        b_blur = _box3_t(self.mean)
        std_map = torch.sqrt(self.var + 30.25)
        z_map = _shift_min_z(c_blur, b_blur, std_map, self.patch_shift_px)

        fg_mask = (
            (z_map >= z_thresh)
            & (valid_t > 0.5)
            & (self.ready_mask > 0.5)
            & (~overexp)
            & (~is_global_shift)
        )
        return fg_mask, z_map, is_global_shift

    def update(self, frame_t, update_mask_t, is_global_shift):
        frame_t = self._prep(frame_t)
        update_mask_t = self._prep_mask(update_mask_t)
        m = ((update_mask_t > 0.5) & (self.ready_mask > 0.5)).to(frame_t.dtype)
        if isinstance(is_global_shift, torch.Tensor):
            shift_flag = is_global_shift.to(device=self.device)
        else:
            shift_flag = torch.tensor(bool(is_global_shift), device=self.device)
        alpha_base = torch.tensor(self.bg_slow_alpha, dtype=frame_t.dtype, device=self.device)
        alpha_fast = torch.tensor(0.05, dtype=frame_t.dtype, device=self.device)
        alpha = torch.where(shift_flag, alpha_fast, alpha_base)
        diff = frame_t - self.mean
        self.mean.add_(diff * m * alpha)
        av = (alpha * 3.0).clamp(max=0.05)
        sq = (diff * diff).amax(dim=0, keepdim=True)
        self.var.mul_(1.0 - av * m).add_(av * m * sq).clamp_(9.0, 2500.0)
        self._prev_frame.copy_(frame_t)

    def primary_mean(self) -> torch.Tensor:
        return self.mean

    def mean_crop_u8(self, x1: int, y1: int, x2: int, y2: int) -> torch.Tensor:
        sub = self.mean[:, y1:y2, x1:x2]
        return torch.clamp(sub, 0.0, 255.0).to(torch.uint8)

    def mean_u8(self) -> torch.Tensor:
        return torch.clamp(self.mean, 0.0, 255.0).to(torch.uint8)


# =====================================================================
# 第 3 段：GPU 5 帧细网格真滑窗（无 self.L 惯性累加）
# =====================================================================
@dataclass
class GridTrack:
    id: int
    bbox: list
    status: str = "Rejected"
    alarm_ready: bool = False
    score: float = 0.0


class SlidingGrid:
    def __init__(self, height: int, width: int, cell_px: int = 4,
                 short_win_frames: int = 5, short_hit_ratio: float = 0.80,
                 short_exit_ratio: float = 0.40, grid_inst_pos_frac: float = 0.25,
                 device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.h = int(height)
        self.w = int(width)
        self.cell_px = max(2, int(cell_px))
        self.gh = max(1, self.h // self.cell_px)
        self.gw = max(1, self.w // self.cell_px)

        self.W = max(1, int(short_win_frames))
        self.short_hit_ratio = float(short_hit_ratio)
        self.short_exit_ratio = float(short_exit_ratio)
        self.grid_inst_pos_frac = float(grid_inst_pos_frac)
        self.min_short_hits = int(math.ceil(self.W * self.short_hit_ratio))
        self.max_short_exit = int(math.floor(self.W * self.short_exit_ratio))

        self.hit_buf = torch.zeros((self.W, self.gh, self.gw), dtype=torch.uint8, device=self.device)
        self.win_cnt = torch.zeros((self.gh, self.gw), dtype=torch.int16, device=self.device)
        self.short_active = torch.zeros((self.gh, self.gw), dtype=torch.bool, device=self.device)
        self._last_fg = None

    def update(self, fg_mask, valid_t, guard_t):
        if fg_mask.ndim == 2:
            fg_mask = fg_mask.unsqueeze(0)
        if valid_t.ndim == 2:
            valid_t = valid_t.unsqueeze(0)
        if guard_t.ndim == 2:
            guard_t = guard_t.unsqueeze(0)
        fg_mask = fg_mask.to(device=self.device)
        valid_f = valid_t.to(device=self.device, dtype=torch.float32)
        guard_f = guard_t.to(device=self.device, dtype=torch.float32)
        self._last_fg = fg_mask

        inst_pos_frac = F.avg_pool2d(
            fg_mask.to(torch.float32).unsqueeze(0), kernel_size=self.cell_px, stride=self.cell_px
        )[0, 0]
        inst_hit = (inst_pos_frac >= self.grid_inst_pos_frac).to(torch.uint8)
        dil = F.max_pool2d(
            inst_hit.to(torch.float32).unsqueeze(0).unsqueeze(0),
            kernel_size=3, stride=1, padding=1,
        )[0, 0]
        inst_hit = (dil > 0.5).to(torch.uint8)

        valid_g = F.interpolate(
            valid_f.unsqueeze(0), size=(self.gh, self.gw), mode="nearest"
        )[0, 0] > 0.5
        guard_g = F.interpolate(
            guard_f.unsqueeze(0), size=(self.gh, self.gw), mode="nearest"
        )[0, 0] > 0.5
        active_b = valid_g & (~guard_g)

        if self.W > 1:
            shifted = torch.cat([self.hit_buf[1:], inst_hit.unsqueeze(0)], dim=0)
        else:
            shifted = inst_hit.unsqueeze(0)
        self.hit_buf.copy_(torch.where(active_b.unsqueeze(0), shifted, self.hit_buf))
        self.win_cnt.copy_(torch.where(
            active_b, (self.win_cnt + 1).clamp(max=self.W), self.win_cnt
        ).to(self.win_cnt.dtype))

        hit_sum = self.hit_buf.sum(dim=0)
        full = self.win_cnt >= self.W
        enter = full & (hit_sum >= self.min_short_hits)
        exit_c = (~full) | (hit_sum <= self.max_short_exit)
        self.short_active.copy_(torch.where(self.short_active, ~exit_c, enter))

    def extract(self, perspective: PerspectiveScaleField, base_min_area: float, origin=(0, 0)):
        ox, oy = int(origin[0]), int(origin[1])
        bin_cpu = self.short_active.to(torch.uint8).cpu().numpy()
        bin_g = cv2.morphologyEx(bin_cpu, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
        num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_g, connectivity=8)
        cell = self.cell_px
        cell_area_px = float(cell * cell)
        boxes = []
        masks = []
        for lbl in range(1, num_lbl):
            gx = int(stats[lbl, cv2.CC_STAT_LEFT])
            gy = int(stats[lbl, cv2.CC_STAT_TOP])
            gw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            gh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area_px = float(stats[lbl, cv2.CC_STAT_AREA]) * cell_area_px
            cy_local = float(centroids[lbl][1]) * cell
            if area_px < perspective.min_area_at(cy_local + oy, base_min_area):
                continue
            x1 = gx * cell + ox
            y1 = gy * cell + oy
            x2 = min(ox + self.w, (gx + gw) * cell + ox)
            y2 = min(oy + self.h, (gy + gh) * cell + oy)
            boxes.append([x1, y1, x2, y2])
            comp = (labels[gy:gy + gh, gx:gx + gw] == lbl)
            up = np.repeat(np.repeat(comp, cell, axis=0), cell, axis=1)
            ly1 = gy * cell
            lx1 = gx * cell
            ly2 = min(self.h, ly1 + up.shape[0])
            lx2 = min(self.w, lx1 + up.shape[1])
            masks.append(np.ascontiguousarray(up[:ly2 - ly1, :lx2 - lx1]))

        if not boxes:
            return []
        if self._last_fg is None:
            return [(b, 0.0) for b in boxes]
        ratios = []
        for box, mask_np in zip(boxes, masks):
            lx1 = max(0, box[0] - ox)
            ly1 = max(0, box[1] - oy)
            lx2 = min(self.w, box[2] - ox)
            ly2 = min(self.h, box[3] - oy)
            mh, mw = ly2 - ly1, lx2 - lx1
            if mh <= 0 or mw <= 0:
                ratios.append(self._last_fg.new_zeros(()))
                continue
            if mask_np.shape != (mh, mw):
                mask_np = cv2.resize(
                    mask_np.astype(np.uint8), (mw, mh), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
            mask_f = torch.from_numpy(mask_np.astype(np.float32)).to(
                device=self._last_fg.device, dtype=torch.float32
            ).unsqueeze(0)
            fg_s = self._last_fg[:, ly1:ly2, lx1:lx2].to(torch.float32)
            cnt = mask_f.sum().clamp_min(1.0)
            ratios.append((fg_s * mask_f).sum() / cnt)
        vals = torch.stack(ratios).cpu().tolist()
        return [(box, float(r)) for box, r in zip(boxes, vals)]

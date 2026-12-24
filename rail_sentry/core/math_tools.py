"""核心数学工具（OpenCV + PyTorch GPU 张量，CPU fallback）：
1. PerspectiveScaleField      : 透视几何尺度场（面积与裁剪视野随 y 轴自适应）
2. align_frame_photometry     : 全局光度对齐（GPU 张量 + 步长 4 抽样）+ 对齐后异常占比门控
3. HeteroscedasticBackground  : 像素级异方差单高斯背景（全状态常驻 GPU + 符号交替振荡抑制）
4. compute_physical_evidence  : 成像物理分解（GPU 高斯/Sobel 卷积 + 局部 ZNCC + YCrCb + 软证据增量图）
5. LogOddsEvidenceGrid        : 空间网格 Log-Odds 证据累积（L 常驻 GPU，仅提取时一次 D2H 同步）
"""

from dataclasses import dataclass
import cv2
import numpy as np
import torch
import torch.nn.functional as F


# =====================================================================
# 预注册到 GPU 的 3x3 高斯核与 Sobel 核（按 device 缓存复用，不逐帧创建）
# =====================================================================
_GAUSS_SIGMA = 0.8
_KERNEL_CACHE: dict = {}


def _get_kernels(device: torch.device):
    key = str(device)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    ax = torch.arange(-1, 2, dtype=torch.float32, device=device)
    g1 = torch.exp(-(ax * ax) / (2.0 * _GAUSS_SIGMA * _GAUSS_SIGMA))
    g1 = g1 / g1.sum()
    gauss2d = torch.outer(g1, g1)
    gauss_k = gauss2d.view(1, 1, 3, 3).expand(3, 1, 3, 3).contiguous()
    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                           dtype=torch.float32, device=device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
                           dtype=torch.float32, device=device).view(1, 1, 3, 3)
    kernels = (gauss_k, sobel_x, sobel_y)
    _KERNEL_CACHE[key] = kernels
    return kernels


def median_background(frames):
    """多帧中值初始化干净底图（float32）"""
    assert len(frames) > 0, "初始化背景失败：没有可用帧"
    return np.median(frames, axis=0).astype(np.float32)


# =====================================================================
# 工具 1：透视几何尺度场
# =====================================================================
class PerspectiveScaleField:
    """基于 ROI 上下边界拟合线性透视缩放 s(y) = a * y + b。
    远端（图像上方）尺度小，近端（图像下方）尺度大（坐标使用原图全幅坐标）。
    """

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
        """面积按线性尺度的平方缩放，并设下限保护极远端小石子"""
        s = self.scale_at(y)
        return max(16.0, float(base_min_area) * (s * s))

    def crop_pad_at(self, y: float, bw: float, bh: float, base_ratio: float = 0.85) -> int:
        """DINOv3 局部复核裁剪外扩半径：远端小目标紧凑裁剪，近端大目标保留宽上下文"""
        s = self.scale_at(y)
        min_pad = int(round(16.0 * s))
        return max(min_pad, int(round(max(bw, bh) * base_ratio)))


# =====================================================================
# 全局光度对齐（GPU 张量）+ 对齐后异常占比门控
# =====================================================================
def align_frame_photometry(
    curr_t: torch.Tensor,
    bg_mean_t: torch.Tensor,
    mask_t: torch.Tensor,
    shift_px_thresh: float = 14.0,
    global_ratio_thresh: float = 0.35,
    stride: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU 张量对齐：在 detect_mask 内步长 stride 抽样估计通道位置/尺度（std），
    直接张量运算完成线性对齐，并只检查“对齐之后”的异常占比。
    输入/输出形状均为 [3, H, W] float32；返回 (aligned_t, is_global_shift 0-dim bool tensor)。
    全程不做主机同步（不调用 .item()）。
    """
    step = max(1, int(stride))
    sub_f = curr_t[:, ::step, ::step]
    sub_b = bg_mean_t[:, ::step, ::step]
    sub_m = (mask_t[:, ::step, ::step] > 0.5).to(curr_t.dtype)  # [1, hs, ws]
    cnt = sub_m.sum().clamp_min(1.0)

    mean_c = (sub_f * sub_m).sum(dim=(1, 2)) / cnt   # [3]
    mean_b = (sub_b * sub_m).sum(dim=(1, 2)) / cnt
    var_c = (((sub_f - mean_c[:, None, None]) ** 2) * sub_m).sum(dim=(1, 2)) / cnt
    var_b = (((sub_b - mean_b[:, None, None]) ** 2) * sub_m).sum(dim=(1, 2)) / cnt
    scale_c = torch.sqrt(var_c.clamp_min(0.0))
    scale_b = torch.sqrt(var_b.clamp_min(0.0))
    gain = (scale_b.clamp_min(2.0) / scale_c.clamp_min(2.0)).clamp(0.75, 1.35)

    aligned = ((curr_t - mean_c[:, None, None]) * gain[:, None, None] + mean_b[:, None, None]).clamp_(0.0, 255.0)
    enough = cnt >= 16.0  # 步长 4 抽样下约等价原 mask 内 >= 256 像素
    aligned = torch.where(enough.expand_as(aligned), aligned, curr_t)

    abs_dev = (aligned - bg_mean_t).abs().amax(dim=0, keepdim=True)
    m_f = (mask_t > 0.5).to(curr_t.dtype)
    total = m_f.sum().clamp_min(1.0)
    ratio = ((abs_dev > shift_px_thresh).to(curr_t.dtype) * m_f).sum() / total
    is_global_shift = (ratio > global_ratio_thresh) & enough
    return aligned, is_global_shift


# =====================================================================
# 工具 2：像素级异方差单高斯背景模型（全状态常驻 GPU）
# =====================================================================
class HeteroscedasticBackground:
    """像素级异方差单高斯背景（GPU 常驻）：
    - 状态：mean/var shape [3, H, W]，ready_mask/_prev_frame shape [1, H, W] / [3, H, W]；
    - 黄线/铁轨/字幕边缘微抖方差自然变大，马氏距离自动降权；平坦路面小石子高信噪比；
    - 延迟建图：feed_init 只补齐未就绪像素的方差，不覆盖 init_bg 中值主分量；
    - 极轻量真实振荡抑制：相邻帧差正负符号交替计数，只抑制反复闪烁的灯光/水波。
    """

    def __init__(self, init_bg, init_stable_frames: int = 3,
                 stable_diff_thresh: float = 10.0, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        if isinstance(init_bg, torch.Tensor):
            mean = init_bg.to(device=self.device, dtype=torch.float32)
        else:
            mean = torch.as_tensor(np.ascontiguousarray(init_bg), dtype=torch.float32, device=self.device)
        if mean.ndim == 3 and mean.shape[-1] == 3:  # HWC -> CHW
            mean = mean.permute(2, 0, 1).contiguous()
        self.mean = mean.contiguous()
        c, h, w = self.mean.shape

        self.var = torch.full((c, h, w), 25.0, dtype=torch.float32, device=self.device)
        self.init_stable_frames = max(1, int(init_stable_frames))
        self.stable_diff_thresh = float(stable_diff_thresh)
        self.ready_mask = torch.zeros((1, h, w), dtype=torch.float32, device=self.device)
        self._init_sq_sum = torch.zeros((c, h, w), dtype=torch.float32, device=self.device)
        self._init_cnt = torch.zeros((1, h, w), dtype=torch.float32, device=self.device)

        # 帧间状态（GPU 常驻）
        self._prev_frame = None                  # [3, H, W]
        self._prev_gray = None                   # [1, H, W]
        self._prev_sign = torch.zeros((1, h, w), dtype=torch.float32, device=self.device)
        self.osc_count = torch.zeros((1, h, w), dtype=torch.float32, device=self.device)

    def feed_init(self, frame_t: torch.Tensor, valid_mask_t: torch.Tensor):
        """无车且相邻帧稳定的像素累计方差并置就绪；不覆盖 init_bg 中值主分量。"""
        if self._prev_frame is None:
            self._prev_frame = frame_t.clone()
            return
        frame_diff = (frame_t - self._prev_frame).abs().amax(dim=0, keepdim=True)
        quiet = (valid_mask_t > 0.5) & (self.ready_mask < 0.5) & (frame_diff <= self.stable_diff_thresh)
        qf = quiet.to(frame_t.dtype)
        dev = frame_t - self.mean
        self._init_sq_sum.add_(dev * dev * qf)
        self._init_cnt.add_(qf)

        newly_ready = quiet & (self._init_cnt >= float(self.init_stable_frames))
        cnt = self._init_cnt.clamp_min(1.0)
        var_new = (self._init_sq_sum / cnt).clamp(16.0, 900.0)
        self.var.copy_(torch.where(newly_ready, var_new, self.var))
        self.ready_mask.copy_(torch.where(newly_ready, torch.ones_like(self.ready_mask), self.ready_mask))

    def primary_mean(self) -> torch.Tensor:
        return self.mean

    def mahalanobis_map(self, aligned_t: torch.Tensor, min_std: float = 5.5) -> torch.Tensor:
        """逐像素三通道最大标准化偏离度 Z(x, y)，返回 [1, H, W] float32"""
        denom = torch.sqrt(self.var + (min_std * min_std))
        return ((aligned_t - self.mean).abs() / denom).amax(dim=0, keepdim=True)

    def oscillation_mask(
        self,
        frame_t: torch.Tensor,
        valid_mask_t: torch.Tensor,
        dead_thresh: float = 4.0,
        count_thresh: float = 2.0,
    ) -> torch.Tensor:
        """相邻帧差正负符号交替计数掩码（[1,H,W] float32 0/1）：
        sign(I_t-I_{t-1}) * sign(I_{t-1}-I_{t-2}) < 0 才累加；
        静止异物落下只跳变一次不触发，反复闪烁的灯光/水波才累积。
        """
        gray = frame_t[0:1] * 0.114 + frame_t[1:2] * 0.587 + frame_t[2:3] * 0.299
        if self._prev_gray is None:
            self._prev_gray = gray.clone()
            return torch.zeros_like(gray)

        d = gray - self._prev_gray
        one = torch.ones_like(gray)
        sign_t = torch.where(d > dead_thresh, one, torch.zeros_like(gray))
        sign_t = torch.where(d < -dead_thresh, -one, sign_t)
        alternate = (sign_t != 0) & (self._prev_sign != 0) & (sign_t != self._prev_sign)

        inc = (self.osc_count + 1.0).clamp(max=6.0)
        dec = (self.osc_count - 1.0).clamp(min=0.0)
        self.osc_count.copy_(torch.where(alternate, inc, dec))
        self._prev_sign.copy_(sign_t)
        self._prev_gray.copy_(gray)

        out = (valid_mask_t > 0.5) & (self.osc_count >= count_thresh)
        return out.to(frame_t.dtype)

    def update_slow(self, frame_t: torch.Tensor, update_mask_t: torch.Tensor, alpha=0.002):
        """浮点掩码原地更新均值与方差（mean.add_ / var.mul_.add_），禁用布尔花式索引。"""
        m = (update_mask_t > 0.5).to(frame_t.dtype) * (self.ready_mask > 0.5).to(frame_t.dtype)
        alpha_t = torch.as_tensor(alpha, dtype=frame_t.dtype, device=self.device)
        diff = frame_t - self.mean
        self.mean.add_(diff * m * alpha_t)
        av = (alpha_t * 3.0).clamp(max=0.05)
        self.var.mul_(1.0 - av * m).add_(av * m * diff * diff).clamp_(9.0, 2500.0)
        if self._prev_frame is None:
            self._prev_frame = frame_t.clone()
        else:
            self._prev_frame.copy_(frame_t)

    def mean_crop_u8(self, x1: int, y1: int, x2: int, y2: int) -> torch.Tensor:
        """仅切片拷出指定局部区域背景均值 uint8 [3, h, w]（仍留在 GPU，按需转 CPU）。"""
        sub = self.mean[:, y1:y2, x1:x2]
        return torch.clamp(sub, 0.0, 255.0).to(torch.uint8)

    def mean_u8(self) -> torch.Tensor:
        """返回 [3, H, W] uint8 GPU 张量（流水线主路径不再调用整图 CPU 拷贝）。"""
        return torch.clamp(self.mean, 0.0, 255.0).to(torch.uint8)


# =====================================================================
# 工具 3：成像物理分解（GPU 卷积 + 局部 ZNCC + YCrCb + 软证据增量图）
# =====================================================================
def compute_physical_evidence(
    curr_t: torch.Tensor,
    bg_t: torch.Tensor,
    z_map_t: torch.Tensor,
    detect_mask_t: torch.Tensor,
    z_thresh: float = 3.2,
    zncc_thresh: float = 0.72,
    flicker_mask: torch.Tensor | None = None,
    is_global_shift=False,
) -> torch.Tensor:
    """GPU 张量直接计算软证据增量图 delta_map ([1, H, W] float32，范围 [-0.8, +1.0])：
    - F.conv2d 3x3 高斯核替代 cv2.GaussianBlur，Sobel 核替代 cv2.Sobel；
    - 逐像素计算灰度 L = 0.114B + 0.587G + 0.299R 与 YCrCb 色度差替代 cv2.cvtColor(LAB)；
    - 5 次 7x7 avg_pool2d 计算局部 ZNCC 与背景局部标准差；
    - 变亮严格拦截、变暗保护高置信深色目标、平坦路面不判纯光照；负证据温和（-0.8/-0.5）。
    """
    if curr_t.ndim == 3 and curr_t.shape[-1] == 3:
        curr_t = curr_t.permute(2, 0, 1)
    if bg_t.ndim == 3 and bg_t.shape[-1] == 3:
        bg_t = bg_t.permute(2, 0, 1)
    device = curr_t.device
    dtype = torch.float32
    curr_t = curr_t.to(dtype)
    bg_t = bg_t.to(dtype)
    z_map_t = z_map_t.to(device=device, dtype=dtype)
    if z_map_t.ndim == 2:
        z_map_t = z_map_t.unsqueeze(0)
    if detect_mask_t.ndim == 2:
        detect_mask_t = detect_mask_t.unsqueeze(0)
    detect_mask_t = detect_mask_t.to(device=device, dtype=dtype)

    gauss_k, sobel_x, sobel_y = _get_kernels(device)

    # 1) 3x3 高斯模糊（深度可分离卷积，等价 cv2.GaussianBlur (3,3), sigma=0.8）
    c_blur = F.conv2d(curr_t.unsqueeze(0), gauss_k, padding=1, groups=3)[0]
    b_blur = F.conv2d(bg_t.unsqueeze(0), gauss_k, padding=1, groups=3)[0]

    # 2) 灰度 L（BGR 权重）与 YCrCb 色度（替代 Lab）
    gc = c_blur[0:1] * 0.114 + c_blur[1:2] * 0.587 + c_blur[2:3] * 0.299
    gb = b_blur[0:1] * 0.114 + b_blur[1:2] * 0.587 + b_blur[2:3] * 0.299

    # 3) 对数空间梯度差（Sobel 卷积）
    log_c = torch.log(gc + 4.0).unsqueeze(0)   # [1,1,H,W]
    log_b = torch.log(gb + 4.0).unsqueeze(0)
    gxc = F.conv2d(log_c, sobel_x, padding=1)[0]
    gyc = F.conv2d(log_c, sobel_y, padding=1)[0]
    gxb = F.conv2d(log_b, sobel_x, padding=1)[0]
    gyb = F.conv2d(log_b, sobel_y, padding=1)[0]
    log_grad_diff = torch.sqrt((gxc - gxb) ** 2 + (gyc - gyb) ** 2)

    # 4) 5 次 7x7 avg_pool2d 计算局部 ZNCC 与背景局部标准差
    def _box7(x):  # x [1, H, W] -> [1, H, W]
        x4 = F.pad(x.unsqueeze(0), (3, 3, 3, 3), mode="replicate")
        return F.avg_pool2d(x4, kernel_size=7, stride=1)[0]

    mu_c = _box7(gc)
    mu_b = _box7(gb)
    dc = gc - mu_c
    db = gb - mu_b
    var_c = _box7(dc * dc)
    var_b = _box7(db * db)
    cov = _box7(dc * db)

    flat = (var_c < 4.0) & (var_b < 4.0)
    zncc = cov / (torch.sqrt(var_c * var_b) + 1e-4)
    zncc = torch.where(flat, torch.ones_like(zncc), zncc).clamp_(-1.0, 1.0)
    bg_textured = torch.sqrt(var_b.clamp_min(0.0)) >= 6.0

    # 5) YCrCb 色度差与明暗方向
    r_c, g_c, b_c = c_blur[2:3], c_blur[1:2], c_blur[0:1]
    r_b, g_b, b_b = b_blur[2:3], b_blur[1:2], b_blur[0:1]
    cr_c = 0.5 * r_c - 0.4187 * g_c - 0.0813 * b_c + 128.0
    cb_c = -0.1687 * r_c - 0.3313 * g_c + 0.5 * b_c + 128.0
    cr_b = 0.5 * r_b - 0.4187 * g_b - 0.0813 * b_b + 128.0
    cb_b = -0.1687 * r_b - 0.3313 * g_b + 0.5 * b_b + 128.0
    dl = gc - gb
    ab_diff = (cr_c - cr_b).abs() + (cb_c - cb_b).abs()

    brighten = dl > 6.0
    darken = dl < -6.0
    max_c = torch.maximum(torch.maximum(c_blur[0:1], c_blur[1:2]), c_blur[2:3])
    overexposed = (max_c >= 248.0) & (dl > 12.0)

    # 6) 变暗保护 / 纯光照 / 分层强前景 / 弱前景（与 CPU 版规则一致）
    dark_strong = darken & (z_map_t >= z_thresh) & ((z_map_t >= 1.5 * z_thresh) | (log_grad_diff >= 0.45))
    is_illum_only = (
        (dl.abs() > 6.0)
        & (ab_diff < 12.0)
        & (zncc >= zncc_thresh)
        & (log_grad_diff < 0.35)
        & bg_textured
        & (~dark_strong)
    )
    bright_strong = (
        brighten
        & (z_map_t >= z_thresh)
        & (~overexposed)
        & ((zncc < zncc_thresh) | (log_grad_diff >= 0.35))
    )
    neutral_strong = (
        (~brighten)
        & (~darken)
        & (z_map_t >= z_thresh)
        & ((zncc < zncc_thresh) | (log_grad_diff >= 0.35) | (ab_diff >= 14.0))
    )
    strong_fg = (bright_strong | dark_strong | neutral_strong) & (~is_illum_only)
    weak_fg = (
        (z_map_t >= z_thresh * 0.8)
        & (zncc < zncc_thresh + 0.08)
        & (~is_illum_only)
        & (~strong_fg)
    )

    # 7) 软证据赋值（torch.where，避免布尔花式索引拷贝）
    delta = torch.full_like(z_map_t, -0.8)
    delta = torch.where(weak_fg, torch.full_like(delta, 0.15), delta)
    delta = torch.where(strong_fg, torch.ones_like(delta), delta)
    delta = torch.where(is_illum_only, torch.full_like(delta, -0.5), delta)

    if flicker_mask is not None:
        fm = flicker_mask if isinstance(flicker_mask, torch.Tensor) else torch.as_tensor(flicker_mask, device=device)
        if fm.ndim == 2:
            fm = fm.unsqueeze(0)
        delta = torch.where(fm > 0.5, torch.minimum(delta, torch.full_like(delta, -0.6)), delta)

    if isinstance(is_global_shift, torch.Tensor):
        shift_b = is_global_shift
        if shift_b.ndim == 0:
            shift_b = shift_b.view(1, 1, 1).expand_as(delta)
        delta = torch.where(shift_b, delta.clamp(max=0.0), delta)
    elif is_global_shift:
        delta = delta.clamp(max=0.0)

    delta = torch.where(detect_mask_t > 0.5, delta, torch.zeros_like(delta))
    return delta


# =====================================================================
# 模块 2/3：自适应快慢双背景 + 粗格子置信度 + 物理似然场（GPU）
# =====================================================================
@dataclass
class FieldState:
    aligned_t: torch.Tensor
    z_slow: torch.Tensor
    z_fast: torch.Tensor
    tile_conf_map: torch.Tensor
    w_obs_map: torch.Tensor
    is_static_fg: torch.Tensor
    is_moving_or_flicker: torch.Tensor
    is_back_to_slow: torch.Tensor
    c_g: torch.Tensor
    healing: torch.Tensor
    suspending: torch.Tensor
    static_tile_ratio: torch.Tensor
    mean_tile_conf: torch.Tensor
    bad_exp: torch.Tensor
    slow_mean: torch.Tensor


class AdaptiveDualBackground:
    """区域自适应快慢双背景 + 粗格子光质可靠度（全 GPU Tensor，CPU fallback 自动可用）。"""

    def __init__(self, init_bg, bayes_cfg=None, proc_fps: float = 3.0,
                 init_stable_frames: int = 3, device=None):
        if bayes_cfg is None:
            from ..config import BayesConfig
            bayes_cfg = BayesConfig()
        self.bayes = bayes_cfg
        self.proc_fps = max(float(proc_fps), 1e-6)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        if isinstance(init_bg, torch.Tensor):
            base = init_bg.to(device=self.device, dtype=torch.float32)
        else:
            base = torch.as_tensor(np.ascontiguousarray(init_bg), dtype=torch.float32, device=self.device)
        if base.ndim == 3 and base.shape[-1] == 3:
            base = base.permute(2, 0, 1).contiguous()
        base = base.contiguous()
        self.slow_mean = base.clone()
        self.fast_mean = base.clone()
        c, h, w = base.shape
        self.slow_var = torch.full((1, h, w), 25.0, dtype=torch.float32, device=self.device)
        self.fast_var = torch.full((1, h, w), 25.0, dtype=torch.float32, device=self.device)
        self.ready_mask = torch.zeros((1, h, w), dtype=torch.float32, device=self.device)
        self.instab_ema = torch.zeros((1, h, w), dtype=torch.float32, device=self.device)
        self.prev_luma = None
        self.init_stable_frames = max(1, int(init_stable_frames))

        self._init_sum = torch.zeros((c, h, w), dtype=torch.float32, device=self.device)
        self._init_sq_sum = torch.zeros((c, h, w), dtype=torch.float32, device=self.device)
        self._init_cnt = torch.zeros((1, h, w), dtype=torch.float32, device=self.device)

        self.heal_streak = torch.zeros((), dtype=torch.float32, device=self.device)
        self.healing = torch.zeros((), dtype=torch.bool, device=self.device)
        self.global_suspend_steps = torch.zeros((), dtype=torch.float32, device=self.device)
        self._prev_roi_meanY = None
        self._prev_roi_bad = None
        self._tile_px = max(1, int(getattr(bayes_cfg, "tile_px", 16)))
        self._h, self._w = h, w
        self.last_state = None

    @staticmethod
    def _luma(frame_t: torch.Tensor) -> torch.Tensor:
        return frame_t[0:1] * 0.114 + frame_t[1:2] * 0.587 + frame_t[2:3] * 0.299

    def _avg_tile(self, x: torch.Tensor, tile: int) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(0)
        return F.avg_pool2d(x.unsqueeze(0), kernel_size=tile, stride=tile)[0, 0]

    def _upsample_tile(self, cg: torch.Tensor, h: int, w: int) -> torch.Tensor:
        return F.interpolate(cg.view(1, 1, cg.shape[0], cg.shape[1]), size=(h, w), mode="nearest")[0]

    def analyze(self, frame_t: torch.Tensor, valid_t: torch.Tensor, z_thresh: float = 3.2) -> FieldState:
        """粗格子可靠性 + 冷启动建图 + 全局挂起 + 自愈 + 四象限划分（全程 GPU）。"""
        cfg = self.bayes
        if frame_t.ndim == 3 and frame_t.shape[-1] == 3:
            frame_t = frame_t.permute(2, 0, 1)
        frame_t = frame_t.to(self.device, dtype=torch.float32)
        valid_t = valid_t.to(self.device, dtype=torch.float32)
        if valid_t.ndim == 2:
            valid_t = valid_t.unsqueeze(0)
        h, w = frame_t.shape[1:]
        tile = self._tile_px

        Y = self._luma(frame_t)
        bad_exp = (Y >= float(cfg.overexp_luma)) | (Y <= float(cfg.underexp_luma))

        if self.prev_luma is None:
            luma_diff = torch.zeros_like(Y)
        else:
            luma_diff = (Y - self.prev_luma).abs()
            valid_f = (valid_t > 0.5).to(frame_t.dtype)
            new_inst = self.instab_ema * 0.8 + luma_diff * 0.2
            self.instab_ema.copy_(torch.where(valid_f > 0.5, new_inst, self.instab_ema))

        # 冷启动干净建图：未就绪像素在无车/光质正常/帧差<=8 的干净帧累计满 3 帧后锁定
        unready = self.ready_mask < 0.5
        if self.prev_luma is not None:
            quiet = (valid_t > 0.5) & unready & (~bad_exp) & (luma_diff <= 8.0)
            qf = quiet.to(frame_t.dtype)
            self._init_sum.add_(frame_t * qf)
            self._init_sq_sum.add_(frame_t * frame_t * qf)
            self._init_cnt.add_(qf)

            newly = quiet & (self._init_cnt >= float(self.init_stable_frames))
            cnt = self._init_cnt.clamp_min(1.0)
            mean = self._init_sum / cnt
            var = (self._init_sq_sum / cnt - mean * mean).amax(dim=0, keepdim=True).clamp(16.0, 900.0)
            nf = newly.to(frame_t.dtype)
            self.slow_mean.copy_(self.slow_mean * (1.0 - nf) + mean * nf)
            self.fast_mean.copy_(self.fast_mean * (1.0 - nf) + mean * nf)
            self.slow_var.copy_(self.slow_var * (1.0 - nf) + var * nf)
            self.fast_var.copy_(self.fast_var * (1.0 - nf) + var * nf)
            self.ready_mask.copy_(torch.where(newly, torch.ones_like(self.ready_mask), self.ready_mask))

        align_mask = valid_t * self.ready_mask
        aligned_t, _ = align_frame_photometry(frame_t, self.slow_mean, align_mask, stride=4)

        den_slow = torch.sqrt(self.slow_var + 30.25)
        den_fast = torch.sqrt(self.fast_var + 30.25)
        z_slow = ((aligned_t - self.slow_mean).abs() / den_slow).amax(dim=0, keepdim=True)
        z_fast = ((frame_t - self.fast_mean).abs() / den_fast).amax(dim=0, keepdim=True)

        badge_ratio = bad_exp.to(frame_t.dtype)
        bad_ratio = self._avg_tile(badge_ratio, tile)
        tile_instab = self._avg_tile(self.instab_ema, tile)
        unstable_ratio = self._avg_tile((z_fast > float(cfg.z_fast_stable)).to(frame_t.dtype), tile)
        instab_term = torch.exp(-((tile_instab / float(cfg.tile_instab_thresh)) ** 2))
        c_g = ((1.0 - 2.0 * bad_ratio) * instab_term * (1.0 - unstable_ratio)).clamp(0.0, 1.0)
        tile_conf_map = self._upsample_tile(c_g, h, w)

        vm = (valid_t > 0.5).to(frame_t.dtype)
        vcount = vm.sum().clamp_min(1.0)
        roi_meanY = (Y * vm).sum() / vcount
        roi_bad = (badge_ratio * vm).sum() / vcount
        if self._prev_roi_meanY is None:
            trigger = torch.zeros((), dtype=torch.bool, device=self.device)
        else:
            trigger = (((roi_meanY - self._prev_roi_meanY).abs() >= 15.0)
                       | ((roi_bad - self._prev_roi_bad) >= 0.20))
        suspend_len = float(round(1.0 * self.proc_fps))
        self.global_suspend_steps.copy_(torch.where(
            trigger,
            torch.clamp(self.global_suspend_steps, min=suspend_len),
            torch.clamp(self.global_suspend_steps - 1.0, min=0.0),
        ))
        suspending = self.global_suspend_steps > 0.5
        self._prev_roi_meanY = roi_meanY.detach()
        self._prev_roi_bad = roi_bad.detach()

        exp_ok = (~bad_exp).to(frame_t.dtype)
        w_obs = tile_conf_map * valid_t * self.ready_mask * exp_ok
        w_obs = torch.where(w_obs < 0.25, torch.zeros_like(w_obs), w_obs)
        w_obs = torch.where(suspending, torch.zeros_like(w_obs), w_obs)

        # 大面积静态偏移自愈检查：无车有效区整体亮度/色彩相对慢背景持续偏离且快背景已稳定
        obs_valid = (valid_t > 0.5) & (self.ready_mask > 0.5) & (~bad_exp)
        Y_slow = self._luma(self.slow_mean)
        heal_fg = obs_valid & ((Y - Y_slow).abs() >= 15.0) & (z_fast <= float(cfg.z_fast_stable))
        tile_fg_ratio = self._avg_tile(heal_fg.to(frame_t.dtype), tile)
        tile_obs = self._avg_tile(obs_valid.to(frame_t.dtype), tile)
        tile_valid = tile_obs > 0.5
        high_static = (tile_fg_ratio > 0.4) & tile_valid
        tile_valid_f = tile_valid.to(frame_t.dtype)
        static_tile_ratio = high_static.to(frame_t.dtype).sum() / tile_valid_f.sum().clamp_min(1.0)

        heal_cond = static_tile_ratio >= float(cfg.global_heal_ratio)
        self.heal_streak.copy_(torch.where(
            heal_cond, (self.heal_streak + 1.0).clamp(max=10.0), torch.zeros_like(self.heal_streak)
        ))
        activate = (self.heal_streak >= 2.0) & heal_cond
        stay = static_tile_ratio >= 0.10
        self.healing.copy_(torch.where(self.healing, stay, activate))
        healing = self.healing

        w_obs = torch.where(healing, torch.zeros_like(w_obs), w_obs)
        hf = healing.to(frame_t.dtype)
        alpha_heal = float(cfg.alpha_heal)
        self.slow_mean.add_((self.fast_mean - self.slow_mean) * (alpha_heal * hf))
        self.slow_var.mul_(1.0 - alpha_heal * hf).add_(self.fast_var * (alpha_heal * hf)).clamp_(9.0, 2500.0)

        active = w_obs > 0.0
        is_static_fg = active & (z_slow >= z_thresh) & (z_fast <= float(cfg.z_fast_stable))
        is_moving = active & (z_fast > float(cfg.z_fast_stable))
        is_back = active & (z_slow < z_thresh * 0.75)

        mean_tile_conf = (c_g * tile_valid_f).sum() / tile_valid_f.sum().clamp_min(1.0)

        if self.prev_luma is None:
            self.prev_luma = Y.clone()
        else:
            self.prev_luma.copy_(Y)

        state = FieldState(
            aligned_t=aligned_t,
            z_slow=z_slow,
            z_fast=z_fast,
            tile_conf_map=tile_conf_map,
            w_obs_map=w_obs,
            is_static_fg=is_static_fg,
            is_moving_or_flicker=is_moving,
            is_back_to_slow=is_back,
            c_g=c_g,
            healing=healing,
            suspending=suspending,
            static_tile_ratio=static_tile_ratio,
            mean_tile_conf=mean_tile_conf,
            bad_exp=bad_exp,
            slow_mean=self.slow_mean,
        )
        self.last_state = state
        return state

    def update(self, frame_t: torch.Tensor, state: FieldState, valid_t: torch.Tensor,
               update_mask_t: torch.Tensor, absorb_mask_t: torch.Tensor | None = None):
        """快背景全无车区更新；慢背景在 update_mask 上按逐格置信度自适应学习率更新。"""
        cfg = self.bayes
        if frame_t.ndim == 3 and frame_t.shape[-1] == 3:
            frame_t = frame_t.permute(2, 0, 1)
        frame_t = frame_t.to(self.device, dtype=torch.float32)
        vm = (valid_t > 0.5).to(frame_t.dtype)
        af = float(cfg.alpha_fast)

        diff_f = frame_t - self.fast_mean
        self.fast_mean.add_(diff_f * (af * vm))
        sq_f = (diff_f * diff_f).amax(dim=0, keepdim=True)
        self.fast_var.mul_(1.0 - af * vm).add_(af * vm * sq_f).clamp_(9.0, 2500.0)

        not_heal = (~self.healing).to(frame_t.dtype)
        m = (update_mask_t > 0.5).to(frame_t.dtype) * self.ready_mask * not_heal
        if absorb_mask_t is None:
            absorb = torch.zeros_like(m)
        else:
            absorb = (absorb_mask_t > 0.5).to(frame_t.dtype)
        amin = float(cfg.alpha_slow_min)
        amax = float(cfg.alpha_slow_max)
        tile_conf = state.tile_conf_map
        close = (state.z_slow < 2.2).to(frame_t.dtype)
        alpha_close = amin + (amax - amin) * tile_conf * tile_conf
        protect = (state.is_static_fg & (absorb < 0.5)).to(frame_t.dtype)
        alpha_dev = amin * (1.0 - protect)
        alpha_map = close * alpha_close + (1.0 - close) * alpha_dev
        alpha = alpha_map * m

        diff_s = frame_t - self.slow_mean
        self.slow_mean.add_(diff_s * alpha)
        sq_s = (diff_s * diff_s).amax(dim=0, keepdim=True)
        av = (alpha * 3.0).clamp(max=0.05)
        self.slow_var.mul_(1.0 - av).add_(av * sq_s).clamp_(9.0, 2500.0)

    def primary_mean(self) -> torch.Tensor:
        return self.slow_mean

    def mean_crop_u8(self, x1: int, y1: int, x2: int, y2: int) -> torch.Tensor:
        sub = self.slow_mean[:, y1:y2, x1:x2]
        return torch.clamp(sub, 0.0, 255.0).to(torch.uint8)

    def mean_u8(self) -> torch.Tensor:
        return torch.clamp(self.slow_mean, 0.0, 255.0).to(torch.uint8)


def compute_physical_llr(
    frame_t: torch.Tensor,
    state: FieldState,
    zncc_thresh: float = 0.72,
    chroma_flat_max: float = 12.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU 物理与 YCrCb 似然图：返回 (llr_map, weighted_llr)，均 [1,H,W] float32。"""
    if frame_t.ndim == 3 and frame_t.shape[-1] == 3:
        frame_t = frame_t.permute(2, 0, 1)
    frame_t = frame_t.to(torch.float32)
    slow_t = state.slow_mean.to(device=frame_t.device, dtype=torch.float32)
    device = frame_t.device
    gauss_k, sobel_x, sobel_y = _get_kernels(device)

    c_blur = F.conv2d(frame_t.unsqueeze(0), gauss_k, padding=1, groups=3)[0]
    b_blur = F.conv2d(slow_t.unsqueeze(0), gauss_k, padding=1, groups=3)[0]
    gc = c_blur[0:1] * 0.114 + c_blur[1:2] * 0.587 + c_blur[2:3] * 0.299
    gb = b_blur[0:1] * 0.114 + b_blur[1:2] * 0.587 + b_blur[2:3] * 0.299

    log_c = torch.log(gc + 4.0).unsqueeze(0)
    log_b = torch.log(gb + 4.0).unsqueeze(0)
    gxc = F.conv2d(log_c, sobel_x, padding=1)[0]
    gyc = F.conv2d(log_c, sobel_y, padding=1)[0]
    gxb = F.conv2d(log_b, sobel_x, padding=1)[0]
    gyb = F.conv2d(log_b, sobel_y, padding=1)[0]
    log_grad_diff = torch.sqrt((gxc - gxb) ** 2 + (gyc - gyb) ** 2)

    def _box7(x):
        x4 = F.pad(x.unsqueeze(0), (3, 3, 3, 3), mode="replicate")
        return F.avg_pool2d(x4, kernel_size=7, stride=1)[0]

    mu_c = _box7(gc)
    mu_b = _box7(gb)
    dc = gc - mu_c
    db = gb - mu_b
    var_c = _box7(dc * dc)
    var_b = _box7(db * db)
    cov = _box7(dc * db)
    flat = (var_c < 4.0) & (var_b < 4.0)
    zncc = cov / (torch.sqrt(var_c * var_b) + 1e-4)
    zncc = torch.where(flat, torch.ones_like(zncc), zncc).clamp_(-1.0, 1.0)

    r_c, g_c, b_c = c_blur[2:3], c_blur[1:2], c_blur[0:1]
    r_b, g_b, b_b = b_blur[2:3], b_blur[1:2], b_blur[0:1]
    cr_c = 0.5 * r_c - 0.4187 * g_c - 0.0813 * b_c + 128.0
    cb_c = -0.1687 * r_c - 0.3313 * g_c + 0.5 * b_c + 128.0
    cr_b = 0.5 * r_b - 0.4187 * g_b - 0.0813 * b_b + 128.0
    cb_b = -0.1687 * r_b - 0.3313 * g_b + 0.5 * b_b + 128.0
    dl = gc - gb
    ab_diff = (cr_c - cr_b).abs() + (cb_c - cb_b).abs()

    brighten = dl > 6.0
    pure_light = brighten & (zncc >= zncc_thresh) & (ab_diff < chroma_flat_max)
    struct_broken = (zncc < zncc_thresh) | (log_grad_diff >= 0.35)
    chroma_shift = ab_diff >= 14.0

    is_static = state.is_static_fg.to(device)
    is_moving = state.is_moving_or_flicker.to(device)
    is_back = state.is_back_to_slow.to(device)
    active = state.w_obs_map.to(device) > 0.0

    llr = torch.zeros_like(state.z_slow.to(device))
    llr = torch.where(is_back, torch.full_like(llr, -1.20), llr)
    pos_hi = is_static & (struct_broken | chroma_shift)
    pos_lo = is_static & (~(struct_broken | chroma_shift))
    llr = torch.where(pos_lo, torch.full_like(llr, 0.10), llr)
    llr = torch.where(pos_hi, torch.full_like(llr, 0.22), llr)
    llr = torch.where(pure_light, torch.full_like(llr, -0.35), llr)
    llr = torch.where(is_moving, torch.zeros_like(llr), llr)
    llr = torch.where(active, llr, torch.zeros_like(llr))

    weighted = state.w_obs_map.to(device, dtype=llr.dtype) * llr
    return llr, weighted


# =====================================================================
# 工具 4：空间网格 Log-Odds 证据累积（L 常驻 GPU，仅提取时一次 D2H）
# =====================================================================
@dataclass
class GridTrack:
    id: int
    bbox: list
    status: str = "Candidate"   # Candidate / Confirmed / Rejected
    peak_L: float = 0.0
    level: int = 0
    prob: float = 0.0
    lane: str = "B"
    tile_conf: float = 1.0
    mean_llr: float = 0.0
    last_verify_step: int = 0
    alarm_ready: bool = False
    alarm_count: int = 0
    verify_hits: int = 0
    reject_hits: int = 0
    score: float = 0.0


class LogOddsEvidenceGrid:
    """在固定细网格上累积静止障碍物存在证据（网格在 ROI 裁剪坐标系内，L 常驻 GPU）：
    - update_grid 全程 GPU：F.interpolate(area) 下采样 + 原地累加/裁剪；
    - extract_and_verify 开头只做一次小网格 GPU->CPU 同步，CPU 连通域分析；
    - 输出的轨迹 bbox 通过 origin 偏移还原为原图全幅坐标。
    """

    def __init__(self, height: int, width: int, cell_px: int = 4,
                 confirm_L: float = 2.5, alarm_L: float = 22.0, device=None,
                 max_L: float | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.h = int(height)
        self.w = int(width)
        self.cell_px = max(2, int(cell_px))
        self.gh = max(1, self.h // self.cell_px)
        self.gw = max(1, self.w // self.cell_px)

        self.confirm_L = float(confirm_L)
        self.alarm_L = float(alarm_L)
        self.max_L = float(max_L) if max_L is not None else float(alarm_L) * 1.25
        self.last_tile_conf = None  # [1, H, W] GPU 粗格子置信度图（供候选框均值查询）
        self.last_llr = None        # [1, H, W] GPU 瞬时似然图

        self.L = torch.zeros((self.gh, self.gw), dtype=torch.float32, device=self.device)
        self.tracks: list[GridTrack] = []
        self._next_id = 1
        self._step = 0

    def update_grid(self, delta_map, detect_mask, guard_mask,
                    tile_conf_map=None, llr_map=None, llr_scale: float = 1.0):
        """GPU 原地更新贝叶斯细网格：正/负证据分离 avg_pool2d 聚合，负证据半权温和衰减。"""
        self._step += 1

        def _as4(x):
            t = x if isinstance(x, torch.Tensor) else torch.as_tensor(x, device=self.device)
            t = t.to(self.device, dtype=torch.float32)
            if t.ndim == 2:
                t = t.unsqueeze(0).unsqueeze(0)
            elif t.ndim == 3:
                t = t.unsqueeze(0)
            return t

        if tile_conf_map is not None:
            tc = tile_conf_map if isinstance(tile_conf_map, torch.Tensor) else torch.as_tensor(tile_conf_map, device=self.device)
            tc = tc.to(self.device, dtype=torch.float32)
            if tc.ndim == 2:
                tc = tc.unsqueeze(0)
            self.last_tile_conf = tc
        if llr_map is not None:
            lm = llr_map if isinstance(llr_map, torch.Tensor) else torch.as_tensor(llr_map, device=self.device)
            lm = lm.to(self.device, dtype=torch.float32)
            if lm.ndim == 2:
                lm = lm.unsqueeze(0)
            self.last_llr = lm

        d4 = _as4(delta_map)
        v4 = _as4(detect_mask)
        g4 = _as4(guard_mask)
        d2 = d4[0, 0]
        cell = self.cell_px
        pos = d2.clamp_min(0.0)
        neg = (-d2).clamp_min(0.0)
        pos_g = F.avg_pool2d(pos.unsqueeze(0).unsqueeze(0), kernel_size=cell, stride=cell)[0, 0]
        neg_g = F.avg_pool2d(neg.unsqueeze(0).unsqueeze(0), kernel_size=cell, stride=cell)[0, 0]
        valid_g = F.interpolate(v4, size=(self.gh, self.gw), mode="nearest")[0, 0] > 0.5
        guard_g = F.interpolate(g4, size=(self.gh, self.gw), mode="nearest")[0, 0] > 0.5
        active = (valid_g & (~guard_g)).to(pos_g.dtype)
        # 混合有正证据的格子：负证据最多抵消正证据，避免 -1.2 吞噬边缘小目标；
        # 纯背景回归格（pos=0）：全量负证据快速清空，使异物移走后区域迅速消失。
        neg_eff = torch.where(pos_g > 0.0, torch.minimum(neg_g, pos_g), neg_g)
        delta_g = (pos_g - neg_eff) * active * float(llr_scale)
        self.L.add_(delta_g).clamp_(0.0, self.max_L)

    def extract_and_verify(
        self,
        perspective: PerspectiveScaleField,
        base_min_area: float,
        curr_frame: np.ndarray,
        bg_u8=None,
        verifier=None,
        recheck_steps: int = 6,
        max_verify_per_frame: int = 6,
        confirm_verify_hits: int = 1,
        reject_confirm_hits: int = 2,
        origin=(0, 0),
        frame_shape=None,
        bg_patch_fn=None,
        guard_mask=None,
        noise_filter=None,
        bg_crop_fn=None,
        now_ts=None,
    ) -> list[GridTrack]:
        """从蓄满证据的网格中提取稳定连通区，关联持久化 ID，并按需批量调用 DINOv3。
        origin=(rx1, ry1)：网格/ROI 裁剪坐标系 -> 原图全幅坐标的偏移。
        bg_patch_fn(rect_full) -> (bg_patch_u8, patch_origin_full)：仅 to_verify 非空时按需切片背景。
        noise_filter: SpatialNoiseFilter（enabled 时先做候选框级持久化 ID 映射与噪点过滤）。
        guard_mask: 全幅动态目标掩码（供 noise_filter 遮挡保护），bg_crop_fn(bbox_full) 供 YCrCb 特征切片。
        now_ts: 逻辑时间（秒，step/proc_fps），缺省时退回推理步数。
        """
        confirm_verify_hits = max(1, int(confirm_verify_hits))
        reject_confirm_hits = max(1, int(reject_confirm_hits))
        ox, oy = int(origin[0]), int(origin[1])

        # 唯一一次全网格 GPU->CPU 同步（网格很小）
        bin_cpu = (self.L >= self.confirm_L).to(torch.uint8).cpu().numpy()
        L_cpu = self.L.cpu().numpy()

        bin_g = cv2.morphologyEx(bin_cpu, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
        num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_g, connectivity=8)
        cell_area_px = float(self.cell_px * self.cell_px)
        regions = []
        for lbl in range(1, num_lbl):
            gx = int(stats[lbl, cv2.CC_STAT_LEFT])
            gy = int(stats[lbl, cv2.CC_STAT_TOP])
            gw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            gh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area_px = float(stats[lbl, cv2.CC_STAT_AREA]) * cell_area_px
            cy_local = float(centroids[lbl][1]) * self.cell_px

            if area_px < perspective.min_area_at(cy_local + oy, base_min_area):
                continue

            x1 = gx * self.cell_px + ox
            y1 = gy * self.cell_px + oy
            x2 = min(ox + self.w, (gx + gw) * self.cell_px + ox)
            y2 = min(oy + self.h, (gy + gh) * self.cell_px + oy)
            peak_L = float(L_cpu[labels == lbl].max())
            regions.append(([x1, y1, x2, y2], peak_L))

        # 候选框区域平均粗格子置信度与区域平均瞬时似然（仅候选框小切片 GPU 求均值）
        if regions and self.last_tile_conf is not None and self.last_llr is not None:
            tc_vals, ll_vals = [], []
            for box, _ in regions:
                lx1 = max(0, box[0] - ox)
                ly1 = max(0, box[1] - oy)
                lx2 = min(self.w, box[2] - ox)
                ly2 = min(self.h, box[3] - oy)
                if lx2 > lx1 and ly2 > ly1:
                    tc_vals.append(self.last_tile_conf[:, ly1:ly2, lx1:lx2].mean())
                    ll_vals.append(self.last_llr[:, ly1:ly2, lx1:lx2].mean())
                else:
                    tc_vals.append(self.last_tile_conf.new_zeros(()))
                    ll_vals.append(self.last_llr.new_zeros(()))
            vals = torch.stack([torch.stack(tc_vals), torch.stack(ll_vals)], dim=0).cpu().tolist()
            regions = [
                (box, peak, float(vals[0][i]), float(vals[1][i]))
                for i, (box, peak) in enumerate(regions)
            ]
        else:
            regions = [(box, peak, 1.0, 0.0) for box, peak in regions]

        noise_enabled = noise_filter is not None and bool(getattr(noise_filter, "enabled", False))
        to_verify: list[GridTrack] = []
        new_tracks: list[GridTrack] = []

        if noise_enabled:
            # 对象级贝叶斯分级 + 空间持久化轨迹池
            eff_now = float(now_ts) if now_ts is not None else float(self._step)
            noise_filter.dino_enabled = verifier is not None
            active_tracks = noise_filter.assign_and_filter(
                regions,
                guard_mask=guard_mask,
                now_ts=eff_now,
                perspective=perspective,
                curr_frame=curr_frame,
                bg_crop_fn=bg_crop_fn,
                origin=(ox, oy),
            )
            new_tracks = list(active_tracks)
            if verifier is not None and hasattr(noise_filter, "select_to_verify"):
                to_verify = noise_filter.select_to_verify(eff_now)
                if max_verify_per_frame and len(to_verify) > int(max_verify_per_frame):
                    to_verify = to_verify[:int(max_verify_per_frame)]
        else:
            # 原有匹配分支（noise_filter 未启用时行为保持兼容）
            matched_old = set()
            for reg in regions:
                box, peak_L = reg[0], reg[1]
                best_t, best_score = None, 0.0
                for idx, old in enumerate(self.tracks):
                    if idx in matched_old:
                        continue
                    s = self._spatial_overlap(old.bbox, box)
                    if s > best_score:
                        best_score, best_t = s, (idx, old)

                if best_t is not None and best_score > 0.0:
                    idx, tr = best_t
                    matched_old.add(idx)
                    tr.bbox = box
                    tr.peak_L = peak_L
                else:
                    tr = GridTrack(id=self._next_id, bbox=box, peak_L=peak_L)
                    self._next_id += 1

                if verifier is None:
                    tr.status = "Confirmed"
                else:
                    interval = recheck_steps * 3 if tr.status == "Confirmed" else recheck_steps
                    if tr.last_verify_step == 0 or (self._step - tr.last_verify_step >= interval):
                        to_verify.append(tr)

                new_tracks.append(tr)

        # 批量调用 DINOv3（仅此时才从 GPU 背景切片拷出候选框外扩区域）
        if to_verify and verifier is not None:
            to_verify.sort(key=lambda t: (t.last_verify_step > 0, -t.peak_L))
            batch = to_verify[:max_verify_per_frame]

            bg_img = bg_u8
            bg_origin = (0, 0)
            if bg_patch_fn is not None:
                rects = []
                for tr in batch:
                    if frame_shape is not None and hasattr(verifier, "expanded_rect"):
                        rects.append(verifier.expanded_rect(tr.bbox, frame_shape, perspective))
                    else:
                        bw = max(1, tr.bbox[2] - tr.bbox[0])
                        bh = max(1, tr.bbox[3] - tr.bbox[1])
                        pad = perspective.crop_pad_at(0.5 * (tr.bbox[1] + tr.bbox[3]), bw, bh, 0.75)
                        rects.append((
                            max(0, tr.bbox[0] - pad), max(0, tr.bbox[1] - pad),
                            tr.bbox[2] + pad, tr.bbox[3] + pad,
                        ))
                if rects:
                    ux1 = min(r[0] for r in rects)
                    uy1 = min(r[1] for r in rects)
                    ux2 = max(r[2] for r in rects)
                    uy2 = max(r[3] for r in rects)
                    bg_img, bg_origin = bg_patch_fn((int(ux1), int(uy1), int(ux2), int(uy2)))
            if bg_img is None:
                bg_img = curr_frame

            if hasattr(verifier, "verify_batch"):
                raw = verifier.verify_batch(
                    curr_frame, bg_img, [t.bbox for t in batch],
                    perspective=perspective, bg_offset=bg_origin,
                )
            else:
                raw = [
                    verifier.is_real_obstacle(
                        curr_frame, bg_img, t.bbox,
                        perspective=perspective, bg_offset=bg_origin,
                    )
                    for t in batch
                ]
            parsed = []
            for item in raw:
                if isinstance(item, tuple):
                    ok = bool(item[0])
                    sc = float(item[1]) if len(item) > 1 else 0.0
                else:
                    ok, sc = bool(item), 0.0
                parsed.append((ok, sc))
            for tr, (ok, sc) in zip(batch, parsed):
                if noise_enabled:
                    tr.last_verify_step = self._step
                    tr.score = float(sc)
                    forced_reject = noise_filter.inject_dino_result(tr.id, ok, sc, eff_now)
                    if forced_reject:
                        lx1 = max(0, (tr.bbox[0] - ox) // self.cell_px)
                        ly1 = max(0, (tr.bbox[1] - oy) // self.cell_px)
                        lx2 = min(self.gw, max(lx1 + 1, (tr.bbox[2] - ox) // self.cell_px))
                        ly2 = min(self.gh, max(ly1 + 1, (tr.bbox[3] - oy) // self.cell_px))
                        self.L[ly1:ly2, lx1:lx2].clamp_(max=self.confirm_L * 0.25)
                    continue

                tr.last_verify_step = self._step
                tr.score = float(sc)
                if ok:
                    tr.verify_hits += 1
                    tr.reject_hits = 0
                    if tr.verify_hits >= confirm_verify_hits:
                        tr.status = "Confirmed"
                    else:
                        tr.status = "Candidate"
                else:
                    tr.verify_hits = 0
                    tr.reject_hits += 1
                    if tr.reject_hits >= reject_confirm_hits:
                        # 连续 2 次拒识才置 Rejected：直接修改 GPU 上对应切片压低证据
                        tr.status = "Rejected"
                        lx1 = max(0, (tr.bbox[0] - ox) // self.cell_px)
                        ly1 = max(0, (tr.bbox[1] - oy) // self.cell_px)
                        lx2 = min(self.gw, max(lx1 + 1, (tr.bbox[2] - ox) // self.cell_px))
                        ly2 = min(self.gh, max(ly1 + 1, (tr.bbox[3] - oy) // self.cell_px))
                        self.L[ly1:ly2, lx1:lx2].clamp_(max=self.confirm_L * 0.25)
                    else:
                        # 单次拒识不降格：保留轨迹待复查，区域继续冻结不吸收
                        tr.status = "Candidate"

        if not noise_enabled:
            for tr in new_tracks:
                tr.alarm_ready = (tr.status == "Confirmed") and (tr.peak_L >= self.alarm_L)

        self.tracks = new_tracks
        return self.tracks

    @staticmethod
    def _spatial_overlap(a, b) -> float:
        xA, yA = max(a[0], b[0]), max(a[1], b[1])
        xB, yB = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, xB - xA) * max(0.0, yB - yA)
        if inter > 0:
            area_min = max(1.0, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))
            return 1.0 + inter / area_min
        ax, ay = 0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3])
        bx, by = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
        dist = float(np.hypot(ax - bx, ay - by))
        return max(0.0, 1.0 - dist / 24.0) if dist <= 24.0 else 0.0

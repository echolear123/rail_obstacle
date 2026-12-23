"""四个核心数学工具（纯 OpenCV + NumPy 向量化）：
1. PerspectiveScaleField      : 透视几何尺度场（面积与裁剪视野随 y 轴自适应）
2. HeteroscedasticBackground  : 像素级异方差背景模型（均值 + 方差 + 二阶安静期延迟建图）
3. compute_physical_evidence  : 成像物理分解（对数空间光照不变梯度 + 色度 + 软证据增量图）
4. LogOddsEvidenceGrid        : 空间网格 Log-Odds 证据累积（替代框级 MOT 跟踪）
"""

from dataclasses import dataclass
import cv2
import numpy as np

# 预计算 256 级对数查表（加 4.0 防暗部噪声放大），将对数变换压到微秒级
_LOG_LUT = np.log(np.arange(256, dtype=np.float32) + 4.0)


def median_background(frames):
    """多帧中值初始化干净底图（float32）"""
    assert len(frames) > 0, "初始化背景失败：没有可用帧"
    return np.median(frames, axis=0).astype(np.float32)


# =====================================================================
# 工具 1：透视几何尺度场
# =====================================================================
class PerspectiveScaleField:
    """基于 ROI 上下边界拟合线性透视缩放 s(y) = a * y + b。
    远端（图像上方）尺度小，近端（图像下方）尺度大。
    """

    def __init__(self, roi_polygon: np.ndarray, far_scale: float = 0.55, near_scale: float = 1.45):
        pts = np.asarray(roi_polygon, dtype=np.float32)
        self.y_top = float(pts[:, 1].min())
        self.y_bot = float(pts[:, 1].max())
        self.far_scale = float(far_scale)
        self.near_scale = float(near_scale)
        self._span = max(1.0, self.y_bot - self.y_top)

    def scale_at(self, y: float) -> float:
        t = float(np.clip((y - self.y_top) / self._span, 0.0, 1.0))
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
# 工具 2：像素级异方差背景模型（均值 + 方差 + 延迟初始化）
# =====================================================================
class HeteroscedasticBackground:
    """每个像素独立维护 (mean, var) 分布：
    - 黄线/铁轨/字幕边缘因 1px 微抖自然长出大方差，马氏距离自动降权，不再满屏炸框；
    - 平坦水泥/红砖路面方差极小，低对比度小石子依然高信噪比浮现；
    - 仅在无车且二阶帧差安静的像素上完成延迟建图，彻底解决车流密集时底图被污染。
    """

    def __init__(self, init_bg: np.ndarray, init_stable_frames: int = 3, stable_diff_thresh: float = 10.0):
        self.mean = init_bg.astype(np.float32).copy()
        h, w = self.mean.shape[:2]
        self.var = np.full((h, w, 3), 25.0, dtype=np.float32)  # 初始标准差 5.0

        self.init_stable_frames = max(1, int(init_stable_frames))
        self.stable_diff_thresh = float(stable_diff_thresh)
        self.ready_mask = np.zeros((h, w), dtype=np.uint8)
        self._init_sum = np.zeros_like(self.mean)
        self._init_sq_sum = np.zeros_like(self.mean)
        self._init_cnt = np.zeros((h, w), dtype=np.uint16)

    def feed_init(self, frame_f32: np.ndarray, prev_frame_f32: np.ndarray | None, valid_mask: np.ndarray):
        """用无车且相邻帧稳定的像素逐像素补齐初始均值与方差"""
        if prev_frame_f32 is None or np.all(self.ready_mask > 0):
            return
        frame_diff = np.max(np.abs(frame_f32 - prev_frame_f32), axis=2)
        quiet = (valid_mask > 0) & (self.ready_mask == 0) & (frame_diff <= self.stable_diff_thresh)
        if not np.any(quiet):
            return

        self._init_sum[quiet] += frame_f32[quiet]
        self._init_sq_sum[quiet] += frame_f32[quiet] ** 2
        self._init_cnt[quiet] += 1

        newly_ready = quiet & (self._init_cnt >= self.init_stable_frames)
        if np.any(newly_ready):
            cnt = self._init_cnt[newly_ready].astype(np.float32)[:, None]
            mu = self._init_sum[newly_ready] / cnt
            var = self._init_sq_sum[newly_ready] / cnt - mu * mu
            self.mean[newly_ready] = mu
            self.var[newly_ready] = np.clip(var, 16.0, 900.0)
            self.ready_mask[newly_ready] = 255

    def mahalanobis_map(self, frame_f32: np.ndarray, min_std: float = 5.5) -> np.ndarray:
        """返回逐像素三通道最大标准化偏离度 Z(x, y)"""
        denom = np.sqrt(self.var + (min_std * min_std))
        return np.max(np.abs(frame_f32 - self.mean) / denom, axis=2)

    def update(self, frame_f32: np.ndarray, update_mask: np.ndarray, alpha: float = 0.003):
        """仅在已就绪且允许更新的像素上同步更新均值与方差"""
        mask = (update_mask > 0) & (self.ready_mask > 0)
        if not np.any(mask):
            return
        diff = frame_f32[mask] - self.mean[mask]
        self.mean[mask] += alpha * diff
        # 方差用略快于均值的速率适应微抖/夜间噪点，并截断防发散
        alpha_v = min(0.05, alpha * 3.0)
        self.var[mask] = np.clip((1.0 - alpha_v) * self.var[mask] + alpha_v * (diff * diff), 9.0, 2500.0)

    def mean_u8(self) -> np.ndarray:
        return np.clip(self.mean, 0, 255).astype(np.uint8)


# =====================================================================
# 工具 3：成像物理分解（对数光照不变梯度 + 色度 + 软证据增量图）
# =====================================================================
def compute_physical_evidence(
    curr_bgr: np.ndarray,
    bg_u8: np.ndarray,
    z_map: np.ndarray,
    detect_mask: np.ndarray,
    z_thresh: float = 3.2,
) -> np.ndarray:
    """将单帧观测转化为连续证据增量图 delta_map (float32)，范围 [-1.5, +1.0]：
    - 物理原理：均匀阴影满足 I = k*B -> ln(I) = ln(B) + ln(k) -> 对数梯度差严格为 0；
      小深色石子虽变暗，但其边界处对数梯度差极大，不会被阴影逻辑误杀。
    - 软打分取代硬截断：强异常 +1.0，模糊弱异常 +0.15，均匀阴影 -0.3，正常背景 -1.5。
    """
    h, w = detect_mask.shape[:2]
    delta_full = np.zeros((h, w), dtype=np.float32)
    ys, xs = np.nonzero(detect_mask)
    if ys.size == 0:
        return delta_full

    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1

    sub_c = cv2.GaussianBlur(curr_bgr[y1:y2, x1:x2], (3, 3), 0)
    sub_b = cv2.GaussianBlur(bg_u8[y1:y2, x1:x2], (3, 3), 0)
    sub_z = z_map[y1:y2, x1:x2]
    sub_m = detect_mask[y1:y2, x1:x2] > 0

    # 1) 对数空间梯度向量差：对乘性光照衰减严格不变
    log_c = _LOG_LUT[cv2.cvtColor(sub_c, cv2.COLOR_BGR2GRAY)]
    log_b = _LOG_LUT[cv2.cvtColor(sub_b, cv2.COLOR_BGR2GRAY)]
    gxc = cv2.Sobel(log_c, cv2.CV_32F, 1, 0, ksize=3)
    gyc = cv2.Sobel(log_c, cv2.CV_32F, 0, 1, ksize=3)
    gxb = cv2.Sobel(log_b, cv2.CV_32F, 1, 0, ksize=3)
    gyb = cv2.Sobel(log_b, cv2.CV_32F, 0, 1, ksize=3)
    log_grad_diff = np.hypot(gxc - gxb, gyc - gyb)

    # 2) Lab 色度差与明暗方向
    lab_c = cv2.cvtColor(sub_c, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_b = cv2.cvtColor(sub_b, cv2.COLOR_BGR2LAB).astype(np.float32)
    dl = lab_c[:, :, 0] - lab_b[:, :, 0]
    ab_diff = np.abs(lab_c[:, :, 1] - lab_b[:, :, 1]) + np.abs(lab_c[:, :, 2] - lab_b[:, :, 2])

    # 3) 物理均匀阴影判定：变暗 且 色度几乎不变 且 对数梯度几乎不变（不伤深色小石子）
    is_uniform_shadow = (dl < -6.0) & (ab_diff < 10.0) & (log_grad_diff < 0.35)

    # 4) 软证据赋值（无一票否决）
    strong_fg = (sub_z >= z_thresh) & (
        (log_grad_diff >= 0.28) | (ab_diff >= 10.0) | (sub_z >= z_thresh * 1.6)
    )
    weak_fg = (sub_z >= z_thresh * 0.65) | (log_grad_diff >= 0.45)

    delta_sub = np.full(sub_z.shape, -1.5, dtype=np.float32)  # 默认回归背景，快速衰减瞬态噪点
    delta_sub[weak_fg] = 0.15                                 # 模糊弱变化：缓慢观望
    delta_sub[strong_fg] = 1.0                                # 明确结构/色度/统计异常：累加证据
    delta_sub[is_uniform_shadow] = -0.3                       # 均匀阴影：温和衰减不累积
    delta_sub[~sub_m] = 0.0

    delta_full[y1:y2, x1:x2] = delta_sub
    return delta_full


# =====================================================================
# 工具 4：空间网格 Log-Odds 证据累积（替代框级 MOT 跟踪）
# =====================================================================
@dataclass
class GridTrack:
    id: int
    bbox: list
    status: str = "Candidate"   # Candidate / Confirmed / Rejected
    peak_L: float = 0.0
    last_verify_step: int = 0
    alarm_ready: bool = False
    alarm_count: int = 0


class LogOddsEvidenceGrid:
    """在固定细网格上累积静止障碍物存在证据：
    - 彻底消灭框分裂/合并导致的掉 ID 与滑窗归零；
    - 车辆经过时直接冻结网格值（delta=0），车走后无缝继续累积；
    - 仅当局部网格证据攒满 confirm_L 时才提取连通区域并分配正式 ID、送入 DINOv3。
    """

    def __init__(self, height: int, width: int, cell_px: int = 4,
                 confirm_L: float = 2.5, alarm_L: float = 22.0):
        self.h = int(height)
        self.w = int(width)
        self.cell_px = max(2, int(cell_px))
        self.gh = max(1, self.h // self.cell_px)
        self.gw = max(1, self.w // self.cell_px)

        self.confirm_L = float(confirm_L)
        self.alarm_L = float(alarm_L)
        self.max_L = float(alarm_L) * 1.25

        self.L = np.zeros((self.gh, self.gw), dtype=np.float32)
        self.tracks: list[GridTrack] = []
        self._next_id = 1
        self._step = 0

    def update_grid(self, delta_map: np.ndarray, detect_mask: np.ndarray, guard_mask: np.ndarray):
        """按网格更新证据：车辆遮挡区冻结，有效路面区累加/衰减"""
        self._step += 1
        d_grid = cv2.resize(delta_map, (self.gw, self.gh), interpolation=cv2.INTER_AREA)
        valid_g = cv2.resize(detect_mask, (self.gw, self.gh), interpolation=cv2.INTER_NEAREST) > 0
        guard_g = cv2.resize(guard_mask, (self.gw, self.gh), interpolation=cv2.INTER_NEAREST) > 0

        active = valid_g & (~guard_g)
        self.L[active] = np.clip(self.L[active] + d_grid[active], 0.0, self.max_L)

    def extract_and_verify(
        self,
        perspective: PerspectiveScaleField,
        base_min_area: float,
        curr_frame: np.ndarray,
        bg_u8: np.ndarray,
        verifier=None,
        recheck_steps: int = 6,
        max_verify_per_frame: int = 6,
    ) -> list[GridTrack]:
        """从蓄满证据的网格中提取稳定连通区，关联持久化 ID，并按需批量调用 DINOv3"""
        bin_g = (self.L >= self.confirm_L).astype(np.uint8)
        # 轻度闭运算连接相邻网格，不腐蚀小石子
        bin_g = cv2.morphologyEx(bin_g, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))

        num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_g, connectivity=8)
        cell_area_px = float(self.cell_px * self.cell_px)
        regions = []
        for lbl in range(1, num_lbl):
            gx = int(stats[lbl, cv2.CC_STAT_LEFT])
            gy = int(stats[lbl, cv2.CC_STAT_TOP])
            gw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            gh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area_px = float(stats[lbl, cv2.CC_STAT_AREA]) * cell_area_px
            cy_px = float(centroids[lbl][1]) * self.cell_px

            if area_px < perspective.min_area_at(cy_px, base_min_area):
                continue

            x1 = gx * self.cell_px
            y1 = gy * self.cell_px
            x2 = min(self.w, (gx + gw) * self.cell_px)
            y2 = min(self.h, (gy + gh) * self.cell_px)
            peak_L = float(self.L[labels == lbl].max())
            regions.append(([x1, y1, x2, y2], peak_L))

        # 空间位置关联已有持久化轨迹（因 L 场锚定在空间中，几乎不漂移）
        matched_old = set()
        new_tracks: list[GridTrack] = []
        to_verify: list[GridTrack] = []

        for box, peak_L in regions:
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

            # 仅对未确认或到复检周期的成熟区域触发 DINOv3
            if verifier is None:
                tr.status = "Confirmed"
            else:
                interval = recheck_steps * 3 if tr.status == "Confirmed" else recheck_steps
                if tr.last_verify_step == 0 or (self._step - tr.last_verify_step >= interval):
                    to_verify.append(tr)

            new_tracks.append(tr)

        # 批量调用 DINOv3（单帧上限防算力雪崩）
        if to_verify and verifier is not None:
            to_verify.sort(key=lambda t: (t.last_verify_step > 0, -t.peak_L))
            batch = to_verify[:max_verify_per_frame]
            if hasattr(verifier, "verify_batch"):
                flags = verifier.verify_batch(curr_frame, bg_u8, [t.bbox for t in batch], perspective=perspective)
            else:
                flags = [verifier.is_real_obstacle(curr_frame, bg_u8, t.bbox) for t in batch]
            for tr, ok in zip(batch, flags):
                tr.last_verify_step = self._step
                tr.status = "Confirmed" if ok else "Rejected"
                if not ok:
                    # 被 DINO 拒识的静止硬阴影/反光：压低网格证据上限，交由慢背景缓慢吸收
                    gx1, gy1 = tr.bbox[0] // self.cell_px, tr.bbox[1] // self.cell_px
                    gx2, gy2 = max(gx1 + 1, tr.bbox[2] // self.cell_px), max(gy1 + 1, tr.bbox[3] // self.cell_px)
                    self.L[gy1:gy2, gx1:gx2] = np.minimum(self.L[gy1:gy2, gx1:gx2], self.confirm_L)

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

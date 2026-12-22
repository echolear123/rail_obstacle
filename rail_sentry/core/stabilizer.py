"""模块一：ORB 前置电子防抖（仅使用 ROI 外的静态区域提特征）。"""

import cv2
import numpy as np


class ORBStabilizer:
    def __init__(self, ref_frame, roi_mask, max_shift_px=25.0, match_max_side=640):
        self.orb = cv2.ORB_create(nfeatures=800)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.max_shift_px = max_shift_px
        self.match_max_side = int(match_max_side)

        static_mask = cv2.bitwise_not(roi_mask)
        if np.count_nonzero(static_mask) < (roi_mask.size * 0.1):
            static_mask = None  # ROI 几乎占满全图时退化为全图
        self.static_mask = static_mask

        h, w = ref_frame.shape[:2]
        self._small_scale = min(1.0, self.match_max_side / max(h, w))
        sw = max(1, int(round(w * self._small_scale)))
        sh = max(1, int(round(h * self._small_scale)))
        self._small_sx = sw / float(w)
        self._small_sy = sh / float(h)

        ref_gray = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY)
        if self._small_scale < 1.0:
            ref_gray = cv2.resize(ref_gray, (sw, sh), interpolation=cv2.INTER_AREA)
            if static_mask is not None:
                static_mask = cv2.resize(static_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
                self.static_mask = static_mask
        self.ref_kp, self.ref_des = self.orb.detectAndCompute(ref_gray, static_mask)
        self.enabled = self.ref_des is not None and len(self.ref_kp) >= 15
        if self.enabled:
            print(f"[INFO] ORB 防抖初始化完成，基准静态特征点数: {len(self.ref_kp)}")
        else:
            print("[WARN] 静态区特征点过少，自动关闭 ORB 防抖")

    def stabilize(self, frame):
        if not self.enabled:
            return frame

        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sx = sy = 1.0
        if self._small_scale < 1.0:
            sw = max(1, int(round(w * self._small_scale)))
            sh = max(1, int(round(h * self._small_scale)))
            gray = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
            sx, sy = sw / float(w), sh / float(h)
        kp, des = self.orb.detectAndCompute(gray, self.static_mask)
        if des is None or len(kp) < 10:
            return frame

        matches = self.bf.match(des, self.ref_des)
        if len(matches) < 10:
            return frame

        matches = sorted(matches, key=lambda x: x.distance)[:max(10, int(len(matches) * 0.6))]
        src_pts = np.float32([kp[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([self.ref_kp[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if M is None:
            return frame

        # 匹配在缩小的灰度图上做，平移量换算回原帧尺度
        dx = M[0, 2] / max(sx, 1e-6)
        dy = M[1, 2] / max(sy, 1e-6)
        scale = np.hypot(M[0, 0], M[0, 1])
        if np.hypot(dx, dy) > self.max_shift_px or not (0.95 <= scale <= 1.05):
            return frame

        # 近似恒等变换直接跳过 warp，减少无谓重采样
        if abs(dx) < 0.35 and abs(dy) < 0.35 and abs(scale - 1.0) < 0.0005 and abs(M[1, 0] - M[0, 1]) < 0.001:
            return frame

        M_full = M.copy()
        M_full[0, 2] = dx
        M_full[1, 2] = dy
        return cv2.warpAffine(frame, M_full, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

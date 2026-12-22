"""DINOv3 ViT-S/16 语义背景差分器：对比 [当前帧] 与 [慢背景] 的 patch 特征余弦距离，
接口与 DinoV2BackgroundDiffer 对齐。
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .dinov3_model import PATCH, load_dinov3, preprocess_bgr, target_size_mult16


class DinoV3BackgroundDiffer:
    def __init__(self, model_path, device="", infer_size=704, layer_idx=8, bg_refresh_interval=10):
        self.model = load_dinov3(model_path, device=device or None)
        self.device = next(self.model.parameters()).device
        self.infer_size = int(infer_size)
        self.layer_idx = int(layer_idx)
        self.bg_refresh_interval = max(1, int(bg_refresh_interval))
        self._bg_cache_feat = None
        self._bg_cache_box = None
        self._bg_cache_age = 0
        self._use_amp = (self.device.type == "cuda")
        print(f"[INFO] DINOv3 背景差分器就绪: infer_size={self.infer_size}, layer={self.layer_idx}")

    def invalidate_bg_cache(self):
        self._bg_cache_feat = None
        self._bg_cache_box = None
        self._bg_cache_age = 0

    @torch.no_grad()
    def diff(self, curr_frame_bgr, bg_slow_u8, valid_mask, thresh=0.30, min_area=150, roi_mask=None):
        """只在 valid_mask 非零区域内做语义差分，返回 (全图坐标候选框, 全图二值掩码)"""
        h, w = valid_mask.shape[:2]
        bin_mask_full = np.zeros((h, w), dtype=np.uint8)

        # 用固定 roi_mask 计算裁剪框，避免车流遮挡导致裁剪尺度每帧变化
        crop_ref = roi_mask if roi_mask is not None else valid_mask
        ys, xs = np.nonzero(crop_ref)
        if ys.size == 0:
            return [], bin_mask_full

        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        crop_box = (x1, y1, x2, y2)
        crop_curr = curr_frame_bgr[y1:y2, x1:x2]
        ch, cw = crop_curr.shape[:2]
        if ch < PATCH or cw < PATCH:
            return [], bin_mask_full

        th, tw = target_size_mult16(ch, cw, self.infer_size)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self._use_amp):
            x_curr = preprocess_bgr(crop_curr, th, tw, self.device)
            f_curr = self.model.forward_all_layers(x_curr, max_layer=self.layer_idx)[self.layer_idx]

            need_bg = (
                self._bg_cache_feat is None
                or self._bg_cache_box != crop_box
                or self._bg_cache_age >= self.bg_refresh_interval
            )
            if need_bg:
                crop_bg = bg_slow_u8[y1:y2, x1:x2]
                x_bg = preprocess_bgr(crop_bg, th, tw, self.device)
                self._bg_cache_feat = self.model.forward_all_layers(
                    x_bg, max_layer=self.layer_idx
                )[self.layer_idx]
                self._bg_cache_box = crop_box
                self._bg_cache_age = 0
            self._bg_cache_age += 1
            f_bg = self._bg_cache_feat

            cos_sim = (f_bg * f_curr).sum(dim=1, keepdim=True)
            cos_dist = (1.0 - cos_sim).clamp(min=0.0).float()

        dist_crop = F.interpolate(cos_dist, size=(ch, cw), mode="bilinear", align_corners=False)
        dist_full = np.zeros((h, w), dtype=np.float32)
        dist_full[y1:y2, x1:x2] = dist_crop.squeeze().cpu().numpy()
        dist_full = np.where(valid_mask > 0, dist_full, 0.0).astype(np.float32)

        bin_mask = (dist_full >= thresh).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel)
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bboxes = []
        for cnt in contours:
            if cv2.contourArea(cnt) >= min_area:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                bboxes.append([bx, by, bx + bw, by + bh])
        return bboxes, bin_mask

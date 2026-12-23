"""二阶段语义复核（DINOv3，仅对静止候选框外扩上下文跑 224x224 小图）。"""

import cv2
import numpy as np

from .dinov3_model import load_dinov3, preprocess_bgr


class DinoVerifier:
    """二阶段语义复核器：仅对静止候选框（外扩上下文）跑 224x224 小图 DINOv3，专杀阴影误报。"""

    def __init__(self, model_path="", device="", layer_idx=8, thresh=0.15,
                 crop_size=224, context_pad_ratio=0.75):
        import torch
        self.layer_idx = int(layer_idx)
        self.thresh = float(thresh)
        self.crop_size = int(crop_size)  # 224 是 16 (dinov3 patch) 的整数倍
        self.context_pad_ratio = float(context_pad_ratio)

        self.model = load_dinov3(model_path, device=device or None)
        self.device = next(self.model.parameters()).device
        self._preprocess = preprocess_bgr
        self.patch = 16
        self._use_amp = (self.device.type == "cuda")
        print(f"[INFO] DinoVerifier 就绪: backend=dinov3, size={self.crop_size}, "
              f"layer={self.layer_idx}, thresh={self.thresh}, device={self.device}")

    def _expand_crop(self, img, bbox, perspective=None):
        h, w = img.shape[:2]
        bx1, by1, bx2, by2 = map(int, bbox)
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(w, bx2), min(h, by2)
        bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)

        if perspective is not None:
            pad = perspective.crop_pad_at(0.5 * (by1 + by2), bw, bh, base_ratio=self.context_pad_ratio)
        else:
            pad = max(16, int(round(max(bw, bh) * self.context_pad_ratio)))

        x1, y1 = max(0, bx1 - pad), max(0, by1 - pad)
        x2, y2 = min(w, bx2 + pad), min(h, by2 + pad)
        cw, ch = max(1, x2 - x1), max(1, y2 - y1)
        # 目标框在裁剪图中的归一化坐标 [0, 1]
        norm_inner = (
            (bx1 - x1) / cw, (by1 - y1) / ch,
            (bx2 - x1) / cw, (by2 - y1) / ch,
        )
        return img[y1:y2, x1:x2], norm_inner

    def is_real_obstacle(self, curr_frame, bg_slow_u8, bbox, perspective=None) -> bool:
        import torch

        crop_curr, norm_inner = self._expand_crop(curr_frame, bbox, perspective=perspective)
        crop_bg, _ = self._expand_crop(bg_slow_u8, bbox, perspective=perspective)
        if crop_curr.size == 0 or crop_bg.size == 0:
            return True

        s = self.crop_size
        gh = gw = s // self.patch
        x_curr = self._preprocess(crop_curr, s, s, self.device)
        x_bg = self._preprocess(crop_bg, s, s, self.device)
        x_pair = torch.cat([x_curr, x_bg], dim=0)  # batch=2 一次前向

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=self._use_amp):
            feats = self.model.forward_all_layers(x_pair, max_layer=self.layer_idx)[self.layer_idx].float()
            cos_dist = (1.0 - (feats[0] * feats[1]).sum(dim=0)).clamp(min=0.0)  # [gh, gw]

        # 只在目标内部网格区域统计响应（取前 30% 均值，避免框边缘路面拉低分数）
        gx1 = max(0, int(np.floor(norm_inner[0] * gw)))
        gy1 = max(0, int(np.floor(norm_inner[1] * gh)))
        gx2 = min(gw, max(gx1 + 1, int(np.ceil(norm_inner[2] * gw))))
        gy2 = min(gh, max(gy1 + 1, int(np.ceil(norm_inner[3] * gh))))

        inner = cos_dist[gy1:gy2, gx1:gx2].flatten()
        if inner.numel() == 0:
            return True
        k = max(1, int(round(inner.numel() * 0.3)))
        score = float(torch.topk(inner, k).values.mean().item())
        return score >= self.thresh

    def verify_batch(self, curr_frame, bg_slow_u8, bboxes, perspective=None) -> list[bool]:
        """批量复核多个候选框，单次 GPU 前向替代逐框循环。"""
        import torch

        if not bboxes:
            return []

        s = self.crop_size
        gh = gw = s // self.patch
        xs_curr, xs_bg, inners, valid_idx = [], [], [], []
        results = [True] * len(bboxes)

        for idx, bbox in enumerate(bboxes):
            c_curr, norm_inner = self._expand_crop(curr_frame, bbox, perspective=perspective)
            c_bg, _ = self._expand_crop(bg_slow_u8, bbox, perspective=perspective)
            if c_curr.size == 0 or c_bg.size == 0:
                continue
            xs_curr.append(self._preprocess(c_curr, s, s, self.device))
            xs_bg.append(self._preprocess(c_bg, s, s, self.device))
            inners.append(norm_inner)
            valid_idx.append(idx)

        if not valid_idx:
            return results

        n = len(valid_idx)
        x_all = torch.cat(xs_curr + xs_bg, dim=0)  # [2N, 3, s, s]

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=self._use_amp):
            feats = self.model.forward_all_layers(x_all, max_layer=self.layer_idx)[self.layer_idx].float()
            f_curr, f_bg = feats[:n], feats[n:]
            cos_dist = (1.0 - (f_curr * f_bg).sum(dim=1)).clamp(min=0.0)  # [N, gh, gw]

        for i, orig_idx in enumerate(valid_idx):
            norm_inner = inners[i]
            gx1 = max(0, int(np.floor(norm_inner[0] * gw)))
            gy1 = max(0, int(np.floor(norm_inner[1] * gh)))
            gx2 = min(gw, max(gx1 + 1, int(np.ceil(norm_inner[2] * gw))))
            gy2 = min(gh, max(gy1 + 1, int(np.ceil(norm_inner[3] * gh))))
            inner = cos_dist[i, gy1:gy2, gx1:gx2].flatten()
            if inner.numel() == 0:
                continue
            k = max(1, int(round(inner.numel() * 0.3)))
            score = float(torch.topk(inner, k).values.mean().item())
            results[orig_idx] = (score >= self.thresh)

        return results

"""快慢双背景模型。"""

import cv2
import numpy as np


def median_background(frames):
    """多帧中值初始化干净底图（float32）"""
    assert len(frames) > 0, "初始化背景失败：没有可用帧"
    return np.median(frames, axis=0).astype(np.float32)


class DualBackground:
    def __init__(self, init_bg):
        self.fast = init_bg.copy()
        self.slow = init_bg.copy()
        self._blend = np.empty_like(self.fast)

    @staticmethod
    def _mask_u8(mask):
        if mask.dtype == np.bool_:
            return mask.astype(np.uint8) * 255
        return mask

    def _update(self, target, frame_f32, mask, alpha):
        # 用 addWeighted + copyTo 替代布尔索引，1080p 下从 ~130ms 降到 ~15ms
        mask_u8 = self._mask_u8(mask)
        cv2.addWeighted(target, 1.0 - alpha, frame_f32, alpha, 0.0, dst=self._blend)
        cv2.copyTo(self._blend, mask_u8, target)

    def update_fast(self, frame_f32, mask, alpha):
        self._update(self.fast, frame_f32, mask, alpha)

    def update_slow(self, frame_f32, mask, alpha):
        self._update(self.slow, frame_f32, mask, alpha)

    def slow_u8(self):
        return np.clip(self.slow, 0, 255).astype(np.uint8)

    def fast_u8(self):
        return np.clip(self.fast, 0, 255).astype(np.uint8)

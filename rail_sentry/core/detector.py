"""YOLO 纯检测动态目标，用于生成车辆/行人掩码（不再使用 ByteTrack 跟踪）。"""

import cv2
import numpy as np


class YoloDetector:
    def __init__(self, model_path, classes=None, conf=0.25, device=""):
        import torch
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.classes = list(classes) if classes is not None else [0, 1, 2, 3, 5, 6, 7]
        self.conf = conf
        self.device = device or None
        self.use_half = torch.cuda.is_available() and (not self.device or "cuda" in str(self.device))

    def detect(self, frame):
        kwargs = dict(
            classes=self.classes,
            conf=self.conf,
            half=self.use_half,
            verbose=False,
        )
        if self.device:
            kwargs["device"] = self.device
        results = self.model.predict(frame, **kwargs)
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        return list(boxes.xyxy.cpu().numpy())

    @staticmethod
    def build_mask(boxes, h, w, dilate_px=20, bottom_expand_ratio=0.35):
        """生成动态目标屏蔽掩码：下方额外按车框高度比例扩展，覆盖积水倒影与车灯反光。"""
        mask = np.zeros((h, w), dtype=np.uint8)
        for box in boxes:
            x1, y1, x2, y2 = map(int, box[:4])
            bh = max(1, y2 - y1)
            extra_bottom = int(round(bh * bottom_expand_ratio))
            cv2.rectangle(
                mask,
                (max(0, x1 - dilate_px), max(0, y1 - dilate_px)),
                (min(w, x2 + dilate_px), min(h, y2 + dilate_px + extra_bottom)),
                255, -1,
            )
        return mask

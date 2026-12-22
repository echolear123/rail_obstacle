"""YOLO + ByteTrack 动态目标检测与掩码生成。"""

import cv2
import numpy as np


class YoloByteTrackDetector:
    def __init__(self, model_path, classes=None, tracker="bytetrack.yaml", conf=0.25, device=""):
        import torch
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.classes = list(classes) if classes is not None else [0, 1, 2, 3, 5, 6, 7]
        self.tracker = tracker
        self.conf = conf
        self.device = device or None
        self.use_half = torch.cuda.is_available() and (not self.device or "cuda" in str(self.device))

    def detect(self, frame):
        kwargs = dict(
            persist=True,
            tracker=self.tracker,
            classes=self.classes,
            conf=self.conf,
            half=self.use_half,
            verbose=False,
        )
        if self.device:
            kwargs["device"] = self.device
        results = self.model.track(frame, **kwargs)
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        return list(boxes.xyxy.cpu().numpy())

    @staticmethod
    def build_mask(boxes, h, w, dilate_px=20):
        """把动态目标框外扩 dilate_px 生成掩码（255 表示需要屏蔽的区域）"""
        mask = np.zeros((h, w), dtype=np.uint8)
        for box in boxes:
            x1, y1, x2, y2 = map(int, box[:4])
            cv2.rectangle(mask,
                          (max(0, x1 - dilate_px), max(0, y1 - dilate_px)),
                          (min(w, x2 + dilate_px), min(h, y2 + dilate_px)),
                          255, -1)
        return mask

"""标注结果视频录制。"""

import os

import cv2


class VideoRecorder:
    def __init__(self, path, fps, size):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), tuple(size))
        if not self.writer.isOpened():
            raise RuntimeError(f"无法创建输出视频: {path}")

    def write(self, frame):
        self.writer.write(frame)

    def close(self):
        self.writer.release()

"""视频源抽象：本地文件（按帧步长跳帧）与 RTSP（按时间采样、断流自动重连）。"""

import os
import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FramePacket:
    frame: np.ndarray | None
    index: int
    timestamp: float
    reset: bool = False  # True 表示 RTSP 断流重连，需重置背景/防抖/状态机


class FileSource:
    is_rtsp = False

    def __init__(self, path):
        self.path = str(path)
        self.cap = None
        self.fps = 25.0

    def open(self):
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开视频: {self.path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[INFO] 打开本地视频: {self.path} | {w}x{h} @ {self.fps:.1f}fps, {n} 帧")
        return self

    @property
    def position(self):
        return self.cap.get(cv2.CAP_PROP_POS_FRAMES)

    def rewind(self, pos=0):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, pos)

    def read_raw(self):
        return self.cap.read()

    def collect_frames(self, n_samples, step):
        """从当前位置抽帧（每 step 帧取 1 帧），读取后不回退，由调用方 rewind"""
        frames = []
        idx = 0
        while len(frames) < n_samples:
            if not self.cap.grab():
                break
            if idx % max(1, step) == 0:
                ok, fr = self.cap.retrieve()
                if not ok or fr is None:
                    break
                frames.append(fr)
            idx += 1
        return frames

    def iter_frames(self, proc_fps):
        """按 fps / proc_fps 的步长跳帧推理（从当前读取位置开始）"""
        step = max(1, int(round(self.fps / max(proc_fps, 0.1))))
        print(f"[INFO] 本地视频 {self.fps:.1f}fps，目标 {proc_fps:.1f}fps，跳帧步长 step={step}")
        idx = 0
        while True:
            if not self.cap.grab():
                break
            if idx % step == 0:
                ok, frame = self.cap.retrieve()
                if not ok or frame is None:
                    break
                yield FramePacket(frame, idx, idx / self.fps, False)
            idx += 1

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class RtspSource:
    is_rtsp = True

    def __init__(self, url, transport="tcp", reconnect_attempts=5, reconnect_backoff_sec=2.0):
        self.url = url
        self.transport = transport
        self.reconnect_attempts = max(1, int(reconnect_attempts))
        self.reconnect_backoff_sec = reconnect_backoff_sec
        self.cap = None
        self.fps = 25.0

    def open(self):
        if self.transport:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{self.transport}"
        self.cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开 RTSP 流: {self.url}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        print(f"[INFO] 打开 RTSP: {self.url} | {self.fps:.1f}fps, transport={self.transport}")
        return self

    @property
    def position(self):
        return 0.0

    def rewind(self, pos=0):
        pass  # 实时流不可回退

    def read_raw(self):
        return self.cap.read()

    def collect_frames(self, n_samples, step):
        """实时流：顺序读取采样，不回退"""
        frames = []
        idx = 0
        while len(frames) < n_samples:
            if not self.cap.grab():
                break
            if idx % max(1, step) == 0:
                ok, fr = self.cap.retrieve()
                if not ok or fr is None:
                    break
                frames.append(fr)
            idx += 1
        return frames

    def _reconnect(self):
        for attempt in range(self.reconnect_attempts):
            time.sleep(self.reconnect_backoff_sec * (attempt + 1))
            try:
                self.close()
                self.open()
                print("[INFO] RTSP 重连成功")
                return True
            except Exception as e:
                print(f"[WARN] RTSP 重连失败({attempt + 1}/{self.reconnect_attempts}): {e}")
        return False

    def iter_frames(self, proc_fps):
        """按墙钟时间每 1/proc_fps 秒取 1 帧；读取失败时自动重连并发送 reset 标记"""
        interval = 1.0 / max(proc_fps, 0.1)
        print(f"[INFO] RTSP 按时间采样，目标 {proc_fps:.1f} 帧/秒（丢旧帧，不积压）")
        last = 0.0
        idx = 0
        while True:
            ok = self.cap.grab()
            if not ok:
                if self._reconnect():
                    yield FramePacket(None, idx, time.time(), True)
                    last = 0.0
                    continue
                print("[WARN] RTSP 重连失败次数用尽，结束")
                break
            now = time.time()
            if last == 0.0 or now - last >= interval:
                ok, frame = self.cap.retrieve()
                if ok and frame is not None:
                    last = now
                    yield FramePacket(frame, idx, now, False)
                    idx += 1

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def open_source(source, rtsp_cfg=None):
    if str(source).lower().startswith(("rtsp://", "rtsps://")):
        cfg = rtsp_cfg
        return RtspSource(
            source,
            transport=getattr(cfg, "transport", "tcp"),
            reconnect_attempts=getattr(cfg, "reconnect_attempts", 5),
            reconnect_backoff_sec=getattr(cfg, "reconnect_backoff_sec", 2.0),
        )
    return FileSource(source)

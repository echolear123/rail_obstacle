"""OpenCV 窗口显示（可关闭用于无界面 RTSP 服务）。"""

import cv2


class Viewer:
    def __init__(self, enabled=True, win_name="Debris Detection Verification"):
        self.enabled = enabled
        self.win_name = win_name
        self._initialized = False

    def show(self, frame):
        """显示一帧并返回按键码（无窗口时返回 None）"""
        if not self.enabled:
            return None
        if not self._initialized:
            cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
            h, w = frame.shape[:2]
            show_w = min(w, 1280)
            cv2.resizeWindow(self.win_name, show_w, int(show_w * h / w))
            cv2.setWindowProperty(self.win_name, cv2.WND_PROP_TOPMOST, 1)
            self._initialized = True
        cv2.imshow(self.win_name, frame)
        return cv2.waitKey(1) & 0xFF

    def close(self):
        if self.enabled and self._initialized:
            cv2.destroyAllWindows()
            self._initialized = False

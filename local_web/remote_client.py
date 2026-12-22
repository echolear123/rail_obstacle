"""本机到 135 推理后端的 HTTP 客户端（隔离远程协议）。"""

import requests


class RemoteClient:
    def __init__(self, base_url: str, timeout: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.trust_env = False  # 内网直连，避免代理环境变量干扰

    def health(self, timeout: float = 3.0) -> dict:
        r = self.session.get(f"{self.base_url}/health", timeout=timeout)
        r.raise_for_status()
        return r.json()

    def start_session(self, config: dict, roi: list, init_frames: list[str]) -> dict:
        payload = {
            "config": config,
            "roi": [[int(x), int(y)] for x, y in roi],
            "init_frames": init_frames,
        }
        r = self.session.post(
            f"{self.base_url}/api/session/start", json=payload, timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()

    def send_frame(self, session_id: str, frame_b64: str, frame_index: int) -> dict:
        payload = {
            "session_id": session_id,
            "frame": frame_b64,
            "frame_index": int(frame_index),
        }
        r = self.session.post(
            f"{self.base_url}/api/session/frame", json=payload, timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()

    def stop_session(self, session_id: str) -> dict:
        r = self.session.post(
            f"{self.base_url}/api/session/stop",
            json={"session_id": session_id},
            timeout=10.0,
        )
        r.raise_for_status()
        return r.json()

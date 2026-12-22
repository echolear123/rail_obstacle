"""135 服务端推理 API：只负责加载 rail_sentry 流水线并对本机传来的帧做推理。

本机负责视频读取、ROI、参数控制、页面展示与报警落盘；服务端不读写视频文件、不弹窗、不落盘。
"""

import base64
import gc
import sys
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rail_sentry.config import AppConfig  # noqa: E402
from rail_sentry.core.background import median_background  # noqa: E402
from rail_sentry.core.pipeline import DebrisPipeline  # noqa: E402

app = FastAPI(title="Rail Sentry Inference Backend", version="0.1.0")

_lock = threading.Lock()
_session = None  # type: "InferenceSession | None"


def _decode_b64_image(data: str) -> np.ndarray:
    if not data:
        raise ValueError("空图像数据")
    if data.startswith("data:") and "," in data:
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("图像解码失败")
    return img


def _encode_jpeg_b64(img: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _resolve_device(preferred: str = "") -> str:
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


class InferenceSession:
    def __init__(self, cfg: AppConfig, roi, init_frames):
        self.id = uuid.uuid4().hex[:8]
        self.cfg = cfg
        self.device = cfg.model.device
        self.pipeline = DebrisPipeline(cfg)
        init_bg = median_background(init_frames)
        self.pipeline.set_roi(roi, init_bg)
        self.height, self.width = init_bg.shape[:2]
        self.frames = 0
        self.created_at = time.time()

    def process(self, frame: np.ndarray):
        t0 = time.perf_counter()
        res = self.pipeline.process(frame)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.frames += 1

        tracks = []
        for t in res.tracks:
            tracks.append({
                "id": int(t.id),
                "status": str(t.status),
                "bbox": [int(v) for v in t.bbox],
            })

        alarms = []
        for a in res.alarms:
            alarms.append({
                "track_id": int(a.track_id),
                "bbox": [int(v) for v in a.bbox],
                "frame_index": int(a.frame_index),
                "timestamp": float(a.timestamp),
                "score": float(a.score),
            })

        return res, tracks, alarms, elapsed_ms


class StartSessionReq(BaseModel):
    config: dict = Field(default_factory=dict)
    roi: list = Field(default_factory=list)
    init_frames: list[str] = Field(default_factory=list)


class FrameReq(BaseModel):
    session_id: str = ""
    frame: str
    frame_index: int = 0


class StopReq(BaseModel):
    session_id: str = ""


def _close_session_locked(reason: str = ""):
    global _session
    if _session is not None:
        print(f"[SERVER] 关闭会话 {_session.id} ({reason})", flush=True)
        _session = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@app.get("/health")
def health():
    return {
        "ok": True,
        "device": _resolve_device(),
        "cuda": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "active_session": _session.id if _session is not None else "",
        "active_frames": _session.frames if _session is not None else 0,
        "service": "rail_sentry-remote-backend",
    }


@app.post("/api/session/start")
def start_session(req: StartSessionReq):
    global _session
    if len(req.roi) < 3:
        raise HTTPException(status_code=400, detail="ROI 至少需要 3 个点")
    if not req.init_frames:
        raise HTTPException(status_code=400, detail="缺少初始化采样帧")

    with _lock:
        _close_session_locked("replaced")
        try:
            cfg = AppConfig.from_dict(req.config)
            # 服务端纯粹推理：关闭窗口/录像/报警落盘
            cfg.runtime.show = False
            cfg.runtime.record_path = ""
            cfg.alarm.enabled = False
            cfg.model.device = _resolve_device(cfg.model.device)

            init_frames = [_decode_b64_image(s) for s in req.init_frames]
            roi = np.asarray(req.roi, dtype=np.int32)
            print(
                f"[SERVER] 开始会话: backend={cfg.background.diff_backend} "
                f"dinov2_input={cfg.background.dinov2_input} layer={cfg.background.dinov2_layer_idx} "
                f"thresh={cfg.background.dinov2_thresh} verifier={cfg.verifier.backend} "
                f"device={cfg.model.device} init_frames={len(init_frames)} roi={roi.tolist()}",
                flush=True,
            )
            t0 = time.time()
            _session = InferenceSession(cfg, roi, init_frames)
            print(f"[SERVER] 会话就绪 {_session.id}, 加载耗时 {time.time() - t0:.2f}s", flush=True)
        except Exception as e:
            _session = None
            raise HTTPException(status_code=500, detail=f"初始化失败: {e}")

        return {
            "session_id": _session.id,
            "width": _session.width,
            "height": _session.height,
            "device": _session.device,
            "init_frames": len(req.init_frames),
            "diff_backend": _session.cfg.background.diff_backend,
            "dinov2_input": _session.cfg.background.dinov2_input,
        }


@app.post("/api/session/frame")
def process_frame(req: FrameReq):
    with _lock:
        if _session is None:
            raise HTTPException(status_code=409, detail="当前没有活动会话")
        if req.session_id and req.session_id != _session.id:
            raise HTTPException(status_code=409, detail="session_id 不匹配")

        try:
            t_req = time.perf_counter()
            frame = _decode_b64_image(req.frame)
            t_decode = time.perf_counter()
            if frame.shape[0] != _session.height or frame.shape[1] != _session.width:
                raise ValueError(
                    f"帧尺寸不匹配: 帧 {frame.shape[1]}x{frame.shape[0]} vs 初始化 {_session.width}x{_session.height}"
                )
            res, tracks, alarms, elapsed_ms = _session.process(frame)
            pipeline_timings = dict(_session.pipeline.last_timings)
            t_proc = time.perf_counter()
            ann_b64 = _encode_jpeg_b64(res.ann, quality=85)
            t_enc = time.perf_counter()
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"推理失败: {e}")

        timings = {
            "decode_ms": round((t_decode - t_req) * 1000.0, 1),
            "process_ms": round((t_proc - t_decode) * 1000.0, 1),
            "encode_ms": round((t_enc - t_proc) * 1000.0, 1),
            "total_ms": round((t_enc - t_req) * 1000.0, 1),
        }
        timings.update(pipeline_timings)

        events = []
        for ev in getattr(_session.pipeline, "last_events", []) or []:
            item = {k: v for k, v in ev.items() if k != "patch"}
            if "patch" in ev and ev["patch"] is not None:
                item["jpeg"] = _encode_jpeg_b64(ev["patch"], quality=85)
            events.append(item)

        return {
            "session_id": _session.id,
            "server_frame_index": int(res.frame_index),
            "client_frame_index": int(req.frame_index),
            "jpeg": ann_b64,
            "width": _session.width,
            "height": _session.height,
            "alarms": alarms,
            "tracks": tracks,
            "events": events,
            "confirmed_ids": sorted(int(v) for v in _session.pipeline.confirmed_ids),
            "has_alarm": bool(res.has_alarm),
            "num_detections": len(res.detections),
            "num_tracks": len(tracks),
            "server_frames": _session.frames,
            "elapsed_ms": round(elapsed_ms, 2),
            "timings": timings,
        }


@app.post("/api/session/stop")
def stop_session(req: StopReq):
    global _session
    with _lock:
        if _session is None:
            return {"ok": True, "stopped": False}
        if req.session_id and req.session_id != _session.id:
            return {"ok": True, "stopped": False, "detail": "session_id 不匹配，保留当前会话"}
        _close_session_locked("stopped")
        return {"ok": True, "stopped": True}

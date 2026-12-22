"""本机控制逻辑 + 简单 Web：

- 读取本地视频并抽帧（初始化背景帧 / 推理帧）
- 通过 HTTP 调 135 的推理后端
- 提供参数设置、ROI 画点与保存、实时结果查看、报警截图本地落盘
"""

import argparse
import base64
import copy
import json
import os
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from rail_sentry.core.types import Alarm
from rail_sentry.io.alarm_saver import AlarmSaver

from .remote_client import RemoteClient

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "rail_sentry" / "configs" / "default.json"
ROI_DIR = ROOT / "data" / "rois"
ALARM_DEFAULT_DIR = ROOT / "data" / "alarms"
HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"

REMOTE_URL = os.environ.get("RAIL_REMOTE_URL", "http://192.168.1.135:18080")

app = FastAPI(title="Rail Sentry Local Control", version="0.1.0")

_state_lock = threading.Lock()
_worker_lock = threading.Lock()
_worker_thread = None  # type: threading.Thread | None
_stop_event = threading.Event()
_latest_jpeg = b""

_STATE = {
    "state": "idle",
    "message": "等待开始",
    "error": "",
    "version": 0,
    "source": "",
    "session_id": "",
    "session_info": {},
    "width": 0,
    "height": 0,
    "work_width": 0,
    "work_height": 0,
    "video_fps": 0.0,
    "total_frames": 0,
    "proc_fps": 0.0,
    "step": 0,
    "processed": 0,
    "frame_index": 0,
    "elapsed": 0.0,
    "measured_fps": 0.0,
    "confirmed_ids": [],
    "alarms_recent": [],
    "events_recent": [],
    "tracks": [],
    "has_alarm": False,
    "num_tracks": 0,
    "num_detections": 0,
    "last_elapsed_ms": 0.0,
    "timings": {},
    "remote_url": REMOTE_URL,
}


class JobParams(BaseModel):
    source: str
    roi: list = Field(default_factory=list)
    proc_fps: float = 3.0
    max_side: int = 960
    diff_backend: str = "dinov2"
    dinov2_input: str = "bg_fast"
    dinov2_layer_idx: int = 5
    dinov2_thresh: float = 0.35
    dinov2_infer_size: int = 700
    dinov3_layer_idx: int = 8
    dinov3_thresh: float = 0.10
    dinov3_infer_size: int = 1024
    verifier: str = "xfeat"
    yolo_conf: float = 0.25
    yolo_dilate_px: int = 20
    occ_overlap_thresh: float = 0.3
    diff_thresh: int = 12
    min_debris_area: int = 150
    stab_enabled: bool = True
    init_sample_frames: int = 10
    init_sample_step: int = 2
    max_frames: int = 0
    alarm_enabled: bool = True
    alarm_min_sec: float = 10.0
    alarm_hit_ratio: float = 0.8
    alarm_max_count: int = 3
    absorb_alpha: float = 0.05


class RoiReq(BaseModel):
    source: str
    roi: list
    width: int = 0
    height: int = 0


def _update_state(**kwargs):
    with _state_lock:
        _STATE.update(kwargs)
        if "version" in kwargs:
            _STATE["version"] = int(kwargs["version"])


def _set_latest_jpeg(data: bytes):
    global _latest_jpeg
    with _state_lock:
        _latest_jpeg = data


def _snapshot():
    with _state_lock:
        return copy.deepcopy(_STATE)


def _encode_jpeg_b64(img, quality=95):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _decode_jpeg_b64(data: str):
    if data.startswith("data:") and "," in data:
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("返回图像解码失败")
    return img


def _video_path(source: str) -> Path:
    if not source or "/" in source or "\\" in source:
        raise HTTPException(status_code=400, detail="非法视频文件名")
    p = (ROOT / source).resolve()
    if p.parent != ROOT.resolve() or not p.is_file():
        raise HTTPException(status_code=404, detail=f"视频不存在: {source}")
    if p.suffix.lower() not in (".mp4", ".avi", ".mov", ".mkv"):
        raise HTTPException(status_code=400, detail="不支持的视频格式")
    return p


def _video_list():
    out = []
    for p in sorted(ROOT.iterdir()):
        if not p.is_file() or p.suffix.lower() not in (".mp4", ".avi", ".mov", ".mkv"):
            continue
        info = {"name": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 1)}
        cap = cv2.VideoCapture(str(p))
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            info.update({
                "fps": round(float(fps), 2),
                "frames": n,
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
                "duration": round(n / fps, 2) if fps > 0 else 0.0,
            })
            cap.release()
        out.append(info)
    return out


def _roi_file(source: str) -> Path:
    return ROI_DIR / f"{Path(source).stem}.json"


def _build_server_config(job: JobParams) -> dict:
    with open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["source"] = job.source
    cfg["runtime"]["proc_fps"] = float(job.proc_fps)
    cfg["runtime"]["show"] = False
    cfg["runtime"]["record_path"] = ""
    cfg["runtime"]["max_frames"] = 0

    cfg["alarm"]["enabled"] = False
    cfg["alarm"]["min_duration_sec"] = float(job.alarm_min_sec)
    cfg["alarm"]["window_hit_ratio"] = float(job.alarm_hit_ratio)
    cfg["alarm"]["max_count"] = int(job.alarm_max_count)

    cfg["model"]["conf"] = float(job.yolo_conf)

    bg = cfg["background"]
    bg["absorb_alpha"] = float(job.absorb_alpha)
    bg["yolo_dilate_px"] = int(job.yolo_dilate_px)
    bg["occ_overlap_thresh"] = float(job.occ_overlap_thresh)
    bg["diff_thresh"] = int(job.diff_thresh)
    bg["min_debris_area"] = int(job.min_debris_area)
    bg["diff_backend"] = job.diff_backend
    bg["dinov2_input"] = job.dinov2_input
    bg["dinov2_layer_idx"] = int(job.dinov2_layer_idx)
    bg["dinov2_thresh"] = float(job.dinov2_thresh)
    bg["dinov2_infer_size"] = int(job.dinov2_infer_size)
    bg["dinov3_layer_idx"] = int(job.dinov3_layer_idx)
    bg["dinov3_thresh"] = float(job.dinov3_thresh)
    bg["dinov3_infer_size"] = int(job.dinov3_infer_size)
    bg["init_sample_frames"] = max(1, int(job.init_sample_frames))
    bg["init_sample_step"] = max(1, int(job.init_sample_step))

    cfg["verifier"]["backend"] = job.verifier
    cfg["stab"]["enabled"] = bool(job.stab_enabled)
    return cfg


def _validate_job(job: JobParams):
    _video_path(job.source)
    if len(job.roi) < 3:
        raise HTTPException(status_code=400, detail="ROI 至少需要 3 个点")
    if job.proc_fps <= 0:
        raise HTTPException(status_code=400, detail="proc_fps 必须大于 0")
    if job.diff_backend not in ("classic", "dinov2", "dinov3"):
        raise HTTPException(status_code=400, detail="diff_backend 只能是 classic/dinov2/dinov3")
    if job.dinov2_input not in ("current", "bg_fast"):
        raise HTTPException(status_code=400, detail="dinov2_input 只能是 current/bg_fast")
    if job.verifier not in ("xfeat", "akaze", "orb", "none"):
        raise HTTPException(status_code=400, detail="verifier 只能是 xfeat/akaze/orb/none")
    if job.dinov2_layer_idx < 1 or job.dinov2_layer_idx > 12:
        raise HTTPException(status_code=400, detail="dinov2_layer_idx 范围 1~12")
    if job.max_frames < 0:
        raise HTTPException(status_code=400, detail="max_frames 不能为负")
    if job.max_side < 0 or (0 < job.max_side < 160):
        raise HTTPException(status_code=400, detail="max_side 需为 0（原始分辨率）或 >=160")
    if job.alarm_min_sec < 0:
        raise HTTPException(status_code=400, detail="alarm_min_sec 不能为负")
    if not (0.0 <= job.alarm_hit_ratio <= 1.0):
        raise HTTPException(status_code=400, detail="alarm_hit_ratio 范围 0~1")
    if job.alarm_max_count < 1:
        raise HTTPException(status_code=400, detail="alarm_max_count 至少为 1")
    if not (0.0 < job.absorb_alpha <= 1.0):
        raise HTTPException(status_code=400, detail="absorb_alpha 范围 (0, 1]")
    if not (0.0 <= job.yolo_conf <= 1.0):
        raise HTTPException(status_code=400, detail="yolo_conf 范围 0~1")
    if job.yolo_dilate_px < 0:
        raise HTTPException(status_code=400, detail="yolo_dilate_px 不能为负")
    if not (0.0 <= job.occ_overlap_thresh <= 1.0):
        raise HTTPException(status_code=400, detail="occ_overlap_thresh 范围 0~1")
    if job.diff_thresh < 0 or job.min_debris_area < 0:
        raise HTTPException(status_code=400, detail="diff_thresh / min_debris_area 不能为负")


def _worker(job: JobParams, stop_event: threading.Event):
    client = RemoteClient(REMOTE_URL, timeout=300.0)
    session_id = ""
    cap = None
    started_at = time.time()
    try:
        source_path = _video_path(job.source)
        cap = cv2.VideoCapture(str(source_path))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频: {source_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        # 本地先缩放到工作分辨率（默认长边 960），ROI 坐标同步缩放；服务端所有像素计算都在工作分辨率上
        scale = 1.0
        if job.max_side and max(width, height) > job.max_side:
            scale = float(job.max_side) / float(max(width, height))
        work_w = max(1, int(round(width * scale)))
        work_h = max(1, int(round(height * scale)))

        def prepare_frame(fr):
            if scale < 1.0:
                return cv2.resize(fr, (work_w, work_h), interpolation=cv2.INTER_AREA)
            return fr

        roi_work = [
            [min(work_w - 1, max(0, int(round(float(x) * scale)))),
             min(work_h - 1, max(0, int(round(float(y) * scale))))]
            for x, y in job.roi
        ]

        _update_state(
            state="initializing",
            message="采样初始化背景帧...",
            source=job.source,
            error="",
            width=width,
            height=height,
            work_width=work_w,
            work_height=work_h,
            video_fps=round(float(fps), 2),
            total_frames=total,
            proc_fps=float(job.proc_fps),
            processed=0,
            frame_index=0,
            elapsed=0.0,
            measured_fps=0.0,
            confirmed_ids=[],
            alarms_recent=[],
            events_recent=[],
            tracks=[],
            has_alarm=False,
            num_tracks=0,
            num_detections=0,
            last_elapsed_ms=0.0,
            timings={},
        )

        # 1) 采集初始化背景帧（与原 CLI 一致：按 step 抽 frame 后交给服务端中值建底图）
        n_samples = max(1, int(job.init_sample_frames))
        sample_step = max(1, int(job.init_sample_step))
        init_frames = []
        idx = 0
        while len(init_frames) < n_samples:
            if stop_event.is_set():
                raise RuntimeError("用户停止")
            if not cap.grab():
                break
            if idx % sample_step == 0:
                ok, fr = cap.retrieve()
                if not ok or fr is None:
                    break
                init_frames.append(_encode_jpeg_b64(prepare_frame(fr), 90))
            idx += 1
        if not init_frames:
            raise RuntimeError("无法读取初始化帧")

        cfg = _build_server_config(job)
        _update_state(
            message=f"已采样 {len(init_frames)} 帧（{work_w}x{work_h}），等待 135 加载模型/初始化背景..."
        )
        start_resp = client.start_session(cfg, roi_work, init_frames)
        session_id = start_resp["session_id"]
        _update_state(session_id=session_id, session_info=start_resp)

        # 2) 回到起点按 proc_fps 跳帧推理
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        step_out = max(1, int(round(fps / max(float(job.proc_fps), 0.1))))

        saver = None
        if job.alarm_enabled:
            saver = AlarmSaver(
                str(ALARM_DEFAULT_DIR), Path(job.source).stem,
                cooldown_sec=30.0, save_crop=True, save_raw=False,
            )

        _update_state(
            state="running",
            message=f"检测中（step={step_out}，约 {fps / step_out:.1f} fps）",
            step=step_out,
        )
        started_at = time.time()
        recent_alarms = []
        recent_events = []
        proc = 0
        idx = 0

        while not stop_event.is_set():
            if job.max_frames > 0 and proc >= job.max_frames:
                _update_state(message=f"达到 max_frames={job.max_frames}")
                break
            if not cap.grab():
                break
            if idx % step_out == 0:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                if stop_event.is_set():
                    break

                frame_work = prepare_frame(frame)
                raw_b64 = _encode_jpeg_b64(frame_work, 90)
                resp = client.send_frame(session_id, raw_b64, idx)
                ann_jpeg = base64.b64decode(resp["jpeg"])
                ann = cv2.imdecode(np.frombuffer(ann_jpeg, np.uint8), cv2.IMREAD_COLOR)

                if saver is not None and resp.get("alarms") and ann is not None:
                    for a in resp["alarms"]:
                        alarm = Alarm(
                            track_id=int(a["track_id"]),
                            bbox=tuple(int(v) for v in a["bbox"]),
                            frame_index=int(a["frame_index"]),
                            timestamp=time.time(),
                            score=float(a.get("score", 0.0)),
                        )
                        saver.maybe_save(ann, frame_work, alarm)

                for ev in resp.get("events") or []:
                    ev_type = ev.get("type")
                    item = {
                        "time": time.strftime("%H:%M:%S"),
                        "type": ev_type,
                        "record_id": int(ev.get("record_id", 0)),
                        "track_id": int(ev.get("track_id", 0)),
                        "bbox": [int(v) for v in ev.get("bbox", [])],
                        "frame_index": int(ev.get("frame_index", 0)),
                    }
                    if ev_type == "ref_saved" and ev.get("jpeg"):
                        refs_dir = ROOT / "data" / "alarm_refs" / Path(job.source).stem
                        refs_dir.mkdir(parents=True, exist_ok=True)
                        fname = (f"rec{item['record_id']}_track{item['track_id']}"
                                 f"_f{item['frame_index']}_bg_before.jpg")
                        ref_path = refs_dir / fname
                        ref_path.write_bytes(base64.b64decode(ev["jpeg"]))
                        item["text"] = f"已保存障碍物原背景 #{item['record_id']}（track #{item['track_id']}）"
                        item["image"] = str(ref_path)
                    elif ev_type == "obstacle_cleared":
                        item["text"] = f"障碍物消失，复核匹配原背景，恢复慢背景 #{item['record_id']}"
                    else:
                        item["text"] = f"事件 {ev_type} #{item['record_id']}"
                    recent_events.append(item)
                    if len(recent_events) > 30:
                        recent_events = recent_events[-30:]

                proc += 1
                elapsed = max(1e-6, time.time() - started_at)
                for a in resp.get("alarms", []):
                    recent_alarms.append({
                        "time": time.strftime("%H:%M:%S"),
                        "track_id": int(a["track_id"]),
                        "bbox": [int(v) for v in a["bbox"]],
                        "frame_index": int(a["frame_index"]),
                    })
                if len(recent_alarms) > 30:
                    recent_alarms = recent_alarms[-30:]

                with _state_lock:
                    version = int(_STATE.get("version", 0)) + 1
                _set_latest_jpeg(ann_jpeg)
                _update_state(
                    version=version,
                    processed=proc,
                    frame_index=idx,
                    elapsed=round(elapsed, 2),
                    measured_fps=round(proc / elapsed, 2),
                    confirmed_ids=resp.get("confirmed_ids", []),
                    alarms_recent=recent_alarms,
                    events_recent=recent_events,
                    tracks=resp.get("tracks", []),
                    has_alarm=bool(resp.get("has_alarm")),
                    num_tracks=int(resp.get("num_tracks", 0)),
                    num_detections=int(resp.get("num_detections", 0)),
                    last_elapsed_ms=float(resp.get("elapsed_ms", 0.0)),
                    timings=resp.get("timings", {}),
                    session_info=start_resp,
                )
            idx += 1

        if stop_event.is_set():
            _update_state(state="stopped", message="已停止")
        else:
            _update_state(state="finished", message=f"处理完成，共推理 {proc} 帧")
    except Exception as e:
        traceback.print_exc()
        _update_state(state="error", error=str(e), message=f"出错: {e}")
    finally:
        if cap is not None:
            cap.release()
        if session_id:
            try:
                client.stop_session(session_id)
            except Exception as e:
                print(f"[LOCAL] 关闭远端会话失败(忽略): {e}")


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(HTML_PATH.read_text(encoding="utf-8"))


@app.get("/api/videos")
def api_videos():
    return {"videos": _video_list()}


@app.get("/api/preview")
def api_preview(source: str):
    p = _video_path(source)
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise HTTPException(status_code=404, detail="无法打开视频")
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise HTTPException(status_code=404, detail="无法读取首帧")
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise HTTPException(status_code=500, detail="首帧编码失败")
    return Response(buf.tobytes(), media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/roi")
def api_get_roi(source: str):
    _video_path(source)
    p = _roi_file(source)
    if not p.is_file():
        return {"roi": [], "width": 0, "height": 0}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        pts = data.get("roi", []) if isinstance(data, dict) else data
        return {
            "roi": [[int(x), int(y)] for x, y in pts],
            "width": int(data.get("width", 0)) if isinstance(data, dict) else 0,
            "height": int(data.get("height", 0)) if isinstance(data, dict) else 0,
        }
    except Exception:
        return {"roi": [], "width": 0, "height": 0}


@app.post("/api/roi")
def api_save_roi(req: RoiReq):
    _video_path(req.source)
    if len(req.roi) < 3:
        raise HTTPException(status_code=400, detail="ROI 至少需要 3 个点")
    pts = [[int(x), int(y)] for x, y in req.roi]
    ROI_DIR.mkdir(parents=True, exist_ok=True)
    data = {"source": req.source, "roi": pts}
    if req.width > 0 and req.height > 0:
        data["width"], data["height"] = int(req.width), int(req.height)
    _roi_file(req.source).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"ok": True, "file": str(_roi_file(req.source)), "points": len(pts)}


@app.get("/api/health")
def api_health():
    try:
        remote = RemoteClient(REMOTE_URL).health(timeout=3.0)
        return {"ok": True, "remote_url": REMOTE_URL, "remote": remote}
    except Exception as e:
        return {"ok": False, "remote_url": REMOTE_URL, "error": str(e)}


@app.get("/api/state")
def api_state():
    return _snapshot()


@app.get("/api/frame")
def api_frame():
    with _state_lock:
        data = _latest_jpeg
    if not data:
        raise HTTPException(status_code=404, detail="暂无结果帧")
    return Response(data, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.post("/api/start")
def api_start(job: JobParams):
    global _worker_thread, _stop_event
    _validate_job(job)
    with _worker_lock:
        if _worker_thread is not None and _worker_thread.is_alive():
            raise HTTPException(status_code=409, detail="已有任务在运行，请先停止")
        _stop_event = threading.Event()
        _set_latest_jpeg(b"")
        with _state_lock:
            _STATE["version"] = 0
        _update_state(
            state="initializing",
            message="正在启动...",
            error="",
            source=job.source,
            session_id="",
            processed=0,
            frame_index=0,
            elapsed=0.0,
            measured_fps=0.0,
            confirmed_ids=[],
            alarms_recent=[],
            events_recent=[],
            tracks=[],
            has_alarm=False,
            num_tracks=0,
            num_detections=0,
            last_elapsed_ms=0.0,
        )
        _worker_thread = threading.Thread(
            target=_worker, args=(job, _stop_event), daemon=True
        )
        _worker_thread.start()
    return {"ok": True}


@app.post("/api/stop")
def api_stop():
    _stop_event.set()
    _update_state(message="正在停止...")
    return {"ok": True}


def main():
    global REMOTE_URL
    parser = argparse.ArgumentParser(description="Rail Sentry 本机控制台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--remote", default=REMOTE_URL, help="135 推理后端地址")
    args = parser.parse_args()
    REMOTE_URL = args.remote.rstrip("/")
    _update_state(remote_url=REMOTE_URL)
    print(f"[LOCAL] Web: http://{args.host}:{args.port}  -> remote {REMOTE_URL}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

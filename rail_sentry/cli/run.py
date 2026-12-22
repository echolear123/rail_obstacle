"""统一命令行入口：支持本地视频与 RTSP。

示例：
  python -m rail_sentry.cli.run --source test.mp4 --no-show --max-frames 5
  python -m rail_sentry.cli.run --source cam097698dd_merged.mp4 --proc-fps 3
  python -m rail_sentry.cli.run --source rtsp://127.0.0.1:8554/cam01 --roi-file data/rois/cam01.json --no-show
"""

import argparse
import os
import sys
from pathlib import Path

# 支持直接脚本运行（python rail_sentry/cli/run.py）与 -m 方式
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from rail_sentry.config import AppConfig  # noqa: E402
from rail_sentry.core.background import median_background  # noqa: E402
from rail_sentry.core.pipeline import DebrisPipeline  # noqa: E402
from rail_sentry.io.alarm_saver import AlarmSaver  # noqa: E402
from rail_sentry.io.recorder import VideoRecorder  # noqa: E402
from rail_sentry.io.viewer import Viewer  # noqa: E402
from rail_sentry.video.roi import (  # noqa: E402
    load_roi, parse_roi_str, save_roi, select_roi_polygon,
)
from rail_sentry.video.source import open_source  # noqa: E402


def derive_source_id(source: str) -> str:
    s = str(source)
    if s.lower().startswith(("rtsp://", "rtsps://")):
        import re
        s = re.sub(r"^rtsps?://", "", s)
        s = re.sub(r"[^0-9A-Za-z]+", "_", s).strip("_")
        return s[-80:] or "rtsp"
    return Path(s).stem or "video"


def build_parser():
    p = argparse.ArgumentParser(description="rail_sentry 路口异物检测（本地视频 / RTSP）")
    p.add_argument("--source", default="", help="本地视频路径或 rtsp://...（也可写在配置文件里）")
    p.add_argument("--config", default="", help="JSON 配置文件路径")
    p.add_argument("--model", default="", help="YOLO 权重路径（覆盖配置）")
    p.add_argument("--roi", default="", help='多边形坐标 "x1,y1;x2,y2;x3,y3"，传入后跳过手动选点')
    p.add_argument("--roi-file", default="", help="ROI JSON 文件，默认 data/rois/<source_id>.json")
    p.add_argument("--no-show", action="store_true", help="不弹结果窗口（ROI 手动选点窗口仍会弹出）")
    p.add_argument("--proc-fps", type=float, default=None, help="目标推理帧率，覆盖配置")
    p.add_argument("--save-video", default="", help="保存标注结果视频路径")
    p.add_argument("--alarm-dir", default="", help="报警截图目录，覆盖配置")
    p.add_argument("--no-alarm", action="store_true", help="关闭报警截图落盘")
    p.add_argument("--no-stab", action="store_true", help="关闭 ORB 前置防抖")
    p.add_argument("--verifier", default=None, choices=["xfeat", "akaze", "orb", "none"], help="二阶段纹理复核器")
    p.add_argument("--diff-backend", default=None, choices=["classic", "dinov2", "dinov3"], help="背景差分后端")
    p.add_argument("--dinov2-thresh", type=float, default=None, help="DINOv2 语义余弦距离阈值，默认 0.30")
    p.add_argument("--dinov2-size", type=int, default=None, help="DINOv2 推理尺寸（14 的倍数），默认 700")
    p.add_argument("--dinov2-input", default=None, choices=["current", "bg_fast"], help="DINOv2 差分输入：current=当前帧 vs 慢背景，bg_fast=快背景 vs 慢背景")
    p.add_argument("--dinov3-thresh", type=float, default=None, help="DINOv3 语义余弦距离阈值，默认 0.30")
    p.add_argument("--dinov3-size", type=int, default=None, help="DINOv3 推理尺寸（16 的倍数），默认 704")
    p.add_argument("--dinov3-layer", type=int, default=None, help="DINOv3 取特征层，默认 8")
    p.add_argument("--max-frames", type=int, default=None, help="仅处理前 N 个推理帧")
    p.add_argument("--cooldown", type=float, default=None, help="报警截图冷却秒数")
    p.add_argument("--alarm-min-sec", type=float, default=None, help="报警滑窗最短持续秒数（同一 track id），默认 10")
    p.add_argument("--alarm-hit-ratio", type=float, default=None, help="报警滑窗命中比例阈值，默认 0.8")
    p.add_argument("--alarm-max-count", type=int, default=None, help="同一障碍物最多连续报警次数，默认 3")
    p.add_argument("--absorb-alpha", type=float, default=None, help="达到报警上限后区域吸收进慢背景的 alpha，默认 0.05")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = AppConfig.load(args.config or None)

    if args.source:
        cfg.source = args.source
    if not cfg.source:
        raise SystemExit("缺少视频源：请使用 --source 或在配置文件中设置 source")
    if args.model:
        cfg.model.yolo_model = os.path.abspath(args.model)
    if args.proc_fps is not None:
        cfg.runtime.proc_fps = args.proc_fps
    if args.no_show:
        cfg.runtime.show = False
    if args.save_video:
        cfg.runtime.record_path = args.save_video
    if args.alarm_dir:
        cfg.alarm.save_dir = args.alarm_dir
    if args.no_alarm:
        cfg.alarm.enabled = False
    if args.no_stab:
        cfg.stab.enabled = False
    if args.verifier is not None:
        cfg.verifier.backend = args.verifier
    if args.diff_backend is not None:
        cfg.background.diff_backend = args.diff_backend
    if args.dinov2_thresh is not None:
        cfg.background.dinov2_thresh = args.dinov2_thresh
    if args.dinov2_size is not None:
        cfg.background.dinov2_infer_size = args.dinov2_size
    if args.dinov2_input is not None:
        cfg.background.dinov2_input = args.dinov2_input
    if args.dinov3_thresh is not None:
        cfg.background.dinov3_thresh = args.dinov3_thresh
    if args.dinov3_size is not None:
        cfg.background.dinov3_infer_size = args.dinov3_size
    if args.dinov3_layer is not None:
        cfg.background.dinov3_layer_idx = args.dinov3_layer
    if args.max_frames is not None:
        cfg.runtime.max_frames = args.max_frames
    if args.cooldown is not None:
        cfg.alarm.cooldown_sec = args.cooldown
    if args.alarm_min_sec is not None:
        cfg.alarm.min_duration_sec = args.alarm_min_sec
    if args.alarm_hit_ratio is not None:
        cfg.alarm.window_hit_ratio = args.alarm_hit_ratio
    if args.alarm_max_count is not None:
        cfg.alarm.max_count = args.alarm_max_count
    if args.absorb_alpha is not None:
        cfg.background.absorb_alpha = args.absorb_alpha

    source_str = cfg.source
    source_id = derive_source_id(source_str)
    src = open_source(source_str, cfg.rtsp)
    src.open()

    show_enabled = bool(cfg.runtime.show)
    viewer = Viewer(enabled=show_enabled)
    recorder = None
    pipeline = None
    proc_cnt = 0
    try:
        n_samples = cfg.background.init_sample_frames
        sample_step = cfg.background.init_sample_step

        # 1) 初始背景采样
        bg_frames = src.collect_frames(n_samples, sample_step)
        if not bg_frames:
            raise RuntimeError("无法读取视频帧，背景初始化失败")
        init_bg = median_background(bg_frames)
        print(f"[INFO] 背景初始化完成（采样 {len(bg_frames)} 帧）")

        # 2) 首帧用于 ROI 选点
        if not src.is_rtsp:
            src.rewind(0)
        ok, first_frame = src.read_raw()
        if not ok or first_frame is None:
            raise RuntimeError(f"无法读取首帧: {source_str}")
        if not src.is_rtsp:
            src.rewind(0)
        h, w = first_frame.shape[:2]

        # 3) ROI：命令行 > ROI 文件 > 交互选择（并保存）
        roi_file = args.roi_file or str(Path("data/rois") / f"{source_id}.json")
        roi = None
        if args.roi:
            roi = parse_roi_str(args.roi)
        elif os.path.isfile(roi_file):
            roi = load_roi(roi_file)
            print(f"[INFO] 从文件加载 ROI: {roi_file}")
        elif show_enabled:
            roi = select_roi_polygon(first_frame, title=f"ROI {source_id}")
            save_roi(roi_file, roi, source=source_str, width=w, height=h)
            print(f"[INFO] ROI 已保存: {roi_file}")
        else:
            raise SystemExit("未找到 ROI：请使用 --roi / --roi-file，或在显示模式下首次运行手动框选")

        # 4) 构建流水线与各 IO 组件
        pipeline = DebrisPipeline(cfg)
        pipeline.set_roi(roi, init_bg)

        alarm_saver = None
        if cfg.alarm.enabled:
            alarm_saver = AlarmSaver(
                cfg.alarm.save_dir, source_id,
                cooldown_sec=cfg.alarm.cooldown_sec,
                save_crop=cfg.alarm.save_crop,
                save_raw=cfg.alarm.save_raw,
            )

        proc_fps = cfg.runtime.proc_fps
        if cfg.runtime.record_path:
            if src.is_rtsp:
                fps_out = proc_fps
            else:
                step = max(1, int(round((src.fps or 25.0) / max(proc_fps, 0.1))))
                fps_out = src.fps / step
            recorder = VideoRecorder(cfg.runtime.record_path, fps_out, (w, h))
            print(f"[INFO] 标注视频将保存至: {cfg.runtime.record_path} (fps={fps_out:.2f})")

        if show_enabled:
            print("[INFO] 开始检测：按 T 暂停并重画 ROI（本地视频），按 q 退出")

        try:
            for pkt in src.iter_frames(proc_fps):
                if pkt.reset:
                    # RTSP 重连：重新采样背景并重置防抖/状态机，ROI 保持不变
                    new_frames = src.collect_frames(n_samples, sample_step)
                    if new_frames:
                        pipeline.set_roi(roi, median_background(new_frames))
                        print("[INFO] RTSP 重连后已重新初始化背景/防抖/状态机")
                    continue

                res = pipeline.process(pkt.frame)
                proc_cnt += 1

                if alarm_saver is not None:
                    for alarm in res.alarms:
                        alarm_saver.maybe_save(res.ann, res.frame, alarm)

                if recorder is not None:
                    recorder.write(res.ann)

                key = viewer.show(res.ann)
                if key == ord("q"):
                    break
                if key in (ord("t"), ord("T")) and not src.is_rtsp:
                    pos = src.position
                    new_roi = select_roi_polygon(res.frame, title="Redraw ROI")
                    new_frames = src.collect_frames(n_samples, sample_step)
                    src.rewind(pos)
                    if new_frames:
                        pipeline.set_roi(new_roi, median_background(new_frames))
                    else:
                        pipeline.set_roi(new_roi)
                    roi = new_roi
                    seg_file = roi_file.replace(".json", f"_f{pkt.index}.json")
                    save_roi(seg_file, new_roi, source=source_str, width=w, height=h)
                    print(f"[INFO] 帧 {pkt.index}: ROI 已更新，背景/防抖/状态机已重置（ROI 另存 {seg_file}）")

                if cfg.runtime.max_frames > 0 and proc_cnt >= cfg.runtime.max_frames:
                    break
        except KeyboardInterrupt:
            print("[INFO] 用户中断")
    finally:
        src.close()
        if recorder is not None:
            recorder.close()
        viewer.close()
        if pipeline is not None:
            print(f"[INFO] 处理完成: 推理 {proc_cnt} 帧, 确认异物 {len(pipeline.confirmed_ids)} 个 "
                  f"(IDs={sorted(pipeline.confirmed_ids)})")


if __name__ == "__main__":
    main()

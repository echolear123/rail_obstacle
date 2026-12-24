# rail_sentry_package

铁路/道路异物检测 Demo：本机 `local_web` 负责读视频、ROI、参数和结果展示；135 服务器 `remote_backend` 纯推理后端。当前流水线为极简物理+双滑窗架构（已移除 DINOv3 复核）。

## 目录结构

```
rail_sentry_package/
├─ rail_sentry/
│  ├─ config.py                 # Model/Background/Temporal/Alarm/Runtime/Rtsp 配置
│  ├─ configs/default.json
│  ├─ core/
│  │  ├─ detector.py            # YOLO 人/车检测 + 动态掩码（框下扩展倒影）
│  │  ├─ math_tools.py          # PerspectiveScaleField / SimpleSlowBackground / SlidingGrid
│  │  ├─ noise_filter.py        # SlidingWindowTracker（空间 ID + 短/长真滑窗）
│  │  ├─ pipeline.py            # DebrisPipeline
│  │  └─ types.py
│  ├─ cli/run.py
│  └─ weights/                  # yolo26n.pt；dinov3 权重暂留但代码不再使用
├─ remote_backend/app.py        # 135 纯推理 FastAPI 后端
├─ local_web/                   # 本机控制与 Web 页面
└─ README.md
```

## 当前流水线

1. **YOLO 整帧动态掩码**：检测人/车等类别 `[0,1,2,3,5,6,7]`，框外扩 `yolo_dilate_px`、框底额外扩展 `0.35×`；当前帧与上一帧掩码合并为 `guard_mask`，同时排除前景检测与背景更新。
2. **GPU 抗微抖单慢背景** `SimpleSlowBackground`：
   - 冷启动 3 帧安静像素就绪（只补方差，不覆盖中值底图）；
   - 仅平移均值的全局亮度补偿（±35 限幅）+ 过曝屏蔽；
   - `±patch_shift_px` 3×3 平滑块匹配马氏距离；全局突变超 `global_shift_ratio` 暂停出框；
   - `update()` 原地更新均值/方差。
3. **双层真滑窗**：
   - GPU `SlidingGrid`：细网格 `cell_px=4` 的 `hit_buf[W,gh,gw]` 真滑窗（无 `L` 惯性累加），3×3 膨胀容忍 1 cell，遮挡冻结，单次 D2H 提取连通域并计算真实前景占比 `fg_ratio`；
   - CPU `SlidingWindowTracker`：Active/Dormant 空间 ID（TTL 25s），首帧预填对齐；短窗滞回判稳，长窗命中率 ≥ `alarm.window_hit_ratio` 才确报；遮挡帧完全冻结。
4. **状态输出**：`Confirmed + alarm_ready`（红框报警）、`Confirmed`（橙框预警）、`Rejected`（隐藏并放行背景吸收）；仅 `Candidate/Confirmed` 冻结慢背景更新。

## 主要参数（`rail_sentry/config.py` / `configs/default.json`）

- `background`：`diff_thresh=9`、`min_debris_area=8`、`bg_slow_alpha=0.002`、`yolo_dilate_px=20`、`global_shift_ratio=0.55`、`overexp_luma=245.0`、`patch_shift_px=2`
- `temporal`：`short_win_frames=4`、`short_hit_ratio=0.25`、`short_exit_ratio=0.0`、`grid_inst_pos_frac=0.06`、`track_fg_hit_ratio=0.08`、`consec_miss_reset=5`、`dormant_ttl_sec=25`、`match_dist_px=28`、`occ_guard_ratio=0.15`
- `alarm`：`min_duration_sec=2.5`、`window_hit_ratio=0.40`

## 运行方式

本机 Web：`http://127.0.0.1:8000`；135 后端：`http://192.168.1.135:18080`（通过 `CUDA_VISIBLE_DEVICES=3` 启动 uvicorn）。

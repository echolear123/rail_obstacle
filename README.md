# Rail Sentry 铁路/道路异物检测 Demo 说明

当前版本是「**本机控制 + 135 GPU 推理**」的解耦 Demo，算法基于四个数学工具构成极简 4 段式闭环：

> **YOLO 纯检测掩码 → 像素级异方差背景（均值+方差）与马氏距离 → 成像物理证据（对数梯度/色度/软增量）→ Log-Odds 空间网格证据累积 → DINOv3 按需局部复核 / 滑窗报警**

本机不跑模型，只负责视频读取、抽帧、ROI 管理、参数下发、结果展示和报警截图落盘；135 只负责纯推理，不读写视频、不弹窗、不落盘。

---

## 1. 目录结构

```text
rail_sentry_package/
├── local_web/                      # 本机控制逻辑 + Web 页面（http://127.0.0.1:8000）
│   ├── app.py                      # FastAPI 控制端：视频/抽帧/ROI/任务/报警截图
│   ├── remote_client.py            # 135 推理后端 HTTP 客户端
│   └── static/index.html           # 单页控制台
├── remote_backend/
│   └── app.py                      # 135 推理服务（FastAPI，uvicorn :18080）
├── rail_sentry/                    # 核心算法包
│   ├── config.py                   # 配置 dataclass、默认值、JSON 读写
│   ├── configs/default.json        # 默认配置
│   ├── cli/run.py                  # 命令行入口（本地视频/RTSP 直跑）
│   ├── core/
│   │   ├── math_tools.py           # 四大数学工具：透视尺度场 / 异方差背景 / 成像物理证据 / Log-Odds 网格
│   │   ├── detector.py             # YOLO 纯检测（predict）生成动态目标掩码
│   │   ├── verifier.py             # DINOv3 二阶段局部语义复核（DinoVerifier，含批量复核与透视裁剪）
│   │   ├── pipeline.py             # 极简 4 段式主流水线
│   │   └── types.py                # Alarm / FrameResult 等数据结构
│   ├── video/                      # 视频源读取（文件/RTSP）、ROI 存取
│   ├── io/                         # 报警截图、录制器、查看器
│   └── weights/                    # 模型权重（不纳入 Git）
│       ├── yolo26n.pt
│       └── dinov3/vit_small_patch16_dinov3_lvd1689m/model.safetensors
├── data/
│   ├── rois/<视频名>.json           # 本机保存的 ROI 多边形
│   └── alarms/<视频名>/             # 本机报警截图
├── test.mp4
└── cam097698dd_merged.mp4
```

权重文件较大，未提交到 GitHub；部署时需随项目放到 `rail_sentry/weights/` 下。

---

## 2. 系统架构与调用关系

```text
本机 local_web :8000                         135 推理后端 :18080
┌─────────────────────────────┐              ┌──────────────────────────────┐
│ 读取本地视频、按 proc_fps 跳帧 │              │ FastAPI (remote_backend.app) │
│ 采样初始化背景帧（10 帧）      │──HTTP/JSON──▶│ /api/session/start           │
│ 缩放工作分辨率（默认长边 960）  │              │   解码 init_frames → 中值底图  │
│ 发送每帧 JPEG(75)             │              │   建 DebrisPipeline / 会话    │
│ 接收 tracks / alarms 坐标     │◀─────────────│ /api/session/frame           │
│ 本机绘制 ROI/轨迹/报警横幅      │              │   执行 5 段式检测             │
│ 本机保存报警截图               │              │   返回 tracks/alarms/timings  │
│ 提供 Web 参数/暂停/快进控制     │              │ /api/session/stop            │
└─────────────────────────────┘              └──────────────────────────────┘
```

- 135 后端不再返回标注 JPEG（`jpeg` 字段为空），标注绘制和编码都在本机完成，避免大图回传。
- 本机 `local_web` 保留视频所有权；135 只接收工作分辨率的 JPEG 帧。
- DINOv3 模型在 135 启动/创建会话时加载到 GPU；本机不加载模型。

---

## 3. 当前极简流水线（四个数学工具）

入口：`rail_sentry/core/pipeline.py::DebrisPipeline.process()`，所有时间参数按 `proc_fps` 换算成推理帧数；数学工具集中在 `rail_sentry/core/math_tools.py`。

### Step 0：初始化背景与异方差建图

- 本机在视频起始帧（或暂停/快进后的 `start_frame`）按 `init_sample_step=2` 抽取 `init_sample_frames=10` 帧，缩放到工作分辨率后发送给 135。
- 135 对 10 帧逐像素取中值得到干净底图（`median_background`，`float32`），初始化 `HeteroscedasticBackground(init_bg, init_stable_frames=3)`。
- 背景逐像素维护均值 `μ` 与方差 `σ²`（初始 `σ²=25`）；`feed_init()` 只在无车且相邻帧差 ≤10 的安静像素上累计，满 3 帧后该像素 `ready_mask=1` 才参与检测。

### Step 1：YOLO 纯检测动态目标掩码

- `YoloDetector.detect()` 使用 `model.predict(..., classes=[0,1,2,3,5,6,7], conf=0.25, half=True)`，**不使用 ByteTrack 跟踪**。
- 所有车/人等动态目标框按 `yolo_dilate_px=20` 外扩，并把框向下额外扩展 `0.35 × 框高`（覆盖车尾倒影/车灯反光），生成 `yolo_mask`。
- 当前帧 `yolo_mask` 与上一帧并集得到 `guard_mask`（遮挡冻结区，防车尾残影）。
- 有效路面：`valid_mask = ROI掩码 & ~当前帧 yolo_mask`。

### Step 2：异方差背景与马氏距离

`rail_sentry/core/math_tools.py::HeteroscedasticBackground`：

- `mahalanobis_map()`：`Z(x,y) = max_c |I − μ| / sqrt(σ² + 5.5²)`，黄线/铁轨/字幕等 1px 微抖边缘的方差自然变大、自动降权，不再满屏碎框；
- 平坦水泥/红砖路面方差小，低对比度小石子依然高信噪比浮现；
- `detect_mask = valid_mask & ready_mask`；
- 更新：仅已就绪像素，`bg_slow_alpha=0.002` 更新均值，方差以 `min(0.05, 3α)` 的速率适应微抖/夜间噪点并截断防发散。

### Step 3：成像物理证据 `compute_physical_evidence()`

- `z_thresh = max(2.2, diff_thresh / 5.6)`（网页帧差阈值默认 18 → 马氏距离阈值 3.2）。
- 对数空间梯度差：查表 `ln(I+4)` 后做 Sobel；均匀阴影满足 `I = k·B` → `ln(I)=ln(B)+const`，对数梯度差为 0；深色小石子边界梯度差大，不被阴影逻辑误杀。
- Lab 色度差与明暗方向用于区分有色异物与均匀阴影。
- 均匀阴影判定：`ΔL < -6` 且 `ab_diff < 10` 且 `log_grad_diff < 0.35`。
- 输出软证据增量图 `delta_map ∈ [-1.5, +1.0]`（无一票否决）：
  - 强前景（`z ≥ z_thresh` 且梯度差 ≥0.28 或色度差 ≥10 或 `z ≥ 1.6×z_thresh`）：`+1.0`；
  - 弱前景（`z ≥ 0.65×z_thresh` 或梯度差 ≥0.45）：`+0.15`；
  - 均匀阴影：`-0.3`；正常背景：`-1.5`；`detect_mask` 外：`0`。

### Step 4：Log-Odds 空间网格证据累积 + DINOv3 按需复核

`rail_sentry/core/math_tools.py::LogOddsEvidenceGrid`：

- 固定细网格 `cell_px=4`，证据 `L ∈ [0, 1.25 × alarm_L]`；
- `update_grid()`：只在 `valid_mask & ~guard_mask` 网格上累加 `delta_map`（车辆/行人遮挡区直接冻结，车走后无缝继续累积）；
- 阈值：`confirm_L = max(1.5, confirm_sec × proc_fps × 0.75)`、`alarm_L = max(confirm_L + 1, min_duration_sec × proc_fps × 0.75)`；默认 3fps 下 `confirm_L=2.25`、`alarm_L=22.5`；
- 提取：`L ≥ confirm_L` 的网格经 3×3 闭运算后取连通域，面积用 `PerspectiveScaleField.min_area_at(cy, min_debris_area)` 校验：透视尺度 `s(y)` 从远端 `0.55` 线性到近端 `1.45`，面积阈值乘 `s²`，下限 16px；
- ID 分配：区域与已有轨迹按空间重叠 / 中心距 ≤24px 关联；只有攒满网格证据的新连通区域出现时才分配正式 `track_id`，瞬态噪点攒不到 `confirm_L`，不会再刷爆 ID；
- DINOv3 复核：同一框分别裁当前帧与 `bg_u8`，缩放到 224×224，`DinoVerifier.verify_batch()` 拼成 batch=2N 一次 GPU 前向；裁剪外扩半径由 `PerspectiveScaleField.crop_pad_at(y, bw, bh, 0.75)` 控制（远端紧凑、近端宽上下文）；
- 复核间隔 `verify_recheck_sec × proc_fps`，已 `Confirmed` 放宽 3 倍；单帧最多复核 6 个框；`score ≥ dinov3_thresh=0.15` → `Confirmed`，否则 `Rejected` 并把该区域 `L` 压回 `confirm_L`。

### Step 5：报警与异方差背景更新

- 报警触发：`status == "Confirmed"` 且区域峰值 `peak_L ≥ alarm_L`；
- 达标后输出 `res.alarms`，本机绘制红框 `OBSTACLE` + 顶部报警横幅 + 报警记录，并按 `AlarmSaver` 冷却时间（默认 30s）保存截图到 `data/alarms/<视频名>/`；
- 未达报警门槛的已确认/候选轨迹由本机画橙框 `TRACK`；
- 背景更新：`bg.update()` 只在 `valid_mask` 内、且排除所有非 `Rejected` 轨迹框的像素上执行（候选/确认目标区域冻结，被 DINO 拒识的光影/误报区域缓慢吸收）。

> 旧版 `diff.py` / `shadow.py` / `state_machine.py` / `background.py` 已被 `core/math_tools.py` 四个数学工具整体替代；`max_miss_sec`、`max_occlusion_sec`、`occ_overlap_thresh` 等旧参数不再参与主流水线。

---

## 4. 本机 Web 控制台用法

启动：

```powershell
cd d:\poject\rail_sentry_package
python -m local_web.app --host 127.0.0.1 --port 8000 --remote http://192.168.1.135:18080
```

浏览器打开：<http://127.0.0.1:8000>

### 4.1 页面参数

页面保留的常用参数：

| 参数 | 默认 | 作用 |
|---|---|---|
| 测试视频 | `test.mp4` | 从项目根目录 mp4 列表选择 |
| `proc_fps` | 3 | 目标推理帧率（跳帧后每秒处理帧数） |
| 推理长边 | 960 | 本机等比缩放到该长边后发 135；0 为原图 |
| DINOv3 复核阈值 | 0.15 | 二阶段余弦距离阈值 |
| 帧差阈值 | 18 | 映射为异方差马氏距离阈值 `z_thresh = max(2.2, diff_thresh / 5.6)` |
| 最小异物面积 | 40 | 网格连通区基础面积阈值，按透视尺度 `s(y)²` 缩放（下限 16px） |
| 报警最短持续(s) | 10 | 换算为 `alarm_L = min_duration_sec × proc_fps × 0.75`，区域峰值证据达标才报警 |
| 本地保存报警截图 | 勾选 | 报警时保存截图到 `data/alarms/` |

以下内部参数当前固定使用默认值（不再显示在页面，仍可通过 `rail_sentry/configs/default.json` 或代码调整）：

- `yolo_conf=0.25`、`yolo_dilate_px=20`、`dinov3_layer_idx=8`
- `init_sample_frames=10`、`init_sample_step=2`
- 证据网格：`cell_px=4`、`confirm_L = confirm_sec × proc_fps × 0.75`（默认 2.25）、`alarm_L = min_duration_sec × proc_fps × 0.75`（默认 22.5）
- `verify_recheck_sec=1.0`、`bg_slow_alpha=0.002`
- 服务端 `max_frames=0`（完整视频）

### 4.2 ROI 绘制

- 视频加载后左侧画布显示首帧；**左键加点、右键撤销、至少 3 点**。
- 支持「清空」「全图 ROI」。
- ROI 保存到本机 `data/rois/<视频名>.json`，按原视频分辨率保存；推理时自动按 `推理长边` 缩放同步。

### 4.3 检测、暂停、重画 ROI、继续

- **开始检测**：采样背景帧 → 启动 135 会话 → 从起始帧按 proc_fps 推理。
- **暂停并重画 ROI**：
  1. 本机停止当前 worker，接口等待并返回当前 `resume_frame`；
  2. 左侧 ROI 画布自动切到**暂停时的源帧画面**并清空旧 ROI；
  3. 按新场景重新绘制 ROI；
  4. 点击 **继续检测（应用新 ROI）**；
  5. 以目标 `start_frame` 创建**全新 135 会话**，重新采样背景并重建状态机/报警状态。
- **停止**：结束任务并回到空闲。

### 4.4 快进 / 后退

- 按钮：**« 后退10s** / **前进10s »**。
- **运行中**点击：停止当前任务 → 从当前进度 ±10s 得到目标帧 → 自动清空旧后端会话/状态机/背景 → 保持当前 ROI 从目标帧自动继续检测。
- **暂停中 / 未开始时**点击：移动暂停帧位置 → 自动加载目标帧预览并清空 ROI → 重新画 ROI 后点击继续检测。
- 切换视频会重置快进/后退的基准帧。

---

## 5. 135 后端部署与运行

当前后端目录：`/data/wwwroot/test/detect_v1/rail_system`

环境：`/data/anaconda3/envs/cv_detect`（Python 3.10、torch 2.5.1+cu121、ultralytics、opencv 等；不额外安装/删除服务器包）。

启动命令（示例，`CUDA_VISIBLE_DEVICES` 按需指定 GPU）：

```bash
cd /data/wwwroot/test/detect_v1/rail_system
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. \
  nohup /data/anaconda3/envs/cv_detect/bin/python -m uvicorn \
  remote_backend.app:app --host 0.0.0.0 --port 18080 \
  > logs/inference.log 2>&1 < /dev/null &
echo $! > logs/inference.pid
```

后端接口：

| 接口 | 方法 | 说明 |
|---|---|---|
| `/health` | GET | 后端健康状态、设备、会话状态 |
| `/api/session/start` | POST | 传 `config/roi/init_frames`（base64 JPEG），建背景与会话 |
| `/api/session/frame` | POST | 传 `session_id/frame_jpeg/frame_index`，返回 `tracks/alarms/confirmed_ids/timings`，不返回标注图 |
| `/api/session/stop` | POST | 释放会话 |

当前部署验证：本机 Web 端口 `8000`，135 后端端口 `18080`；测试视频默认 `test.mp4`，`cam097698dd_merged.mp4` 为多场景拼接长视频。

---

## 6. 本机 API 速查（local_web）

| 接口 | 方法 | 说明 |
|---|---|---|
| `/` | GET | 控制台页面 |
| `/api/videos` | GET | 根目录测试视频列表（含 fps/帧数/分辨率） |
| `/api/preview?source=xxx&frame=N` | GET | 获取指定帧预览（不传 frame 为第 0 帧） |
| `/api/roi?source=xxx` | GET/POST | 读取/保存 ROI JSON |
| `/api/health` | GET | 本机+135 健康检查 |
| `/api/state` | GET | 当前任务状态、进度、耗时、确认 IDs、报警记录 |
| `/api/frame` | GET | 最新本机标注 JPEG |
| `/api/start` | POST | 启动任务；`start_frame` 可指定从源帧 N 开始 |
| `/api/stop` | POST | 停止 worker 并返回 `resume_frame`（用于暂停定位） |

默认本机输出：

- ROI：`data/rois/<视频名>.json`
- 报警截图：`data/alarms/<视频名>/`
- 135 会话日志：`/data/wwwroot/test/detect_v1/rail_system/logs/inference.log`

---

## 7. 已删除/不再使用的旧实验内容

以下模块已清理，不在当前运行链路中：

- XFeat / AKAZE / ORB 二阶段纹理复核与 `weights/xfeat_hub/`
- DINOv2 模型与差分、DINOv3 逐帧背景差分（仅保留 DINOv3 局部复核 `DinoVerifier`）
- ResNet34 实验差分分支、`scripts/test_resnet_patch_depth.py`
- ORB 前置电子防抖 `stabilizer.py`
- 双背景 `bg_fast`（只保留单慢背景 `bg_slow`）
- ByteTrack 跟踪（YOLO 仅 `predict()` 生成掩码）
- 旧版传统差分/状态机模块：`diff.py`（Lab+ZNCC 差分）、`shadow.py`、`state_machine.py`（框级 MOT+波形补丁）、`background.py`（已由 `core/math_tools.py` 四个数学工具替代）
- 报警次数上限 / 吸收背景 alpha / 原背景记录恢复逻辑
- 服务端画框和标注大图回传（改由本机绘制）
- 旧示例配置 `example_dinov2.json`、`example_dinov3.json`

---

## 8. 已知注意事项

1. **小目标阈值**：`min_debris_area` 默认 40，由 `PerspectiveScaleField` 按 y 轴透视缩放（下限 16px），小石子不再被大面积阈值过滤；黄线/铁轨/字幕等边缘由异方差马氏距离自动降权，误报由软证据累积 + DINOv3 复核抑制。若某场景小石子仍漏检，优先在网页调低帧差阈值（如 18→14）或最小异物面积。
2. **cam 拼接视频**：`cam097698dd_merged.mp4` 由多个场景拼接，不同片段背景/机位可能不同；建议到新片段时使用「暂停并重画 ROI」，不要沿用上一段 ROI。
3. **首次报警时间**：确认约 1s 后出现橙/红轨迹框，但需满足 10s 滑窗且命中率 80% 才触发报警，因此真正报警会比障碍物出现晚约 10s；这是当前业务规则，不是漏检。
4. **权重**：仓库未包含 `.pt` / `.safetensors` 模型权重；换机器部署时需确认 `rail_sentry/weights/yolo26n.pt` 与 `rail_sentry/weights/dinov3/.../model.safetensors` 存在。
5. **代码同步**：当前本地代码可能领先 GitHub，如更新远端请检查 `git status` 后提交；未提交的测试图片 `obs00001/2/3.jpg` 可按需保留或删除。

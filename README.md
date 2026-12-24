# Rail Sentry 铁路/道路异物检测 Demo 说明

当前版本是「**本机控制 + 135 GPU 推理**」的解耦 Demo，算法基于四个数学工具构成极简 4 段式闭环：

> **YOLO 纯检测掩码 → LUT 全局光度对齐 + 单高斯异方差背景（马氏距离 + 符号交替振荡抑制）→ 成像物理证据（对数梯度 + 局部 ZNCC + 色度 + 软增量）→ Log-Odds 空间网格证据累积 → DINOv3 局部光度对齐复核 / 滑窗报警**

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
│   │   ├── math_tools.py           # 核心数学工具：透视尺度 / LUT 光度对齐 / 单高斯背景 / 物理证据 / Log-Odds 网格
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
│ 本机绘制 ROI/轨迹/报警横幅      │              │   执行 4 段式检测             │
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

> 当前已升级为 **统一概率框架（L0/L1/L2/L3）**：ROI 内 GPU 运行 `AdaptiveDualBackground`（粗格子 16px 光质置信度 `c_g`/`w_obs` + 冷启动干净建图 + 全局曝光挂起 + 大面积偏移自愈 + 区域自适应快慢双背景）→ `compute_physical_llr`（GPU 对数梯度/7×7 ZNCC/YCrCb 四象限连续似然比 LLR）→ `LogOddsEvidenceGrid`（细网格 `cell_px=4`，`L∈[0,6]`，正/负证据分离池化）→ `SpatialNoiseFilter`（空间持久化 ID + 对象级贝叶斯递推 + DINOv3 按级别调度注入）。外部 HTTP 协议不变，通过 `status/alarm_ready` 无缝映射：L3 确报=`Confirmed+alarm_ready`，L2 预警=`Confirmed`，L1 观察=`Candidate`，L0 忽略/噪点=`Rejected`；`GridTrack` 保留 `level/prob/lane/tile_conf/mean_llr` 字段，`Alarm.score=prob`。

> **GPU 化实现（保持算法逻辑与参数不变）**：YOLO 仍在整帧检测；生成 `yolo_mask/guard_mask` 后立即裁剪 ROI 外接矩形 `(rx1,ry1,rx2,ry2)`，`AdaptiveDualBackground` / `roi_mask` / `LogOddsEvidenceGrid` 只在裁剪尺寸 `(rh,rw)` 上初始化；帧与掩码每帧一次性上传 GPU，背景→证据→网格→背景更新全程在 GPU Tensor 上运行（无 CUDA 时自动回退 CPU），`extract_and_verify()` 开头仅做一次小网格 `L` 与 `(L≥confirm_L)` 的 GPU→CPU 同步；DINOv3 仅当 `to_verify` 非空时才从 GPU 背景按候选框外扩区域切片拷出 uint8，框坐标加回 `(rx1,ry1)` 后在原分辨率帧上裁剪复核。

### Step 0：初始化背景与异方差建图

- 本机在视频起始帧（或暂停/快进后的 `start_frame`）按 `init_sample_step=2` 抽取 `init_sample_frames=10` 帧，缩放到工作分辨率后发送给 135。
- 135 对 10 帧逐像素取中值得到干净底图（`median_background`，`float32`），初始化 `HeteroscedasticBackground(init_bg, init_stable_frames=3)`。
- 背景回退为单高斯：逐像素维护均值 `μ` 与方差 `σ²`（初始 `σ²=25`）；另维护极轻量的相邻帧差符号交替计数 `osc_count`，只抑制真正反复闪烁的灯光/水波（静止异物落下只跳变一次，不触发）。
- `feed_init()` 只用无车且相邻帧差 ≤10 的安静像素补齐未就绪像素的方差（不覆盖中值主分量），满 3 帧后该像素 `ready_mask=1` 才参与检测。

### Step 1：YOLO 纯检测动态目标掩码

- `YoloDetector.detect()` 使用 `model.predict(..., classes=[0,1,2,3,5,6,7], conf=0.25, half=True)`，**不使用 ByteTrack 跟踪**。
- 所有车/人等动态目标框按 `yolo_dilate_px=20` 外扩，并把框向下额外扩展 `0.35 × 框高`（覆盖车尾倒影/车灯反光），生成 `yolo_mask`。
- 当前帧 `yolo_mask` 与上一帧并集得到 `guard_mask`（遮挡冻结区，防车尾残影）。
- 有效路面：`valid_mask = ROI掩码 & ~当前帧 yolo_mask`。

### Step 2：GPU 全局光度对齐 + 单高斯马氏距离 + 符号交替振荡抑制

- `align_frame_photometry()`：GPU Tensor 上在 `detect_mask` 内按 `stride=4` 隔点抽样求各通道均值/std（尺度），张量运算完成线性对齐（gain 限幅 `[0.75, 1.35]`）；仅统计“对齐之后”偏离 >14 的 ROI 像素占比，超过 `global_shift_ratio=0.35` 才判为 `is_global_shift`（全程不调用 `.item()`）。
- `mahalanobis_map()`：`Z(x,y) = max_c |I − μ| / sqrt(σ² + 5.5²)`，黄线/铁轨/字幕等 1px 微抖边缘方差自然变大、自动降权。
- `oscillation_mask()`：相邻帧差正负符号交替计数（`sign(I_t−I_{t−1})·sign(I_{t−1}−I_{t−2}) < 0`），静止异物落下只跳变一次不触发，只有反复闪烁的灯光/水波才累积输出掩码。
- 背景状态（`mean/var/ready_mask/_prev_frame/_prev_gray`）全部常驻 GPU；`update_slow()` 用浮点掩码原地 `mean.add_()` / `var.mul_().add_()` 更新，不做布尔花式索引拷贝。
- `detect_mask = valid_mask & ready_mask`。

### Step 3：成像物理证据 `compute_physical_evidence()`

- `z_thresh = max(2.2, diff_thresh / 5.6)`（网页帧差阈值默认 18 → 马氏距离阈值 3.2）。
- GPU 卷积：预注册 3×3 高斯核与 Sobel 核，用 `F.conv2d` 完成高斯模糊与对数空间（`ln(I+4)`）梯度差；均匀阴影满足 `I = k·B` → 对数梯度差为 0。
- GPU 逐像素灰度 `L = 0.114B + 0.587G + 0.299R` 与 YCrCb 色度差替代 CPU `cvtColor(BGR2LAB)`；5 次 `F.avg_pool2d(kernel=7,stride=1,padding=3,replicate)` 计算 7×7 局部 ZNCC 与背景局部标准差，平坦低方差块视为结构一致。
- 纯光照判定 `is_illum_only`：仅当背景局部标准差 ≥6（路面原本有清晰纹理）且 `ZNCC ≥ zncc_thresh=0.72`、`|ΔL| > 6`、`ab_diff < 12`、`log_grad_diff < 0.35` 时成立；平坦路面上的低纹理块不判纯光照。
- 变亮/变暗不对称：变亮区（`ΔL > 6`）严格拦截，强前景必须 `z ≥ z_thresh` 且（`ZNCC < zncc_thresh` 或 `log_grad_diff ≥ 0.35`）且非过曝；变暗区（`ΔL < -6`）在 `z ≥ 1.5×z_thresh` 或 `log_grad_diff ≥ 0.45` 时允许强前景，不被纯光照负分一刀切。
- 中性/异色区强前景需 `z ≥ z_thresh` 且（ZNCC 低 / 梯度高 / `ab_diff ≥ 14`）；弱前景 `z ≥ 0.8×z_thresh` 且 `ZNCC < zncc_thresh + 0.08` → `+0.15`。
- 软证据：正常背景 `-0.8`（温和衰减，避免 4×4 网格淹没小目标）、均匀光照 `-0.5`、强前景 `+1.0`；振荡掩码区域压到 ≤ `-0.6`；`is_global_shift` 时本帧全图禁止正累积（`delta ≤ 0`）。

### Step 4：Log-Odds 空间网格证据累积 + DINOv3 按需复核

`rail_sentry/core/math_tools.py::LogOddsEvidenceGrid`：

- 固定细网格 `cell_px=4`，证据 `L ∈ [0, 1.25 × alarm_L]` 常驻 GPU；`update_grid()` 用 `F.interpolate(..., mode="area"/"nearest")` 在 GPU 原地累加/裁剪；
- `extract_and_verify()` 开头只做唯一一次小网格 GPU→CPU 同步，把 `(L ≥ confirm_L)` 掩码与 `L` 拷回 CPU 做 `cv2.connectedComponentsWithStats`；轨迹 `bbox` 加回 `origin=(rx1,ry1)` 还原为全幅坐标；
- 拒识压低证据时直接修改 GPU 上 `self.L[gy1:gy2, gx1:gx2].clamp_(max=0.25×confirm_L)`；
- 阈值：`confirm_L = max(1.5, confirm_sec × proc_fps × 0.75)`、`alarm_L = max(confirm_L + 1, min_duration_sec × proc_fps × 0.75)`；默认 3fps 下 `confirm_L=2.25`、`alarm_L=22.5`；
- 提取：`L ≥ confirm_L` 的网格经 3×3 闭运算后取连通域，面积用 `PerspectiveScaleField.min_area_at(cy, min_debris_area)` 校验：透视尺度 `s(y)` 从远端 `0.55` 线性到近端 `1.45`，面积阈值乘 `s²`，下限 16px；
- ID 分配：区域与已有轨迹按空间重叠 / 中心距 ≤24px 关联；只有攒满网格证据的新连通区域出现时才分配正式 `track_id`；
- DINOv3 复核：仅当 `to_verify` 非空时才从 GPU 背景切片拷出候选框并集外扩区域转 uint8；同一框在原分辨率帧与背景切片上裁剪，先由 `_align_crop_to_bg()` 用框外环带统计量把当前 crop 线性对齐到背景 crop（gain 限幅 `[0.8, 1.25]`），再缩放到 224×224；`verify_batch()` 拼成 batch=2N 一次 GPU 前向，返回 `(ok, score)`；
- 外扩半径由 `PerspectiveScaleField.crop_pad_at(y, bw, bh, 0.75)` 控制；复核间隔 `verify_recheck_sec × proc_fps`，已 `Confirmed` 放宽 3 倍；单帧最多复核 6 个框；
- 单次通过（`confirm_verify_hits=1`）即置 `Confirmed`；单次拒识保持 `Candidate`（区域继续冻结不吸收），只有同一轨迹连续 2 次被拒识才置 `Rejected`、压低区域 `L` 并允许背景吸收。

### Step 5：报警与背景更新

- 报警触发：`status == "Confirmed"` 且区域峰值 `peak_L ≥ alarm_L`，`Alarm.score` 写入最近一次 DINOv3 分数；
- 达标后输出 `res.alarms`，本机绘制红框 `OBSTACLE` + 顶部报警横幅 + 报警记录，并按 `AlarmSaver` 冷却时间（默认 30s）保存截图到 `data/alarms/<视频名>/`；
- 未达报警门槛的已确认/候选轨迹由本机画橙框 `TRACK`；
- 背景更新 `update_slow()`：仅 `valid_mask` 内并排除非 `Rejected` 轨迹框的已就绪像素（候选/确认及单次拒识轨迹区域冻结），`bg_slow_alpha=0.002` 更新均值，方差以 `min(0.05, 3α)` 适应微抖并截断防发散；`is_global_shift` 时学习率临时提升为 `min(0.05, α×10)`。

### Step 6：空间持久化轨迹记忆与噪点过滤（候选框级 CPU）

`rail_sentry/core/noise_filter.py::SpatialNoiseFilter`（`cfg.noise_filter.enabled` 开关；关闭时完全走原匹配分支，行为与改造前一致）：

- Active / Dormant 空间轨迹池：休眠后原地复活复用原 `track_id` 与持久化 `GridTrack` 状态（`status/last_verify_step/verify_hits/score`）；休眠超过 `dormant_ttl_sec=25s` 且已过静音期才清理；
- 两阶段匹配：先 active 再 dormant；框有交集或中心距 ≤ `max(18, match_dist_px × s(y))`；仅无车遮挡条件下的复活才累计 `revival_times`（过车遮挡引起的不计）；
- 无车干净帧统计：无遮挡复活阈值 `flicker_revivals_thresh=3`；面积跳变 ≥ `quant_area_tol_px=32px` 且相对 ≥ `area_jump_ratio=0.35` 的双向翻转阈值 `size_reversal_thresh=3`；面积 CV ≥ `area_cv_thresh=0.45` 且至少 1 次方向翻转（非大目标/非有色保护）；
- YCrCb 小切片特征：框内中位亮度差与色度差（最近 5 帧中位）；纯亮度反光态（`dy≥12, dchroma≤6`）阈值降为 `max(2, th-1)`；稳定有色保护态（`dchroma≥12`）与大目标（面积 > `900×s(y)²`）阈值各 +2；
- 触发噪点则进入/顺延 `mute_sec=20s` 静音期：静音轨迹不进 DINOv3、不产出 Alarm、也不冻结背景更新，彻底安静超过静音期后自然解除；时间基准使用逻辑时间 `step / proc_fps`。

> 旧版 `diff.py` / `shadow.py` / `state_machine.py` / `background.py` 已被 `core/math_tools.py` 整体替代；`max_miss_sec`、`max_occlusion_sec`、`occ_overlap_thresh` 等旧参数不再参与主流水线。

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
- 背景模型：`global_shift_ratio=0.35`、`zncc_thresh=0.72`（单高斯 + 符号交替振荡抑制）
- DINO 复核开关：`dino_verify_enabled=false`（当前默认关闭：网格证据达标即 `Confirmed`，不加载 DINOv3 模型；置 `true` 恢复复核）
- 证据网格：`cell_px=4`、`confirm_L = confirm_sec × proc_fps × 0.75`（默认 2.25）、`alarm_L = min_duration_sec × proc_fps × 0.75`（默认 22.5）
- `verify_recheck_sec=1.0`、`confirm_verify_hits=1`（单次通过即确认；连续 2 次拒识才允许背景吸收）、`bg_slow_alpha=0.002`
- 噪点过滤：`noise_filter.enabled=true`、`dormant_ttl_sec=25`、`window_sec=15`、`mute_sec=20`、`match_dist_px=28`、`occ_guard_ratio=0.15`、`small_area_max_px=900`、`quant_area_tol_px=32`、`flicker_revivals_thresh=3`、`area_jump_ratio=0.35`、`size_reversal_thresh=3`、`area_cv_thresh=0.45`、`y_only_luma_min=12`、`y_only_chroma_max=6`、`chroma_protect_thresh=12`
- 贝叶斯框架（`cfg.bayes`）：`tile_px=16`、`overexp_luma=242`、`underexp_luma=18`、`tile_instab_thresh=10`、`global_heal_ratio=0.25`、`alpha_fast=0.15`、`alpha_slow_min=0.0005`、`alpha_slow_max=0.015`、`alpha_heal=0.25`、`z_fast_stable=2.4`、`lane_a_area_px=1600`、`prior_L_a=-1.10`、`prior_L_b=-2.44`、`dino_llr_gain=8.0`、`flicker_llr=-1.10`、`size_rev_llr=-0.75`、`p_l1=0.30`、`p_l2=0.70`、`p_l3=0.92`、`min_sec_l2_a=2.5`、`min_sec_l2_b=5.0`、`min_sec_l3_a=5.0`、`min_sec_l3_b=10.0`、`min_tile_conf_b=0.55`
- `last_timings` 额外附带 `healing`（0/1）与 `mean_tile_conf` 供排查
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

"""粗格子光质置信度 + 自适应快慢双背景 + 贝叶斯 L0~L3 分级：纯合成单元测试(无需真实权重)。"""

import sys
import time
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rail_sentry.config import BayesConfig, NoiseFilterConfig  # noqa: E402
from rail_sentry.core.math_tools import (  # noqa: E402
    AdaptiveDualBackground,
    LogOddsEvidenceGrid,
    PerspectiveScaleField,
    compute_physical_llr,
)
from rail_sentry.core.noise_filter import SpatialNoiseFilter  # noqa: E402

PROC_FPS = 3.0


class MockVerifier:
    """替代 DINOv3：返回固定连续分数，模拟过线/低分。"""
    context_pad_ratio = 0.75

    def __init__(self, score=0.9, thresh=0.15):
        self.score = float(score)
        self.thresh = float(thresh)
        self.calls = 0
        self.last_scores = []

    def verify_batch(self, curr_frame, bg_img, bboxes, perspective=None, bg_offset=(0, 0)):
        self.calls += 1
        out = []
        for _ in bboxes:
            s = float(self.score)
            self.last_scores.append(s)
            out.append((s >= self.thresh, s))
        return out


class Sim:
    """复刻 pipeline.process 的 GPU/CPU 合成仿真（无 YOLO/无真实 DINO）。"""

    def __init__(self, h, w, init_bg, verifier=None, bayes_cfg=None, noise_cfg=None,
                 confirm_L=0.10, device="cpu"):
        self.h, self.w = h, w
        self.device = torch.device(device)
        self.bayes = bayes_cfg or BayesConfig()
        self.noise_cfg = noise_cfg or NoiseFilterConfig()
        self.verifier = verifier
        self.perspective = PerspectiveScaleField(
            np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.int32)
        )
        self.bg = AdaptiveDualBackground(
            init_bg, bayes_cfg=self.bayes, proc_fps=PROC_FPS, init_stable_frames=3,
            device=self.device,
        )
        self.grid = LogOddsEvidenceGrid(
            h, w, cell_px=4, confirm_L=confirm_L, alarm_L=10.0, device=self.device, max_L=6.0
        )
        self.nf = SpatialNoiseFilter(
            self.noise_cfg, bayes_cfg=self.bayes, dinov3_thresh=0.15,
            proc_fps=PROC_FPS, dino_enabled=(verifier is not None),
        )
        self.step_idx = 0
        self.history = []

    def step(self, frame_u8):
        self.step_idx += 1
        now = float(self.step_idx) / PROC_FPS
        frame_np = np.ascontiguousarray(frame_u8)
        frame_t = torch.from_numpy(frame_np).to(self.device).permute(2, 0, 1).to(torch.float32).contiguous()
        valid_t = torch.ones((1, self.h, self.w), dtype=torch.float32, device=self.device)
        guard_t = torch.zeros_like(valid_t)

        state = self.bg.analyze(frame_t, valid_t, z_thresh=3.2)
        llr, weighted = compute_physical_llr(frame_t, state, zncc_thresh=0.72)
        self.grid.update_grid(
            weighted, valid_t, guard_t, tile_conf_map=state.tile_conf_map, llr_map=llr, llr_scale=1.0
        )
        guard_np = np.zeros((self.h, self.w), dtype=np.uint8)

        def bg_crop_fn(bbox, _state=state):
            x1 = max(0, int(bbox[0]))
            y1 = max(0, int(bbox[1]))
            x2 = min(self.w, int(bbox[2]))
            y2 = min(self.h, int(bbox[3]))
            sub = _state.slow_mean[:, y1:y2, x1:x2]
            return sub.permute(1, 2, 0).clamp(0, 255).to(torch.uint8).cpu().numpy()

        tracks = self.grid.extract_and_verify(
            self.perspective, 16, frame_np, bg_u8=None, verifier=self.verifier,
            origin=(0, 0), frame_shape=(self.h, self.w), bg_patch_fn=None,
            guard_mask=guard_np, noise_filter=self.nf, bg_crop_fn=bg_crop_fn, now_ts=now,
        )

        freeze, absorb = self.nf.collect_background_regions()
        bg_update = valid_t.clone()
        absorb_mask = torch.zeros_like(valid_t)
        rx1 = ry1 = 0
        for bbox in freeze:
            lx1 = max(0, int(bbox[0]) - rx1)
            ly1 = max(0, int(bbox[1]) - ry1)
            lx2 = min(self.w, int(bbox[2]) - rx1)
            ly2 = min(self.h, int(bbox[3]) - ry1)
            if lx2 > lx1 and ly2 > ly1:
                bg_update[:, ly1:ly2, lx1:lx2] = 0.0
        for bbox in absorb:
            lx1 = max(0, int(bbox[0]) - rx1)
            ly1 = max(0, int(bbox[1]) - ry1)
            lx2 = min(self.w, int(bbox[2]) - rx1)
            ly2 = min(self.h, int(bbox[3]) - ry1)
            if lx2 > lx1 and ly2 > ly1:
                absorb_mask[:, ly1:ly2, lx1:lx2] = 1.0
        self.bg.update(frame_t, state, valid_t, bg_update, absorb_mask_t=absorb_mask)

        alarms = [t.id for t in tracks if t.status == "Confirmed" and t.alarm_ready]
        snap = {
            "t": now,
            "tracks": [(t.id, t.bbox[:], t.level, t.prob, t.lane, t.status, t.alarm_ready) for t in tracks],
            "alarms": alarms,
            "records": {
                tid: (r.level, r.prob, r.lane, r.status, r.alarm_ready, r.obj_L, r.dino_pos_hits)
                for tid, r in self.nf.records.items()
            },
            "state": state,
            "slow_mean": self.bg.slow_mean.detach().clone(),
            "fast_mean": self.bg.fast_mean.detach().clone(),
        }
        self.history.append(snap)
        return snap


def make_bg(h, w, val=80):
    return np.full((h, w, 3), val, dtype=np.uint8)


class BayesPipelineTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)

    def test_1_overexposed_and_flicker_tile_rejected(self):
        """强光过曝 / 频繁闪光格子：w_obs≈0、慢背景几乎不污染、L0、0 报警。"""
        h, w = 160, 240
        base = make_bg(h, w, 80)
        region = (slice(48, 80), slice(96, 128))  # 32x32 对齐到 16px 粗格子

        # (a) 过曝区域亮度打到 250
        sim = Sim(h, w, base, verifier=None)
        for _ in range(5):
            sim.step(base)
        self.assertGreater(float(sim.bg.ready_mask.mean()), 0.99)
        frames = []
        for _ in range(20):
            f = base.copy()
            f[region] = (250, 250, 250)
            frames.append(f)
        snap = None
        for f in frames:
            snap = sim.step(f)
        st = snap["state"]
        w_obs_patch = float(st.w_obs_map[:, region[0], region[1]].mean())
        slow_patch = float(sim.bg.slow_mean[:, region[0], region[1]].mean())
        self.assertLess(w_obs_patch, 0.05, "过曝粗格子 w_obs 应降至接近 0")
        self.assertLess(abs(slow_patch - 80.0), 6.0, "慢背景不应被过曝区域污染")
        max_level = max((r[0] for r in snap["records"].values()), default=0)
        self.assertEqual(max_level, 0)
        self.assertEqual(sum(len(s["alarms"]) for s in sim.history), 0)

        # (b) 每帧剧烈闪动（80 <-> 200）
        sim2 = Sim(h, w, base, verifier=None)
        for _ in range(5):
            sim2.step(base)
        snap2 = None
        for i in range(24):
            f = base.copy()
            v = 200 if i % 2 == 0 else 80
            f[region] = (v, v, v)
            snap2 = sim2.step(f)
        st2 = snap2["state"]
        w_obs_fl = float(st2.w_obs_map[:, region[0], region[1]].mean())
        slow_fl = float(sim2.bg.slow_mean[:, region[0], region[1]].mean())
        self.assertLess(w_obs_fl, 0.10, "频繁闪光粗格子 w_obs 应接近 0")
        self.assertLess(abs(slow_fl - 80.0), 6.0, "慢背景不应被闪光污染")
        max_level_fl = max((r[0] for r in snap2["records"].values()), default=0)
        self.assertEqual(max_level_fl, 0)
        self.assertEqual(sum(len(s["alarms"]) for s in sim2.history), 0)

    def test_2_bad_initial_bg_and_global_shift_heal(self):
        """整体偏移 +35 灰度稳定：2 秒内触发 healing_mode 拉齐 slow_mean，0 误报；自愈后新异物可检出。"""
        h, w = 160, 240
        # 初始底图与实际画面整体偏移 +35（冷启动干净建图会锁定实际画面；再模拟一次全局换挡触发自愈）
        init_bg = make_bg(h, w, 80)
        actual = make_bg(h, w, 80)
        sim = Sim(h, w, init_bg, verifier=None)
        for _ in range(5):
            sim.step(actual)
        self.assertGreater(float(sim.bg.ready_mask.mean()), 0.99)

        shifted = make_bg(h, w, 115)  # +35 全局曝光换挡
        heal_step = None
        start_step = sim.step_idx
        for _ in range(15):
            snap = sim.step(shifted)
            if bool(snap["state"].healing.item()) and heal_step is None:
                heal_step = sim.step_idx - start_step
        self.assertIsNotNone(heal_step, "全局偏移应触发 healing_mode")
        self.assertLessEqual(heal_step / PROC_FPS, 2.0 + 1e-6, "healing 应在 2 秒内触发")
        self.assertEqual(sum(len(s["alarms"]) for s in sim.history), 0, "自愈期间不得误报")
        slow_now = float(sim.bg.slow_mean.mean())
        self.assertGreater(slow_now, 92.0, "healing 应把 slow_mean 向偏移后的亮度拉齐")

        # 自愈完成后放一个新静止异物（60x60 有色大目标 -> A 类）
        verifier = MockVerifier(score=0.9)
        sim.verifier = verifier
        sim.nf.dino_enabled = True
        obj_frame = shifted.copy()
        obj_frame[50:110, 60:120] = (20, 20, 160)
        max_level, max_prob = 0, 0.0
        for _ in range(30):
            snap = sim.step(obj_frame)
            for rec in snap["records"].values():
                max_level = max(max_level, rec[0])
                max_prob = max(max_prob, rec[1])
        self.assertGreaterEqual(max_level, 2, f"自愈后新静止异物应可检出(L2+)，实际 max_level={max_level}, prob={max_prob}")

    def test_3_region_adaptive_background_update(self):
        """干净稳态格子 vs 频繁闪烁格子并行 30 帧：稳态格子慢背景跟进明显更快。"""
        h, w = 160, 240
        base = make_bg(h, w, 80)
        steady_sl = (slice(16, 80), slice(16, 80))
        flick_sl = (slice(16, 80), slice(96, 160))
        sim = Sim(h, w, base, verifier=None)
        for _ in range(5):
            sim.step(base)

        for i in range(30):
            f = base.copy()
            f[steady_sl] = (88, 88, 88)                 # 干净稳态 +8
            fv = 150 if i % 2 == 0 else 80              # 频繁闪动
            f[flick_sl] = (fv, fv, fv)
            sim.step(f)

        steady_mean = float(sim.bg.slow_mean[:, steady_sl[0], steady_sl[1]].mean())
        flick_mean = float(sim.bg.slow_mean[:, flick_sl[0], flick_sl[1]].mean())
        steady_delta = steady_mean - 80.0
        flick_delta = abs(flick_mean - 80.0)
        print(f"[test3] steady_delta={steady_delta:.3f} flick_delta={flick_delta:.3f}")
        self.assertGreater(steady_delta, 1.0, "干净稳态格子慢背景应明显跟进")
        self.assertLess(flick_delta, 0.8, "频繁闪烁格子慢背景应几乎不动")
        self.assertGreater(steady_delta, 3.0 * flick_delta, "稳态格子跟进速度应显著快于闪烁格子")

    def test_4_lane_a_vs_lane_b_levels_timing(self):
        """A 类 60x60 大目标 vs B 类 18x18 小石子：A ~2.5s L2/~5s L3；B ~5s L2/~10s L3。"""
        h, w = 180, 320
        base = make_bg(h, w, 80)
        verifier = MockVerifier(score=0.9)
        sim = Sim(h, w, base, verifier=verifier, bayes_cfg=BayesConfig())
        for _ in range(5):
            sim.step(base)

        frame = base.copy()
        frame[50:110, 30:90] = (20, 20, 160)     # 60x60 A 类
        frame[60:78, 220:238] = (20, 20, 160)    # 18x18 B 类
        a_l2 = a_l3 = b_l2 = b_l3 = None
        start_idx = sim.step_idx
        for _ in range(40):
            snap = sim.step(frame)
            t = (sim.step_idx - start_idx) / PROC_FPS
            for rec in snap["records"].values():
                lvl, prob, lane = rec[0], rec[1], rec[2]
                # 记录对应赛道首次到达的等级
                if lane == "A":
                    if lvl >= 2 and a_l2 is None:
                        a_l2 = t
                    if lvl >= 3 and a_l3 is None:
                        a_l3 = t
                elif lane == "B":
                    if lvl >= 2 and b_l2 is None:
                        b_l2 = t
                    if lvl >= 3 and b_l3 is None:
                        b_l3 = t
        print(f"[test4] A_L2={a_l2} A_L3={a_l3} B_L2={b_l2} B_L3={b_l3} verifier_calls={verifier.calls}")
        self.assertIsNotNone(a_l2)
        self.assertIsNotNone(a_l3)
        self.assertIsNotNone(b_l2)
        self.assertIsNotNone(b_l3)
        self.assertAlmostEqual(a_l2, 2.5, delta=0.9, msg=f"A_L2={a_l2}")
        self.assertAlmostEqual(a_l3, 5.0, delta=1.0, msg=f"A_L3={a_l3}")
        self.assertAlmostEqual(b_l2, 5.0, delta=1.0, msg=f"B_L2={b_l2}")
        self.assertAlmostEqual(b_l3, 10.0, delta=1.2, msg=f"B_L3={b_l3}")
        self.assertGreater(verifier.calls, 0, "DINO 调度应被调用")

    def test_5_lane_b_light_spot_blocked(self):
        """B 类 18x18 固定反光小斑（纯亮度 + DINO 0.07）：永不升到 L2/L3。"""
        h, w = 160, 240
        base = make_bg(h, w, 80)
        verifier = MockVerifier(score=0.07)
        sim = Sim(h, w, base, verifier=verifier, bayes_cfg=BayesConfig())
        for _ in range(5):
            sim.step(base)
        frame = base.copy()
        # 18x18 固定反光小斑：仅亮度棋盘纹（YCrCb 色度不变），模拟局部反光/波纹
        for yy in range(18):
            for xx in range(18):
                v = 235 if ((yy + xx) % 2 == 0) else 170
                frame[60 + yy, 60 + xx] = (v, v, v)
        max_level = 0
        max_prob = 0.0
        for _ in range(60):  # 20s
            snap = sim.step(frame)
            for rec in snap["records"].values():
                max_level = max(max_level, rec[0])
                max_prob = max(max_prob, rec[1])
        print(f"[test5] max_level={max_level} max_prob={max_prob:.3f} dino_calls={verifier.calls}")
        self.assertGreaterEqual(verifier.calls, 1, "应进入 L1 并触发 DINO 低分复核")
        self.assertLessEqual(max_level, 1, "B 类反光小斑不应升到 L2/L3")
        self.assertEqual(sum(len(s["alarms"]) for s in sim.history), 0)
        self.assertLess(max_prob, BayesConfig().p_l2 + 1e-6)

    def test_6_removal_clear_and_gpu_perf_marker(self):
        """L3 确报异物移走后 2 秒内跌回 L0；本用例同时校验逻辑部分（GPU 性能另在 CUDA 环境测）。"""
        h, w = 180, 320
        base = make_bg(h, w, 80)
        verifier = MockVerifier(score=0.9)
        sim = Sim(h, w, base, verifier=verifier, bayes_cfg=BayesConfig())
        for _ in range(5):
            sim.step(base)
        frame = base.copy()
        frame[50:110, 30:90] = (20, 20, 160)
        l3_rec_id = None
        for _ in range(28):
            snap = sim.step(frame)
            for tid, rec in snap["records"].items():
                if rec[0] >= 3:
                    l3_rec_id = tid
                    break
            if l3_rec_id is not None:
                break
        self.assertIsNotNone(l3_rec_id, "异物应达到 L3 确报")
        self.assertTrue(any(r[6] for r in sim.history[-1]["tracks"] if r[0] == l3_rec_id or r[4] == "A"),
                        "L3 应 alarm_ready=True")

        # 搬走异物
        cleared_step = None
        start_step = sim.step_idx
        for _ in range(10):
            snap = sim.step(base)
            rec = snap["records"].get(l3_rec_id)
            if rec is not None and rec[0] == 0:
                cleared_step = sim.step_idx - start_step
                break
            if rec is None:
                cleared_step = sim.step_idx - start_step
                break
        print(f"[test6] cleared_after_steps={cleared_step}")
        self.assertIsNotNone(cleared_step, "异物移走后应跌回 L0 或消失")
        self.assertLessEqual(cleared_step / PROC_FPS, 2.0 + 1e-6, "移走后应在 2 秒内 L0 消警")
        self.assertEqual(len(sim.history[-1]["alarms"]), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA GPU 测性能")
    def test_6b_gpu_perf_960x540(self):
        """960x540 下 GPU bg(analyze+update) + evidence(liir) + update 合计 <10ms（CUDA 预热后）。"""
        device = torch.device("cuda:0")
        h, w = 540, 960
        rng = np.random.default_rng(0)
        bg = (rng.random((h, w, 3)) * 60 + 70).astype(np.float32)
        bayes = BayesConfig()
        abg = AdaptiveDualBackground(bg, bayes_cfg=bayes, proc_fps=3.0, device=device)
        grid = LogOddsEvidenceGrid(h, w, cell_px=4, confirm_L=0.30, alarm_L=10.0, device=device, max_L=6.0)
        valid_t = torch.ones((1, h, w), dtype=torch.float32, device=device)
        guard_t = torch.zeros_like(valid_t)

        def run_once(add=0.0):
            frame_t = torch.from_numpy(np.clip(bg + add, 0, 255).astype(np.uint8)).to(device).permute(2, 0, 1).float().contiguous()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            state = abg.analyze(frame_t, valid_t, z_thresh=3.2)
            llr, weighted = compute_physical_llr(frame_t, state, zncc_thresh=0.72)
            grid.update_grid(weighted, valid_t, guard_t, tile_conf_map=state.tile_conf_map, llr_map=llr, llr_scale=1.0)
            abg.update(frame_t, state, valid_t, valid_t)
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1000.0

        for i in range(5):
            run_once(0.0)
        times = [run_once(0.0) for _ in range(15)]
        avg = float(np.mean(times))
        print(f"[test6b] 960x540 GPU bg+evidence+update avg={avg:.2f}ms max={max(times):.2f}ms")
        self.assertLess(avg, 10.0, f"GPU 总耗时 {avg:.2f}ms 应 <10ms")


if __name__ == "__main__":
    unittest.main(verbosity=2)

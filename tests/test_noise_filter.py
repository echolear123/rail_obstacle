"""最小单元测试：空间持久化轨迹记忆与闪烁/形变噪点过滤器（纯合成，无需权重/GPU）。"""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rail_sentry.config import NoiseFilterConfig  # noqa: E402
from rail_sentry.core.math_tools import LogOddsEvidenceGrid, PerspectiveScaleField  # noqa: E402
from rail_sentry.core.noise_filter import SpatialNoiseFilter  # noqa: E402


class StubVerifier:
    """替代 DINOv3：记录调用次数并返回通过。"""
    context_pad_ratio = 0.75

    def __init__(self, ok=True):
        self.calls = 0
        self.ok = ok

    def expanded_rect(self, bbox, frame_shape, perspective=None):
        x1, y1, x2, y2 = [int(v) for v in bbox]
        pad = 20
        return (max(0, x1 - pad), max(0, y1 - pad),
                min(frame_shape[1], x2 + pad), min(frame_shape[0], y2 + pad))

    def verify_batch(self, curr_frame, bg_img, bboxes, perspective=None, bg_offset=(0, 0)):
        self.calls += 1
        return [(self.ok, 0.5) for _ in bboxes]


def make_perspective(w=320, h=240):
    poly = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.int32)
    return PerspectiveScaleField(poly)


def make_bg(h=240, w=320, val=80):
    return np.full((h, w, 3), val, dtype=np.uint8)


def bg_crop_fn_for(bg):
    def _fn(bbox):
        x1, y1, x2, y2 = [int(v) for v in bbox]
        return bg[y1:y2, x1:x2].copy()
    return _fn


def grid_with_region(w, h, bbox, cell_px, fill_val):
    grid = LogOddsEvidenceGrid(h, w, cell_px=cell_px, confirm_L=1.0, alarm_L=1.0, device="cpu")
    x1, y1, x2, y2 = [int(v) for v in bbox]
    gy1, gy2 = y1 // cell_px, max(y1 // cell_px + 1, y2 // cell_px)
    gx1, gx2 = x1 // cell_px, max(x1 // cell_px + 1, x2 // cell_px)
    grid.L.zero_()
    grid.L[gy1:gy2, gx1:gx2] = fill_val
    return grid


class NoiseFilterTests(unittest.TestCase):

    def test_1_flicker_same_id_and_muted(self):
        """原地纯亮度闪烁：同一 track_id 维持，复活 2 次后静音，不进 DINO/不报警。"""
        h, w = 240, 320
        bg = make_bg(h, w)
        bbox = [40, 40, 60, 60]  # 20x20=400px
        curr_on = bg.copy()
        curr_on[40:60, 40:60] = (140, 140, 140)  # 纯亮度抬升，色度不变
        guard0 = np.zeros((h, w), np.uint8)
        persp = make_perspective(w, h)
        bg_crop = bg_crop_fn_for(bg)
        bg_patch = lambda r: (bg[r[1]:r[3], r[0]:r[2]].copy(), (r[0], r[1]))

        cfg = NoiseFilterConfig()
        nf = SpatialNoiseFilter(cfg)
        stub = StubVerifier(ok=True)
        grid = grid_with_region(w, h, bbox, cell_px=4, fill_val=1.0)
        # alarm_L=10.0：peak_L=1.0 远未达报警门槛
        grid.alarm_L = 10.0

        now = 0.0
        dt = 1.0 / 3.0
        observed_ids = []
        mute_reached_cycle = None
        calls_at_mute = None

        for cycle in range(5):
            # on 帧
            now += dt
            grid._step += 1
            gx1, gx2 = bbox[0] // 4, max(bbox[0] // 4 + 1, bbox[2] // 4)
            gy1, gy2 = bbox[1] // 4, max(bbox[1] // 4 + 1, bbox[3] // 4)
            grid.L.zero_()
            grid.L[gy1:gy2, gx1:gx2] = 1.0
            tracks = grid.extract_and_verify(
                persp, 16, curr_on, verifier=stub, recheck_steps=1, confirm_verify_hits=1,
                origin=(0, 0), frame_shape=(h, w), bg_patch_fn=bg_patch,
                guard_mask=guard0, noise_filter=nf, bg_crop_fn=bg_crop, now_ts=now,
            )
            for t in tracks:
                observed_ids.append(t.id)
                self.assertFalse(t.alarm_ready)
            rec = nf.records[1]
            if rec.is_muted and mute_reached_cycle is None:
                mute_reached_cycle = cycle
                calls_at_mute = stub.calls
            calls_here = stub.calls
            # off 2 帧（灭）
            for _ in range(2):
                now += dt
                grid._step += 1
                grid.L.zero_()
                off_tracks = grid.extract_and_verify(
                    persp, 16, bg, verifier=stub, recheck_steps=1, confirm_verify_hits=1,
                    origin=(0, 0), frame_shape=(h, w), bg_patch_fn=bg_patch,
                    guard_mask=guard0, noise_filter=nf, bg_crop_fn=bg_crop, now_ts=now,
                )
                self.assertEqual(off_tracks, [])
            if cycle >= 2:
                # 静音后不增加 DINO 调用且不返回可报警轨迹
                self.assertEqual(stub.calls, calls_here)

        self.assertEqual(len(nf.records), 1, "不应产生新 track_id")
        self.assertEqual(set(observed_ids), {1}, "复活应沿用原 track_id")
        rec = nf.records[1]
        self.assertIsNotNone(mute_reached_cycle)
        self.assertLessEqual(mute_reached_cycle, 2, "第 2~3 次复活后应已静音")
        self.assertTrue(rec.is_muted)
        self.assertGreaterEqual(len(rec.revival_times), 2)
        self.assertIsNotNone(calls_at_mute)
        self.assertEqual(rec.track.id, 1)

    def test_2_size_reversal_muted(self):
        """同一位置面积 80<->300 双向乱抖：方向翻转触发噪点并静音。"""
        h, w = 240, 320
        bg = make_bg(h, w)
        guard0 = np.zeros((h, w), np.uint8)
        persp = make_perspective(w, h)
        bg_crop = bg_crop_fn_for(bg)
        nf = SpatialNoiseFilter(NoiseFilterConfig())

        bbox_a = [100, 60, 110, 68]   # 10x8 = 80
        bbox_b = [95, 56, 115, 71]    # 20x15 = 300
        seq = [bbox_a, bbox_b, bbox_a, bbox_b, bbox_a]
        now = 0.0
        ids = set()
        for i, bbox in enumerate(seq):
            now += 0.5
            tracks = nf.assign_and_filter(
                [(bbox, 4.0)], guard_mask=guard0, now_ts=now, perspective=persp,
                curr_frame=bg, bg_crop_fn=bg_crop,
            )
            for t in tracks:
                ids.add(t.id)
        rec = nf.records[1]
        self.assertEqual(len(nf.records), 1)
        self.assertTrue(rec.is_muted, "应触发噪点并静音")
        self.assertGreaterEqual(len(rec.size_reversal_times), 3)
        self.assertEqual(ids, {1})

    def test_3_occlusion_no_false_kill_and_alarm(self):
        """真静止异物被 guard_mask 遮住再露出 4 次：ID 不变、不被误杀、正常确认报警。"""
        h, w = 240, 320
        bg = make_bg(h, w)
        bbox = [80, 60, 104, 84]  # 24x24
        persp = make_perspective(w, h)
        bg_crop = bg_crop_fn_for(bg)

        cfg = NoiseFilterConfig()
        nf = SpatialNoiseFilter(cfg)
        stub = StubVerifier(ok=True)
        grid = grid_with_region(w, h, bbox, cell_px=4, fill_val=2.5)
        grid.alarm_L = 1.0  # 兼容旧字段；新体系由对象级贝叶斯分级控制 alarm_ready
        grid.last_tile_conf = torch.ones((1, h, w), dtype=torch.float32)
        grid.last_llr = torch.full((1, h, w), 0.22, dtype=torch.float32)

        gx1, gx2 = bbox[0] // 4, max(bbox[0] // 4 + 1, bbox[2] // 4)
        gy1, gy2 = bbox[1] // 4, max(bbox[1] // 4 + 1, bbox[3] // 4)
        bg_patch = lambda r: (bg[r[1]:r[3], r[0]:r[2]].copy(), (r[0], r[1]))

        now = 0.0
        ids = set()
        guard = np.zeros((h, w), np.uint8)

        # 初次出现
        now += 0.5
        grid._step += 1
        guard[:] = 0
        grid.L.zero_()
        grid.L[gy1:gy2, gx1:gx2] = 2.5
        tracks = grid.extract_and_verify(
            persp, 16, bg, verifier=stub, recheck_steps=1, confirm_verify_hits=1,
            origin=(0, 0), frame_shape=(h, w), bg_patch_fn=bg_patch,
            guard_mask=guard, noise_filter=nf, bg_crop_fn=bg_crop, now_ts=now,
        )
        for t in tracks:
            ids.add(t.id)
        self.assertEqual(len(tracks), 1)

        for _ in range(4):
            # 被车遮挡 2 帧：grid 无候选，guard_mask 覆盖 bbox
            for _ in range(2):
                now += 0.5
                grid._step += 1
                guard[:] = 0
                guard[bbox[1]:bbox[3], bbox[0]:bbox[2]] = 255
                grid.L.zero_()
                tr = grid.extract_and_verify(
                    persp, 16, bg, verifier=stub, recheck_steps=1, confirm_verify_hits=1,
                    origin=(0, 0), frame_shape=(h, w), bg_patch_fn=bg_patch,
                    guard_mask=guard, noise_filter=nf, bg_crop_fn=bg_crop, now_ts=now,
                )
                self.assertEqual(tr, [])
            # 露出
            now += 0.5
            grid._step += 1
            guard[:] = 0
            grid.L.zero_()
            grid.L[gy1:gy2, gx1:gx2] = 2.5
            tr = grid.extract_and_verify(
                persp, 16, bg, verifier=stub, recheck_steps=1, confirm_verify_hits=1,
                origin=(0, 0), frame_shape=(h, w), bg_patch_fn=bg_patch,
                guard_mask=guard, noise_filter=nf, bg_crop_fn=bg_crop, now_ts=now,
            )
            self.assertEqual(len(tr), 1)
            ids.add(tr[0].id)

        # 新体系需要静态持续时长 + 连续 DINO 命中，遮挡循环后再给足干净观测帧
        for _ in range(35):
            now += 0.5
            grid._step += 1
            guard[:] = 0
            grid.L.zero_()
            grid.L[gy1:gy2, gx1:gx2] = 2.5
            tr = grid.extract_and_verify(
                persp, 16, bg, verifier=stub, recheck_steps=1, confirm_verify_hits=1,
                origin=(0, 0), frame_shape=(h, w), bg_patch_fn=bg_patch,
                guard_mask=guard, noise_filter=nf, bg_crop_fn=bg_crop, now_ts=now,
            )
            self.assertEqual(len(tr), 1)
            ids.add(tr[0].id)

        self.assertEqual(len(nf.records), 1)
        rec = nf.records[1]
        self.assertEqual(ids, {1})
        self.assertEqual(len(rec.revival_times), 0, "过车遮挡的复活不应计入原地闪烁")
        self.assertFalse(rec.is_muted, "过车遮挡不得被误杀")
        self.assertGreaterEqual(stub.calls, 1)
        self.assertEqual(rec.level, 3, f"应正常升级到 L3，实际 level={rec.level}, prob={rec.prob}")
        self.assertEqual(rec.status, "Confirmed")
        self.assertTrue(rec.alarm_ready)

    def test_4_far_small_stone_growth_not_killed(self):
        """远端小石子单向长大叠加 16px 小抖动：不触发缩放翻转、正常放行。"""
        h, w = 240, 320
        bg = make_bg(h, w)
        guard0 = np.zeros((h, w), np.uint8)
        persp = PerspectiveScaleField(np.array([[0, 20], [320, 20], [320, 220], [0, 220]], dtype=np.int32))
        bg_crop = bg_crop_fn_for(bg)
        nf = SpatialNoiseFilter(NoiseFilterConfig())

        boxes = [
            [100, 40, 104, 45],  # 20
            [99, 40, 105, 46],   # 36
            [99, 40, 105, 48],   # 48
            [99, 40, 105, 48],   # 48
            [98, 39, 106, 47],   # 64 (+16)
            [99, 40, 105, 48],   # 48 (-16)
            [98, 39, 106, 47],   # 64 (+16)
            [99, 40, 105, 48],   # 48 (-16)
        ]
        now = 0.0
        seen_ids = set()
        for bbox in boxes:
            now += 0.5
            tracks = nf.assign_and_filter(
                [(bbox, 5.0)], guard_mask=guard0, now_ts=now, perspective=persp,
                curr_frame=bg, bg_crop_fn=bg_crop,
            )
            self.assertEqual(len(tracks), 1, "远端小石子不应被静音")
            seen_ids.add(tracks[0].id)
        rec = nf.records[1]
        self.assertEqual(len(nf.records), 1)
        self.assertEqual(seen_ids, {1})
        self.assertEqual(len(rec.size_reversal_times), 0)
        self.assertFalse(rec.is_muted)

    def test_5_chroma_protected_vs_luma_only(self):
        """有色目标获得更高保护门槛，纯亮度跳变更快被静音。"""
        h, w = 240, 320
        bg = make_bg(h, w)
        bbox = [60, 60, 80, 80]  # 400 px
        guard0 = np.zeros((h, w), np.uint8)
        bg_crop = bg_crop_fn_for(bg)

        def run(color, cycles):
            nf = SpatialNoiseFilter(NoiseFilterConfig())
            curr_on = bg.copy()
            curr_on[60:80, 60:80] = color
            now = 0.0
            states_after_3 = None
            for cycle in range(cycles):
                now += 0.5
                nf.assign_and_filter(
                    [(bbox, 4.0)], guard_mask=guard0, now_ts=now, perspective=None,
                    curr_frame=curr_on, bg_crop_fn=bg_crop,
                )
                if cycle == 2:
                    states_after_3 = (nf.records[1].is_muted, nf.records[1].is_luma_only,
                                      nf.records[1].is_chroma_protected)
                for _ in range(2):
                    now += 0.5
                    nf.assign_and_filter(
                        [], guard_mask=guard0, now_ts=now, perspective=None,
                        curr_frame=bg, bg_crop_fn=bg_crop,
                    )
            rec = nf.records[1]
            return nf, rec, states_after_3

        nf_luma, rec_luma, st_luma = run((140, 140, 140), cycles=3)
        nf_col, rec_col, st_col = run((40, 40, 200), cycles=3)
        # 2 次复活后（第 3 个亮帧）：纯亮度已静音，有色目标未静音
        self.assertTrue(st_luma[0], "纯亮度目标应在 2 次复活后静音")
        self.assertTrue(st_luma[1], "纯亮度目标应判 is_luma_only")
        self.assertFalse(st_col[0], "高色度目标不应在 2 次复活后静音")
        self.assertTrue(st_col[2], "有色目标应判 is_chroma_protected")

        # 继续到 5 次复活：有色目标达到保护后的 5 次门槛才静音
        nf_col2, rec_col2, _ = run((40, 40, 200), cycles=6)
        self.assertTrue(rec_col2.is_muted)
        self.assertGreaterEqual(len(rec_col2.revival_times), 5)
        self.assertTrue(rec_col2.is_chroma_protected)

    def test_6_disabled_keeps_legacy_behavior(self):
        """noise_filter.enabled=False：完全走原有匹配分支，过滤器状态不被触碰。"""
        h, w = 240, 320
        bg = make_bg(h, w)
        bbox = [60, 60, 100, 100]
        persp = make_perspective(w, h)
        nf = SpatialNoiseFilter(NoiseFilterConfig(enabled=False))
        grid = grid_with_region(w, h, bbox, cell_px=4, fill_val=2.5)
        gx1, gx2 = bbox[0] // 4, max(bbox[0] // 4 + 1, bbox[2] // 4)
        gy1, gy2 = bbox[1] // 4, max(bbox[1] // 4 + 1, bbox[3] // 4)

        ids = []
        for _ in range(2):
            grid._step += 1
            grid.L.zero_()
            grid.L[gy1:gy2, gx1:gx2] = 2.5
            tracks = grid.extract_and_verify(
                persp, 16, bg, verifier=None, origin=(0, 0), frame_shape=(h, w),
                noise_filter=nf,
            )
            self.assertEqual(len(tracks), 1)
            ids.append(tracks[0].id)
        self.assertEqual(ids, [1, 1])
        self.assertEqual(nf.records, {}, "关闭时不应触碰噪点过滤器状态")


if __name__ == "__main__":
    unittest.main(verbosity=2)

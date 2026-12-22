"""时序状态机：管理疑似遗留物 + 遮挡冻结 + 二阶段纹理复核触发 + 滑窗报警门控。"""

from collections import deque

import numpy as np


class DebrisTrack:
    def __init__(self, track_id, bbox, born_frame=0, window_frames=0):
        self.id = track_id
        self.bbox = bbox
        self.static_frames = 1
        self.occluded_frames = 0
        self.miss_frames = 0
        self.status = "Candidate"  # Candidate / Confirmed / Rejected(光影)
        self.last_verify_frame = 0
        self.born_frame = born_frame
        self.age_frames = 1
        self.matched_now = True
        self.recent_hits = deque(maxlen=window_frames) if window_frames and window_frames > 0 else None
        self.alarm_ready = False
        self.alarm_count = 0
        self.record_id = None


class DebrisStateMachine:
    def __init__(self, verifier=None, confirm_frames=25, max_occlusion_frames=375,
                 max_miss_frames=15, recheck_frames=25,
                 alarm_window_frames=0, alarm_min_hits=0,
                 occlusion_overlap_thresh=0.3):
        self.tracks = []
        self.next_id = 1
        self.verifier = verifier
        self.confirm_frames = confirm_frames
        self.max_occlusion_frames = max_occlusion_frames
        self.max_miss_frames = max_miss_frames
        self.recheck_frames = recheck_frames
        self.alarm_window_frames = max(0, int(alarm_window_frames))
        self.alarm_min_hits = max(0, int(alarm_min_hits))
        self.occlusion_overlap_thresh = float(occlusion_overlap_thresh)
        self.frame_idx = 0

    @staticmethod
    def compute_iou(boxA, boxB):
        xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
        xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
        inter = max(0, xB - xA) * max(0, yB - yA)
        if inter == 0:
            return 0.0
        areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return inter / float(areaA + areaB - inter)

    @staticmethod
    def is_occluded_by_mask(bbox, yolo_mask, overlap_thresh=0.3):
        x1, y1, x2, y2 = map(int, bbox)
        roi = yolo_mask[y1:y2, x1:x2]
        if roi.size == 0:
            return False
        return (np.count_nonzero(roi) / float(roi.size)) > overlap_thresh

    @staticmethod
    def _center_dist_ratio(boxA, boxB):
        """中心点距离 / 两者平均对角线长度，越小越接近"""
        ax, ay = (boxA[0] + boxA[2]) * 0.5, (boxA[1] + boxA[3]) * 0.5
        bx, by = (boxB[0] + boxB[2]) * 0.5, (boxB[1] + boxB[3]) * 0.5
        diagA = np.hypot(boxA[2] - boxA[0], boxA[3] - boxA[1])
        diagB = np.hypot(boxB[2] - boxB[0], boxB[3] - boxB[1])
        return float(np.hypot(ax - bx, ay - by) / max(10.0, 0.5 * (diagA + diagB)))

    def update(self, detected_bboxes, yolo_mask, curr_frame, bg_slow_u8):
        self.frame_idx += 1
        matched_t, matched_d = set(), set()

        for track in self.tracks:
            track.matched_now = False

        for t_idx, track in enumerate(self.tracks):
            best_score, best_d_idx = 0.0, -1
            for d_idx, det_box in enumerate(detected_bboxes):
                if d_idx in matched_d:
                    continue
                iou = self.compute_iou(track.bbox, det_box)
                if iou >= 0.2:
                    score = 1.0 + iou
                else:
                    dist_r = self._center_dist_ratio(track.bbox, det_box)
                    score = (0.5 - dist_r) if dist_r < 0.5 else 0.0
                if score > best_score:
                    best_score, best_d_idx = score, d_idx

            if best_d_idx != -1 and not self.is_occluded_by_mask(
                detected_bboxes[best_d_idx], yolo_mask, self.occlusion_overlap_thresh
            ):
                # EMA 平滑检测框，抑制 DINO 网格或差分边缘抖动
                det_b = detected_bboxes[best_d_idx]
                alpha = 0.4
                track.bbox = [
                    int(round(track.bbox[i] * (1.0 - alpha) + det_b[i] * alpha))
                    for i in range(4)
                ]
                track.static_frames += 1
                track.occluded_frames = 0
                track.miss_frames = 0
                track.matched_now = True

                # 达到确认帧数时触发二阶段纹理复核
                if track.static_frames >= self.confirm_frames:
                    if track.status == "Confirmed":
                        need_verify = (
                            track.static_frames - track.last_verify_frame >= self.recheck_frames
                        )
                    else:
                        # Candidate 首次达到确认帧数复核；Rejected 按 recheck_frames 节流复检
                        need_verify = (track.last_verify_frame == 0) or (
                            track.static_frames - track.last_verify_frame >= self.recheck_frames
                        )
                    if self.verifier is not None and need_verify:
                        track.last_verify_frame = track.static_frames
                        if self.verifier.is_real_obstacle(curr_frame, bg_slow_u8, track.bbox):
                            track.status = "Confirmed"
                        else:
                            track.status = "Rejected"
                    elif self.verifier is None:
                        track.status = "Confirmed"

                matched_t.add(t_idx)
                matched_d.add(best_d_idx)

        surviving = []
        for t_idx, track in enumerate(self.tracks):
            if t_idx in matched_t:
                if track.recent_hits is not None:
                    track.recent_hits.append(1)
                surviving.append(track)
                continue

            if track.recent_hits is not None:
                track.recent_hits.append(0)

            if self.is_occluded_by_mask(track.bbox, yolo_mask, self.occlusion_overlap_thresh):
                track.occluded_frames += 1
                if track.occluded_frames <= self.max_occlusion_frames:
                    surviving.append(track)
            else:
                track.miss_frames += 1
                if track.miss_frames <= self.max_miss_frames:
                    surviving.append(track)

        for d_idx, det_box in enumerate(detected_bboxes):
            if d_idx not in matched_d:
                nt = DebrisTrack(self.next_id, det_box, born_frame=self.frame_idx,
                                 window_frames=self.alarm_window_frames)
                if nt.recent_hits is not None:
                    nt.recent_hits.append(1)
                surviving.append(nt)
                self.next_id += 1

        for track in surviving:
            track.age_frames = self.frame_idx - track.born_frame + 1
            if self.alarm_window_frames <= 0:
                track.alarm_ready = (track.status == "Confirmed")
            else:
                hits = sum(track.recent_hits) if track.recent_hits is not None else 0
                track.alarm_ready = (
                    track.matched_now
                    and track.status == "Confirmed"
                    and not self.is_occluded_by_mask(
                        track.bbox, yolo_mask, self.occlusion_overlap_thresh
                    )
                    and track.age_frames >= self.alarm_window_frames
                    and track.recent_hits is not None
                    and len(track.recent_hits) >= self.alarm_window_frames
                    and hits >= self.alarm_min_hits
                )

        self.tracks = surviving
        return self.tracks

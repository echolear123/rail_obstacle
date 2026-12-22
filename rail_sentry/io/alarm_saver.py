"""报警截图落盘：标注整帧、障碍物裁剪、可选原始帧 + JSONL 索引 + 冷却去重。"""

import json
import time
from datetime import datetime
from pathlib import Path

import cv2


class AlarmSaver:
    def __init__(self, save_dir, source_id, cooldown_sec=30.0, save_crop=True, save_raw=False):
        safe_id = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(source_id))
        self.root = Path(save_dir) / safe_id
        self.source_id = str(source_id)
        self.cooldown_sec = cooldown_sec
        self.save_crop = save_crop
        self.save_raw = save_raw
        self._last_saved = {}

    def maybe_save(self, ann_frame, raw_frame, alarm):
        """同一 track_id 在冷却时间内只保存一次；保存成功返回整帧截图路径，否则 None"""
        now = time.time()
        last = self._last_saved.get(alarm.track_id)
        if last is not None and (now - last) < self.cooldown_sec:
            return None

        dt = datetime.now()
        day = dt.strftime("%Y%m%d")
        ts = dt.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        out_dir = self.root / day
        out_dir.mkdir(parents=True, exist_ok=True)
        base = f"alarm_{ts}_id{alarm.track_id}"

        full_path = out_dir / f"{base}.jpg"
        cv2.imwrite(str(full_path), ann_frame)
        rec = {
            "time": dt.isoformat(timespec="milliseconds"),
            "timestamp": now,
            "source": self.source_id,
            "frame_index": alarm.frame_index,
            "track_id": alarm.track_id,
            "bbox": [int(v) for v in alarm.bbox],
            "score": alarm.score,
            "full": str(full_path),
        }

        if self.save_crop and raw_frame is not None:
            h, w = raw_frame.shape[:2]
            x1, y1, x2, y2 = [int(v) for v in alarm.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                crop_path = out_dir / f"{base}_crop.jpg"
                cv2.imwrite(str(crop_path), raw_frame[y1:y2, x1:x2])
                rec["crop"] = str(crop_path)

        if self.save_raw and raw_frame is not None:
            raw_path = out_dir / f"{base}_raw.jpg"
            cv2.imwrite(str(raw_path), raw_frame)
            rec["raw"] = str(raw_path)

        with open(self.root / "index.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        self._last_saved[alarm.track_id] = now
        print(f"[ALARM] id={alarm.track_id} bbox={alarm.bbox} -> {full_path}")
        return full_path

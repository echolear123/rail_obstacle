"""ROI 工具：坐标解析、多边形掩码、JSON 存取、交互式选点。"""

import json
import os

import cv2
import numpy as np


def parse_roi_str(roi_str):
    """解析 "x1,y1;x2,y2;x3,y3" 形式的多边形坐标"""
    points = [[int(float(v)) for v in p.split(",")] for p in roi_str.split(";") if p.strip()]
    if len(points) < 3:
        raise ValueError("ROI 至少需要 3 个点")
    return np.array(points, dtype=np.int32)


def polygon_mask(shape_hw, polygon):
    mask = np.zeros(shape_hw, dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 255)
    return mask


def save_roi(path, polygon, source="", width=None, height=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = {"source": source, "roi": [[int(x), int(y)] for x, y in np.asarray(polygon).tolist()]}
    if width is not None and height is not None:
        data["width"], data["height"] = int(width), int(height)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_roi(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    pts = data["roi"] if isinstance(data, dict) else data
    if len(pts) < 3:
        raise ValueError(f"ROI 文件至少需要 3 个点: {path}")
    return np.array(pts, dtype=np.int32)


def select_roi_polygon(frame, title="Draw ROI"):
    """交互式框选：左键加点，右键撤销，回车/空格确认，ESC 使用全图"""
    points = []
    win_name = f"{title} (Left: Add | Right: Undo | Enter: Done)"
    h, w = frame.shape[:2]

    def mouse_cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append([x, y])
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    show_w = min(w, 1280)
    cv2.resizeWindow(win_name, show_w, int(show_w * h / w))
    cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)
    cv2.setMouseCallback(win_name, mouse_cb)

    while True:
        vis = frame.copy()
        if len(points) > 0:
            pts = np.array(points, dtype=np.int32)
            cv2.polylines(vis, [pts], isClosed=(len(points) >= 3), color=(0, 255, 255), thickness=2)
            for p in points:
                cv2.circle(vis, tuple(p), 4, (0, 0, 255), -1)
        cv2.putText(vis, f"Points: {len(points)} | Left add | Right undo | ENTER confirm | ESC full",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow(win_name, vis)
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 32) and len(points) >= 3:
            break
        elif key == 27:  # ESC 使用全图
            points = [[0, 0], [w, 0], [w, h], [0, h]]
            break

    cv2.destroyWindow(win_name)
    print(f"[INFO] 选定 ROI_POLYGON = {points}")
    return np.array(points, dtype=np.int32)

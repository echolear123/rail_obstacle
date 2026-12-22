"""快慢背景特征差分（Lab 亮度加权 + 一阶 Sobel 梯度幅值）。"""

import cv2
import numpy as np


def diff_dual_backgrounds(bg_fast, bg_slow, valid_mask, diff_thresh=20, min_area=150):
    h, w = valid_mask.shape[:2]
    bin_mask_full = np.zeros((h, w), dtype=np.uint8)
    ys, xs = np.nonzero(valid_mask)
    if ys.size == 0:
        return [], bin_mask_full

    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    sub_mask = valid_mask[y1:y2, x1:x2]

    fast_u8 = cv2.GaussianBlur(np.clip(bg_fast[y1:y2, x1:x2], 0, 255).astype(np.uint8), (3, 3), 0)
    slow_u8 = cv2.GaussianBlur(np.clip(bg_slow[y1:y2, x1:x2], 0, 255).astype(np.uint8), (3, 3), 0)

    lab_fast = cv2.cvtColor(fast_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_slow = cv2.cvtColor(slow_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    color_diff = (0.7 * np.abs(lab_fast[:, :, 0] - lab_slow[:, :, 0]) +
                  1.0 * np.abs(lab_fast[:, :, 1] - lab_slow[:, :, 1]) +
                  1.0 * np.abs(lab_fast[:, :, 2] - lab_slow[:, :, 2]))

    gray_fast = cv2.cvtColor(fast_u8, cv2.COLOR_BGR2GRAY)
    gray_slow = cv2.cvtColor(slow_u8, cv2.COLOR_BGR2GRAY)
    grad_fast = cv2.magnitude(
        cv2.Sobel(gray_fast, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gray_fast, cv2.CV_32F, 0, 1, ksize=3),
    )
    grad_slow = cv2.magnitude(
        cv2.Sobel(gray_slow, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gray_slow, cv2.CV_32F, 0, 1, ksize=3),
    )
    grad_diff = np.abs(grad_fast - grad_slow) * 0.25

    combined = np.clip(0.7 * color_diff + 0.3 * grad_diff, 0, 255).astype(np.uint8)
    combined = cv2.bitwise_and(combined, combined, mask=sub_mask)

    _, sub_bin = cv2.threshold(combined, diff_thresh, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sub_bin = cv2.morphologyEx(sub_bin, cv2.MORPH_OPEN, kernel)
    sub_bin = cv2.morphologyEx(sub_bin, cv2.MORPH_CLOSE, kernel)

    bin_mask_full[y1:y2, x1:x2] = sub_bin
    contours, _ = cv2.findContours(sub_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            bboxes.append([x1 + bx, y1 + by, x1 + bx + bw, y1 + by + bh])

    return bboxes, bin_mask_full

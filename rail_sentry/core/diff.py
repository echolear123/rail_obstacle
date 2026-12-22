"""快慢背景特征差分（Lab 亮度加权 + 一阶 Sobel 梯度幅值）。"""

import cv2
import numpy as np


def diff_dual_backgrounds(bg_fast, bg_slow, valid_mask, diff_thresh=20, min_area=150):
    fast_u8 = np.clip(bg_fast, 0, 255).astype(np.uint8)
    slow_u8 = np.clip(bg_slow, 0, 255).astype(np.uint8)

    # 1. Lab 空间差分：亮度 L 权重 0.7，保证黑白灰障碍物能检出
    lab_fast = cv2.cvtColor(fast_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_slow = cv2.cvtColor(slow_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    color_diff = (0.7 * np.abs(lab_fast[:, :, 0] - lab_slow[:, :, 0]) +
                  1.0 * np.abs(lab_fast[:, :, 1] - lab_slow[:, :, 1]) +
                  1.0 * np.abs(lab_fast[:, :, 2] - lab_slow[:, :, 2]))

    # 2. 一阶 Sobel 梯度幅值差分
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

    # 3. 融合并安全截断
    combined = np.clip(0.7 * color_diff + 0.3 * grad_diff, 0, 255).astype(np.uint8)
    combined = cv2.bitwise_and(combined, combined, mask=valid_mask)

    # 4. 二值化 + 形态学去噪
    _, bin_mask = cv2.threshold(combined, diff_thresh, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel)
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            x, y, w, h = cv2.boundingRect(cnt)
            bboxes.append([x, y, x + w, y + h])

    return bboxes, bin_mask

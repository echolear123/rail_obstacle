"""模块二：二阶段纹理复核（XFeat 优先，自动降级 AKAZE/ORB）。

后续可扩展 DinoVerifier 实现同样的 is_real_obstacle 接口，作为红框 Crop 的二阶段裁判。
"""

import os
import sys
import zipfile

import cv2
import numpy as np


class BaseVerifier:
    def is_real_obstacle(self, curr_frame, bg_slow_u8, bbox) -> bool:
        raise NotImplementedError


class TextureVerifier(BaseVerifier):
    def __init__(self, backend="xfeat", inlier_ratio=0.35, xfeat_dirs=None, allow_remote=False):
        self.backend = backend
        self.inlier_ratio = inlier_ratio
        self.xfeat = None

        # 自动兼容：orb 强制 ORB；其余优先 AKAZE，没有则 ORB
        if backend == "orb":
            self.fallback_det = cv2.ORB_create(nfeatures=500)
            self.fallback_name = "orb"
        elif hasattr(cv2, "AKAZE_create"):
            self.fallback_det = cv2.AKAZE_create()
            self.fallback_name = "akaze"
        elif hasattr(cv2, "AKAZE") and hasattr(cv2.AKAZE, "create"):
            self.fallback_det = cv2.AKAZE.create()
            self.fallback_name = "akaze"
        else:
            self.fallback_det = cv2.ORB_create(nfeatures=500)
            self.fallback_name = "orb"

        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        if backend == "xfeat":
            try:
                import torch  # noqa: F401
                print("[INFO] 正在加载 XFeat 轻量级深度特征提取器...")
                self.xfeat = self._load_local_xfeat(xfeat_dirs or [])
                if self.xfeat is None and allow_remote:
                    import torch as _torch
                    print("[INFO] 本地未找到 XFeat，尝试 torch.hub 在线下载...")
                    self.xfeat = _torch.hub.load(
                        "verlab/accelerated_features", "XFeat", pretrained=True, top_k=256
                    )
                if self.xfeat is None:
                    raise RuntimeError("本地未找到 XFeat 目录或压缩包")
                self.xfeat.eval()
                print("[INFO] XFeat 加载成功！")
            except Exception as e:
                print(f"[WARN] XFeat 加载失败 ({e})，自动降级为 OpenCV {self.fallback_name.upper()} 复核")
                self.backend = self.fallback_name

    @staticmethod
    def _find_repo(root):
        if not os.path.isdir(root):
            return None
        if os.path.isfile(os.path.join(root, "hubconf.py")):
            return root
        for name in sorted(os.listdir(root)):
            cand = os.path.join(root, name)
            if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "hubconf.py")):
                return cand
        return None

    @classmethod
    def _load_local_xfeat(cls, search_dirs):
        """在给定目录中查找/解压本地 XFeat 仓库，返回已加载权重的模型或 None"""
        repo_dir = None
        for d in search_dirs:
            repo_dir = cls._find_repo(d)
            if repo_dir:
                break
        if repo_dir is None:
            # 若目录里放了 verlab-accelerated_features*.zip，则自动解压到该目录
            for d in search_dirs:
                if not os.path.isdir(d):
                    continue
                for name in os.listdir(d):
                    if name.lower().endswith(".zip") and "accelerated_features" in name.lower():
                        zp = os.path.join(d, name)
                        print(f"[INFO] 解压本地 XFeat 压缩包: {zp}")
                        with zipfile.ZipFile(zp) as zf:
                            zf.extractall(d)
                        repo_dir = cls._find_repo(d)
                        break
                if repo_dir:
                    break
        if repo_dir is None:
            return None

        weights = os.path.join(repo_dir, "weights", "xfeat.pt")
        sys.path.insert(0, repo_dir)
        try:
            from modules.xfeat import XFeat as _XFeat
        finally:
            sys.path.remove(repo_dir)
        print(f"[INFO] 本地 XFeat 目录: {repo_dir}，权重: {weights if os.path.isfile(weights) else '无(随机初始化)'}")
        return _XFeat(weights if os.path.isfile(weights) else None, top_k=256)

    @staticmethod
    def _crop_and_resize(img, bbox, pad=16, min_size=128):
        h, w = img.shape[:2]
        x1, y1, x2, y2 = map(int, bbox)
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = img[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        scale = 1.0
        if ch < min_size or cw < min_size:
            scale = max(min_size / max(1, ch), min_size / max(1, cw))
            crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_LINEAR)
        return crop, scale

    def is_real_obstacle(self, curr_frame, bg_slow_u8, bbox):
        """对比疑似框内 [当前帧] 与 [干净慢背景] 的纹理匹配率：
        路面纹理仍高度匹配(位移<5px) -> 光影/反光，返回 False；纹理被破坏 -> 真障碍物，返回 True。
        """
        crop_curr, scale = self._crop_and_resize(curr_frame, bbox)
        crop_bg, _ = self._crop_and_resize(bg_slow_u8, bbox)
        spatial_tol = 5.0 * scale

        if self.backend == "xfeat" and self.xfeat is not None:
            try:
                out_bg = self.xfeat.detectAndCompute(crop_bg, top_k=256)[0]
                out_curr = self.xfeat.detectAndCompute(crop_curr, top_k=256)[0]
                n_bg = len(out_bg["keypoints"])
                if n_bg < 8:
                    return True
                mkpts_bg, mkpts_curr = self.xfeat.match_xfeat(crop_bg, crop_curr, top_k=256)
                if len(mkpts_bg) == 0:
                    return True
                dists = np.linalg.norm(mkpts_bg - mkpts_curr, axis=1)
                static_inliers = int(np.sum(dists < spatial_tol))
                return (static_inliers / float(n_bg)) < self.inlier_ratio
            except Exception:
                pass  # 异常时退化到 AKAZE/ORB

        gray_bg = cv2.cvtColor(crop_bg, cv2.COLOR_BGR2GRAY)
        gray_curr = cv2.cvtColor(crop_curr, cv2.COLOR_BGR2GRAY)
        kp_bg, des_bg = self.fallback_det.detectAndCompute(gray_bg, None)
        kp_curr, des_curr = self.fallback_det.detectAndCompute(gray_curr, None)

        if des_bg is None or len(kp_bg) < 8:
            return True
        if des_curr is None or len(kp_curr) == 0:
            return True

        matches = self.bf.match(des_bg, des_curr)
        static_inliers = 0
        for m in matches:
            pt_bg = np.array(kp_bg[m.queryIdx].pt)
            pt_curr = np.array(kp_curr[m.trainIdx].pt)
            if np.linalg.norm(pt_bg - pt_curr) < spatial_tol:
                static_inliers += 1

        return (static_inliers / float(len(kp_bg))) < self.inlier_ratio

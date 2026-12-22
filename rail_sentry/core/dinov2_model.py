"""DINOv2 ViT-S/14 纯 torch 推理实现（加载官方 .pth 权重，不依赖 timm）。

支持中间层特征提取（默认第 8 层，局部空间对应性更好）与位置编码插值。
"""

import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DIM = 384
DEPTH = 12
HEADS = 6
PATCH = 14
_NATIVE_GRID = 518 // PATCH  # 官方权重 pos_embed 固定 37x37


class DinoV2Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(DIM, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(DIM, DIM * 3)
        self.attn.proj = nn.Linear(DIM, DIM)
        # 官方权重里 LayerScale 参数名为 ls1.gamma / ls2.gamma
        self.ls1 = nn.Module()
        self.ls1.gamma = nn.Parameter(torch.ones(DIM))
        self.norm2 = nn.LayerNorm(DIM, eps=1e-6)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(DIM, DIM * 4)
        self.mlp.fc2 = nn.Linear(DIM * 4, DIM)
        self.ls2 = nn.Module()
        self.ls2.gamma = nn.Parameter(torch.ones(DIM))
        self.head_dim = DIM // HEADS
        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.attn.qkv(self.norm1(x)).reshape(b, n, 3, HEADS, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        y = (attn @ v).transpose(1, 2).reshape(b, n, c)
        x = x + self.ls1.gamma * self.attn.proj(y)
        y = self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))
        return x + self.ls2.gamma * y


class DinoV2ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + _NATIVE_GRID ** 2, DIM))
        self.mask_token = nn.Parameter(torch.zeros(1, DIM))
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, DIM, kernel_size=PATCH, stride=PATCH)
        self.blocks = nn.ModuleList([DinoV2Block() for _ in range(DEPTH)])
        self.norm = nn.LayerNorm(DIM, eps=1e-6)

    def interpolate_pos_encoding(self, gh, gw):
        pos = self.pos_embed
        n = pos.shape[1] - 1
        if n == gh * gw:
            return pos
        grid0 = int(math.sqrt(n))
        cls_pos, patch_pos = pos[:, :1], pos[:, 1:]
        patch_pos = patch_pos.reshape(1, grid0, grid0, DIM).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(gh, gw), mode="bicubic", align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, gh * gw, DIM)
        return torch.cat([cls_pos, patch_pos], dim=1)

    def forward_features(self, x, layer_idx=8):
        """取中间层特征（默认第 8 层）；只有取最后一层时才过 self.norm"""
        b, _, h, w = x.shape
        gh, gw = h // PATCH, w // PATCH
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(b, -1, -1), x], dim=1)
        x = x + self.interpolate_pos_encoding(gh, gw)
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i == layer_idx - 1:
                break
        if layer_idx >= DEPTH:
            x = self.norm(x)
        return x[:, 1:]  # 去掉 CLS，只保留 patch token


def load_dinov2_model(model_path, device=""):
    if not device:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 加载 DINOv2 权重: {model_path} (device={device})")
    model = DinoV2ViT()
    state_dict = torch.load(model_path, map_location="cpu")
    if "model" in state_dict:
        state_dict = state_dict["model"]
    model.load_state_dict(state_dict, strict=True)
    model.eval().to(device)
    return model, torch.device(device)


def target_size(h, w, infer_size):
    """按长边缩放到 infer_size，宽高取 14 的倍数"""
    scale = infer_size / max(h, w)
    tw = max(PATCH, int(round(w * scale / PATCH)) * PATCH)
    th = max(PATCH, int(round(h * scale / PATCH)) * PATCH)
    return th, tw


def preprocess(img_bgr, th, tw, device):
    img_rgb = cv2.cvtColor(cv2.resize(img_bgr, (tw, th)), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(img_rgb).float().permute(2, 0, 1) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    x = (x - mean) / std
    return x.unsqueeze(0).to(device)


@torch.no_grad()
def extract_patch_features(model, x, grid_hw, layer_idx=8):
    """返回 L2 归一化的 patch 特征 [1, C, gh, gw]"""
    gh, gw = grid_hw
    feats = model.forward_features(x, layer_idx=layer_idx)
    feats = F.normalize(feats, p=2, dim=-1)
    return feats.reshape(1, gh, gw, -1).permute(0, 3, 1, 2)

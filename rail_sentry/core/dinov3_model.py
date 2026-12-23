"""纯 PyTorch DINOv3 ViT-S/16 推理实现（timm 格式 safetensors 权重，不依赖 timm/transformers）。

结构：patch16 + cls + 4 个 register token（reg_token）+ 12 层 ViT，RoPE（base=100, separate）作用于 patch token，
LayerScale gamma_1/gamma_2，qkv 无 bias，proj/mlp 有 bias。支持一次性返回全部 12 层的 patch 特征。
"""

import math
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DIM = 384
DEPTH = 12
HEADS = 6
PATCH = 16
NUM_REG = 4
HEAD_DIM = DIM // HEADS
ROPE_BASE = 100.0

DEFAULT_WEIGHTS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "weights",
    "dinov3", "vit_small_patch16_dinov3_lvd1689m", "model.safetensors",
)


def _rope_rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _rope_apply(x, sin, cos):
    # x: [B, heads, HW, head_dim]；sin/cos: [HW, head_dim]
    return (x * cos) + (_rope_rotate_half(x) * sin)


def rope_sincos(h, w, device, dtype=torch.float32):
    """DINOv3 RoPE（normalize_coords=separate, base=100）；返回 sin, cos [h*w, head_dim]"""
    periods = ROPE_BASE ** (
        2 * torch.arange(HEAD_DIM // 4, device=device, dtype=torch.float32) / (HEAD_DIM / 2)
    )
    coords_h = torch.arange(0.5, h, device=device, dtype=torch.float32) / h
    coords_w = torch.arange(0.5, w, device=device, dtype=torch.float32) / w
    coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1).flatten(0, 1)
    coords = 2.0 * coords - 1.0  # [HW, 2]
    angles = 2 * math.pi * coords[:, :, None] / periods[None, None, :]  # [HW, 2, D/4]
    angles = angles.flatten(1, 2).tile(2)  # [HW, D]
    return torch.sin(angles).to(dtype), torch.cos(angles).to(dtype)


class DinoV3Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(DIM, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(DIM, DIM * 3, bias=False)
        self.attn.proj = nn.Linear(DIM, DIM, bias=True)
        self.gamma_1 = nn.Parameter(torch.ones(DIM))
        self.norm2 = nn.LayerNorm(DIM, eps=1e-6)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(DIM, DIM * 4, bias=True)
        self.mlp.fc2 = nn.Linear(DIM * 4, DIM, bias=True)
        self.gamma_2 = nn.Parameter(torch.ones(DIM))

    def forward(self, x, sin, cos):
        b, n, c = x.shape
        qkv = self.attn.qkv(self.norm1(x)).reshape(b, n, 3, HEADS, HEAD_DIM).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        prefix = n - sin.shape[0]  # cls + reg tokens 不加 RoPE
        q_rope = _rope_apply(q[:, :, prefix:, :], sin, cos)
        k_rope = _rope_apply(k[:, :, prefix:, :], sin, cos)
        q = torch.cat([q[:, :, :prefix, :], q_rope], dim=2)
        k = torch.cat([k[:, :, :prefix, :], k_rope], dim=2)
        y = F.scaled_dot_product_attention(q, k, v)  # [B, heads, N, head_dim]
        y = y.transpose(1, 2).reshape(b, n, c)
        x = x + self.gamma_1 * self.attn.proj(y)
        x = x + self.gamma_2 * self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))
        return x


class DinoV3ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, DIM, kernel_size=PATCH, stride=PATCH, bias=True)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, DIM))
        self.reg_token = nn.Parameter(torch.zeros(1, NUM_REG, DIM))
        self.blocks = nn.ModuleList([DinoV3Block() for _ in range(DEPTH)])
        self.norm = nn.LayerNorm(DIM, eps=1e-6)

    @torch.no_grad()
    def forward_all_layers(self, x, max_layer=None):
        """支持 max_layer 提前退出，避免无用的高层前向计算"""
        b, _, h, w = x.shape
        gh, gw = h // PATCH, w // PATCH
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)  # B, HW, C
        cls = self.cls_token.expand(b, -1, -1)
        reg = self.reg_token.expand(b, -1, -1)
        x = torch.cat([cls, reg, x], dim=1)
        sin, cos = rope_sincos(gh, gw, x.device, x.dtype)

        stop_at = DEPTH if max_layer is None else min(DEPTH, int(max_layer))
        n_prefix = 1 + NUM_REG
        feats = {}
        for i, blk in enumerate(self.blocks, start=1):
            x = blk(x, sin, cos)
            if max_layer is None or i == stop_at:
                patch_tok = x[:, n_prefix:]
                if i >= DEPTH:
                    patch_tok = self.norm(patch_tok)
                tok = F.normalize(patch_tok, p=2, dim=-1)
                feats[i] = tok.reshape(b, gh, gw, DIM).permute(0, 3, 1, 2).contiguous()
            if i >= stop_at:
                break
        return feats


def load_dinov3(weights_path=None, device=None):
    weights_path = weights_path or DEFAULT_WEIGHTS
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    from safetensors.torch import load_file

    sd = load_file(weights_path, device="cpu")
    model = DinoV3ViT()
    model.load_state_dict(sd, strict=True)
    model.eval().to(device)
    return model


def target_size_mult16(h, w, infer_size=704):
    scale = infer_size / max(h, w)
    tw = max(PATCH, int(round(w * scale / PATCH)) * PATCH)
    th = max(PATCH, int(round(h * scale / PATCH)) * PATCH)
    return th, tw


def preprocess_bgr(img_bgr, th, tw, device):
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (tw, th), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return ((x - mean) / std).unsqueeze(0).to(device)


if __name__ == "__main__":
    # 简单自检：同图 vs 同图 余弦距离应全 0，不同图应有差异
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = load_dinov3(device=dev)
    a = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "without.png"))
    assert a is not None, "找不到 without.png"
    th, tw = target_size_mult16(*a.shape[:2], 704)
    x = preprocess_bgr(a, th, tw, dev)
    f1 = m.forward_all_layers(x)
    f2 = m.forward_all_layers(x)
    d_same = (1.0 - (f1[6] * f2[6]).sum(dim=1)).max().item()
    print(f"[SELF-CHECK] input={tw}x{th}, layers={len(f1)}, self-dist max={d_same:.6f}")

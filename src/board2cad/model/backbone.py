"""DINOv2 ViT-S/14 backbone with optional rank-8 LoRA on the attention query and value projections."""
from __future__ import annotations

import torch
import torch.nn as nn


class LoRAQKV(nn.Module):
    """Wraps a fused qkv Linear(d, 3d); adds low-rank updates to the q and v slices only."""

    def __init__(self, qkv: nn.Linear, rank: int = 8, alpha: float = 8.0):
        super().__init__()
        self.qkv = qkv
        d = qkv.in_features
        self.d, self.scale = d, alpha / rank
        self.lora_q_a = nn.Parameter(torch.randn(rank, d) * (1 / d ** 0.5))
        self.lora_q_b = nn.Parameter(torch.zeros(d, rank))
        self.lora_v_a = nn.Parameter(torch.randn(rank, d) * (1 / d ** 0.5))
        self.lora_v_b = nn.Parameter(torch.zeros(d, rank))

    def forward(self, x):
        out = self.qkv(x)
        dq = (x @ self.lora_q_a.t()) @ self.lora_q_b.t() * self.scale
        dv = (x @ self.lora_v_a.t()) @ self.lora_v_b.t() * self.scale
        zero = torch.zeros_like(dq)
        return out + torch.cat([dq, zero, dv], dim=-1)


class TinyBackbone(nn.Module):
    """Offline/test stand-in with the same interface (cls + patch tokens, dim 384). Not a ViT-S."""

    embed_dim = 384

    def __init__(self, dim: int = 384):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 32, 7, 7), nn.GELU(), nn.Conv2d(32, 64, 2, 2), nn.GELU(),
                                  nn.Conv2d(64, dim, 1))
        self.blocks = nn.ModuleList()

    def forward_features(self, x):
        f = self.conv(x)
        p = f.flatten(2).transpose(1, 2)
        return {"x_norm_clstoken": p.mean(1), "x_norm_patchtokens": p}


class Backbone(nn.Module):
    def __init__(self, name: str = "dinov2_vits14", pretrained: bool = True, lora_rank: int = 8):
        super().__init__()
        if name == "tiny":
            self.net = TinyBackbone()
        else:
            self.net = torch.hub.load("facebookresearch/dinov2", name, pretrained=pretrained, trust_repo=True)
        self.embed_dim = self.net.embed_dim
        self.lora_rank = lora_rank
        for p in self.net.parameters():
            p.requires_grad = False
        self.has_lora = False
        if lora_rank > 0 and len(self.net.blocks):
            for blk in self.net.blocks:
                blk.attn.qkv = LoRAQKV(blk.attn.qkv, lora_rank)
            self.has_lora = True
        self.set_lora_trainable(False)
        # ImageNet normalisation expected by DINOv2
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def lora_parameters(self):
        return [p for n, p in self.named_parameters() if "lora_" in n]

    def set_lora_trainable(self, flag: bool):
        for p in self.lora_parameters():
            p.requires_grad = flag

    def forward(self, images: torch.Tensor):
        """images (N,3,H,W) float in [0,1] -> (cls (N,D), patches (N,T,D), grid side)."""
        x = (images - self.mean) / self.std
        out = self.net.forward_features(x)
        patches = out["x_norm_patchtokens"]
        g = int(round(patches.shape[1] ** 0.5))
        return out["x_norm_clstoken"], patches, g

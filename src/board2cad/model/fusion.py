"""Multi-view fusion: K per-view tokens (+ camera pose + view index) -> 4-layer transformer."""
from __future__ import annotations

import torch
import torch.nn as nn


class ViewFusion(nn.Module):
    def __init__(self, d: int = 384, layers: int = 4, ff: int = 1536, heads: int = 6, max_views: int = 8,
                 tokens_per_view: int = 1, pose_dim: int = 12, dropout: float = 0.1):
        super().__init__()
        self.pose_proj = nn.Linear(pose_dim, d)
        self.view_emb = nn.Embedding(max_views, d)
        self.tok_pos = nn.Parameter(torch.zeros(tokens_per_view, d)) if tokens_per_view > 1 else None
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)

    def forward(self, feats: torch.Tensor, poses: torch.Tensor) -> torch.Tensor:
        """feats (B,K,T,d), poses (B,K,12) -> memory (B,K*T,d)."""
        B, K, T, d = feats.shape
        x = feats + self.pose_proj(poses)[:, :, None, :] + self.view_emb(torch.arange(K, device=feats.device))[None, :, None, :]
        if self.tok_pos is not None:
            x = x + self.tok_pos[None, None]
        return self.encoder(x.reshape(B, K * T, d))

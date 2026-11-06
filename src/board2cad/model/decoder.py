"""Autoregressive program decoder with aligned continuous heads.

Position j holds token_j. Its hidden state predicts (a) token_{j+1}, and (b) the
continuous values + rotation class *of token_j* (so the numbers are aligned with
their part token and conditioned on its package id). The coordinates of
token_{j-1} are fed back as input at position j so the decoder knows what it has
already placed.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..grammar import MAX_LEN, VOCAB


class ProgramDecoder(nn.Module):
    def __init__(self, d: int = 384, layers: int = 6, ff: int = 1536, heads: int = 6, dropout: float = 0.1,
                 coord_bins: int = 0):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB, d)
        self.pos_emb = nn.Embedding(MAX_LEN, d)
        self.coord_in = nn.Linear(8, d)  # prev (x,y,w,h) + prev rotation one-hot
        layer = nn.TransformerDecoderLayer(d, heads, ff, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers, norm=nn.LayerNorm(d))
        self.head_tok = nn.Linear(d, VOCAB)
        self.head_coord = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 4))
        self.head_rot = nn.Linear(d, 4)
        self.nb = coord_bins
        if coord_bins:
            self.head_xbin = nn.Linear(d, coord_bins)
            self.head_ybin = nn.Linear(d, coord_bins)

    def forward(self, tokens, prev_cin, memory):
        """tokens (B,L), prev_cin (B,L,8) (already shifted), memory (B,M,d)."""
        L = tokens.shape[1]
        x = self.tok_emb(tokens) + self.pos_emb(torch.arange(L, device=tokens.device))[None] + self.coord_in(prev_cin)
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=tokens.device), 1)
        h = self.decoder(x, memory, tgt_mask=mask, tgt_is_causal=True)
        c, bins = self.head_coord(h), None
        if self.nb:
            bins = torch.stack([self.head_xbin(h), self.head_ybin(h)], 2)  # (B,T,2,nb)
            xy = (bins.argmax(-1) + 0.5 + 0.5 * torch.tanh(c[..., :2])) / self.nb
            c = torch.cat([xy, c[..., 2:]], -1)
        return self.head_tok(h), c, self.head_rot(h), bins

"""Full model: DINOv2(+LoRA) -> view fusion -> program decoder."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..grammar import BOS, EOS, MAX_PARTS, PAD, PKG_OFFSET, VOCAB, allowed_next, targets_to_board
from .backbone import Backbone
from .decoder import ProgramDecoder
from .fusion import ViewFusion


@dataclass
class ModelConfig:
    backbone: str = "dinov2_vits14"
    pretrained: bool = True
    lora_rank: int = 8
    d: int = 384
    fusion_layers: int = 4
    decoder_layers: int = 6
    ff: int = 1536
    heads: int = 6
    pool: str = "cls"        # "cls" = one token per view (proposal); "grid" = cls + 4x4 patch grid (ablation)
    pool_grid: int = 4
    dropout: float = 0.1
    max_views: int = 8
    backbone_chunk: int = 32  # images per backbone forward pass


class Board2CAD(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()
        self.backbone = Backbone(cfg.backbone, cfg.pretrained, cfg.lora_rank)
        assert self.backbone.embed_dim == cfg.d
        self.tokens_per_view = 1 if cfg.pool == "cls" else 1 + cfg.pool_grid ** 2
        self.fusion = ViewFusion(cfg.d, cfg.fusion_layers, cfg.ff, cfg.heads, cfg.max_views,
                                 self.tokens_per_view, dropout=cfg.dropout)
        self.decoder = ProgramDecoder(cfg.d, cfg.decoder_layers, cfg.ff, cfg.heads, cfg.dropout)

    # ---- encoding -------------------------------------------------------------------------
    def view_features(self, images: torch.Tensor) -> torch.Tensor:
        """images (B,K,3,H,W) uint8/float -> (B,K,T,d)."""
        B, K = images.shape[:2]
        flat = images.flatten(0, 1)
        flat = flat.float() / 255.0 if flat.dtype == torch.uint8 else flat
        train_bb = any(p.requires_grad for p in self.backbone.parameters())
        outs = []
        for s in range(0, len(flat), self.cfg.backbone_chunk):
            with torch.set_grad_enabled(train_bb and torch.is_grad_enabled()):
                cls, patches, g = self.backbone(flat[s:s + self.cfg.backbone_chunk])
            if self.cfg.pool == "cls":
                outs.append(cls[:, None])
            else:
                grid = patches.transpose(1, 2).reshape(len(cls), -1, g, g)
                grid = F.adaptive_avg_pool2d(grid.float(), self.cfg.pool_grid).flatten(2).transpose(1, 2)
                outs.append(torch.cat([cls[:, None], grid.to(cls.dtype)], 1))
        return torch.cat(outs).reshape(B, K, self.tokens_per_view, -1)

    def encode(self, images, poses):
        return self.fusion(self.view_features(images).to(poses.dtype), poses)

    # ---- teacher-forced training pass ------------------------------------------------------
    @staticmethod
    def _shifted_inputs(coords, rot, kind):
        oh = F.one_hot(rot, 4).float() * (kind == 2).unsqueeze(-1).float()
        cin = torch.cat([coords, oh], -1)
        return torch.cat([torch.zeros_like(cin[:, :1]), cin[:, :-1]], 1)

    def forward(self, images, poses, tokens, coords, rot, kind):
        memory = self.encode(images, poses)
        logits, coord_pred, rot_logits = self.decoder(tokens, self._shifted_inputs(coords, rot, kind), memory)
        return logits, coord_pred, rot_logits

    def loss(self, batch: dict, w_coord: float = 0.5, w_rot: float = 0.25) -> dict:
        tokens, coords, rot, kind = batch["tokens"], batch["coords"], batch["rot"], batch["kind"]
        logits, cpred, rlog = self(batch["images"], batch["poses"], tokens, coords, rot, kind)
        l_tok = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB).float(), tokens[:, 1:].reshape(-1), ignore_index=PAD)
        sel = kind > 0
        l_coord = (cpred[sel].float() - coords[sel]).abs().mean() if sel.any() else logits.sum() * 0
        part = kind == 2
        l_rot = F.cross_entropy(rlog[part].float(), rot[part]) if part.any() else logits.sum() * 0
        total = l_tok + w_coord * l_coord + w_rot * l_rot
        with torch.no_grad():
            m = tokens[:, 1:] != PAD
            acc = ((logits[:, :-1].argmax(-1) == tokens[:, 1:]) & m).sum().item() / max(m.sum().item(), 1)
            racc = (rlog[part].argmax(-1) == rot[part]).float().mean().item() if part.any() else 0.0
        return {"loss": total, "tok": l_tok.item(), "coord": l_coord.item(), "rot": l_rot.item(),
                "tok_acc": acc, "rot_acc": racc}

    # ---- decoding --------------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, images, poses, max_parts: int = MAX_PARTS):
        """Greedy constrained decoding -> list[Board | None] (None if the sequence is unusable)."""
        was_training = self.training
        self.eval()
        dev = poses.device
        memory = self.encode(images, poses)
        B = memory.shape[0]
        toks = torch.full((B, 1), BOS, dtype=torch.long, device=dev)
        coords = torch.zeros(B, 0, 4, device=dev)
        rots = torch.zeros(B, 0, dtype=torch.long, device=dev)
        n_parts = np.zeros(B, int)
        done = np.zeros(B, bool)
        for _ in range(max_parts + 2):
            s = toks.shape[1] - 1
            pos = torch.arange(toks.shape[1], device=dev)[None].expand_as(toks)
            kind = torch.where(pos >= 2, 2, torch.where(pos == 1, 1, 0))
            c_full = torch.cat([coords, torch.zeros(B, 1, 4, device=dev)], 1)
            r_full = torch.cat([rots, torch.zeros(B, 1, dtype=torch.long, device=dev)], 1)
            logits, cpred, rlog = self.decoder(toks, self._shifted_inputs(c_full, r_full, kind), memory)
            coords = torch.cat([coords, cpred[:, -1:]], 1)
            rots = torch.cat([rots, rlog[:, -1:].argmax(-1)], 1)
            masks = np.stack([allowed_next(int(toks[b, -1]), int(n_parts[b])) for b in range(B)])
            lg = logits[:, -1].float().masked_fill(~torch.from_numpy(masks).to(dev), float("-inf"))
            nxt = lg.argmax(-1)
            nxt[torch.from_numpy(done).to(dev)] = PAD
            for b in range(B):
                if not done[b] and int(nxt[b]) >= PKG_OFFSET:
                    n_parts[b] += 1
                if not done[b] and int(nxt[b]) == EOS:
                    done[b] = True
            toks = torch.cat([toks, nxt[:, None]], 1)
            if done.all():
                break
        boards = []
        t_np, c_np, r_np = toks.cpu().numpy(), coords.cpu().numpy(), rots.cpu().numpy()
        for b in range(B):
            try:
                boards.append(targets_to_board(t_np[b], c_np[b], r_np[b]))
            except Exception:
                boards.append(None)
        self.train(was_training)
        return boards

    # ---- parameter bookkeeping -----------------------------------------------------------------
    def set_stage(self, stage: int):
        """stage 1: backbone frozen (no LoRA); stage 2: LoRA adapters enabled."""
        self.backbone.set_lora_trainable(stage >= 2)

    def param_groups(self) -> dict:
        return count_params(self)


def count_params(model: Board2CAD) -> dict:
    n = lambda params: sum(p.numel() for p in params)  # noqa: E731
    bb_base = [p for name, p in model.backbone.named_parameters() if "lora_" not in name]
    lora = model.backbone.lora_parameters()
    fusion, dec = n(model.fusion.parameters()), n(model.decoder.parameters())
    d = model.decoder
    heads = n(list(d.head_tok.parameters()) + list(d.head_coord.parameters()) + list(d.head_rot.parameters()))
    emb_dec = n(list(d.tok_emb.parameters()) + list(d.pos_emb.parameters()) + list(d.coord_in.parameters()))
    emb_fus = n(list(model.fusion.pose_proj.parameters()) + list(model.fusion.view_emb.parameters()))
    if model.fusion.tok_pos is not None:
        emb_fus += model.fusion.tok_pos.numel()
    core_fusion = n(model.fusion.encoder.parameters())
    core_dec = n(d.decoder.parameters())
    out = {"backbone_frozen": n(bb_base), "lora": n(lora), "fusion_transformer": core_fusion,
           "decoder_transformer": core_dec, "embeddings_and_heads": emb_dec + emb_fus + heads}
    out["trainable_planned"] = out["lora"] + core_fusion + core_dec + out["embeddings_and_heads"]
    out["total"] = out["trainable_planned"] + out["backbone_frozen"]
    return out

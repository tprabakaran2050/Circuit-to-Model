"""Full model: DINOv2(+LoRA) -> view fusion -> program decoder."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..packages import ALL_PACKAGES, PACKAGES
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
    geo_pos: bool = False     # add board-plane ray-hit position embedding to grid tokens
    fov_deg: float = 50.0     # must match make_cameras
    coord_bins: int = 0       # >0: x,y as bin classification + residual
    aux_cells: float = 0.0    # >0: weight of dense per-cell (object, package) loss on fusion grid tokens
    aux_src: str = "memory"   # "memory": aux head on fusion output; "features": on pre-fusion grid tokens


class Board2CAD(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()
        self.backbone = Backbone(cfg.backbone, cfg.pretrained, cfg.lora_rank)
        assert self.backbone.embed_dim == cfg.d
        self.tokens_per_view = 1 if cfg.pool == "cls" else 1 + cfg.pool_grid ** 2
        self.fusion = ViewFusion(cfg.d, cfg.fusion_layers, cfg.ff, cfg.heads, cfg.max_views,
                                 self.tokens_per_view, dropout=cfg.dropout)
        self.decoder = ProgramDecoder(cfg.d, cfg.decoder_layers, cfg.ff, cfg.heads, cfg.dropout, cfg.coord_bins)
        if cfg.geo_pos:
            assert cfg.pool == "grid", "geo_pos needs pool=grid"
            self.geo_proj = nn.Linear(26, cfg.d)
        if cfg.aux_cells > 0:
            assert cfg.pool == "grid", "aux_cells needs pool=grid"
            self.aux_head = nn.Linear(cfg.d, 1 + len(ALL_PACKAGES))
            self.register_buffer("pkg_z", torch.tensor([PACKAGES[n].z for n in ALL_PACKAGES], dtype=torch.float32), persistent=False)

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

    @staticmethod
    def project_points(poses: torch.Tensor, pts_mm: torch.Tensor, res: int, fov_deg: float = 50.0):
        """poses (B,K,12), pts (B,N,3) board frame mm -> pixels (B,K,N,2), camera depth (B,K,N)."""
        c = res / 2
        f = c / math.tan(math.radians(fov_deg) / 2)
        poses = poses.float()
        R, C = poses[..., :9].reshape(*poses.shape[:2], 3, 3), poses[..., 9:] * 150.0
        pc = torch.einsum("bkij,bknj->bkni", R, pts_mm.float()[:, None] - C[:, :, None])
        z = pc[..., 2]
        zs = torch.where(z.abs() < 1e-6, torch.full_like(z, 1e-6), z)
        return torch.stack([f * pc[..., 0] / zs + c, f * pc[..., 1] / zs + c], -1), z

    def lift_grid(self, poses: torch.Tensor, res: int) -> torch.Tensor:
        """Board-plane (z=0) hit point in mm of each grid-cell centre ray: (B,K,G*G,2)."""
        G = self.cfg.pool_grid
        c = res / 2
        f = c / math.tan(math.radians(self.cfg.fov_deg) / 2)
        poses = poses.float()
        R, C = poses[..., :9].reshape(*poses.shape[:2], 3, 3), poses[..., 9:] * 150.0
        px = (torch.arange(G, device=poses.device, dtype=torch.float32) + 0.5) * res / G
        v, u = torch.meshgrid(px, px, indexing="ij")
        d_cam = torch.stack([(u - c) / f, (v - c) / f, torch.ones_like(u)], -1).reshape(-1, 3)
        d = torch.einsum("bkji,nj->bkni", R, d_cam)  # R^T d_cam
        dz = d[..., 2].clamp(max=-1e-6)
        s = (-C[:, :, None, 2] / dz).clamp(0, 3000)
        return C[:, :, None, :2] + s[..., None] * d[..., :2]

    def _geo_embed(self, poses, res):
        xy = self.lift_grid(poses, res) / 120.0
        freq = (2.0 ** torch.arange(6, device=xy.device)) * math.pi
        a = xy[..., None] * freq  # (B,K,N,2,6)
        e = torch.cat([xy, a.sin().flatten(-2), a.cos().flatten(-2)], -1)  # 2+12+12 = 26
        return self.geo_proj(e)

    def _aux_loss(self, memory, batch):
        """Dense supervision: grid cell containing a projected part centre -> object + package class."""
        tokens, coords, kind, poses = batch["tokens"], batch["coords"], batch["kind"], batch["poses"]
        B, K = poses.shape[:2]
        G, res = self.cfg.pool_grid, batch["images"].shape[-1]
        T = 1 + G * G
        logit = self.aux_head(memory.reshape(B, K, T, -1)[:, :, 1:]).float()  # (B,K,G*G,1+NPKG)
        W, L = coords[:, 1, 0] * 120, coords[:, 1, 1] * 120
        part = kind == 2
        pkg = (tokens - PKG_OFFSET).clamp(0, len(ALL_PACKAGES) - 1)
        pts = torch.stack([coords[..., 0] * W[:, None], coords[..., 1] * L[:, None], self.pkg_z[pkg]], -1)
        uv, z = self.project_points(poses, pts, res, self.cfg.fov_deg)  # (B,K,N,2)
        ok = part[:, None] & (z > 0) & (uv >= 0).all(-1) & (uv < res).all(-1)
        ij = (uv * G / res).floor().long().clamp(0, G - 1)
        flat = ij[..., 1] * G + ij[..., 0]  # uv = (u, v): row i from v, col j from u
        bi, ki, ni = ok.nonzero(as_tuple=True)
        idx = (bi * K + ki) * (G * G) + flat[bi, ki, ni]
        obj = torch.zeros(B * K * G * G, device=memory.device)
        cls = torch.zeros(B * K * G * G, dtype=torch.long, device=memory.device)
        obj[idx] = 1.0
        cls[idx] = pkg[bi, ni]
        lg = logit.reshape(-1, logit.shape[-1])
        l_obj = F.binary_cross_entropy_with_logits(lg[:, 0], obj, pos_weight=torch.tensor(10.0, device=obj.device))
        pos = obj > 0
        l_cls = F.cross_entropy(lg[pos, 1:], cls[pos]) if pos.any() else lg.sum() * 0
        pred = lg[:, 0] > 0
        tp = (pred & pos).sum().item()
        rec = tp / max(pos.sum().item(), 1)
        prec = tp / max(pred.sum().item(), 1)
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        return l_obj + l_cls, rec, prec, f1

    def _features(self, images, poses):
        feats = self.view_features(images).to(poses.dtype)
        if self.cfg.geo_pos:
            geo = self._geo_embed(poses, images.shape[-1]).to(feats.dtype)
            feats = torch.cat([feats[:, :, :1], feats[:, :, 1:] + geo], 2)
        return feats

    def encode(self, images, poses):
        return self.fusion(self._features(images, poses), poses)

    # ---- teacher-forced training pass ------------------------------------------------------
    @staticmethod
    def _shifted_inputs(coords, rot, kind):
        oh = F.one_hot(rot, 4).float() * (kind == 2).unsqueeze(-1).float()
        cin = torch.cat([coords, oh], -1)
        return torch.cat([torch.zeros_like(cin[:, :1]), cin[:, :-1]], 1)

    def forward(self, images, poses, tokens, coords, rot, kind):
        memory = self.encode(images, poses)
        logits, coord_pred, rot_logits, bins = self.decoder(tokens, self._shifted_inputs(coords, rot, kind), memory)
        return logits, coord_pred, rot_logits, bins

    def loss(self, batch: dict, w_coord: float = 0.5, w_rot: float = 0.25) -> dict:
        tokens, coords, rot, kind = batch["tokens"], batch["coords"], batch["rot"], batch["kind"]
        feats = self._features(batch["images"], batch["poses"])
        memory = self.fusion(feats, batch["poses"])
        logits, cpred, rlog, bins = self.decoder(tokens, self._shifted_inputs(coords, rot, kind), memory)
        l_tok = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB).float(), tokens[:, 1:].reshape(-1), ignore_index=PAD)
        sel = kind > 0
        l_coord = (cpred[sel].float() - coords[sel]).abs().mean() if sel.any() else logits.sum() * 0
        part = kind == 2
        l_rot = F.cross_entropy(rlog[part].float(), rot[part]) if part.any() else logits.sum() * 0
        l_dec = l_coord  # decoded-coordinate L1 (logged; comparable across modes)
        l_bin = logits.sum() * 0
        if bins is not None and sel.any():
            nb = self.cfg.coord_bins
            t = coords[sel][:, :2].float()
            b = (t * nb).floor().long().clamp(0, nb - 1)
            q = t * nb - b - 0.5
            bl = bins[sel].float()  # (N,2,nb)
            l_bin = (F.cross_entropy(bl[:, 0], b[:, 0]) + F.cross_entropy(bl[:, 1], b[:, 1])) / 2
            # recover 0.5*tanh(r) from decoded coords (argmax bin is constant; gradient flows to r)
            res = cpred[sel][:, :2].float() * nb - bl.argmax(-1) - 0.5
            wh = (cpred[sel][:, 2:].float() - coords[sel][:, 2:]).abs().sum()
            l_coord = ((res - q).abs().sum() + wh) / (4 * len(t))
        total = l_tok + w_coord * l_coord + w_rot * l_rot + 0.5 * l_bin
        extra = {}
        if self.cfg.aux_cells > 0:
            l_aux, rec, prec, f1 = self._aux_loss(feats if self.cfg.aux_src == "features" else memory, batch)
            total = total + self.cfg.aux_cells * l_aux
            extra = {"aux": l_aux.item(), "aux_rec": rec, "aux_prec": prec, "aux_f1": f1}
        with torch.no_grad():
            m = tokens[:, 1:] != PAD
            acc = ((logits[:, :-1].argmax(-1) == tokens[:, 1:]) & m).sum().item() / max(m.sum().item(), 1)
            racc = (rlog[part].argmax(-1) == rot[part]).float().mean().item() if part.any() else 0.0
        return {"loss": total, "tok": l_tok.item(), "coord": l_dec.item(), "bin": l_bin.item(), "rot": l_rot.item(),
                "tok_acc": acc, "rot_acc": racc, **extra}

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
            logits, cpred, rlog, _ = self.decoder(toks, self._shifted_inputs(c_full, r_full, kind), memory)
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
    if d.nb:
        heads += n(list(d.head_xbin.parameters()) + list(d.head_ybin.parameters()))
    if hasattr(model, "geo_proj"):
        heads += n(model.geo_proj.parameters())
    if hasattr(model, "aux_head"):
        heads += n(model.aux_head.parameters())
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

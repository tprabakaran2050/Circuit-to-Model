"""On-the-fly batches. Images are never stored: a board is a function of its seed
and the GPU renderer produces K views in ~25 ms, so 10k-50k boards cost no disk."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..grammar import board_to_targets
from .generate import GenConfig, generate_board
from .render import RANDOMIZATIONS, Appearance, make_cameras, render_views


@dataclass
class DataConfig:
    res: int = 448
    ring_views: int = 8          # cameras on the orbit; K of them are used
    gen: GenConfig = field(default_factory=GenConfig)
    randomize: dict = field(default_factory=lambda: {k: True for k in RANDOMIZATIONS})
    pose_rot_noise_deg: float = 1.0
    pose_trans_noise_mm: float = 2.0
    first_views: bool = False    # use views 0..K-1 instead of a random subset (deterministic eval)


def make_batch(seeds, cfg: DataConfig, K: int, device="cpu", salt: int = 0, train: bool = True) -> dict:
    imgs, poses, toks, coords, rots, kinds, boards, vis, hits, cams_l = ([] for _ in range(10))
    for seed in seeds:
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(salt)]))
        board = generate_board(int(seed), cfg.gen)
        cams = make_cameras(board, rng, cfg.ring_views, cfg.res)
        idx = np.arange(K) if cfg.first_views else np.sort(rng.choice(cfg.ring_views, K, replace=False))
        cams = cams.subset(idx)
        app = Appearance.sample(rng, cfg.randomize)
        out = render_views(board, cams, app, device, rng)
        t, c, r, k = board_to_targets(board)
        imgs.append(out["img"])
        vis.append(out["vis"])
        hits.append(out["hit"])
        nr, nt = (cfg.pose_rot_noise_deg, cfg.pose_trans_noise_mm) if train else (0.0, 0.0)
        poses.append(torch.from_numpy(cams.pose_features(nr, nt, rng)))
        toks.append(t), coords.append(c), rots.append(r), kinds.append(k)
        boards.append(board.canonical())
        cams_l.append(cams)
    return {
        "images": torch.stack(imgs),                     # (B,K,3,H,W) uint8
        "poses": torch.stack(poses).to(device),          # (B,K,12)
        "tokens": torch.from_numpy(np.stack(toks)).to(device),
        "coords": torch.from_numpy(np.stack(coords)).to(device),
        "rot": torch.from_numpy(np.stack(rots)).to(device),
        "kind": torch.from_numpy(np.stack(kinds)).to(device),
        "boards": boards, "vis": vis, "hits": hits, "cams": cams_l, "seeds": list(seeds),
    }

"""Evaluate a model on a list of layout seeds."""
from __future__ import annotations

import time

import torch

from ..builder import is_executable
from ..program import board_to_dsl
from ..synth.dataset import DataConfig, make_batch
from .match import Scores, hidden_parts


@torch.no_grad()
def evaluate(model, seeds, data_cfg: DataConfig, K: int, device="cuda", batch_size: int = 8,
             check_cadquery: bool = False, salt: int = 12345) -> dict:
    sc = Scores()
    model.eval()
    t_gen, n = 0.0, 0
    for s in range(0, len(seeds), batch_size):
        batch = make_batch(seeds[s:s + batch_size], data_cfg, K, device, salt=salt, train=False)
        t0 = time.time()
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=device != "cpu"):
            preds = model.generate(batch["images"].to(device), batch["poses"])
        t_gen += time.time() - t0
        n += len(preds)
        for pred, gt, vis in zip(preds, batch["boards"], batch["vis"]):
            ex = None if pred is None else is_executable(board_to_dsl(pred.canonical()), use_cadquery=check_cadquery)
            sc.add(pred, gt, hidden_parts(vis.cpu().numpy()), ex)
    out = sc.summary()
    out["sec_per_board"] = t_gen / max(n, 1)
    out["K"] = K
    return out

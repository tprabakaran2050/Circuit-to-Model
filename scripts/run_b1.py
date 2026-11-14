"""Train the B1 grid detector on frozen DINOv2 patch features and evaluate the full
detect -> lift -> merge -> template pipeline for K in {1,4,8} on the same test seeds as the main model.

usage: python scripts/run_b1.py --config configs/base.yaml --steps 3000
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from board2cad.baselines.b1_detect_place import (GridDetector, build_targets, decode_grid, detections_to_board,
                                                  detector_loss)
from board2cad.cli import load_config
from board2cad.eval.match import Scores, hidden_parts
from board2cad.model.backbone import Backbone
from board2cad.synth.dataset import make_batch
from board2cad.synth.generate import split_seeds

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/base.yaml")
ap.add_argument("--eval-config", default=None, help="config whose data: section is used for test only")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--out", default="runs/b1")
a = ap.parse_args()

tc, mc, dc = load_config(a.config)
dc_eval = load_config(a.eval_config)[2] if a.eval_config else dc
dev = tc.device
rng = np.random.default_rng(tc.seed)
seeds = split_seeds(tc.n_train, tc.n_val, tc.n_test, base_seed=tc.seed)
bb = Backbone(mc.backbone, True, 0).to(dev).eval()
det = GridDetector().to(dev)
opt = torch.optim.AdamW(det.parameters(), 3e-4, weight_decay=0.01)


def patches_and_targets(batch):
    imgs = batch["images"].flatten(0, 1).float().div(255).to(dev)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        _, patches, g = bb(imgs)
    tgt = build_targets(zip(batch["boards"], batch["cams"], [v.cpu().numpy() for v in batch["vis"]]), dc.res, g, dev)
    return patches.float(), g, tgt


t0 = time.time()
for it in range(a.steps):
    for gp in opt.param_groups:
        gp["lr"] = 3e-4 * 0.5 * (1 + np.cos(np.pi * it / a.steps))
    s = rng.choice(seeds["train"], a.bs, replace=False)
    batch = make_batch(s, dc, int(rng.choice([1, 2, 4, 8])), dev, salt=int(rng.integers(1 << 20)), train=True)
    patches, g, tgt = patches_and_targets(batch)
    loss = detector_loss(det(patches, g), tgt)
    opt.zero_grad(), loss.backward(), opt.step()
    if it % 100 == 0:
        print(f"[b1 {it}/{a.steps}] loss={loss.item():.3f} {time.time() - t0:.0f}s", flush=True)

det.eval()
results = {}
for K in (1, 4, 8):
    sc = Scores()
    t_k = time.time()
    for i in range(0, len(seeds["test"]), 4):
        batch = make_batch(seeds["test"][i:i + 4], dc_eval, K, dev, salt=12345, train=False)
        patches, g, _ = patches_and_targets(batch)
        with torch.no_grad():
            per_img = decode_grid(det(patches, g))
        for b, (board, cams, vis) in enumerate(zip(batch["boards"], batch["cams"], batch["vis"])):
            pred = detections_to_board(per_img[b * K:(b + 1) * K], cams, board.width, board.length)
            sc.add(pred, board, hidden_parts(vis.cpu().numpy()), True)
    results[K] = sc.summary()
    results[K]["sec_per_board"] = (time.time() - t_k) / len(seeds["test"])  # includes rendering
    print(K, json.dumps(results[K]), flush=True)
print(f"train+eval wall {time.time() - t0:.0f}s, peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
Path(a.out).mkdir(parents=True, exist_ok=True)
Path(a.out, "results.json").write_text(json.dumps(results, indent=1))
torch.save(det.state_dict(), Path(a.out, "detector.pt"))

"""Two-stage training: (1) backbone frozen, fusion+decoder train; (2) LoRA enabled, short fine-tune."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .eval.evaluate import evaluate
from .model.board2cad import Board2CAD, ModelConfig, count_params
from .synth.dataset import DataConfig, make_batch
from .synth.generate import GenConfig, split_seeds


@dataclass
class TrainConfig:
    name: str = "debug"
    out_dir: str = "runs"
    n_train: int = 1000
    n_val: int = 64
    n_test: int = 64
    batch_size: int = 8
    grad_accum: int = 1
    steps_stage1: int = 500
    steps_stage2: int = 100
    lr: float = 3e-4
    lr_lora: float = 1e-4
    weight_decay: float = 0.01
    warmup: int = 50
    k_choices: list = field(default_factory=lambda: [1, 2, 4, 8])
    eval_every: int = 250
    eval_K: int = 4
    seed: int = 0
    fixed_epoch_salt: bool = False   # True = identical views every epoch (used to overfit tiny sets)
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    amp: bool = True
    log_every: int = 25


def _lr_at(step, total, base, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    return base * 0.5 * (1 + np.cos(np.pi * (step - warmup) / max(total - warmup, 1)))


def make_optimizer(model: Board2CAD, cfg: TrainConfig, stage: int):
    base = [p for n, p in model.named_parameters() if "lora_" not in n and p.requires_grad]
    groups = [{"params": base, "lr": cfg.lr, "base_lr": cfg.lr}]
    if stage >= 2:
        groups.append({"params": model.backbone.lora_parameters(), "lr": cfg.lr_lora, "base_lr": cfg.lr_lora})
    return torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)


def train(cfg: TrainConfig, model_cfg: ModelConfig, data_cfg: DataConfig, model: Board2CAD | None = None,
          train_seeds=None, val_seeds=None, log=print) -> dict:
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = cfg.device
    splits = split_seeds(cfg.n_train, cfg.n_val, cfg.n_test, base_seed=cfg.seed)
    train_seeds = train_seeds if train_seeds is not None else splits["train"]
    val_seeds = val_seeds if val_seeds is not None else splits["val"]
    model = (model or Board2CAD(model_cfg)).to(dev)
    run = Path(cfg.out_dir) / cfg.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(
        {"train": asdict(cfg), "model": asdict(model_cfg), "params": count_params(model)}, indent=1, default=str))
    logf = open(run / "log.jsonl", "a")
    history, step = [], 0
    for stage, n_steps in ((1, cfg.steps_stage1), (2, cfg.steps_stage2)):
        if n_steps <= 0:
            continue
        model.set_stage(stage)
        opt = make_optimizer(model, cfg, stage)
        model.train()
        t0 = time.time()
        for it in range(n_steps):
            for g in opt.param_groups:
                g["lr"] = _lr_at(it, n_steps, g["base_lr"], cfg.warmup if stage == 1 else 10)
            opt.zero_grad(set_to_none=True)
            stats = None
            for _ in range(cfg.grad_accum):
                seeds = rng.choice(train_seeds, cfg.batch_size, replace=len(train_seeds) < cfg.batch_size)
                K = int(rng.choice(cfg.k_choices))
                salt = 0 if cfg.fixed_epoch_salt else int(rng.integers(1 << 20))
                batch = make_batch(seeds, data_cfg, K, dev, salt=salt, train=True)
                batch["images"] = batch["images"].to(dev)
                with torch.autocast(device_type=torch.device(dev).type, dtype=torch.bfloat16, enabled=cfg.amp and dev != "cpu"):
                    stats = model.loss(batch)
                (stats["loss"] / cfg.grad_accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if it % cfg.log_every == 0 or it == n_steps - 1:
                rec = {"step": step, "stage": stage, "K": K, "loss": stats["loss"].item(), **{k: stats[k] for k in ("tok", "coord", "rot", "tok_acc", "rot_acc", "aux", "aux_rec", "aux_prec", "aux_f1") if k in stats},
                       "sec": time.time() - t0}
                history.append(rec)
                logf.write(json.dumps(rec) + "\n"), logf.flush()
                log(f"[s{stage} {it + 1}/{n_steps}] K={K} loss={rec['loss']:.3f} tok={rec['tok']:.3f} "
                    f"acc={rec['tok_acc']:.3f} coord={rec['coord']:.3f} rot_acc={rec['rot_acc']:.2f}")
            if cfg.eval_every and (it + 1) % cfg.eval_every == 0 and val_seeds:
                m = evaluate(model, val_seeds, data_cfg, cfg.eval_K, dev)
                logf.write(json.dumps({"step": step, "val": m}) + "\n"), logf.flush()
                log(f"  val K={cfg.eval_K}: F1={m['f1']:.3f} center={m['center_err_mm']:.2f}mm exec={m['exec_rate']:.2f}")
                model.train()
        torch.save(model.state_dict(), run / f"stage{stage}.pt")
    logf.close()
    return {"history": history, "model": model, "run_dir": str(run)}

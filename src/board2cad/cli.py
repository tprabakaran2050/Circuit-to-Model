"""Command line: board2cad gen | train | eval | b1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from .model.board2cad import Board2CAD, ModelConfig
from .synth.dataset import DataConfig
from .synth.generate import GenConfig, generate_board, split_seeds
from .train import TrainConfig, train


def load_config(path: str | None):
    raw = yaml.safe_load(Path(path).read_text()) if path else {}
    data = dict(raw.get("data", {}))
    gen = GenConfig(**data.pop("gen", {}))
    if "size_range" in vars(gen):
        gen.size_range = tuple(gen.size_range)
    if "parts_range" in vars(gen):
        gen.parts_range = tuple(gen.parts_range)
    return (TrainConfig(**raw.get("train", {})), ModelConfig(**raw.get("model", {})),
            DataConfig(gen=gen, **data))


def cmd_gen(a):
    from .builder import cadquery_available, export_step
    from .program import board_to_dsl
    from .synth.render import Appearance, make_cameras, render_views
    from PIL import Image
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    b = generate_board(a.seed)
    (out / f"board_{a.seed}.dsl").write_text(board_to_dsl(b))
    rng = np.random.default_rng(a.seed)
    cams = make_cameras(b, rng, 8, 448)
    imgs = render_views(b, cams, Appearance.sample(rng), "cuda" if torch.cuda.is_available() else "cpu", rng)["img"]
    im = imgs.cpu().numpy().transpose(0, 2, 3, 1)
    grid = np.concatenate([np.concatenate(list(im[:4]), 1), np.concatenate(list(im[4:]), 1)], 0)
    Image.fromarray(grid).save(out / f"board_{a.seed}_views.png")
    if cadquery_available():
        export_step(b, out / f"board_{a.seed}.step")
    print(f"wrote {out}")


def cmd_train(a):
    tc, mc, dc = load_config(a.config)
    if a.name:
        tc.name = a.name
    train(tc, mc, dc)


def cmd_eval(a):
    from .eval.evaluate import evaluate
    tc, mc, dc = load_config(a.config)
    mc.pretrained = False
    dev = tc.device
    model = Board2CAD(mc).to(dev)
    model.load_state_dict(torch.load(a.checkpoint, map_location=dev))
    seeds = split_seeds(tc.n_train, tc.n_val, tc.n_test, base_seed=tc.seed)[a.split]
    res = {K: evaluate(model, seeds, dc, K, dev, check_cadquery=a.cadquery) for K in a.K}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


def main():
    p = argparse.ArgumentParser("board2cad")
    sub = p.add_subparsers(required=True)
    g = sub.add_parser("gen"); g.add_argument("--seed", type=int, default=0); g.add_argument("--out", default="data/sample"); g.set_defaults(f=cmd_gen)
    t = sub.add_parser("train"); t.add_argument("--config"); t.add_argument("--name"); t.set_defaults(f=cmd_train)
    e = sub.add_parser("eval"); e.add_argument("--config"); e.add_argument("--checkpoint", required=True)
    e.add_argument("--split", default="test"); e.add_argument("--K", type=int, nargs="+", default=[1, 4, 8])
    e.add_argument("--cadquery", action="store_true"); e.add_argument("--out"); e.set_defaults(f=cmd_eval)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()

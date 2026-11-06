r"""Run the pipeline on a few seeds (CPU, TinyBackbone) and write learn/explorer_data.js for explorer.html.
  <py> learn/dump_explorer.py      (~1 min)
<py> = .venv/bin/python (Mac/Linux) or .venv\Scripts\python.exe (Windows)."""
from __future__ import annotations

import base64
import io
import json
import pathlib

import numpy as np
import torch
from PIL import Image

from board2cad.eval.match import Scores, match_parts
from board2cad.grammar import BOARD, BOS, EOS, ID_TO_PKG, PAD
from board2cad.model.board2cad import Board2CAD, ModelConfig
from board2cad.packages import PACKAGES
from board2cad.synth.dataset import DataConfig, make_batch
from board2cad.synth.generate import GenConfig, split_seeds

HERE = pathlib.Path(__file__).parent
KS = (1, 4, 8)
STEPS = 450
OFF = {k: False for k in ("lighting", "glare", "blur", "mask_color", "background", "noise")}


def png(img_chw: torch.Tensor) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_chw.permute(1, 2, 0).numpy()).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def parts_json(board):
    return [{"pkg": p.pkg, "x": p.x, "y": p.y, "rot": p.rot, "w": p.w, "h": p.h, "rect": p.rect()} for p in board.parts]


def shape(t) -> list:
    return list(t.shape)


def main():
    torch.manual_seed(0)
    seeds = split_seeds(6, 0, 0)["train"]
    data = DataConfig(res=112, first_views=True, gen=GenConfig(parts_range=(4, 8)), randomize=OFF,
                      pose_rot_noise_deg=0, pose_trans_noise_mm=0)
    batches = {K: make_batch(seeds, data, K) for K in KS}   # first_views: K=1 ⊂ K=4 ⊂ K=8 views
    model = Board2CAD(ModelConfig(backbone="tiny", fusion_layers=2, decoder_layers=2, dropout=0.0))
    model.set_stage(1)

    shapes = {}
    with torch.no_grad():
        for K, b in batches.items():
            f = model.view_features(b["images"])
            m = model.fusion(f, b["poses"])
            cin = model._shifted_inputs(b["coords"], b["rot"], b["kind"])
            lg, cp, rl = model.decoder(b["tokens"], cin, m)
            shapes[K] = [("images", shape(b["images"]), "uint8 pixels"), ("poses", shape(b["poses"]), "vec(R) + C/150"),
                         ("view features", shape(f), "backbone, 1 token per view"),
                         ("fusion memory", shape(m), "after self-attention across views"),
                         ("prev coords in", shape(cin), "coords + rot one-hot, shifted by 1"),
                         ("token logits", shape(lg), "17-way next token"), ("coord pred", shape(cp), "x/W y/L w/32 h/32"),
                         ("rot logits", shape(rl), "4 rotation classes")]

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    hist = []
    for step in range(STEPS):
        K = KS[step % len(KS)]
        out = model.loss(batches[K])
        opt.zero_grad(), out["loss"].backward(), opt.step()
        hist.append({"step": step, "K": K, **{k: (v.item() if torch.is_tensor(v) else v) for k, v in out.items()}})
        if step % 75 == 0:
            print(f"step {step:>3} K={K} loss {hist[-1]['loss']:.4f}")

    b8 = batches[8]
    names = {PAD: "PAD", BOS: "BOS", EOS: "EOS", BOARD: "BOARD"}
    boards, f1 = [], {}
    preds = {K: model.generate(batches[K]["images"], batches[K]["poses"]) for K in KS}
    for K in KS:
        sc = Scores()
        for pr, gt in zip(preds[K], batches[K]["boards"]):
            sc.add(pr, gt)
        f1[K] = sc.summary()
    for i, seed in enumerate(seeds):
        gt = b8["boards"][i]
        cams = b8["cams"][i]
        centres = np.array([[p.x, p.y, PACKAGES[p.pkg].z] for p in gt.parts])
        uv, _ = cams.project(centres)
        n = len(gt.parts) + 3
        tok = b8["tokens"][i].tolist()
        boards.append({
            "seed": seed, "W": gt.width, "L": gt.length, "parts": parts_json(gt),
            "views": [png(b8["images"][i, k]) for k in range(8)], "uv": uv.round(2).tolist(),
            "seq": [{"j": j, "tok": tok[j], "name": names.get(tok[j], ID_TO_PKG.get(tok[j])),
                     "kind": int(b8["kind"][i, j]), "rot": int(b8["rot"][i, j]),
                     "coords": [round(v, 4) for v in b8["coords"][i, j].tolist()]} for j in range(n)],
            "pred": {K: None if preds[K][i] is None else
                     {"W": preds[K][i].width, "L": preds[K][i].length, "parts": parts_json(preds[K][i]),
                      "pairs": match_parts(preds[K][i], gt)} for K in KS},
        })
    out = {"res": data.res, "Ks": KS, "steps": STEPS, "shapes": shapes, "hist": hist, "boards": boards, "scores": f1,
           "breakouts": sorted(p.stem for p in (HERE / "breakouts").glob("*.ipynb"))}
    (HERE / "explorer_data.js").write_text("window.DATA = " + json.dumps(out) + ";\n")
    print({K: round(v["f1"], 3) for K, v in f1.items()}, "->", HERE / "explorer_data.js")


if __name__ == "__main__":
    main()

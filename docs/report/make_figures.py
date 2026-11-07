"""Generate report figures. Run from repo root: .venv/Scripts/python.exe docs/report/make_figures.py"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "learn")]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from board2cad.program import board_to_dsl
from board2cad.synth.dataset import DataConfig, make_batch
from board2cad.synth.generate import split_seeds
from trace import draw_board

OUT = ROOT / "docs" / "report" / "figures"
RES = ROOT / "docs" / "results"


def load(f):
    return [json.loads(l.replace("NaN", "null")) for l in open(f, encoding="utf-8-sig") if l.strip()]


def teaser():
    seed = split_seeds(2000, 64, 128, 0)["test"][0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    b = make_batch([seed], DataConfig(first_views=True), 4, dev, salt=12345, train=False)
    imgs = b["images"][0].cpu().numpy().transpose(0, 2, 3, 1)
    board = b["boards"][0]
    fig = plt.figure(figsize=(7.0, 3.0))
    gs = fig.add_gridspec(2, 4, left=0.06, right=0.99, top=0.93, bottom=0.1, wspace=0.3, hspace=0.12,
                          width_ratios=[1, 1, 1.1, 1.2])
    for i in range(4):
        ax = fig.add_subplot(gs[i // 2, i % 2]); ax.imshow(imgs[i]); ax.axis("off")
        ax.set_title(f"view {i}", fontsize=7, pad=1)
    ax = fig.add_subplot(gs[:, 2]); draw_board(ax, board, label=False)
    ax.set_title("ground-truth layout", fontsize=7, pad=1); ax.tick_params(labelsize=5)
    ax.set_xlabel("x (mm)", fontsize=6); ax.set_ylabel("y (mm)", fontsize=6)
    ax = fig.add_subplot(gs[:, 3]); ax.axis("off")
    lines = board_to_dsl(board).splitlines()[:7]
    ax.text(0, 0.95, "\n".join(lines) + "\n...", family="monospace", fontsize=5.2, va="top")
    ax.set_title("parts program", fontsize=7, pad=1)
    fig.savefig(OUT / "teaser.png", dpi=300); plt.close(fig)
    print("teaser seed", seed, "n_parts", len(board.parts))


def val_curves():
    runs = {"cls (base)": "sweep/cls_base", "G=16": "sweep/g16", "G=16 + geo": "phase4/geo",
            "G=16 + geo + bins": "phase4/both", "aux16": "phase5a/aux16", "aux32": "phase5a/aux32"}
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for k, f in runs.items():
        v = [l for l in load(RES / (f + "_log.jsonl")) if "val" in l]
        ax.plot([l["step"] for l in v], [l["val"]["f1"] for l in v], marker="o", ms=3, label=k)
    ax.set_xlabel("training step", fontsize=7); ax.set_ylabel("val F1 (K=4)", fontsize=7)
    ax.set_ylim(0, 0.05); ax.tick_params(labelsize=6); ax.legend(fontsize=5, ncol=2, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "val_curves.png", dpi=300); plt.close(fig)


def b1_vs_k():
    r = json.load(open(RES / "b1_rot" / "results.json"))
    Ks = [1, 4, 8]
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    ax.plot(Ks, [r[str(k)]["f1"] for k in Ks], "o-", label="B1 F1")
    ax.plot(Ks, [r[str(k)]["precision"] for k in Ks], "s--", label="B1 precision")
    ax.plot(Ks, [r[str(k)]["recall"] for k in Ks], "^--", label="B1 recall")
    ax.plot(Ks, [0.011, 0.015, 0.014], "x-", color="C3", label="Board2CAD (cls, base)")  # STATUS.md
    ax.set_xticks(Ks); ax.set_xlabel("views K", fontsize=7); ax.set_ylabel("test score", fontsize=7)
    ax.tick_params(labelsize=6); ax.legend(fontsize=5.5); ax.set_ylim(0, 0.8)
    fig.tight_layout(); fig.savefig(OUT / "b1_vs_k.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    b1_vs_k(); val_curves(); teaser()

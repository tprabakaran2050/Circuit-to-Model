"""Leetcode-style debug printer: show("name", value) prints type, shape, range and a peek."""
from __future__ import annotations

import dataclasses

import numpy as np

try:
    import torch
except ImportError:  # trace.py is usable without torch
    torch = None


def _peek(a: np.ndarray, n: int = 4) -> str:
    flat = a.reshape(-1)[:n]
    vals = ", ".join(f"{v:.3f}" if a.dtype.kind == "f" else str(v) for v in flat)
    return f"[{vals}{', ...' if a.size > n else ''}]"


def describe(x) -> str:
    if torch is not None and isinstance(x, torch.Tensor):
        a = x.detach().cpu().float().numpy() if x.dtype in (torch.bfloat16, torch.float16) else x.detach().cpu().numpy()
        rng = f"  min={a.min():.3f} max={a.max():.3f}" if a.size else ""
        return f"Tensor {tuple(x.shape)} {str(x.dtype).replace('torch.', '')}{rng}  {_peek(a)}"
    if isinstance(x, np.ndarray):
        rng = f"  min={x.min():.3f} max={x.max():.3f}" if x.size and x.dtype.kind in "fiub" else ""
        return f"ndarray {x.shape} {x.dtype}{rng}  {_peek(x)}"
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        fields = []
        for f in dataclasses.fields(x):
            v = getattr(x, f.name)
            fields.append(f"{f.name}=<{len(v)} items>" if isinstance(v, (list, tuple)) and len(v) > 4
                          else f"{f.name}={v:.2f}" if isinstance(v, float) else f"{f.name}={v!r}")
        return f"{type(x).__name__}  " + " ".join(fields)
    if isinstance(x, (list, tuple)):
        head = describe(x[0]) if x else ""
        return f"{type(x).__name__} len={len(x)}" + (f"  [0]: {head}" if head else "")
    if isinstance(x, dict):
        return f"dict keys={list(x)}"
    return f"{type(x).__name__}  {x!r}"


def show(name: str, x, width: int = 18) -> None:
    print(f"{name:<{width}} {describe(x)}")


def draw_board(ax, board, color=None, label=True, alpha=0.8):
    """Top-down drawing of a Board (mm). Parts in their render colour unless `color` is given."""
    from matplotlib.patches import Rectangle

    from board2cad.packages import PACKAGES
    ax.add_patch(Rectangle((0, 0), board.width, board.length, fc=(0.05, 0.3, 0.12), ec="k", alpha=0.25))
    for i, p in enumerate(board.parts):
        x0, y0, x1, y1 = p.rect()
        fc = color or tuple(min(1, c * 2.5) for c in PACKAGES[p.pkg].color)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=fc, ec="k", lw=0.5, alpha=alpha))
        if label:
            ax.text(p.x, p.y, str(i), fontsize=6, ha="center", va="center")
    ax.set_xlim(-2, board.width + 2), ax.set_ylim(-2, board.length + 2)
    ax.set_aspect("equal"), ax.set_xlabel("x (mm)"), ax.set_ylabel("y (mm)")


if __name__ == "__main__":
    from board2cad.schema import Part
    show("part", Part("r0603", 12.4, 8.1, 1, 1.6, 0.8))
    show("coords", np.array([[0.1, 0.07, 0.05, 0.025]], np.float32))
    show("weights", [2.0, 1.0, 0.7])
    if torch is not None:
        show("tensor", torch.zeros(1, 9, 4))

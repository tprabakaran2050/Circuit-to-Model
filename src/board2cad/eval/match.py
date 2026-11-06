"""Scoring: Hungarian matching on (package identity, centre distance), F1 and error metrics."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..packages import PACKAGES
from ..schema import Board

TOL_MM = 2.0
BIG = 1e6


def circular_rot_error(a: int, b: int) -> float:
    """Rotation error in degrees between two rotation classes (0..3), circular."""
    d = (a - b) % 4
    return 90.0 * min(d, 4 - d)


def rot_symmetry(pkg: str) -> int:
    """How many of the 4 rotation classes look identical for this package."""
    s = PACKAGES[pkg]
    if s.texture == 1:
        return 1
    return 4 if abs(s.w - s.h) < 0.05 else 2


def sym_rot_error(a: int, b: int, sym: int) -> float:
    return min(circular_rot_error(a, (b + k * 4 // sym) % 4) for k in range(sym))


def match_parts(pred: Board, gt: Board, tol: float = TOL_MM) -> list[tuple[int, int]]:
    """Pairs (pred_idx, gt_idx). A pair is kept only if type agrees and the centre is within tol mm."""
    if not pred.parts or not gt.parts:
        return []
    P = np.array([[p.x, p.y] for p in pred.parts])
    G = np.array([[g.x, g.y] for g in gt.parts])
    dist = np.linalg.norm(P[:, None] - G[None], axis=-1)
    same = np.array([[p.pkg == g.pkg for g in gt.parts] for p in pred.parts])
    ok = same & (dist <= tol)
    cost = np.where(ok, dist, BIG)
    r, c = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(r, c) if ok[i, j]]


@dataclass
class Scores:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    center_err: list = field(default_factory=list)
    rot_err: list = field(default_factory=list)
    size_err: list = field(default_factory=list)
    rot_err_sym: list = field(default_factory=list)
    hidden_total: int = 0
    hidden_hit: int = 0
    boards: int = 0
    executable: int = 0

    def add(self, pred: Board | None, gt: Board, hidden: np.ndarray | None = None, executable: bool | None = None):
        self.boards += 1
        if pred is None:
            self.fn += len(gt.parts)
            if hidden is not None:
                self.hidden_total += int(hidden.sum())
            return
        self.executable += int(True if executable is None else executable)
        pairs = match_parts(pred, gt)
        self.tp += len(pairs)
        self.fp += len(pred.parts) - len(pairs)
        self.fn += len(gt.parts) - len(pairs)
        matched_gt = set()
        for i, j in pairs:
            p, g = pred.parts[i], gt.parts[j]
            matched_gt.add(j)
            self.center_err.append(float(np.hypot(p.x - g.x, p.y - g.y)))
            self.rot_err.append(circular_rot_error(p.rot, g.rot))
            self.rot_err_sym.append(sym_rot_error(p.rot, g.rot, rot_symmetry(g.pkg)))
            self.size_err.append((abs(p.w - g.w) + abs(p.h - g.h)) / 2)
        if hidden is not None:
            self.hidden_total += int(hidden.sum())
            self.hidden_hit += sum(1 for j in matched_gt if hidden[j])

    def summary(self) -> dict:
        prec = self.tp / max(self.tp + self.fp, 1)
        rec = self.tp / max(self.tp + self.fn, 1)
        mean = lambda v: float(np.mean(v)) if v else float("nan")  # noqa: E731
        return {
            "precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "center_err_mm": mean(self.center_err), "rot_err_deg": mean(self.rot_err),
            "rot_err_sym_deg": mean(self.rot_err_sym),
            "size_err_mm": mean(self.size_err),
            "exec_rate": self.executable / max(self.boards, 1),
            "hidden_recall": self.hidden_hit / self.hidden_total if self.hidden_total else float("nan"),
            "n_boards": self.boards,
        }


def hidden_parts(vis: np.ndarray, min_pixels: int = 4) -> np.ndarray:
    """vis (K,N) visible pixels per view -> bool (N,) parts invisible in every given view."""
    return vis.sum(0) < min_pixels

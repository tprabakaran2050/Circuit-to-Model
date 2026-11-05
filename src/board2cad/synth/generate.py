"""Procedural board generator. Every board is a pure function of its integer seed."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from ..grammar import MAX_PARTS
from ..packages import ALL_PACKAGES, PACKAGES
from ..program import board_to_dsl
from ..schema import Board, Part, q2


@dataclass
class GenConfig:
    size_range: tuple[float, float] = (40.0, 120.0)
    parts_range: tuple[int, int] = (5, 40)
    packages: list[str] = field(default_factory=lambda: list(ALL_PACKAGES))
    margin: float = 1.5      # keep-out from the board edge (mm)
    clearance: float = 0.6   # min gap between footprints (mm)
    row_prob: float = 0.35   # probability a placement is a repeated row


def _sample_dims(pkg: str, rng: np.random.Generator) -> tuple[float, float]:
    spec = PACKAGES[pkg]
    if pkg == "box":
        return q2(rng.uniform(3, 14)), q2(rng.uniform(3, 14))
    if pkg == "header":
        return q2(2.54 * rng.integers(2, 13)), q2(spec.h * rng.uniform(0.95, 1.05))
    s = rng.uniform(0.95, 1.05, 2)
    return q2(spec.w * s[0]), q2(spec.h * s[1])


def _fits(part: Part, others: list[Part], W: float, L: float, cfg: GenConfig) -> bool:
    x0, y0, x1, y1 = part.rect()
    m = cfg.margin
    if x0 < m or y0 < m or x1 > W - m or y1 > L - m:
        return False
    c = cfg.clearance
    for o in others:
        a0, b0, a1, b1 = o.rect()
        if x0 < a1 + c and x1 > a0 - c and y0 < b1 + c and y1 > b0 - c:
            return False
    return True


def _generate_once(seed: int, attempt: int, cfg: GenConfig) -> Board:
    rng = np.random.default_rng(np.random.SeedSequence([seed, attempt]))
    W, L = (q2(v) for v in rng.uniform(*cfg.size_range, 2))
    n_target = int(rng.integers(cfg.parts_range[0], cfg.parts_range[1] + 1))
    n_target = min(n_target, MAX_PARTS)
    weights = np.array([PACKAGES[p].weight for p in cfg.packages])
    weights = weights / weights.sum()
    parts: list[Part] = []
    for _ in range(4000):
        if len(parts) >= n_target:
            break
        pkg = cfg.packages[int(rng.choice(len(cfg.packages), p=weights))]
        w, h = _sample_dims(pkg, rng)
        rot = int(rng.integers(0, 4))
        proto = Part(pkg, 0.0, 0.0, rot, w, h)
        ew, eh = proto.extent()
        if ew + 2 * cfg.margin > W or eh + 2 * cfg.margin > L:
            continue
        x = rng.uniform(cfg.margin + ew / 2, W - cfg.margin - ew / 2)
        y = rng.uniform(cfg.margin + eh / 2, L - cfg.margin - eh / 2)
        if rng.random() < cfg.row_prob:
            count = int(rng.integers(2, 7))
            along_x = bool(rng.integers(0, 2))
            gap = rng.uniform(cfg.clearance + 0.1, 2.5)
            pitch = (ew if along_x else eh) + gap
            for k in range(count):
                if len(parts) >= n_target:
                    break
                px, py = (x + k * pitch, y) if along_x else (x, y + k * pitch)
                cand = Part(pkg, q2(px), q2(py), rot, w, h)
                if _fits(cand, parts, W, L, cfg):
                    parts.append(cand)
        else:
            cand = Part(pkg, q2(x), q2(y), rot, w, h)
            if _fits(cand, parts, W, L, cfg):
                parts.append(cand)
    return Board(W, L, parts).canonical()


def generate_board(seed: int, cfg: GenConfig | None = None) -> Board:
    """Deterministic in `seed`. Re-draws with derived sub-seeds if too few parts fit."""
    cfg = cfg or GenConfig()
    for attempt in range(50):
        b = _generate_once(seed, attempt, cfg)
        if len(b.parts) >= cfg.parts_range[0]:
            return b
    raise RuntimeError(f"could not generate a valid board for seed {seed}")


def program_hash(board: Board) -> str:
    return hashlib.sha1(board_to_dsl(board.canonical()).encode()).hexdigest()


def split_seeds(n_train: int, n_val: int, n_test: int, base_seed: int = 0) -> dict[str, list[int]]:
    """Disjoint layout-seed splits. Seeds are drawn without replacement from a
    shuffled range, so no layout seed can appear in two splits."""
    total = n_train + n_val + n_test
    perm = np.random.default_rng(base_seed).permutation(total * 4)[:total].tolist()
    return {"train": perm[:n_train], "val": perm[n_train:n_train + n_val], "test": perm[n_train + n_val:]}

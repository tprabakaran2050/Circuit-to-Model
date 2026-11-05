"""Token grammar. A program is  BOS BOARD pkg_1 ... pkg_n EOS  (n >= 1).

Every position also carries aligned continuous values (4 numbers) and a rotation
class:
  BOARD position : (W/120, L/120, 0, 0)
  part position  : (x/W, y/L, w/DIM, h/DIM)   -- x,y relative to the board
"""
from __future__ import annotations

import numpy as np

from .packages import ALL_PACKAGES
from .schema import Board, Part, q2

PAD, BOS, EOS, BOARD = 0, 1, 2, 3
PKG_OFFSET = 4
VOCAB = PKG_OFFSET + len(ALL_PACKAGES)
MAX_PARTS = 40
MAX_LEN = MAX_PARTS + 3  # BOS BOARD parts... EOS
BOARD_SCALE = 120.0
DIM_SCALE = 32.0

PKG_TO_ID = {p: PKG_OFFSET + i for i, p in enumerate(ALL_PACKAGES)}
ID_TO_PKG = {v: k for k, v in PKG_TO_ID.items()}
PKG_IDS = list(range(PKG_OFFSET, VOCAB))


def board_to_targets(board: Board):
    """-> tokens (MAX_LEN,), coords (MAX_LEN,4), rot (MAX_LEN,), kind (MAX_LEN,)
    where kind is 0 none, 1 board position, 2 part position."""
    b = board.canonical()
    n = len(b.parts)
    assert 1 <= n <= MAX_PARTS, f"{n} parts"
    tokens = np.zeros(MAX_LEN, np.int64)
    coords = np.zeros((MAX_LEN, 4), np.float32)
    rot = np.zeros(MAX_LEN, np.int64)
    kind = np.zeros(MAX_LEN, np.int64)
    tokens[0], tokens[1] = BOS, BOARD
    coords[1] = (b.width / BOARD_SCALE, b.length / BOARD_SCALE, 0, 0)
    kind[1] = 1
    for i, p in enumerate(b.parts):
        j = 2 + i
        tokens[j] = PKG_TO_ID[p.pkg]
        coords[j] = (p.x / b.width, p.y / b.length, p.w / DIM_SCALE, p.h / DIM_SCALE)
        rot[j] = p.rot
        kind[j] = 2
    tokens[2 + n] = EOS
    return tokens, coords, rot, kind


def targets_to_board(tokens, coords, rot) -> Board:
    """Inverse of board_to_targets for a decoded sequence (stops at EOS)."""
    tokens = np.asarray(tokens)
    coords = np.asarray(coords, dtype=np.float64)
    rot = np.asarray(rot)
    if len(tokens) < 3 or tokens[0] != BOS or tokens[1] != BOARD:
        raise ValueError("sequence must start with BOS BOARD")
    W = q2(coords[1, 0] * BOARD_SCALE)
    L = q2(coords[1, 1] * BOARD_SCALE)
    parts = []
    for j in range(2, len(tokens)):
        t = int(tokens[j])
        if t in (EOS, PAD):
            break
        if t not in ID_TO_PKG:
            raise ValueError(f"non-package token {t} at {j}")
        cx, cy, cw, ch = coords[j]
        parts.append(Part(ID_TO_PKG[t], q2(cx * W), q2(cy * L), int(rot[j]) % 4,
                          q2(max(cw * DIM_SCALE, 0.01)), q2(max(ch * DIM_SCALE, 0.01))))
    return Board(W, L, parts)


def allowed_next(prev: int, n_parts: int) -> np.ndarray:
    """Boolean mask over VOCAB of tokens that may follow `prev` having emitted n_parts parts."""
    m = np.zeros(VOCAB, bool)
    if prev == BOS:
        m[BOARD] = True
    elif prev == BOARD:
        m[PKG_OFFSET:] = True
    elif prev >= PKG_OFFSET:
        if n_parts >= MAX_PARTS:
            m[EOS] = True
        else:
            m[PKG_OFFSET:] = True
            m[EOS] = True
    else:  # EOS / PAD
        m[PAD] = True
    return m


def is_valid_sequence(tokens) -> bool:
    toks = [int(t) for t in tokens]
    if len(toks) < 4 or toks[0] != BOS:
        return False
    n = 0
    for prev, nxt in zip(toks[:-1], toks[1:]):
        if not allowed_next(prev, n)[nxt]:
            return False
        if nxt >= PKG_OFFSET:
            n += 1
    return toks[-1] == EOS or toks[-1] == PAD

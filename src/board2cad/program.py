"""Board <-> text program. Two forms:

* DSL (what the decoder writes):  board(W, L) / part(pkg, x, y, rot_deg, w, h)
* CadQuery source (what is executed): generated from the same Board.
"""
from __future__ import annotations

import re

from .packages import PACKAGES
from .schema import ROT_DEGREES, THICKNESS, Board, Part, q2


class ProgramError(ValueError):
    pass


def board_to_dsl(board: Board) -> str:
    lines = [f"board({board.width:.2f}, {board.length:.2f})"]
    for p in board.parts:
        lines.append(f"part({p.pkg}, {p.x:.2f}, {p.y:.2f}, {ROT_DEGREES[p.rot]}, {p.w:.2f}, {p.h:.2f})")
    return "\n".join(lines) + "\n"


_NUM = r"(-?\d+(?:\.\d+)?)"
_BOARD_RE = re.compile(rf"^board\(\s*{_NUM}\s*,\s*{_NUM}\s*\)$")
_PART_RE = re.compile(
    rf"^part\(\s*([a-z0-9_]+)\s*,\s*{_NUM}\s*,\s*{_NUM}\s*,\s*(\d+)\s*,\s*{_NUM}\s*,\s*{_NUM}\s*\)$")


def dsl_to_board(text: str) -> Board:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        raise ProgramError("empty program")
    m = _BOARD_RE.match(lines[0])
    if not m:
        raise ProgramError(f"first line must be board(W, L): {lines[0]!r}")
    W, L = float(m.group(1)), float(m.group(2))
    if W <= 0 or L <= 0:
        raise ProgramError("non-positive board size")
    parts = []
    for ln in lines[1:]:
        m = _PART_RE.match(ln)
        if not m:
            raise ProgramError(f"bad line: {ln!r}")
        pkg, x, y, rot, w, h = m.groups()
        if pkg not in PACKAGES:
            raise ProgramError(f"unknown package {pkg!r}")
        if int(rot) not in ROT_DEGREES:
            raise ProgramError(f"bad rotation {rot}")
        if float(w) <= 0 or float(h) <= 0:
            raise ProgramError("non-positive part size")
        parts.append(Part(pkg, q2(x), q2(y), ROT_DEGREES.index(int(rot)), q2(w), q2(h)))
    return Board(q2(W), q2(L), parts)


def board_to_cadquery_source(board: Board) -> str:
    """Executable CadQuery program. Defines `result`, a Workplane holding one compound."""
    out = [
        "import cadquery as cq",
        "",
        "def part(x, y, rot, w, h, z):",
        "    s = cq.Workplane('XY').box(w, h, z).rotate((0, 0, 0), (0, 0, 1), rot)",
        "    return s.translate((x, y, z / 2)).val()",
        "",
        f"board = cq.Workplane('XY').box({board.width:.2f}, {board.length:.2f}, {THICKNESS}, "
        f"centered=(False, False, False)).translate((0, 0, -{THICKNESS})).val()",
        "shapes = [board]",
    ]
    for p in board.parts:
        z = PACKAGES[p.pkg].z
        out.append(f"shapes.append(part({p.x:.2f}, {p.y:.2f}, {ROT_DEGREES[p.rot]}, "
                   f"{p.w:.2f}, {p.h:.2f}, {z}))  # {p.pkg}")
    out.append("result = cq.Workplane('XY').newObject([cq.Compound.makeCompound(shapes)])")
    return "\n".join(out) + "\n"

"""Core data types.

Board frame: origin at the board corner, x right, y up, z out of the board.
The board top surface is z=0. Units are millimetres.
"""
from __future__ import annotations

from dataclasses import dataclass, field

THICKNESS = 1.6
ROT_DEGREES = (0, 90, 180, 270)


def q2(v: float) -> float:
    """Quantise to 0.01 mm so programs round-trip exactly through text."""
    return round(float(v), 2) + 0.0


@dataclass(frozen=True)
class Part:
    pkg: str
    x: float
    y: float
    rot: int  # class 0..3, i.e. rot*90 degrees counter-clockwise
    w: float  # package-frame size (before rotation)
    h: float

    def extent(self) -> tuple[float, float]:
        """Axis-aligned footprint size in the board frame."""
        return (self.h, self.w) if self.rot % 2 else (self.w, self.h)

    def rect(self) -> tuple[float, float, float, float]:
        ew, eh = self.extent()
        return (self.x - ew / 2, self.y - eh / 2, self.x + ew / 2, self.y + eh / 2)


@dataclass
class Board:
    width: float
    length: float
    parts: list[Part] = field(default_factory=list)
    thickness: float = THICKNESS

    def canonical(self) -> "Board":
        """Parts sorted by (y, x): the single target sequence order."""
        return Board(self.width, self.length,
                     sorted(self.parts, key=lambda p: (p.y, p.x, p.pkg)), self.thickness)

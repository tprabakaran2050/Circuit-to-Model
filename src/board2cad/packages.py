"""Package-family table: nominal footprint (w, h) and body height z in mm, the
top-face texture used by the renderer (0 none, 1 pin-1 dot, 2 end caps) and a
sampling weight for procedural boards."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PackageSpec:
    name: str
    w: float
    h: float
    z: float
    texture: int
    color: tuple[float, float, float]
    weight: float


_SPECS = [
    PackageSpec("soic8", 5.0, 4.0, 1.5, 1, (0.10, 0.10, 0.11), 2.0),
    PackageSpec("soic16", 10.0, 4.0, 1.7, 1, (0.10, 0.10, 0.11), 1.0),
    PackageSpec("qfp32", 9.0, 9.0, 1.6, 1, (0.09, 0.09, 0.10), 0.7),
    PackageSpec("qfp64", 12.0, 12.0, 1.6, 1, (0.09, 0.09, 0.10), 0.4),
    PackageSpec("sot23", 3.0, 1.7, 1.1, 0, (0.12, 0.12, 0.12), 1.5),
    PackageSpec("r0603", 1.6, 0.8, 0.5, 2, (0.20, 0.20, 0.20), 6.0),
    PackageSpec("r0805", 2.0, 1.25, 0.6, 2, (0.18, 0.18, 0.18), 3.0),
    PackageSpec("c0603", 1.6, 0.8, 0.8, 2, (0.55, 0.40, 0.25), 5.0),
    PackageSpec("c1206", 3.2, 1.6, 1.0, 2, (0.58, 0.43, 0.27), 2.0),
    PackageSpec("header", 15.24, 2.5, 8.5, 0, (0.04, 0.04, 0.04), 0.6),
    PackageSpec("usb", 9.0, 7.5, 3.2, 0, (0.72, 0.72, 0.75), 0.3),
    PackageSpec("electrolytic", 6.3, 6.3, 7.0, 0, (0.25, 0.30, 0.45), 0.5),
]
BOX = PackageSpec("box", 6.0, 6.0, 2.0, 0, (0.4, 0.4, 0.4), 0.5)

PACKAGES: dict[str, PackageSpec] = {s.name: s for s in _SPECS + [BOX]}
FAMILIES: list[str] = [s.name for s in _SPECS]
ALL_PACKAGES: list[str] = FAMILIES + ["box"]  # 12 families + box fallback
# Reduced set from the proposal's risk plan: six most common families + box fallback.
REDUCED_PACKAGES: list[str] = ["r0603", "c0603", "r0805", "soic8", "sot23", "c1206", "box"]

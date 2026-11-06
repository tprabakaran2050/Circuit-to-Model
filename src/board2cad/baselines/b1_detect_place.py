"""B1: detect-then-place baseline (stand-in for the YOLO-style pipeline in the proposal).

Per frame, a small detector head on frozen DINOv2 patch features predicts one part per
14px cell (objectness, package, rotation, sub-cell offset). Detections are lifted to the
board plane with the known camera, merged across views, and replaced with the nominal
package template (no learned size). `detections_to_board` is detector-agnostic, so it is
also tested with oracle detections to validate the geometry independent of learning.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..grammar import PKG_OFFSET
from ..packages import ALL_PACKAGES, PACKAGES
from ..schema import Board, Part, q2
from ..synth.render import Cameras

NPKG = len(ALL_PACKAGES)
PATCH = 14


@dataclass
class Detection:
    pkg: str
    u: float   # pixel coords in the view
    v: float
    angle: float  # image-space radians: direction of the part's local +x axis in the photo
    score: float = 1.0


def image_angle(cams: Cameras, k: int, x: float, y: float, z: float, rot: int) -> float:
    a = rot * np.pi / 2
    uv, _ = cams.project(np.array([[x, y, z], [x + 3 * np.cos(a), y + 3 * np.sin(a), z]]))
    return float(np.arctan2(uv[k, 1, 1] - uv[k, 0, 1], uv[k, 1, 0] - uv[k, 0, 0]))


def board_rot_from_image(cams: Cameras, k: int, u: float, v: float, angle: float, z: float) -> int:
    x1, y1 = lift_to_plane(cams, k, u, v, z)
    x2, y2 = lift_to_plane(cams, k, u + 10 * np.cos(angle), v + 10 * np.sin(angle), z)
    return int(round(np.arctan2(y2 - y1, x2 - x1) / (np.pi / 2))) % 4


def lift_to_plane(cams: Cameras, k: int, u: float, v: float, z: float) -> tuple[float, float]:
    """Intersect the pixel ray of view k with the plane height z (board frame) -> (x, y)."""
    c = cams.res / 2
    d_cam = np.array([(u - c) / cams.f, (v - c) / cams.f, 1.0])
    d = cams.R[k].T @ d_cam
    t = (z - cams.C[k][2]) / d[2]
    p = cams.C[k] + t * d
    return float(p[0]), float(p[1])


def detections_to_board(per_view: list[list[Detection]], cams: Cameras, width: float, length: float,
                        merge_radius: float = 2.0, min_views: int = 1) -> Board:
    """Lift every detection to board coordinates, cluster per package, average, add templates."""
    pts = []  # (pkg, x, y, rot, score)
    for k, dets in enumerate(per_view):
        for d in dets:
            x, y = lift_to_plane(cams, k, d.u, d.v, PACKAGES[d.pkg].z)
            rot = board_rot_from_image(cams, k, d.u, d.v, d.angle, PACKAGES[d.pkg].z)
            pts.append((d.pkg, x, y, rot, d.score))
    clusters: list[list[tuple]] = []
    for p in sorted(pts, key=lambda t: -t[4]):
        for c in clusters:
            cx, cy = np.mean([q[1] for q in c]), np.mean([q[2] for q in c])
            if c[0][0] == p[0] and np.hypot(cx - p[1], cy - p[2]) <= merge_radius:
                c.append(p)
                break
        else:
            clusters.append([p])
    parts = []
    for c in clusters:
        if len(c) < min_views:
            continue
        w = np.array([q[4] for q in c])
        x = float(np.average([q[1] for q in c], weights=w))
        y = float(np.average([q[2] for q in c], weights=w))
        rot = int(np.bincount([q[3] for q in c], weights=w, minlength=4).argmax())
        spec = PACKAGES[c[0][0]]
        parts.append(Part(c[0][0], q2(x), q2(y), rot, spec.w, spec.h))
    return Board(width, length, parts).canonical()


def oracle_detections(board: Board, cams: Cameras, vis: np.ndarray, noise_px: float = 0.0,
                      rng: np.random.Generator | None = None, min_pixels: int = 4) -> list[list[Detection]]:
    """Ground-truth detections (visible parts only), optionally with pixel noise."""
    rng = rng or np.random.default_rng(0)
    pts = np.array([[p.x, p.y, PACKAGES[p.pkg].z] for p in board.parts])
    uv, _ = cams.project(pts)
    out = []
    for k in range(cams.K):
        dets = []
        for i, p in enumerate(board.parts):
            if vis[k, i] >= min_pixels:
                u, v = uv[k, i] + noise_px * rng.standard_normal(2)
                ang = image_angle(cams, k, p.x, p.y, PACKAGES[p.pkg].z, p.rot)
                dets.append(Detection(p.pkg, float(u), float(v), ang))
        out.append(dets)
    return out


# ------------------------------------------------------------------------------------------
class GridDetector(nn.Module):
    """Per-cell head over frozen DINOv2 patch features: obj(1) + pkg(NPKG) + rot(4: cos2t, sin2t, cos t, sin t) + offset(2)."""

    def __init__(self, d: int = 384):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(d, 256, 3, padding=1), nn.GELU(), nn.Conv2d(256, 256, 3, padding=1),
                                 nn.GELU(), nn.Conv2d(256, 1 + NPKG + 4 + 2, 1))

    def forward(self, patches: torch.Tensor, g: int):
        x = patches.transpose(1, 2).reshape(len(patches), -1, g, g)
        return self.net(x)  # (N, C, g, g)


def build_targets(hits_cams_boards, res: int, g: int, device) -> torch.Tensor:
    """-> (N, 8, g, g): [obj, pkg_id (-1 none), cos2t, sin2t, cos t, sin t, off_u, off_v] per view (t = image angle)."""
    tgt = []
    for board, cams, vis in hits_cams_boards:
        pts = np.array([[p.x, p.y, PACKAGES[p.pkg].z] for p in board.parts])
        uv, _ = cams.project(pts)
        for k in range(cams.K):
            t = torch.zeros(8, g, g)
            t[1] = -1
            for i, p in enumerate(board.parts):
                if vis[k, i] < 4:
                    continue
                u, v = uv[k, i]
                gx, gy = int(u // PATCH), int(v // PATCH)
                if 0 <= gx < g and 0 <= gy < g and t[0, gy, gx] == 0:
                    th = image_angle(cams, k, p.x, p.y, PACKAGES[p.pkg].z, p.rot)
                    t[:, gy, gx] = torch.tensor([1, ALL_PACKAGES.index(p.pkg), np.cos(2 * th), np.sin(2 * th),
                                                 np.cos(th), np.sin(th), u / PATCH - gx, v / PATCH - gy])
            tgt.append(t)
    return torch.stack(tgt).to(device)


def detector_loss(out: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    obj = out[:, 0]
    pos = tgt[:, 0] > 0
    l_obj = F.binary_cross_entropy_with_logits(obj, tgt[:, 0], pos_weight=torch.tensor(20.0, device=out.device))
    if not pos.any():
        return l_obj
    cls = out[:, 1:1 + NPKG].permute(0, 2, 3, 1)[pos]
    rot = out[:, 1 + NPKG:5 + NPKG].permute(0, 2, 3, 1)[pos].tanh()  # (c2, s2, c1, s1)
    off = out[:, 5 + NPKG:].permute(0, 2, 3, 1)[pos]
    t = tgt.permute(0, 2, 3, 1)[pos]  # (P, 8)
    loss = (l_obj + F.cross_entropy(cls, t[:, 1].long()) + 0.5 * F.l1_loss(rot[:, :2], t[:, 2:4])
            + 2.0 * F.l1_loss(off.sigmoid(), t[:, 6:8]))
    pin1 = torch.tensor([PACKAGES[p].texture == 1 for p in ALL_PACKAGES], device=out.device)[t[:, 1].long()]
    if pin1.any():  # full direction only where a pin-1 dot makes it visible
        loss = loss + 0.5 * F.l1_loss(rot[pin1][:, 2:], t[pin1][:, 4:6])
    return loss


@torch.no_grad()
def decode_grid(out: torch.Tensor, thresh: float = 0.5) -> list[list[Detection]]:
    """(N,C,g,g) -> per-image detections with 3x3 non-maximum suppression."""
    obj = out[:, 0].sigmoid()
    keep = (obj == F.max_pool2d(obj[:, None], 3, 1, 1)[:, 0]) & (obj > thresh)
    res = []
    for n in range(len(out)):
        dets = []
        for gy, gx in keep[n].nonzero().tolist():
            cls = int(out[n, 1:1 + NPKG, gy, gx].argmax())
            c2, s2, c1, s1 = out[n, 1 + NPKG:5 + NPKG, gy, gx].tolist()
            ang = np.arctan2(s2, c2) / 2  # axis, up to 180 degrees
            if PACKAGES[ALL_PACKAGES[cls]].texture == 1:
                th1 = np.arctan2(s1, c1)
                if np.cos(ang + np.pi - th1) > np.cos(ang - th1):
                    ang += np.pi
            ou, ov = out[n, 5 + NPKG:, gy, gx].sigmoid().tolist()
            dets.append(Detection(ALL_PACKAGES[cls], (gx + ou) * PATCH, (gy + ov) * PATCH, float(ang),
                                  float(obj[n, gy, gx])))
        res.append(dets)
    return res

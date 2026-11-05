"""Calibrated multi-view renderer: pinhole cameras + exact ray/box intersection
(z-buffered, GPU/CPU torch), with domain randomisation of appearance.

Default renderer for the project (Blender is not required). Boards are axis-aligned
boxes in the board frame, so a ray/slab test gives exact visibility and occlusion.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from ..packages import PACKAGES
from ..schema import THICKNESS, Board

RANDOMIZATIONS = ("lighting", "glare", "blur", "mask_color", "background", "noise")
MASK_COLORS = [(0.04, 0.32, 0.14), (0.05, 0.12, 0.45), (0.55, 0.06, 0.06), (0.03, 0.03, 0.035),
               (0.85, 0.85, 0.82), (0.45, 0.10, 0.45), (0.85, 0.65, 0.05)]
POSE_DIM = 12


@dataclass
class Cameras:
    R: np.ndarray   # (K,3,3) world -> camera rotation
    C: np.ndarray   # (K,3) camera centre in board frame (mm)
    f: float        # focal length in pixels
    res: int

    @property
    def K(self) -> int:
        return len(self.C)

    @property
    def t(self) -> np.ndarray:
        return -np.einsum("kij,kj->ki", self.R, self.C)

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """pts (N,3) board frame -> pixels (K,N,2) and depth (K,N)."""
        pc = np.einsum("kij,nj->kni", self.R, np.asarray(pts, float)) + self.t[:, None, :]
        z = pc[..., 2]
        c = self.res / 2
        uv = np.stack([self.f * pc[..., 0] / z + c, self.f * pc[..., 1] / z + c], -1)
        return uv, z

    def pose_features(self, rot_noise_deg: float = 0.0, trans_noise_mm: float = 0.0,
                      rng: np.random.Generator | None = None) -> np.ndarray:
        """(K,12) = flattened R (9) + camera centre / 150 mm (3), optionally perturbed
        to emulate calibration error."""
        R, C = self.R.copy(), self.C.copy()
        if (rot_noise_deg or trans_noise_mm) and rng is not None:
            for k in range(self.K):
                ang = np.deg2rad(rot_noise_deg) * rng.standard_normal(3)
                R[k] = _rodrigues(ang) @ R[k]
            C = C + trans_noise_mm * rng.standard_normal(C.shape)
        return np.concatenate([R.reshape(self.K, 9), C / 150.0], 1).astype(np.float32)

    def subset(self, idx) -> "Cameras":
        return Cameras(self.R[idx], self.C[idx], self.f, self.res)


def _rodrigues(w: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def make_cameras(board: Board, rng: np.random.Generator, n_views: int = 8, res: int = 448,
                 fov_deg: float = 50.0, elev_range=(45.0, 85.0)) -> Cameras:
    """Views on a jittered ring around the board with random elevation (a phone orbit)."""
    W, L = board.width, board.length
    diag = math.hypot(W, L)
    tan_h = math.tan(math.radians(fov_deg) / 2)
    az0 = rng.uniform(0, 360)
    Rs, Cs = [], []
    for k in range(n_views):
        az = math.radians(az0 + k * 360.0 / n_views + rng.uniform(-8, 8))
        el = math.radians(rng.uniform(*elev_range))
        dist = 0.62 * diag / tan_h * rng.uniform(0.9, 1.1)
        target = np.array([W / 2 + rng.uniform(-.05, .05) * W, L / 2 + rng.uniform(-.05, .05) * L, 0.0])
        C = target + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        fwd = (target - C) / np.linalg.norm(target - C)
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        Rs.append(np.stack([right, down, fwd]))
        Cs.append(C)
    return Cameras(np.stack(Rs), np.stack(Cs), (res / 2) / tan_h, res)


@dataclass
class Appearance:
    light: np.ndarray = field(default_factory=lambda: np.array([0.3, 0.2, 0.93]))
    ambient: float = 0.45
    diffuse: float = 0.6
    gloss: float = 0.0
    mask_color: tuple = (0.04, 0.32, 0.14)
    bg1: tuple = (0.5, 0.5, 0.5)
    bg2: tuple = (0.5, 0.5, 0.5)
    bg_dir: tuple = (0.0, 1.0)
    blur_sigma: float = 0.0
    noise_sigma: float = 0.0
    exposure: float = 1.0
    part_jitter: float = 0.0

    @staticmethod
    def sample(rng: np.random.Generator, flags: dict | None = None) -> "Appearance":
        on = {k: True for k in RANDOMIZATIONS}
        on.update(flags or {})
        a = Appearance()
        if on["lighting"]:
            el, az = math.radians(rng.uniform(35, 85)), rng.uniform(0, 2 * math.pi)
            a.light = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            a.ambient, a.diffuse = rng.uniform(0.25, 0.6), rng.uniform(0.4, 0.9)
            a.exposure = rng.uniform(0.75, 1.25)
            a.part_jitter = 0.15
        if on["glare"]:
            a.gloss = rng.uniform(0.0, 0.7)
        if on["blur"]:
            a.blur_sigma = rng.uniform(0.0, 1.5)
        if on["mask_color"]:
            a.mask_color = MASK_COLORS[int(rng.integers(len(MASK_COLORS)))]
        if on["background"]:
            a.bg1, a.bg2 = tuple(rng.uniform(0.05, 0.95, 3)), tuple(rng.uniform(0.05, 0.95, 3))
            th = rng.uniform(0, 2 * math.pi)
            a.bg_dir = (math.cos(th), math.sin(th))
        if on["noise"]:
            a.noise_sigma = rng.uniform(0.0, 0.05)
        return a


def _boxes(board: Board):
    lo = [(0, 0, -board.thickness)]
    hi = [(board.width, board.length, 0.0)]
    for p in board.parts:
        x0, y0, x1, y1 = p.rect()
        lo.append((x0, y0, 0.0))
        hi.append((x1, y1, PACKAGES[p.pkg].z))
    return np.array(lo, np.float32), np.array(hi, np.float32)


def _raycast(o: torch.Tensor, d: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, chunk: int = 1 << 17):
    """o (3,), d (P,3) -> t (P,), box index (P,) (-1 miss), entry axis (P,)."""
    ts, ids, axes = [], [], []
    for s in range(0, len(d), chunk):
        dd = d[s:s + chunk]
        inv = 1.0 / torch.where(dd.abs() < 1e-9, torch.full_like(dd, 1e-9), dd)
        t1 = (lo[None] - o) * inv[:, None, :]
        t2 = (hi[None] - o) * inv[:, None, :]
        tmin, tmax = torch.minimum(t1, t2), torch.maximum(t1, t2)
        tn, axis = tmin.max(-1)
        tf = tmax.min(-1).values
        hit = (tn <= tf) & (tf > 0) & (tn > 0)
        tn = torch.where(hit, tn, torch.full_like(tn, float("inf")))
        t, idx = tn.min(-1)
        ax = axis.gather(1, idx[:, None]).squeeze(1)
        idx = torch.where(torch.isfinite(t), idx, torch.full_like(idx, -1))
        ts.append(t), ids.append(idx), axes.append(ax)
    return torch.cat(ts), torch.cat(ids), torch.cat(axes)


def _gauss_blur(img: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma < 0.3:
        return img
    r = int(math.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, device=img.device, dtype=img.dtype)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    c = img.shape[1]
    img = F.conv2d(F.pad(img, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(img, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


@torch.no_grad()
def render_views(board: Board, cams: Cameras, app: Appearance, device="cpu",
                 rng: np.random.Generator | None = None) -> dict:
    """-> dict(img uint8 (K,3,H,W), hit int16 (K,H,W) (-1 none, 0 board, i+1 part i),
    vis int64 (K,N) visible pixel counts per part)."""
    rng = rng or np.random.default_rng(0)
    dev = torch.device(device)
    res, N = cams.res, len(board.parts)
    lo_np, hi_np = _boxes(board)
    lo, hi = torch.from_numpy(lo_np).to(dev), torch.from_numpy(hi_np).to(dev)
    centers = torch.tensor([[p.x, p.y] for p in board.parts] or [[0, 0]], dtype=torch.float32, device=dev)
    rots = torch.tensor([p.rot for p in board.parts] or [0], device=dev)
    wh = torch.tensor([[p.w, p.h] for p in board.parts] or [[1, 1]], dtype=torch.float32, device=dev)
    part_col = torch.tensor([PACKAGES[p.pkg].color for p in board.parts] or [[0, 0, 0]], dtype=torch.float32, device=dev)
    tex = torch.tensor([PACKAGES[p.pkg].texture for p in board.parts] or [0], device=dev)
    if app.part_jitter:
        j = torch.from_numpy(rng.uniform(1 - app.part_jitter, 1 + app.part_jitter, (max(N, 1), 3))).float().to(dev)
        part_col = (part_col * j).clamp(0, 1)
    box_col = torch.cat([torch.tensor([app.mask_color], dtype=torch.float32, device=dev), part_col])[: N + 1]

    u = torch.arange(res, device=dev, dtype=torch.float32) + 0.5
    vv, uu = torch.meshgrid(u, u, indexing="ij")
    dir_cam = torch.stack([(uu - res / 2) / cams.f, (vv - res / 2) / cams.f, torch.ones_like(uu)], -1).reshape(-1, 3)
    light = torch.tensor(app.light / np.linalg.norm(app.light), dtype=torch.float32, device=dev)
    bg1, bg2 = (torch.tensor(c, dtype=torch.float32, device=dev) for c in (app.bg1, app.bg2))
    s = ((uu / res) * app.bg_dir[0] + (vv / res) * app.bg_dir[1])
    s = ((s - s.min()) / (s.max() - s.min() + 1e-9)).reshape(-1, 1)
    bg = bg1 * (1 - s) + bg2 * s

    imgs, hits, vis = [], [], []
    for k in range(cams.K):
        Rk = torch.from_numpy(cams.R[k]).float().to(dev)
        o = torch.from_numpy(cams.C[k]).float().to(dev)
        d = dir_cam @ Rk                      # (R^T applied to row vectors) camera -> world
        d = d / d.norm(dim=-1, keepdim=True)
        t, idx, ax = _raycast(o, d, lo, hi)
        miss = idx < 0
        sidx = idx.clamp(min=0)
        pt = o + t[:, None] * d
        n = torch.zeros_like(d)
        sign = -torch.sign(d.gather(1, ax[:, None]).squeeze(1))
        n.scatter_(1, ax[:, None], sign[:, None])
        albedo = box_col[sidx].clone()
        # top-face textures on parts
        top = (~miss) & (idx > 0) & (ax == 2)
        pi = (sidx - 1).clamp(min=0)
        dx, dy = pt[:, 0] - centers[pi, 0], pt[:, 1] - centers[pi, 1]
        r = rots[pi]
        lu = torch.where(r == 0, dx, torch.where(r == 1, dy, torch.where(r == 2, -dx, -dy)))
        lv = torch.where(r == 0, dy, torch.where(r == 1, -dx, torch.where(r == 2, -dy, dx)))
        fu, fv = lu / wh[pi, 0], lv / wh[pi, 1]
        mark1 = top & (tex[pi] == 1) & ((fu + 0.32) ** 2 * wh[pi, 0] ** 2 + (fv + 0.28) ** 2 * wh[pi, 1] ** 2 < 0.35)
        mark2 = top & (tex[pi] == 2) & (fu.abs() > 0.34)
        albedo[mark1] = 0.85
        albedo[mark2] = 0.78
        shade = app.ambient + app.diffuse * (n @ light).clamp(min=0)
        color = albedo * shade[:, None]
        if app.gloss > 0:
            refl = 2 * (n @ light)[:, None] * n - light
            spec = (refl * (-d)).sum(-1).clamp(min=0) ** 40
            color = color + (app.gloss * spec * (n[:, 2] > 0.5).float())[:, None]
        color = torch.where(miss[:, None], bg, color)
        img = color.reshape(res, res, 3).permute(2, 0, 1)[None]
        img = _gauss_blur(img, app.blur_sigma) * app.exposure
        if app.noise_sigma > 0:
            g = torch.Generator(device=dev).manual_seed(int(rng.integers(1 << 31)))
            img = img + app.noise_sigma * torch.randn(img.shape, device=dev, generator=g)
        imgs.append((img.clamp(0, 1) * 255).round().to(torch.uint8)[0])
        hid = torch.where(miss, torch.full_like(idx, -1), idx)
        hits.append(hid.reshape(res, res).to(torch.int16))
        cnt = torch.bincount((hid + 1).long(), minlength=N + 2)[2:N + 2] if N else torch.zeros(0, dtype=torch.long, device=dev)
        vis.append(cnt)
    return {"img": torch.stack(imgs), "hit": torch.stack(hits), "vis": torch.stack(vis) if N else torch.zeros(cams.K, 0)}

import numpy as np
import pytest
import torch

from board2cad.synth.generate import GenConfig, generate_board, program_hash, split_seeds
from board2cad.synth.render import Appearance, make_cameras, render_views
from board2cad.packages import PACKAGES


def test_generator_constraints():
    cfg = GenConfig()
    for seed in range(300):
        b = generate_board(seed, cfg)
        assert 40 <= b.width <= 120 and 40 <= b.length <= 120
        assert 5 <= len(b.parts) <= 40
        for i, p in enumerate(b.parts):
            x0, y0, x1, y1 = p.rect()
            assert x0 >= 0 and y0 >= 0 and x1 <= b.width and y1 <= b.length
            for q in b.parts[i + 1:]:
                a0, b0, a1, b1 = q.rect()
                assert x1 <= a0 or a1 <= x0 or y1 <= b0 or b1 <= y0, "overlap"


def test_generator_deterministic_and_seed_sensitive():
    assert generate_board(5) == generate_board(5)
    assert generate_board(5) != generate_board(6)


def test_generator_makes_repeated_rows():
    """The context the joint model can exploit: many boards contain >=3 same-package same-rotation parts on a line."""
    rows = 0
    for seed in range(100):
        b = generate_board(seed)
        for key in {(p.pkg, p.rot) for p in b.parts}:
            grp = [p for p in b.parts if (p.pkg, p.rot) == key]
            for axis in ("x", "y"):
                other = "y" if axis == "x" else "x"
                vals = [round(getattr(p, other), 2) for p in grp]
                if any(vals.count(v) >= 3 for v in vals):
                    rows += 1
                    break
    assert rows > 20


def test_splits_have_no_layout_leakage():
    s = split_seeds(500, 100, 100, base_seed=3)
    sets = {k: set(v) for k, v in s.items()}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    hashes = {k: {program_hash(generate_board(i)) for i in v} for k, v in s.items()}
    assert not (hashes["train"] & hashes["test"]) and not (hashes["train"] & hashes["val"])


def test_render_calibration_projected_centres_hit_their_part():
    """Project each part's top-face centre with the camera; the ray-cast id map at that
    pixel must be that part (when unoccluded). Verifies camera + renderer agree."""
    rng = np.random.default_rng(0)
    checked = 0
    for seed in range(6):
        b = generate_board(seed)
        cams = make_cameras(b, rng, 4, 224)
        out = render_views(b, cams, Appearance(), "cpu", rng)
        pts = np.array([[p.x, p.y, PACKAGES[p.pkg].z] for p in b.parts])
        uv, z = cams.project(pts)
        hit = out["hit"].numpy()
        for k in range(cams.K):
            for i in range(len(b.parts)):
                u, v = int(np.floor(uv[k, i, 0])), int(np.floor(uv[k, i, 1]))
                if 0 <= u < 224 and 0 <= v < 224 and out["vis"][k, i] > 50:
                    assert hit[k, v, u] == i + 1, (seed, k, i)
                    checked += 1
    assert checked > 50


def test_views_differ_and_pose_noise_scales():
    rng = np.random.default_rng(1)
    b = generate_board(2)
    cams = make_cameras(b, rng, 8, 112)
    out = render_views(b, cams, Appearance(), "cpu", rng)
    imgs = out["img"].float()
    assert all((imgs[i] - imgs[j]).abs().mean() > 1 for i in range(8) for j in range(i + 1, 8))
    clean = cams.pose_features()
    small = cams.pose_features(0.5, 1.0, np.random.default_rng(0))
    big = cams.pose_features(5.0, 10.0, np.random.default_rng(0))
    assert np.abs(big - clean).mean() > 3 * np.abs(small - clean).mean() > 0


def test_occlusion_hides_parts_in_some_views():
    """Tall parts must occlude small ones from low elevations -> hidden-part recall is measurable."""
    rng = np.random.default_rng(2)
    hidden_somewhere = 0
    for seed in range(20):
        b = generate_board(seed)
        cams = make_cameras(b, rng, 8, 224, elev_range=(25, 40))
        vis = render_views(b, cams, Appearance(), "cpu", rng)["vis"].numpy()
        hidden_somewhere += int(((vis < 4).any(0) & (vis >= 4).any(0)).sum())
    assert hidden_somewhere > 0


def test_domain_randomisation_changes_appearance():
    b = generate_board(4)
    cams = make_cameras(b, np.random.default_rng(0), 1, 112)
    a = render_views(b, cams, Appearance.sample(np.random.default_rng(1)), "cpu")["img"].float()
    c = render_views(b, cams, Appearance.sample(np.random.default_rng(2)), "cpu")["img"].float()
    assert (a - c).abs().mean() > 5
    fixed = {k: False for k in ("lighting", "glare", "blur", "mask_color", "background", "noise")}
    x = render_views(b, cams, Appearance.sample(np.random.default_rng(1), fixed), "cpu")["img"]
    y = render_views(b, cams, Appearance.sample(np.random.default_rng(2), fixed), "cpu")["img"]
    assert torch.equal(x, y)

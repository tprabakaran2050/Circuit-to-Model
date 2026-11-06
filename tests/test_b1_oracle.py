"""B1's geometry (pixel -> board plane -> cross-view merge -> template) must be exact when
the detector is perfect; otherwise detector errors cannot be separated from placement bugs."""
import numpy as np

from board2cad.baselines.b1_detect_place import (board_rot_from_image, detections_to_board, image_angle,
                                                  lift_to_plane, oracle_detections)
from board2cad.eval.match import Scores
from board2cad.packages import PACKAGES
from board2cad.synth.generate import generate_board
from board2cad.synth.render import Appearance, make_cameras, render_views


def test_lift_inverts_projection():
    rng = np.random.default_rng(0)
    b = generate_board(3)
    cams = make_cameras(b, rng, 4, 448)
    p = b.parts[0]
    z = PACKAGES[p.pkg].z
    uv, _ = cams.project(np.array([[p.x, p.y, z]]))
    for k in range(4):
        x, y = lift_to_plane(cams, k, *uv[k, 0], z)
        assert abs(x - p.x) < 1e-6 and abs(y - p.y) < 1e-6


def test_image_angle_round_trip():
    rng = np.random.default_rng(7)
    b = generate_board(4)
    cams = make_cameras(b, rng, 4, 448)
    for _ in range(20):
        p = b.parts[int(rng.integers(len(b.parts)))]
        rot, z = int(rng.integers(4)), PACKAGES[p.pkg].z
        for k in range(4):
            assert board_rot_from_image(cams, k, *cams.project(np.array([[p.x, p.y, z]]))[0][k, 0],
                                        image_angle(cams, k, p.x, p.y, z, rot), z) == rot


def test_oracle_detections_reproduce_board():
    rng = np.random.default_rng(1)
    s = Scores()
    for seed in range(10):
        b = generate_board(seed)
        cams = make_cameras(b, rng, 8, 448)
        vis = render_views(b, cams, Appearance(), "cpu", rng)["vis"].numpy()
        dets = oracle_detections(b, cams, vis)
        pred = detections_to_board(dets, cams, b.width, b.length)
        s.add(pred, b, executable=True)
    m = s.summary()
    # only parts never visible in any view can be missed; placement itself must be exact
    assert m["precision"] == 1.0 and m["recall"] > 0.95 and m["center_err_mm"] < 0.05 and m["rot_err_deg"] == 0


def test_pixel_noise_degrades_gracefully_and_multiview_averages_it_out():
    rng = np.random.default_rng(2)
    errs = {}
    b = generate_board(5)
    cams = make_cameras(b, rng, 8, 448)
    vis = render_views(b, cams, Appearance(), "cpu", rng)["vis"].numpy()
    for K in (1, 8):
        e = []
        for trial in range(20):
            sub = cams.subset(np.arange(K))
            dets = oracle_detections(b, sub, vis[:K], noise_px=3.0, rng=np.random.default_rng(trial))
            pred = detections_to_board(dets, sub, b.width, b.length, merge_radius=2.5)
            s = Scores()
            s.add(pred, b)
            e.append(s.summary()["center_err_mm"])
        errs[K] = np.nanmean(e)
    assert errs[8] < errs[1]

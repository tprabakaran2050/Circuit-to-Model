import pytest
import torch

from board2cad.model.board2cad import Board2CAD, ModelConfig, count_params
from board2cad.packages import PACKAGES
from board2cad.synth.dataset import DataConfig, make_batch

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _model(pretrained=False, **kw):
    try:
        return Board2CAD(ModelConfig(pretrained=pretrained, **kw))
    except Exception as e:  # dinov2 hub code unavailable offline
        pytest.skip(f"DINOv2 unavailable: {e}")


def test_param_budget_matches_proposal():
    """The proposal's arithmetic (21.55M trainable) holds for our real layers.
    Total differs: the frozen ViT-S/14 is 22.06M, not the quoted 21M."""
    c = count_params(_model())
    assert c["lora"] / 1e6 == pytest.approx(0.15, abs=0.01)
    assert c["fusion_transformer"] / 1e6 == pytest.approx(7.10, abs=0.05)
    assert c["decoder_transformer"] / 1e6 == pytest.approx(14.20, abs=0.05)
    assert c["embeddings_and_heads"] / 1e6 == pytest.approx(0.10, abs=0.03)
    assert c["trainable_planned"] / 1e6 == pytest.approx(21.55, rel=0.03)
    assert c["total"] / 1e6 == pytest.approx(42.55 + 1.05, abs=0.2)  # 22.06M real backbone


def test_stage_freezing():
    m = _model()
    m.set_stage(1)
    assert not any(p.requires_grad for p in m.backbone.parameters())
    m.set_stage(2)
    assert all(p.requires_grad for p in m.backbone.lora_parameters())
    assert not any(p.requires_grad for n, p in m.backbone.named_parameters() if "lora_" not in n)


@pytest.mark.parametrize("K", [1, 4, 8])
def test_forward_backward_shapes_and_grads(K):
    m = _model(lora_rank=8).to(DEV)
    m.set_stage(2)
    cfg = DataConfig(res=112)
    batch = make_batch([1, 2], cfg, K, DEV)
    out = m.loss(batch)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.fusion.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.decoder.parameters())
    # LoRA B starts at zero so only the B matrices get gradient on step 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in m.backbone.named_parameters() if "lora_" in n)
    assert all(p.grad is None for n, p in m.backbone.named_parameters() if "lora_" not in n)


def test_generate_returns_boards():
    m = _model().to(DEV)
    batch = make_batch([1, 2], DataConfig(res=112), 2, DEV)
    boards = m.generate(batch["images"], batch["poses"], max_parts=6)
    assert len(boards) == 2
    assert all(b is None or len(b.parts) <= 6 for b in boards)


@pytest.mark.parametrize("G", [4, 16])
def test_grid_pooling_shapes_and_generate(G):
    m = _model(pool="grid", pool_grid=G).to(DEV)
    batch = make_batch([1, 2], DataConfig(res=224), 2, DEV)
    assert m.view_features(batch["images"].to(DEV)).shape == (2, 2, 1 + G * G, 384)
    out = m.loss(batch)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert m.fusion.tok_pos.grad is not None
    assert len(m.generate(batch["images"], batch["poses"], max_parts=4)) == 2


def test_lift_grid_matches_projection():
    import numpy as np
    from board2cad.synth.generate import generate_board
    from board2cad.synth.render import make_cameras
    G, res = 16, 448
    m = _model(pool="grid", pool_grid=G, geo_pos=True)
    worst = 0.0
    for seed in range(3):
        b = generate_board(seed)
        cams = make_cameras(b, np.random.default_rng(seed), 8, res)
        lift = m.lift_grid(torch.from_numpy(cams.pose_features())[None], res)[0].numpy()  # (K,G*G,2)
        for pt in [(b.width / 2, b.length / 2), (b.width * .2, b.length * .8)]:
            uv, _ = cams.project(np.array([[pt[0], pt[1], 0.0]]))
            for k in range(8):
                u, v = uv[k, 0]
                if not (0 <= u < res and 0 <= v < res):
                    continue
                i, j = int(v * G / res), int(u * G / res)
                err = np.hypot(*(lift[k, i * G + j] - np.array(pt)))
                worst = max(worst, err)
                assert err < 15, (seed, k, err)
    print("max lift error mm", worst)


def test_bin_residual_roundtrip():
    nb = 64
    t = torch.rand(10000)
    b = (t * nb).floor().long().clamp(0, nb - 1)
    q = (t * nb - b - 0.5).clamp(-0.499, 0.499)
    r = torch.atanh(2 * q)
    dec = (b + 0.5 + 0.5 * torch.tanh(r)) / nb
    assert (dec - t).abs().max() < 1e-5 + 0.001 / nb


def test_geo_bins_shapes_and_generate():
    m = _model(pool="grid", pool_grid=16, geo_pos=True, coord_bins=64).to(DEV)
    batch = make_batch([1, 2], DataConfig(res=224), 2, DEV)
    out = m.loss(batch)
    assert torch.isfinite(out["loss"]) and "bin" in out
    out["loss"].backward()
    assert m.geo_proj.weight.grad is not None and m.decoder.head_xbin.weight.grad is not None
    assert len(m.generate(batch["images"], batch["poses"], max_parts=4)) == 2


def test_project_points_matches_cameras():
    import numpy as np
    from board2cad.synth.generate import generate_board
    from board2cad.synth.render import make_cameras
    res, worst = 448, 0.0
    for seed in range(3):
        b = generate_board(seed)
        cams = make_cameras(b, np.random.default_rng(seed), 8, res)
        pts = np.array([[p.x, p.y, PACKAGES[p.pkg].z] for p in b.parts])
        uv, z = Board2CAD.project_points(torch.from_numpy(cams.pose_features())[None], torch.from_numpy(pts)[None], res)
        ref, zr = cams.project(pts)
        worst = max(worst, float(np.abs(uv[0].numpy() - ref).max()))
    print("max projection px error", worst)
    assert worst < 0.5


@pytest.mark.parametrize("src", ["memory", "features"])
def test_aux_cells_shapes_backward_generate(src):
    m = _model(pool="grid", pool_grid=4, geo_pos=True, aux_cells=1.0, aux_src=src).to(DEV)
    batch = make_batch([1, 2], DataConfig(res=224), 2, DEV)
    out = m.loss(batch)
    assert torch.isfinite(out["loss"]) and "aux" in out and 0 <= out["aux_rec"] <= 1
    assert 0 <= out["aux_prec"] <= 1 and 0 <= out["aux_f1"] <= 1
    out["loss"].backward()
    assert m.aux_head.weight.grad is not None
    assert len(m.generate(batch["images"], batch["poses"], max_parts=4)) == 2

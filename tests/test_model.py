import pytest
import torch

from board2cad.model.board2cad import Board2CAD, ModelConfig, count_params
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

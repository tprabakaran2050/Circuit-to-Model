"""End-to-end learnability: can the full pipeline (render -> DINOv2 -> fusion -> decoder ->
constrained decode -> program -> score) memorise a handful of boards? If this fails, training
on thousands of boards cannot be trusted either."""
import pytest
import torch

from board2cad.eval.evaluate import evaluate
from board2cad.model.board2cad import Board2CAD, ModelConfig
from board2cad.synth.dataset import DataConfig
from board2cad.synth.generate import GenConfig
from board2cad.train import TrainConfig, train

OFF = {k: False for k in ("lighting", "glare", "blur", "mask_color", "background", "noise")}


def _run(steps, tmp_path, device):
    try:
        model = Board2CAD(ModelConfig())
    except Exception as e:
        pytest.skip(f"DINOv2 unavailable: {e}")
    data = DataConfig(res=224, first_views=True, pose_rot_noise_deg=0, pose_trans_noise_mm=0,
                      gen=GenConfig(parts_range=(5, 12)), randomize=OFF)
    seeds = list(range(16))
    cfg = TrainConfig(name="overfit", out_dir=str(tmp_path), steps_stage1=steps, steps_stage2=0, batch_size=16,
                      k_choices=[4], fixed_epoch_salt=True, eval_every=0, log_every=1000, lr=5e-4, device=device)
    out = train(cfg, ModelConfig(), data, model=model, train_seeds=seeds, val_seeds=[], log=lambda *_: None)
    # salt=0 -> the same cameras the model was trained on (memorisation test, not generalisation)
    metrics = evaluate(out["model"], seeds, data, 4, device, salt=0)
    return out["history"][-1], metrics


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU to run in reasonable time")
def test_overfit_tiny_fast(tmp_path, device):
    last, m = _run(150, tmp_path, device)
    assert last["tok_acc"] > 0.95, last
    assert last["rot_acc"] > 0.95, last
    assert m["exec_rate"] == 1.0, m


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_overfit_tiny_decoded_programs_score(tmp_path, device):
    """Free-running constrained decoding reproduces most memorised boards within 2 mm."""
    last, m = _run(500, tmp_path, device)
    assert m["exec_rate"] == 1.0 and m["f1"] > 0.6, m

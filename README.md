# Board2CAD

Multi-view RGB frames of a PCB (with camera poses) -> an executable CadQuery parts program
(board outline + per-component package, centre, rotation, size) -> editable source and a STEP model.

Course project, team Board2CAD. See [docs/STATUS.md](docs/STATUS.md) for current progress and next steps,
and [docs/DESIGN.md](docs/DESIGN.md) for the grammar, coordinate frame and deviations from the proposal.

## Setup (Windows, uv)
```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe numpy scipy pillow pyyaml pytest cadquery
uv pip install --python .venv\Scripts\python.exe -e . --no-deps
```
The first model construction downloads DINOv2 ViT-S/14 through `torch.hub`.

## Use
```powershell
.venv\Scripts\python -m pytest -q                      # fast tests (~1 min on a GPU)
.venv\Scripts\python -m pytest -q -m slow              # longer training tests
.venv\Scripts\python -m board2cad.cli gen --seed 7     # one board: program, STEP, 8 rendered views
.venv\Scripts\python -m board2cad.cli train --config configs/debug.yaml
.venv\Scripts\python -m board2cad.cli eval --config configs/base.yaml --checkpoint runs/base/stage2.pt
.venv\Scripts\python scripts\run_b1.py --config configs/base.yaml   # detect-then-place baseline
```

## Layout
- `src/board2cad/schema.py, packages.py, grammar.py, program.py, builder.py` - program representation and CadQuery execution
- `src/board2cad/synth/` - procedural boards, GPU ray-cast renderer with domain randomisation, on-the-fly batches
- `src/board2cad/model/` - DINOv2 (+LoRA), view fusion, autoregressive decoder
- `src/board2cad/eval/` - Hungarian matching and metrics
- `src/board2cad/baselines/` - B1 detect-then-place
- `tests/` - each test checks a claim the project depends on

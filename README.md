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

## Learning the code (learn/)
- `learn/00_one_board_end_to_end.ipynb`: one seed through the whole pipeline (generate, targets, render, model, loss, training, decoding, scoring) with printed inputs/outputs and the math. CPU, about a minute.
- `/breakout` in Claude Code with code highlighted makes `learn/breakouts/<module>__<name>.ipynb`: callers, math, traced real values, an empty cell to rewrite it yourself, a checker, a plot. Save the notebook, then `/check` reviews what you wrote.
- `learn/explorer.html`: interactive view of the same pipeline. Build its data first (below), then open the file in a browser.

**If Mac:**
```
uv venv && uv pip install -e ".[dev,learn]"                          # once
.venv/bin/python learn/run_nb.py learn/breakouts/grammar__board_to_targets.ipynb   # smoke test: prints "TODO: fill in ..."
.venv/bin/python learn/dump_explorer.py                              # data for explorer.html
open learn/explorer.html
```

**If Windows** (after the Setup section above):
```
uv pip install --python .venv\Scripts\python.exe ipykernel matplotlib nbclient nbformat   # once
.venv\Scripts\python learn\run_nb.py learn\breakouts\grammar__board_to_targets.ipynb   # smoke test: prints "TODO: fill in ..."
.venv\Scripts\python learn\dump_explorer.py                          # data for explorer.html
start learn\explorer.html
```
On both: in VSCode pick `.venv` as the notebook kernel. `/breakout` and `/check` live in `.claude/skills/` and pick the right Python themselves.

## Layout
- `src/board2cad/schema.py, packages.py, grammar.py, program.py, builder.py` - program representation and CadQuery execution
- `src/board2cad/synth/` - procedural boards, GPU ray-cast renderer with domain randomisation, on-the-fly batches
- `src/board2cad/model/` - DINOv2 (+LoRA), view fusion, autoregressive decoder
- `src/board2cad/eval/` - Hungarian matching and metrics
- `src/board2cad/baselines/` - B1 detect-then-place
- `tests/` - each test checks a claim the project depends on

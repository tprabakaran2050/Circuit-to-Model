# Handoff: where we are and what the other machine should run

Written 2026-11-05. Machine A (Windows, RTX 5080) built everything and is finishing the first main training run.
Machine B should pick up the experiments below **in parallel** and record results in `docs/results/` (create it, one markdown or json file per task).
If both machines edit the same file, merge by keeping the better/more complete numbers and both sets of notes.

## Setup on machine B
See README Setup. Needs: Python 3.11, torch with CUDA, `pip install -e . --no-deps`, numpy scipy pillow pyyaml pytest cadquery.
Check: `python -m pytest -q` should pass (~1 min with a GPU; the overfit test is skipped without CUDA).
The DINOv2 weights download on first run via `torch.hub` (needs internet to github.com / dl.fbaipublicfiles.com).

## Task A (highest priority): does grid pooling fix localisation?
Why: the single-CLS-token model (proposal design) reached val F1 ~0.01 on machine A. B1 gets F1 ~0.58.
```
cp configs/base.yaml configs/grid.yaml
# edit configs/grid.yaml: train.name: grid ; add
# model:
#   pool: grid
#   pool_grid: 4
python -m board2cad.cli train --config configs/grid.yaml
python -m board2cad.cli eval --config configs/grid.yaml --checkpoint runs/grid/stage2.pt --K 1 4 8
```
Record F1, centre err, rot err, exec rate per K in `docs/results/grid.md`. Compare to the B1 table in STATUS.md.
Note `cli eval` rebuilds the model with `pretrained=False`; weights come from the checkpoint (this is fine, DINOv2 weights are inside it).
Then try `pool_grid: 8` if 4 is better but still low.

## Task B: run the slow tests
`python -m pytest -q -m slow` (needs a GPU; ~3 min). Expect `test_overfit_tiny_decoded_programs_score` to pass (F1 > 0.6 on 16 memorised boards). Report pass/fail and the printed metrics.

## Task C: B1 rotation fix
B1's rotation error is ~90 deg (chance). Ideas: larger rot loss weight; evaluate rotation only on IC families; add the top-face pin-1 cue at higher resolution. Re-run `python scripts/run_b1.py --config configs/base.yaml --steps 2500 --out runs/b1_rot` and report.

## Task D: randomisation ablation (proposal hypothesis 3, synthetic part only)
Train two models (same config otherwise): `data.randomize` all True vs all False (see `configs/base.yaml`; keys: lighting, glare, blur, mask_color, background, noise). Evaluate both on the randomised test split. Expect: the model trained without randomisation degrades.

## Conventions
- Every metric uses seed 0 splits: `split_seeds(n_train, n_val, n_test, base_seed=0)`; do not change n_* without noting it, otherwise splits differ.
- Evaluate memorisation tests with the same `salt` as training.
- Commit messages: plain, no tool attribution lines (project preference).
- Do not commit `runs/`, `data/`, checkpoints, logs (gitignored). Put small result summaries in `docs/results/`.
- After finishing, update the table in `docs/STATUS.md` and the "Where we left off" section in `CLAUDE.md`.

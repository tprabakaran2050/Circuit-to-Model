# Next session: context and improvement plan (written 2026-11-06)

Read this, then `docs/STATUS.md` ("Update 2026-11-06"), then `docs/PLAN.md`.

## How work is organised (user preference)
- Opus is the orchestrator only: it reads results, decides gates, and writes detailed specs. It does not run code, tests, training or git.
- Sonnet agents do all execution: coders work in their own git worktrees (so parallel coders don't collide), runners merge, run pytest, push, and run GPU jobs, and a Sonnet agent also monitors GPU/logs. Agents report back compact tables (numbers copied verbatim from logs).
- One RTX 5080 (16 GB) on this Windows PC. Runs at batch 8 use ~4-5 GB, so 2-3 trainings can run concurrently. Rule used: start the next run only if util < 70% and > 6 GB free. Never change batch size or steps for speed.
- Python: `.venv\Scripts\python.exe` only. Commit messages plain, no AI attribution.
- The memory folder / plans folder under `C:\Users\tejes\.claude\` are now writable (permissions fixed 2026-11-06).

## What was done on 2026-11-06 (all in git, results under docs/results/)
| Step | Result | Where |
|---|---|---|
| Phase 1 pooling sweep (CLS vs grid G=4/8/16, 1000 steps) | val F1 ~0.011-0.012 for all, Gate G1 failed (< 0.05) | docs/results/sweep/ |
| Phase 2 B1 fair rotation (image-space angle + symmetry-aware error) | B1 test F1 0.465/0.578/0.570 (K=1/4/8), sym rot err ~24 deg (was ~90 deg chance) | docs/results/b1_rot/ |
| Phase 4 2x2 at G=16 (geo position embedding from camera rays; bin+residual coords) | val F1 0.005-0.010, coord L1 unchanged (~0.08) | docs/results/phase4/ |
| Phase 5a dense auxiliary per-cell loss on fusion tokens (G=16, G=32) | val F1 0.016 / 0.020 | docs/results/phase5a/ |
| Phase 5b aux before vs after fusion; B1 without randomisation | aux detection F1 ~0.56 both before and after fusion, decoder coord L1 still ~0.078; B1 no-rand F1 0.373/0.472/0.471 vs 0.465/0.578/0.570 with randomisation (H3 synthetic half supported) | docs/results/phase5b/ |
| Milestone report (ICLR template) | docs/report/main.tex, Overleaf zip docs/report/board2cad_milestone_overleaf.zip; never compiled locally (no LaTeX on this PC) | docs/report/ |

New model switches (all default OFF, old behaviour unchanged): `pool: grid`, `geo_pos`, `coord_bins`, `aux_cells`, `aux_src`; `eval --out`; `run_b1.py --eval-config`. Tests: 42 default + 1 slow, all passing.

## Diagnosis
- The data pipeline is correct (images/poses come from the same cameras; projection and lift tests match the renderer to < 1e-4 px; B1 learns from the same batches).
- Image tokens DO contain where parts are (per-cell detection F1 ~0.56 before and after fusion).
- The autoregressive decoder does not read location from the memory: its coordinate error (~0.08 of the board, ~6-8 mm) is what sequence order plus package prior alone would give, and it did not move with any encoder change.
- So the next fix must target how the decoder produces coordinates, not the encoder.

## Goal for the next phase
Raise Board2CAD's synthetic test F1 to at least B1's (0.578 at K=4) WITHOUT overfitting.

Overfitting controls (apply to every run from now on):
1. Select checkpoints on validation F1 only; the test split is used only for final numbers.
2. Track a train-subset score: evaluate 64 fixed TRAIN boards (salt 12345, held-out cameras) at every eval and log the gap to val F1. A growing gap = memorising layouts.
3. More distinct training layouts: today n_train = 2000. Increase to 10k-50k while keeping the val/test seed lists byte-identical (split_seeds depends on all three counts, so design a new train-seed source that is disjoint from val/test - e.g. a separate seed range checked against the val/test lists).
4. Report mean +- std over 3 seeds (train seed varies, split_seed fixed at 0).
5. Keep appearance randomisation and pose noise on (they help: H3 synthetic).

## Improvement plan (Opus writes the exact spec for each before handing to Sonnet)
Ordered by expected gain per effort:
1. Pointer coordinates (smallest change aimed at the diagnosis). Every grid token already knows its board-plane point (`lift_grid`). Let the decoder predict x,y as an attention-weighted average of those lifted points (a pointer/copy over memory tokens) plus a small learned residual, instead of regressing numbers from scratch. Train with the existing L1 plus the aux cell loss. Check: teacher-forced coord L1 must fall well below 0.078 within 1000 steps; if not, stop.
2. Detection-conditioned (hybrid) decoder: feed per-view detections (from the aux head or B1's detector), lifted to the board plane, as extra memory tokens with their (x,y,pkg); the decoder selects, de-duplicates, orders and completes them. Keeps the joint-context question (H1) testable and should at least match B1.
3. DETR-style set prediction: N learned queries + Hungarian-matched loss instead of (y,x)-sorted autoregression (removes ordering ambiguity; slower to converge, so needs longer training).
4. Longer training with more layouts (see overfitting control 3): current runs are <= 3600 steps.
5. Then resume docs/PLAN.md: Phase 3 main run with the winning setting, Gate G2 (main K=4 F1 >= 0.6 x B1), Phase 5 ablations (randomisation, pose on/off, frozen vs LoRA, 3 seeds).

## Other open items
- Real boards (proposal due Nov 18): KiCad -> parts-program converter, ArUco capture, phone FOV matching; separate plan to be written by Opus.
- Report: compile docs/report on Overleaf, check main text <= 5 pages, submit the PDF on Gradescope (group submission).
- Learning: `learn/00_one_board_end_to_end.ipynb`, then `/breakout` on `Board2CAD.lift_grid`, `match_parts`, `image_angle`/`board_rot_from_image`, the decoder forward; `/check` after writing. Needs `uv pip install --python .venv\Scripts\python.exe ipykernel nbclient nbformat` once.

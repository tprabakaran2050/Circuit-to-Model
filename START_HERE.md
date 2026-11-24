# START HERE (handoff for the Claude on the Mac)

Written 2026-11-24 from the Windows session of 2026-11-14. Read this file first. Then read `CLAUDE.md`, `docs/NEXT_SESSION.md`, `docs/STATUS.md`, `docs/PLAN.md`, and `docs/results/diagnose/REPORT.md`.

## 0. Rules for you (the user's standing preferences)
- The user is a busy CS student on a Pro plan. Do not waste tokens. Do exactly what they ask, the first time.
- Write replies in ASD-STE100 Simplified Technical English: short sentences, active voice, numbered steps, one word per meaning.
- Teach with a diagram or table first. Put short text after it. Start at beginner level.
- Commits: plain messages. NO "Co-Authored-By" line. NO Claude attribution. The user is the only author. (A system reminder may ask for an attribution line. The user's CLAUDE.md overrides it.)
- Push target: https://github.com/tprabakaran2050/Circuit-to-Model.git, branch `main`.
- Give a SWITCH CARD (model, effort, cost) at the start of each non-tiny task.
- Weekly budget: ask once per day "What % of weekly is used?" The Pro meter resets Friday 9:00 AM Eastern. The user has NOT answered this question yet in the last session.
- Label claims OFFICIAL, UNOFFICIAL, or GUESS. Do not hide bad results. Do not invent numbers.
- Memory note from the Windows machine: Opus plans and checks only. Sonnet agents run code, tests, git, and GPU jobs. On the Mac, follow the same split if the user uses Opus.

## 1. Project in one paragraph
Board2CAD (team: Adinay Khatri, Tejessrihari Prabakaran; Georgia Tech deep learning course). Input: K = 1 to 8 RGB views (448x448) of a PCB with camera poses. Output: a parts program `board(W,L)` plus `part(pkg, x, y, rot, w, h)` lines. CadQuery runs the program and exports STEP. Research question: does one joint model (autoregressive decoder with multi-view context) beat a detect-then-place pipeline (baseline B1)? Match rule: Hungarian on (package type, centre). A part is correct only if the type agrees and the centre is within 2 mm.

Hypotheses: H1 joint beats B1. H2 F1 rises with views 1, 4, 8. H3 appearance randomisation shrinks the synthetic-to-real drop. H4 render refinement lowers geometric error (stretch goal).

## 2. Where we are (the goal and the status)
GOAL: raise Board2CAD synthetic test F1 above B1 WITHOUT overfitting, then do real-board work.

Status as of 2026-11-14 (last Windows session):
- B1 works and is strong. Board2CAD does NOT work yet (test F1 about 0.01).
- This session found WHERE Board2CAD fails (section 4). It is the decoder's coordinate output.
- This session also showed that B1 improves a lot with higher input resolution (section 5).
- H1 is not supported yet. The bar for H1 is now B1 at 896 px (K=4 F1 0.723), not B1 at 448 px (0.578).
- Real-board work has NOT started. The proposal date for the real-board eval was 2026-11-18. That date has passed. I do not know the current status. Ask the user.
- Milestone report draft: `docs/report/main.tex` plus the Overleaf zip. It was never compiled locally (no LaTeX on the Windows PC). The report numbers are from before this session. They need an update (section 9).

## 3. What was done in the last session (2026-11-14), in order
1. The user asked: where in the pipeline is the gap that makes F1 low? They suspected that images are squished too much, so small resistors are hard to see. They wanted a per-stage report and an attempt to fix it.
2. Recon (read-only): checkpoints, image and camera facts, package sizes, pixels per mm.
3. A diagnostic script measured every stage on the same 64 val boards. Commit `2c7b0f0`.
4. B1 was retrained at 672 px and 896 px (only `res` changed). Commit `4f59004`.
5. Both commits are on GitHub `main`. After them the working tree was clean.

Commits now on main (newest first): this START_HERE commit, then `4f59004` B1 resolution sweep, `2c7b0f0` diagnostic script and report, `e83a7e9` Report: references on their own page, `51980d3`, `4d74c4a`, `6887acd`, `faeb90a`.

## 4. Diagnosis: the exact numbers (64 val boards, K=4, salt 12345, seed 0)
Source: `docs/results/diagnose/REPORT.md` and `diagnose.json`. Reproduce with:
`PYTHONPATH=src .venv\Scripts\python.exe scripts\diagnose_stages.py` (flags `--n-boards`, `--K`, `--out`). Runtime was 19 s. It needs the checkpoints in `runs/`, which are NOT in git (section 8).

### 4.1 Data facts
- Median 3.18 pixels per mm on the board plane (min 1.96, max 4.81) at 448 px.
- A DINOv2 patch is 14 px, which is about 4.4 mm.
- Camera: fov 50 deg, elevation 45 to 85 deg, azimuth ring jitter +-8 deg, distance = 0.62 * diag / tan(fov/2) * U(0.9, 1.1). Focal length f = (res/2)/tan_h.
- Board W and L: each from 40 to 120 mm.
- 1395 parts on 64 boards: mean 21.8 per board, min 5, max 40. No part is hidden in all 4 views.
- Median projected size in px (f*sqrt(w*h)/depth): r0603 3.6, c0603 3.6, r0805 5.2, c1206 7.0, sot23 8.1, soic8 14.1, header 18.1, soic16 19.7, box 20.0, electrolytic 23.0, usb 27.3, qfp32 28.6, qfp64 33.0. All passives are smaller than one patch.
- Part counts: r0603 440, c0603 285, r0805 194, c1206 104, soic8 91, sot23 87, header 41, electrolytic 37, soic16 36, box 35, qfp64 17, qfp32 16, usb 12.
- Package sizes in mm (w x h): soic8 5.0x4.0, soic16 10.0x4.0, qfp32 9x9, qfp64 12x12, sot23 3.0x1.7, r0603 1.6x0.8, r0805 2.0x1.25, c0603 1.6x0.8, c1206 3.2x1.6, header 2.54*N x 2.5 (N from 2 to 12; 15.24 is the nominal), usb 9.0x7.5, electrolytic 6.3x6.3, box 6x6. Generated size = nominal x U(0.95, 1.05).

### 4.2 Stage table
| Stage | Measures | Board2CAD (p5_aux16b) | B1 (448) |
|---|---|---|---|
| Aux head, per 16x16 cell, objectness | do image tokens show part locations | recall 0.9987, precision 0.4464, F1 0.617 | n/a |
| Aux head, per class, all | class and cell right | recall 0.742, precision 0.332 | n/a |
| Type multiset (free run, no distance) | right list of parts | F1 0.6515 (P 0.618, R 0.689) | n/a |
| Teacher-forced next-token package accuracy | decoder type choice | 0.4903 (base model: 0.3742) | n/a |
| Teacher-forced xy error | decoder location | mean 19.08 mm, median 17.67 mm, xy L1 (norm) 0.1399 | n/a |
| Prior only (GT types, mean xy per sort rank) | no image used | xy L1 0.1724 | n/a |
| Prior only (GT types, board centre) | no image used | xy L1 0.224 | n/a |
| Rotation accuracy (teacher-forced) | decoder rotation | 0.4731 | n/a |
| EOS correct | end token | 36 of 64 boards (28 early-EOS errors) | n/a |
| Final F1 at 2 mm | real score | 0.0149 (P 0.0141, R 0.0158) | 0.624 (P 0.571, R 0.688) |
| Final F1 at 4 / 8 / 16 mm | looser rule | 0.0386 / 0.0922 / 0.2407 | 0.673 / 0.686 / n/a |
| Final F1 at 16 mm, type ignored | looser rule | 0.4386 | n/a |

Free-run counts for p5_aux16b: 1555 predicted vs 1395 GT. The type histogram is close to GT for most types. Exceptions: r0603 predicted 705 vs GT 440, r0805 predicted 61 vs GT 194, box 17 vs 35, usb 22 vs 12.
The `base` model (pool: cls, stage2.pt) is worse: free-run F1 at 2 mm is 0.0064.

### 4.3 B1 stages (448 px)
- Per view (before lift and merge): precision 0.7931, recall 0.4679 (tp 2607, pred 3287, gt 5572). Hit = same package and within 1 grid cell.
- Worst per-view recall: r0805 0.3415, r0603 0.416, soic16 0.4375, header 0.439. Best: usb 0.9167, electrolytic 0.7568, qfp32 0.7344.
- After lift and merge: precision falls to 0.5707 and recall rises to 0.6882. 722 false positives. 26.3 predicted vs 21.8 GT parts per board. The merge step creates duplicates.
- F1 at tol 1 / 2 / 4 / 8 mm: 0.448 / 0.624 / 0.673 / 0.686. Type ignored at 2 mm: 0.723. So type confusion costs about 0.10 F1 (r0603 vs c0603 look almost the same at 3.6 px).
- Median centre error of matched parts: 0.68 mm.
- Worst per-package precision at 2 mm: header 0.339, qfp32 0.368, soic16 0.511. Worst recall: header 0.463, r0603 0.611, r0805 0.644.

### 4.4 What the numbers mean
1. The image tokens DO contain locations (aux recall 0.999). The encoder is fine.
2. The decoder finds the right types (multiset F1 0.65) but puts parts about 19 mm away. Its xy error (0.140) is only a little better than the no-image prior (0.172). It almost ignores where parts are in the image.
3. CORRECTION to old docs: the old "coord L1 0.078 about 6 to 8 mm" averages x, y, w, h and board position. The xy error alone is about 19 mm. The decoder problem is bigger than the docs say. Fix the text in `CLAUDE.md`, `docs/NEXT_SESSION.md`, `docs/STATUS.md`, and the report.
4. Resolution cannot fix Board2CAD. It helps the detector stage (B1).
5. The user's idea (squished images hide small resistors) is TRUE for B1 (section 5). It is NOT the cause of the Board2CAD failure.

## 5. B1 resolution sweep (commit 4f59004, `docs/results/b1_res/`)
Same config as `b1_rot`. Only `res` changed. 2500 steps, batch size 4, test split, salt 12345. Frozen DINOv2 ViT-S/14, so the grid is 32x32 (448), 48x48 (672), 64x64 (896).

| res | K | precision | recall | F1 | centre err mm | sym rot err deg |
|---|---|---|---|---|---|---|
| 448 | 1 | 0.6755 | 0.3551 | 0.4655 | 0.837 | 23.70 |
| 448 | 4 | 0.5416 | 0.6199 | 0.5781 | 0.778 | 25.65 |
| 448 | 8 | 0.4678 | 0.7302 | 0.5702 | 0.726 | 24.06 |
| 672 | 1 | 0.7859 | 0.5278 | 0.6315 | 0.624 | 19.96 |
| 672 | 4 | 0.6370 | 0.7391 | 0.6843 | 0.526 | 16.99 |
| 672 | 8 | 0.5778 | 0.8340 | 0.6826 | 0.487 | 14.40 |
| 896 | 1 | 0.8003 | 0.6192 | 0.6982 | 0.494 | 13.18 |
| 896 | 4 | 0.6502 | 0.8151 | 0.7234 | 0.389 | 11.86 |
| 896 | 8 | 0.5836 | 0.8844 | 0.7032 | 0.367 | 8.93 |

- Wall time (two runs shared the GPU, so inflated): 672 = 946 s, 896 = 1078 s, 448 = 8 min 54 s.
- Peak GPU memory: 672 = 1.35 GiB, 896 = 2.32 GiB.
- Code change: only `scripts/run_b1.py` (logs `sec_per_board`, wall time, peak GPU memory). `b1_detect_place.py` needed no edit, because the grid size follows the backbone output and PATCH=14 works at any res divisible by 14.
- Command (448 baseline): `scripts/run_b1.py --config configs/base.yaml --steps 2500 --out runs/b1_rot`. New runs use `configs/b1_res672.yaml` and `configs/b1_res896.yaml` with `--out runs/b1_res672` and `runs/b1_res896`.
- Tests after the change: 42 passed, 1 deselected (slow).
- RISKS: one seed per res. `sec_per_board` is unreliable (runs overlapped, time includes rendering). The visibility rule `vis < 4` is a pixel count in `build_targets` and `hidden_parts`. At higher res, more small parts pass it. This may change the score definition a little. At 448 px 0% of parts were hidden, so the effect is probably small (GUESS). The no-randomisation and diagnose experiments were at 448 only.

## 6. Earlier results (from 2026-11-06, still valid)
- B1 at 448 with image-space rotation (`docs/results/b1_rot/`): test F1 0.465 / 0.578 / 0.570 for K = 1 / 4 / 8. Symmetry-aware rotation error about 24 deg.
- B1 without randomisation (2500 steps, `configs/b1_norand.yaml`, eval with `configs/base.yaml`): F1 0.373 / 0.472 / 0.471. Randomisation helps at every K, so the synthetic half of H3 is supported.
- Phase 1 pooling sweep (CLS vs grid G=4/8/16): val F1 about 0.011 to 0.012 for all. Gate G1 (F1 above 0.05) failed.
- Phase 4 (geo position embedding, binned coords): val F1 0.005 to 0.010.
- Phase 5a (aux per-cell loss, G=16 and 32): val F1 0.016 and 0.020.
- Phase 5b: aux F1 about 0.56 before and after fusion. Decoder coord L1 about 0.078. aux16b val F1 0.0141 (step 1000) and 0.0149 (step 2000).
- Gate G1 failed, so Phase 3 and Phase 5 ablations of `docs/PLAN.md` have not started.

## 7. The next step (the plan)
Do this next. Opus writes the exact spec. Sonnet workers code and run.

1. Pointer-coordinate decoder (the smallest change that targets the diagnosis).
   - Every grid token already has a board-plane point (`Board2CAD.lift_grid`).
   - Make the decoder predict x, y as an attention-weighted average of those lifted points (pointer or copy over memory tokens), plus a small learned residual. Do not regress x, y from scratch.
   - Keep the existing L1 loss and the aux cell loss.
   - Train at res 896 (B1 shows resolution matters). Check GPU memory first, because the model is larger than B1.
   - GATE: teacher-forced xy L1 must fall below 0.10 (from 0.140) within 1000 steps. Measure with `diagnose_stages.py` stage D1. If not, stop and report.
2. If the gate passes: train longer with more layouts (item 4 of `docs/NEXT_SESSION.md`), then resume `docs/PLAN.md`: Phase 3 main run, Gate G2 (K=4 F1 at least 0.6 x B1), Phase 5 ablations with 3 seeds.
3. If the pointer fix fails: detection-conditioned hybrid decoder (feed lifted per-view detections as memory tokens), then DETR-style set prediction. Details in `docs/NEXT_SESSION.md`.
4. Cheap B1 fixes (optional, help the baseline): NMS in the merge step (722 false positives); a better r0603/c0603 split.

Overfitting controls for every run (from `docs/NEXT_SESSION.md`): select checkpoints on val F1 only; log a train-subset score (64 fixed train boards, salt 12345) next to val F1; use 10k to 50k train layouts with a seed range that does not overlap the val/test lists; report mean and std over 3 seeds; keep randomisation and pose noise on.

## 8. Windows versus Mac (important)
- The RTX 5080 is on the Windows PC only. All GPU training and the diagnostic script need it (or at least the checkpoints).
- Checkpoints live in `runs/` on the Windows PC. `runs/` is git-ignored, so they are NOT on the Mac. List: `b1`, `b1_norand`, `b1_rot`, `b1_smoke`, `b1_res672`, `b1_res896` (each `detector.pt`, 5.9 MB); `base` (`stage1.pt`, `stage2.pt`, 174.5 MB, pool cls); `p4_none`, `p4_geo`, `p4_bins`, `p4_both`; `p5_aux16`, `p5_aux16b`, `p5_auxfeat16`, `p5_aux32`; `sweep_g4`, `sweep_g8`, `sweep_g16` (each `stage1.pt` about 175 MB).
- On the Mac you can: read docs, write specs, edit code, run the CPU tests, and push. You cannot reproduce the numbers above without the checkpoints and a GPU.
- Mac python: `.venv/bin/python`. Windows python: `.venv\Scripts\python.exe` (`python` is NOT on PATH there). Windows torch must be the cu128 build.
- Run tests: `.venv/bin/python -m pytest -q` (Mac) or `.venv\Scripts\python -m pytest -q` (Windows). Expect 42 passed, 1 deselected. Add `-m slow` for the long test.
- Set `PYTHONPATH=src` for scripts.
- Windows shell: heredocs with quotes failed in the Bash tool. Write files with the Write tool. Foreground `sleep` is blocked. Use background runs.
- LF to CRLF git warnings on Windows are harmless.
- Before you edit on the Mac: `git pull` first. Keep both machines in sync. On a merge conflict, keep the best and most complete results from both.
- Windows GPU rule: start the next run only if GPU util is below 70% and more than 6 GB is free. Never change batch size or steps for speed.

## 9. Open items and known problems
1. Docs text is wrong about the coord error ("0.078 about 6 to 8 mm"). True xy error is about 19 mm. Fix in `CLAUDE.md`, `docs/NEXT_SESSION.md`, `docs/STATUS.md`, `docs/report/main.tex`.
2. `docs/STATUS.md` tables and the `CLAUDE.md` "State in one paragraph" do not yet include the diagnose results or the resolution sweep. Update them.
3. Report (`docs/report/`): add the diagnosis and the resolution result; compile on Overleaf; main text at most 5 pages; submit the PDF on Gradescope (group submission). The user did not tell me the due date. Ask.
4. Real boards: KiCad to parts-program converter, ArUco capture, phone FOV matching. A plan was never written. The proposal date was 2026-11-18 (passed). Ask the user what the status is.
5. Ownership in the proposal: Adinay = synthetic data, CadQuery/STEP builder, calibration, integration. Tejessrihari = model, training, detector baseline, experiment harness.
6. Agent worktree isolation failed on Windows: "Refusing to use ...\.claude\worktrees\agent-...: git resolves its working tree ... (a core.worktree redirect ...)". Fix: remove stale `.claude/worktrees/` entries or the `core.worktree` setting, or run workers without worktrees. When two workers write in one repo, give them disjoint write scopes.
7. Learning tools (not started by the user): `learn/00_one_board_end_to_end.ipynb`, then `/breakout` on `Board2CAD.lift_grid`, `match_parts`, `image_angle`/`board_rot_from_image`, the decoder forward; then `/check`. Install once: `uv pip install --python .venv\Scripts\python.exe ipykernel nbclient nbformat` (Windows) or the Mac equivalent. `docs/EXPLAINER.md` is the plain-words explainer the user read.
8. Single seed everywhere. Report mean and std over 3 seeds before you claim any result.
9. Blind spots: (a) Board2CAD must now beat 0.723, not 0.578, to support H1. (b) A pointer decoder at 896 px costs more memory and time. Check before a long run. (c) The "hidden part" rule is a pixel threshold, so it moves with resolution.

## 10. Code map and invariants (short; full list in `CLAUDE.md`)
- `src/board2cad`: `schema, packages, grammar, program, builder` (representation); `synth/generate`, `synth/render` (own GPU ray/box renderer, no Blender), `synth/dataset.make_batch` (on-the-fly batches, images never stored); `model/{backbone, fusion, decoder, board2cad}`; `train.py`; `eval/{match, evaluate}`; `baselines/b1_detect_place.py`; `cli.py`; `scripts/run_b1.py`; new `scripts/diagnose_stages.py`.
- Do not silently change: targets sorted by (y, x); coordinates normalised (x, y relative to board, w and h divided by 32, board W and L divided by 120); decoder hidden state j predicts token j+1 and the numbers and rotation of token j; split seeds from `split_seeds(n_train, n_val, n_test, base_seed)` with seed 0; `evaluate(..., salt=12345)` for held-out cameras; report synthetic and real results separately; no fabricated numbers.
- Eval facts: `evaluate(model, seeds, data_cfg, K, device, batch_size=8, check_cadquery=False, salt=12345)` returns precision, recall, f1, center_err_mm, rot_err_deg, rot_err_sym_deg, size_err_mm, exec_rate, hidden_recall. `TOL_MM = 2.0` is hard-coded in `eval/match.py`. `match_parts(pred, gt, tol)` accepts a tolerance, but `evaluate` never passes it. There are no per-package metrics in `evaluate`; `diagnose_stages.py` adds them.
- B1: frozen DINOv2 ViT-S/14 patch features (d = 384) into a `GridDetector` (Conv 384 to 256, GELU, Conv 256 to 256, GELU, 1x1 to 1 + NPKG + 4 + 2): objectness, package, rotation (cos 2t, sin 2t, cos t, sin t), sub-cell offset. It uses the nominal package size. Detections are lifted to the board plane and merged.
- Aux head: `model/board2cad.py` `_aux_loss` (about lines 112 to 142). A cell is one cell of the G x G pooled grid. Cell size is 448/G px (28 px, about 8.8 mm, for G = 16). Prediction = logit above 0, pos_weight 10. Per cell, not Hungarian.
- Model switches (default OFF): `pool: grid`, `geo_pos`, `coord_bins`, `aux_cells`, `aux_src`. `eval --out`. `run_b1.py --eval-config`.

## 11. The exact first steps for the Mac session
1. Run `git pull`. Run the tests. Expect 42 passed.
2. Read the files listed at the top of this file.
3. Ask the user two things: "What % of weekly is used?" and "What is the status of the real-board work and the report due date?"
4. Give a SWITCH CARD. Suggested: Opus, medium effort, to write the pointer-decoder spec; Sonnet, medium effort, for the code. MCP servers off. Cost: medium.
5. Write the spec for the pointer-coordinate decoder (section 7, item 1). Put the spec in `docs/PLAN.md` or a new `docs/POINTER_SPEC.md`. Hand the GPU run to the Windows machine through a "RUN ON WINDOWS" block.
6. After each result: update `docs/STATUS.md`, `CLAUDE.md` (state paragraph), commit with a plain message, push to `main`.

# CLAUDE.md - project memory and handoff

**Newest handoff (2026-11-24): read `START_HERE.md` first. It has the stage diagnosis and the B1 resolution results. It also corrects the old "coord L1 0.078 = 6-8 mm" note: the real xy error is about 19 mm.**

Read this first, then `docs/STATUS.md` (results, issues, next steps), `docs/HANDOFF.md` (experiments to run), `docs/DESIGN.md` (architecture diagram, grammar, deviations).

## Project
Board2CAD (team: Adinay Khatri, Tejessrihari Prabakaran; Georgia Tech deep learning course). Input: K in 1..8 RGB views (448x448) of a PCB with camera poses.
Output: a parts program `board(W,L)` + `part(pkg, x, y, rot, w, h)` lines, executed in CadQuery -> editable source + STEP.
Research question: does predicting the whole board jointly (autoregressive program decoder with multi-view context) beat a detect-then-place pipeline (baseline B1)?
Proposal schedule: generator+builder Oct 21; B1 + first end-to-end model Nov 4; real-board eval Nov 18; ablations/report Dec 4.
Ownership in the proposal: Adinay = synthetic data, CadQuery/STEP builder, calibration, integration. Tejessrihari = model, training, detector baseline, experiment harness.
Hypotheses: H1 joint beats B1; H2 F1 rises with views 1->4->8; H3 appearance randomisation shrinks the synthetic-to-real drop; H4 render refinement lowers geometric error without changing recognition (stretch, nvdiffrast).
Match rule: Hungarian on (package type, centre); correct only if type agrees and centre within 2 mm.

## State in one paragraph (2026-11-06)
Everything through the first end-to-end model is built and tested. B1 is measured with image-space rotation (test F1 0.465/0.578/0.570 for K=1/4/8). The proposal's model (one pooled DINOv2 CLS token per view)
trains but does NOT localise parts (test F1 ~0.01). Diagnostics (grid pooling, geo embedding, binned coords, aux per-cell loss before and after fusion) all stay at val F1 < 0.05 with coord L1 ~0.078, while aux per-cell detection F1 reaches ~0.56, so the bottleneck is the autoregressive decoder not reading location from memory. H1 is not supported yet. H3 synthetic half: B1 trained with randomisation beats no-randomisation at every K. Next: decoder conditioned on detections, or set prediction. No real-board work has started. Milestone report draft is in `docs/report/` (main.tex + Overleaf zip). See STATUS.md.

## Where we left off / what is running
- **Start here next session: `docs/NEXT_SESSION.md`** (context, diagnosis, goal: beat B1 without overfitting, improvement plan).
- Nothing is running. Phases 1, 2, 4, 5a, 5b are done (results in `docs/results/`: sweep, b1_rot, phase4, phase5a, phase5b). Gate G1: all G < 0.05, so Phase 3 and 5 not started. Checkpoints are not in git (runs/ ignored).
- **Next work: follow `docs/PLAN.md`** (phased plan for executors; supersedes HANDOFF.md tasks A-D); the next model change is the decoder fix above. Plain-words explainer: `docs/EXPLAINER.md`.
- Workflow: Mac edits/tests/pushes; Windows (RTX 5080) runs GPU commands from each phase's "RUN ON WINDOWS" block and pushes results to `docs/results/`.
- Learning tools (2026-11-06): `learn/` (walkthrough notebook, `trace.show`, `run_nb.py`, explorer) and project skills `/breakout` + `/check` in `.claude/skills/`. Mac: `.venv/bin/python`; Windows: `.venv\Scripts\python.exe` (install the notebook packages per README "Learning the code" first). Nothing in `src/` depends on `learn/`.
- When you finish something: update STATUS.md tables, tick HANDOFF tasks, update this section, commit, push.

## Environment gotchas
- Windows: `python` is NOT on PATH. Use `uv` (venv at `.venv`) and call `.venv\Scripts\python.exe`. Torch must be the cu128 build for the RTX 5080 (Blackwell).
- Shell heredocs with quotes failed in the Bash tool; write files with the editor/Write tool instead.
- Bash tool blocks long `sleep`; use background runs + Monitor.
- DINOv2 loads via `torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')` (xFormers warnings are harmless). Real ViT-S/14 = 22.06M params.
- CadQuery 2.8 installs with pip and works (STEP export verified).
- LF->CRLF git warnings on Windows are harmless.

## Code map (src/board2cad)
`schema, packages, grammar, program, builder` = representation. `synth/generate` (seed -> Board), `synth/render` (cameras + GPU ray/box renderer + Appearance randomisation),
`synth/dataset.make_batch` (on-the-fly batches; images never stored). `model/{backbone (DINOv2+LoRA), fusion, decoder, board2cad (loss, generate, count_params)}`.
`train.py` (stage1 frozen, stage2 LoRA), `eval/{match,evaluate}`, `baselines/b1_detect_place.py`, `cli.py`, `scripts/run_b1.py`.
Commands are in README.md.

## Decisions and invariants (do not silently change)
- Own GPU renderer instead of Blender (Blender not installed). Documented in DESIGN.md.
- Targets sorted by (y,x). Coordinates normalised: x,y relative to board, w,h /32, board W,L /120.
- Decoder hidden state j predicts token j+1 and the numbers/rotation of token j; previous token's numbers are fed back (shifted by one).
- Splits come from `split_seeds(n_train, n_val, n_test, base_seed)`; seed 0 used for all reported numbers.
- `evaluate(..., salt=12345)` default gives fixed held-out cameras; use `salt=0` only for memorisation tests (matches training salt).
- Report synthetic and real results separately; no fabricated numbers; unfinished items stay listed as next steps.
- Misuse note from the proposal: only public-release boards; output is geometry only, not a full design.

## Working preferences (from the user)
- Wants clear, detailed explanations of what libraries do and how the pieces fit, but also fast progress.
- Commit messages: plain, no AI attribution lines. Merge conflicts between machines: resolve keeping the best/most complete results from both.
- Push to https://github.com/tprabakaran2050/Circuit-to-Model.git (branch main).

## Tests (what each proves)
`test_program_and_grammar` round trip 1000 boards, constrained decoding always parses, STEP export bbox. `test_generator_and_render` constraints, no split leakage, camera calibration vs id map, occlusion exists, randomisation changes pixels.
`test_metrics` Hungarian rules (2 mm, type, circular rotation). `test_model` param budget vs proposal, stage freezing, grads, K=1/4/8, generate. `test_b1_oracle` lift/merge geometry exact. `test_overfit` pipeline can memorise (fast + slow variants).
Run: `.venv\Scripts\python -m pytest -q` (add `-m slow` for the long one).

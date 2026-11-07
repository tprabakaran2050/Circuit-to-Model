# Board2CAD: explainer + execution plan (synthetic phase)

Written 2026-11-05 by Opus, after reading every file in `src/`, `tests/`, `configs/`, `scripts/`, `CLAUDE.md`, `docs/*.md` and the proposal PDF.

How to use this file:
- **Part 1 is for you (Tejes).** It explains the project in plain words.
- **Part 2** says where we want to be when this plan is done.
- **Part 3** is the rulebook every executor must follow.
- **Part 4** has the phases. Each phase names its executor (Sonnet low, Sonnet medium, or Opus), its machine (Mac or Windows), its exact steps, a "done when" line and a "stop if" line.
- Give an executor ONE phase at a time. Tell it: "Read `docs/PLAN.md` Part 3 and Phase N only, then do Phase N." (Phase 0 copies this file to `docs/PLAN.md`.)

---------------------------------------------------------------------------------------------------

# PART 1 — What this project is and how it works (plain words)

## 1.1 The goal in one breath
You take a few photos (1 to 8) of a circuit board from different angles. You also know where the camera was for each photo. The computer should write a short text "recipe" for the board:
```
board(80.00, 60.00)                         <- board is 80 mm wide, 60 mm long
part(soic8, 12.30, 20.10, 90, 5.00, 4.00)   <- a chip of type soic8, centre at x=12.3 mm, y=20.1 mm, turned 90 degrees, 5 x 4 mm
part(r0603, 30.00, 8.50, 0, 1.60, 0.80)     <- a tiny resistor
```
A free CAD library called **CadQuery** reads that recipe and builds a 3D model. The model can be saved as a **STEP** file, the standard format every CAD program opens. The recipe is short, readable and editable, which a 3D scan (a "mesh" of triangles) is not.

**The research question:** is it better to write the whole recipe in one go, so the model can use patterns like "resistors come in rows"? Or is the old way better: find each part on its own, then place it ("detect-then-place", called **B1**)?

## 1.2 Why fake (synthetic) boards
Real boards with exact labels are rare and slow to make. So the code invents boards. Every fake board comes from one whole number, its **seed**. The same seed always gives the same board, so we never store images. We re-draw them in about 25 ms whenever we need them. This gives unlimited, perfectly labelled training data for free.

**Train, validation and test splits** are sets of seeds that never overlap, made by `split_seeds`. This proves the model is tested on boards it never saw. "Validation" is checked during training; "test" is used only for final numbers.

## 1.3 The pieces, file by file, in the order data flows

**A. The parts catalogue — `src/board2cad/packages.py`**
A table of 12 package types (chip shapes) plus a "box" fallback. Each type has:
- a normal width, height and body height in mm,
- a colour,
- a top marking: pin-1 dot on chips, metal end caps on resistors and capacitors, or none,
- a sampling weight, so tiny resistors are common and USB plugs are rare.

**B. The data types — `src/board2cad/schema.py`**
- `Part` = (package, x, y, rot, w, h). `rot` is 0, 1, 2 or 3, meaning 0, 90, 180 or 270 degrees counter-clockwise.
- `Board` = width, length and a list of parts.
- The board's corner is (0, 0). x goes right, y goes up, and the top of the board is at height 0. Numbers are rounded to 0.01 mm so the text recipe converts back exactly.
- `canonical()` sorts parts by y, then x. That gives every board ONE correct order, which matters because the model writes parts one after another.

**C. Fake board maker — `src/board2cad/synth/generate.py`**
- Picks a board size from 40 to 120 mm and a target of 5 to 40 parts.
- Drops parts at random spots and keeps each one only if it fits: it must stay away from the edge and from other parts.
- 35% of the time it places a **row** of 2 to 6 identical parts, because real boards have rows of resistors. Rows are "layout context" the joint model is supposed to exploit.

**D. Fake camera — `src/board2cad/synth/render.py`**
- `make_cameras`: puts 8 cameras on a ring around the board, at random heights (45–85 degrees above the board) and random spin. This is like walking around a board with a phone.
- `render_views`: for every pixel it shoots a straight line (a "ray") from the camera. It finds the first box the ray hits (the board is a flat box; each part is a box) and colours the pixel with simple lighting. This is exact, so a tall part really hides a small one behind it ("occlusion").
- `Appearance`: **domain randomisation**. It randomly changes light direction and strength, shiny glare, blur, board colour (green, blue, red, black and so on), background and camera noise. The idea: if the model sees thousands of different "looks", a real photo is just one more look. This is hypothesis H3.
- It also returns a "hit map" saying which part each pixel shows. Tests use this to check the camera maths.
- Small random errors are added to the camera positions during training (1 degree, 2 mm). Real calibration is never perfect.

**E. Turning a board into model targets — `src/board2cad/grammar.py`**
The model works with a vocabulary of 17 symbols: PAD, BOS (start), EOS (end), BOARD, and one per package. A board becomes:
`BOS BOARD pkg1 pkg2 ... pkgN EOS`
Next to each symbol sit 4 numbers:
- at BOARD: width/120 and length/120,
- at each part: x/width, y/length, w/32 and h/32. Every number is scaled to roughly 0..1 because networks learn small numbers more easily.
- Each part also has a rotation class.

`allowed_next` is a rulebook. After BOS only BOARD is allowed, after BOARD only a package, after a package another package or EOS, and at most 40 parts. During writing, forbidden symbols are blocked, so **the output can never be broken text**. That is why the "executable rate" is always 1.0.

**F. Recipe text and 3D — `program.py`, `builder.py`**
- `board_to_dsl` writes the `board(...)` / `part(...)` text and `dsl_to_board` reads it back.
- `board_to_cadquery_source` writes real CadQuery Python code: one box per part, rotated and moved into place.
- `builder.py` runs that code, checks the solid is valid, and saves a STEP file.

**G. The model — `src/board2cad/model/`**
Think of it as three workers in a row.

1. **The eyes: `backbone.py`.** DINOv2 ViT-S/14 is a 22-million-weight image network that Meta already trained on huge photo collections. It cuts a 448×448 photo into a 32×32 grid of 14-pixel squares ("patches"). For each square it outputs 384 numbers describing what is there. It also outputs one extra summary vector for the whole photo, the **CLS token**.
   - At first the eyes are **frozen**: their weights don't change.
   - Later, **LoRA** adds tiny extra weight matrices (rank 8) inside each attention layer. Only those train (0.15M weights instead of 22M), so the eyes adapt a little without forgetting what they know.

2. **The meeting room: `fusion.py`.** Each photo contributes its tokens. To each token we add:
   - the camera pose (where the camera was, 12 numbers, turned into 384 by a small layer),
   - a "this is photo number k" tag.

   A 4-layer **transformer encoder** lets all tokens from all photos look at each other and share information. That is what "multi-view fusion" means. The output is called the **memory**.

3. **The writer: `decoder.py`.** A 6-layer **transformer decoder** writes the recipe one symbol at a time ("autoregressive"). At each step it:
   - looks at what it has written so far (it can't peek ahead; a "causal mask" blocks that),
   - looks at the memory (**cross-attention**: "which parts of which photos matter for this next part?"),
   - outputs three things: the next symbol, 4 numbers (x, y, w, h) for the current part, and a rotation class.

   It is also told the numbers of the previous part, so it knows where it already put things.

`board2cad.py` glues the three workers together. It contains:
- **the loss** (the score training tries to push down): `token mistakes + 0.5 × number mistakes + 0.25 × rotation mistakes`.
  - Token and rotation mistakes are measured by **cross-entropy**, which is "how surprised was the model by the right answer".
  - Number mistakes are measured by **L1**, the plain distance.
- **`generate`**: writes a recipe for new photos. It picks the most likely allowed symbol each step and stops at EOS.
- **`count_params`**: checks the size matches the proposal. It does: 21.54M trainable versus 21.55M planned.

**H. Training — `train.py`**
- **Teacher forcing:** during training the writer is shown the TRUE previous symbols, not its own guesses, so it learns fast. At test time it must use its own guesses ("free-running"), which is harder.
- **Stage 1:** the eyes are frozen; only the meeting room and the writer learn. 3000 steps.
- **Stage 2:** LoRA is switched on, with a smaller learning rate. 600 steps.
- Each step makes a fresh batch: 8 random training seeds, a random number of photos K (1, 2, 4 or 8), and random cameras and looks.
- Optimiser details:
  - AdamW, a standard optimiser.
  - Warm-up then cosine decay of the step size.
  - Gradient clipping, which stops huge jumps.
  - bf16 mixed precision, which is faster on the GPU.
- Every `eval_every` steps it scores the validation boards and writes a log line to `runs/<name>/log.jsonl`.

**I. Scoring — `eval/match.py`, `eval/evaluate.py`**
- **Hungarian matching:** pairs each predicted part with at most one true part so the total distance is smallest (scipy does this).
- A pair counts as **correct** only if the package type matches AND the centres are within 2 mm. This is the proposal's rule.
- **Precision** = correct ÷ predicted ("how much of what I said is right").
- **Recall** = correct ÷ true parts ("how much of the board I found").
- **F1** = the balance of the two. 1.0 is perfect; 0 is useless.
- Also reported: centre error (mm), rotation error (degrees, wrapping around), size error, executable rate, and "hidden-part recall" (did we find parts that no photo could see).
- Test cameras are fixed (`salt=12345`) so every model is scored on identical photos.

**J. The baseline B1 — `baselines/b1_detect_place.py`, `scripts/run_b1.py`**
1. A small conv network looks at the frozen DINOv2 patch grid. For each 14-pixel square it says: "is a part centre here? which type? which rotation? where exactly inside the square?"
2. Each found part is projected from the photo onto the board surface using the known camera (`lift_to_plane`).
3. Finds from different photos are merged if they are the same type within 2 mm.
4. Each part gets the catalogue's standard size.

**K. Tests — `tests/`** (each one proves something the project relies on)
- Text round-trip on 1000 boards.
- Decoding always parses.
- STEP export works.
- Generator rules hold, with no overlap between splits.
- Camera maths lands on the right part.
- Occlusion really happens.
- Randomisation really changes pixels.
- Scoring rules are right.
- Model size matches the proposal.
- Freezing works.
- The model runs with 1, 4 and 8 photos.
- B1's placement maths is exact with perfect detections.
- The whole pipeline can memorise 16 boards (F1 0.74), which proves the plumbing has no bug.

## 1.4 Where things stand (honestly)

| Proposal item | State |
|---|---|
| Generator + builder (Oct 21) | Done, tested |
| B1 + first end-to-end model (Nov 4) | Built. B1 F1 ≈ 0.47 / 0.59 / 0.58 at 1 / 4 / 8 photos. **The model's F1 ≈ 0.01** |
| Real boards (Nov 18) | Not started (you chose: synthetic first) |
| Ablations + report (Dec 4) | Not started |

## 1.5 Why the model fails right now (the key idea)
The proposal gives the meeting room ONE token per photo: the CLS summary. That summary is good at "what kind of things are in this photo", but it throws away **where** they are.

Some numbers. In these renders the board covers roughly 3 pixels per mm. The 2 mm pass mark is about 6 pixels, and a tiny resistor is about 5×2 pixels. No amount of training can recover a 6-pixel position from one 384-number summary of a whole photo. So the model learned the only thing it could: which part types are common. That's why it gets about 50% of symbols right but almost no part placed within 2 mm.

The fix keeps more of the patch grid. The code already supports this with `pool: grid`: the CLS token plus the patch grid averaged down to G×G cells.

| Grid G | Cell size | Tokens per photo | Tokens at 8 photos |
|---|---|---|---|
| 4 | ≈ 112 px ≈ 39 mm | 17 | 136 |
| 8 | ≈ 56 px ≈ 19 mm | 65 | 520 |
| 16 | ≈ 28 px ≈ 10 mm | 257 | 2056 |

A cell does not need to be 2 mm wide: the 384 numbers inside each cell can still describe where things sit inside it. But a 39 mm cell is probably too coarse. That's why the plan tries 4, 8 and 16 side by side, briefly, before one long run.

## 1.6 Two problems I found that the docs do not mention

1. **B1's rotation is at chance (~90°) because of the setup, not because rotation is hard.** The cameras spin randomly around the board. B1's detector sees a single 14-pixel square of one photo and is asked for the rotation *relative to the board*. But the same part looks turned differently in every photo depending on where the camera stands, and the detector is not told the camera. It literally cannot know the answer.
   - The "perfect detector" test hid this, because it copies the true board rotation straight in.
   - The fix: ask the detector for the angle *in the photo* (what it can see), then turn that into a board angle with the known camera, the same way centres are already projected.
   - A second point: a resistor looks the same turned 0° or 180°, so no method can tell those apart. We add a fair "symmetry-aware" rotation error next to the original one.
   - Until this is fixed, comparing against B1 is not fair to B1 on rotation.

2. **The training seed and the test-split seed are the same number.** `train.py` uses `cfg.seed` both to start the random weights and to choose which boards are train, val and test. The proposal asks for 3 random seeds per result. Changing the seed would quietly change the test boards too, so the 3 runs would not be comparable. The fix is a separate `split_seed` that stays 0.

## 1.7 How the plan below gets you to "three weeks in"
1. Find the pooling that lets the model place parts: a short sweep, then one long run.
2. Make B1 fair (rotation fix).
3. Compare them properly at 1, 4 and 8 photos. That answers H1 (joint beats detect-then-place?) and H2 (more photos help?) on synthetic data.
4. Run the proposal's ablations on synthetic data:
   - randomisation on vs off (H3, synthetic part),
   - camera pose on vs off,
   - frozen vs LoRA,
   - 3 seeds.
5. If the model still loses to B1 after step 1, Opus designs the next model change before ablations are spent on it.

Real boards come after this, in a separate plan, as you asked.

---------------------------------------------------------------------------------------------------

# PART 2 — Target state when this plan is finished
- [ ] The Board2CAD model places parts. Test F1 is reported at K = 1, 4, 8 for the chosen pooling, stage 1 and stage 2.
- [ ] B1 rotation is fixed. B1 is re-measured with the original and the symmetry-aware rotation error.
- [ ] `docs/results/` holds a json + md per experiment. `docs/STATUS.md` has one main table: Board2CAD vs B1 at K = 1, 4, 8.
- [ ] Ablations done (synthetic): randomisation on/off, pose on/off, frozen vs LoRA, 3 seeds for the main model.
- [ ] `docs/EXPLAINER.md` (Part 1) and `docs/PLAN.md` (this file) are in git. CLAUDE.md "State" and "Where we left off" are current.
- Not in scope: real boards, nvdiffrast refinement, Blender, the report text.

---------------------------------------------------------------------------------------------------

# PART 3 — Rules for every executor (read before any phase)

1. **Do only the phase you were given.** If a step is unclear or fails, stop and report. Do not improvise model or metric changes.
2. **Two machines.**
   - **Mac:** where you (the executor) edit code, run CPU tests, commit and push. It has no CUDA.
   - **Windows PC (RTX 5080):** where Tejes runs the GPU commands you hand over.
   - When a phase needs the GPU, finish your Mac steps, commit and push. Then print the "RUN ON WINDOWS" block from the phase for Tejes, copied exactly, and stop.
   - Tejes runs it, commits the small result files under `docs/results/`, pushes, and starts the next phase.
3. **Windows commands** (PowerShell):
   - `python` is NOT on PATH. Always use `.venv\Scripts\python.exe`.
   - Run `git pull` first.
   - Never use `>` to save json in PowerShell (it writes UTF-16). Use the `--out` flag added in Phase 1.
4. **Never invent numbers.** Copy metrics verbatim from json files. If something didn't run, write "not run".
5. **Do not change** unless the phase says so:
   - the grammar,
   - the 2 mm + type match rule,
   - `split_seeds` arguments (`n_train 2000, n_val 64, n_test 128`, split seed 0),
   - eval `salt=12345`,
   - loss weights,
   - `configs/base.yaml`.
6. **Never commit** `runs/`, `*.pt`, `*.log`, `data/` (they are gitignored). Small result json/md go in `docs/results/`.
7. **Commits:**
   - plain messages, **no AI attribution / Co-Authored-By lines** (CLAUDE.md rule, which overrides any default),
   - branch `main`, push to origin.
   - Commit only files you changed in this phase.
8. **Tests:**
   - On the Mac run `.venv/bin/python -m pytest -q` before every commit that touches `src/` or `tests/`. All must pass. GPU-only tests are skipped on the Mac; that is expected.
   - On Windows use `.venv\Scripts\python.exe -m pytest -q`.
9. **Keep changes small.** Reuse existing functions. No new dependencies. No refactors that were not asked for.
10. **End every phase** with a short report:
    - what changed (files),
    - test result,
    - what Tejes must run (if anything),
    - anything surprising.

---------------------------------------------------------------------------------------------------

# PART 4 — Phases

## Phase 0 — Mac setup and docs  ·  Sonnet low  ·  Mac
Goal: a working CPU environment on the Mac, and this plan and explainer saved in the repo.

Steps:
1. Run: `uv venv --python 3.11 .venv`
2. Install CPU torch and the other packages: `uv pip install --python .venv/bin/python torch numpy scipy pillow pyyaml pytest`. No cu128 index on the Mac. Do NOT install cadquery unless it installs cleanly with this command; the STEP test skips without it. Try `uv pip install --python .venv/bin/python cadquery`; if it errors, skip it and note that.
3. Run: `uv pip install --python .venv/bin/python -e . --no-deps`
4. Run `.venv/bin/python -m pytest -q`. The first run downloads DINOv2 code and weights via torch.hub (internet needed). Record the pass/skip counts.
5. Copy this plan file to `docs/PLAN.md`, and Part 1 alone to `docs/EXPLAINER.md`.
6. Commit "Add explainer and execution plan" and push.

Done when: tests pass (skips are fine), and both docs are pushed.
Stop if: more than the GPU-only tests fail. Report the failing test names and errors.

## Phase 1 — Grid-pooling test, eval `--out`, and a short sweep  ·  Sonnet low  ·  Mac, then Windows
Goal: find out which grid size lets the model place parts, cheaply (about 1000 steps each).

Mac steps:

1. Add this test at the end of `tests/test_model.py`. It reuses `_model`, `DEV`, `make_batch` and `DataConfig`, which are already imported:
   ```python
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
   ```
   res=224 gives a 16×16 patch grid, so G=16 is valid.

2. In `src/board2cad/cli.py`, give `eval` an optional `--out` path that writes the same json it prints:
   - In `main()`, add `e.add_argument("--out")`.
   - At the end of `cmd_eval`, after the print, add `if a.out: Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(res, indent=1))` (two lines, normal style).

3. Create three configs. Each is an exact copy of `configs/base.yaml` with three changes:
   - `train.name` set to `sweep_g4`, `sweep_g8` and `sweep_g16`,
   - `steps_stage1: 1000`, `steps_stage2: 0`, `eval_every: 500`,
   - a block:
     ```yaml
     model:
       pool: grid
       pool_grid: 4      # 8, 16 in the other two files
     ```

   Files: `configs/sweep_g4.yaml`, `configs/sweep_g8.yaml`, `configs/sweep_g16.yaml`. Put a first-line comment in each: `# Phase 1 sweep: short stage-1 run, grid G`.

4. Run the tests, commit "Add grid pooling test, eval --out, pooling sweep configs" and push.

RUN ON WINDOWS (print this block for Tejes):
```
git pull
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m board2cad.cli train --config configs\sweep_g4.yaml
.venv\Scripts\python.exe -m board2cad.cli train --config configs\sweep_g8.yaml
.venv\Scripts\python.exe -m board2cad.cli train --config configs\sweep_g16.yaml
mkdir docs\results\sweep -Force
copy runs\sweep_g4\log.jsonl docs\results\sweep\g4_log.jsonl
copy runs\sweep_g8\log.jsonl docs\results\sweep\g8_log.jsonl
copy runs\sweep_g16\log.jsonl docs\results\sweep\g16_log.jsonl
git add docs\results\sweep
git commit -m "Pooling sweep logs"
git push
```
If sweep_g16 runs out of GPU memory: edit `configs\sweep_g16.yaml` to `batch_size: 4` and add `grad_accum: 2` under `train:`, then re-run. Mention this in the commit message.

If `runs\base\log.jsonl` exists (the old one-token run), also copy it to `docs\results\sweep\cls_base_log.jsonl`.

5. (Mac, after Tejes pushes) Write `docs/results/sweep/README.md`:
   - a table of grid G against val F1, centre err, exec at step 500 and step 1000,
   - the last-logged tok_acc, coord and rot_acc for each.

   Read the values from the `"val"` lines and last step lines of each `*_log.jsonl`. Add the cls reference (F1 0.011 @1000 from STATUS.md, or from cls_base_log.jsonl if present). Commit and push.

Done when: the sweep table is in git.
Stop if: any run crashes (not OOM). Report the traceback.

## Gate G1 — choose pooling  ·  Opus  ·  Mac
Read `docs/results/sweep/README.md`. Rule:
- Pick the G with the best val F1 at step 1000. If two are within 0.02, take the smaller G (cheaper).
- If every G has val F1 < 0.05, do NOT start Phase 3. Opus designs a model change instead: see the "Phase 4 menu".

Result (2026-11-06): all G < 0.05 -> Phase 4 run (docs/results/phase4, phase5a, phase5b); Phase 3 and 5 not started.

Write the decision and its reason at the top of the sweep README, then commit.

## Phase 2 — Make B1 fair: rotation in image space + symmetry-aware rotation error  ·  Sonnet medium  ·  Mac (code), Windows (re-run)
Can run before or after Phase 1's GPU runs; it touches different files.

Why (see Part 1.6): the detector must predict what it can see, the part's angle *in the photo*. The known camera then converts that to a board angle.

**Exact spec. Implement exactly this.**

1. **Metric** (`src/board2cad/eval/match.py`):
   - Add `rot_symmetry(pkg) -> int`, returning how many of the 4 rotation classes look identical:
     - `PACKAGES[pkg].texture == 1` (pin-1 dot) → 1,
     - else if `abs(PACKAGES[pkg].w - PACKAGES[pkg].h) < 0.05` (square, no pin-1, e.g. electrolytic) → 4,
     - else → 2.
   - Add `sym_rot_error(a, b, sym)` = min over `k in range(sym)` of `circular_rot_error(a, (b + k * 4 // sym) % 4)`. sym=2 means 0 ≡ 180; sym=4 means all equal → always 0.
   - In `Scores`: add a list `rot_err_sym`, append `sym_rot_error(p.rot, g.rot, rot_symmetry(g.pkg))` next to the existing `rot_err` append, and add `"rot_err_sym_deg"` to `summary()`. **Keep `rot_err_deg` unchanged.**
   - Test in `tests/test_metrics.py`:
     - for `r0603`: rot 0 vs 2 → sym error 0; 0 vs 1 → 90,
     - for `soic8`: 0 vs 2 → 180,
     - for `electrolytic`: 0 vs 1 → 0.

2. **Detector angle targets** (`src/board2cad/baselines/b1_detect_place.py`):
   - Add a helper `image_angle(cams, k, x, y, z, rot) -> float`:
     - project the board points `(x, y, z)` and `(x + 3cos(rot·π/2), y + 3sin(rot·π/2), z)` with `cams.project` (use only view k),
     - return `atan2(dv, du)` in radians. This is the image direction of the part's local +x axis.
   - Add the inverse `board_rot_from_image(cams, k, u, v, angle, z) -> int`:
     - `lift_to_plane` the pixel `(u, v)` and `(u + 10cos(angle), v + 10sin(angle))` at height z,
     - `phi = atan2(y2 - y1, x2 - x1)`,
     - return `int(round(phi / (π/2))) % 4`.
   - Change `Detection.rot: int` to `Detection.angle: float` (image-space radians).
   - `detections_to_board` computes each detection's board rot with `board_rot_from_image(cams, k, d.u, d.v, d.angle, PACKAGES[d.pkg].z)`. Use that int where `d.rot` was used. The cluster vote (`bincount`) stays.
   - `oracle_detections` sets `angle=image_angle(cams, k, p.x, p.y, PACKAGES[p.pkg].z, p.rot)`.
   - **The detector's output channels stay 1 + NPKG + 4 + 2**, but the 4 rotation channels now mean `(cos2θ, sin2θ, cosθ, sinθ)`, where θ is the image angle.
   - `build_targets` returns a target tensor of **8 rows**: `obj, pkg, c2, s2, c1, s1, off_u, off_v` (it was 5). pkg is still initialised to -1. Update every index in `detector_loss` and `decode_grid` to match.
   - `detector_loss`: replace the rotation cross-entropy with
     - `0.5 * L1(tanh(pred[c2, s2]), target[c2, s2])` over all positives, plus
     - `0.5 * L1(tanh(pred[c1, s1]), target[c1, s1])` over positives whose package has texture == 1.

     (Axis-only for symmetric parts, full direction only where a pin-1 dot makes it visible.)
   - `decode_grid`:
     - `α = atan2(s2, c2) / 2` (the axis, defined up to 180°),
     - if the predicted package has texture == 1: `θ1 = atan2(s1, c1)`, and choose α or α + π, whichever is closer (circularly) to θ1,
     - else use α,
     - `Detection(..., angle=that)`.

3. **Tests:**
   - `tests/test_b1_oracle.py` must still pass unchanged. The oracle now goes board → image angle → board, and `rot_err_deg == 0` must still hold. This is the key check that the two helpers are exact inverses.
   - Add one test: for 20 random parts and 4 cameras, `board_rot_from_image(..., image_angle(...)) == rot`.
4. Update the comment in `scripts/run_b1.py` if needed. Its logic should need no change; it calls these functions.
5. Run the tests, commit "B1: predict rotation in image space; add symmetry-aware rotation error", push.

RUN ON WINDOWS:
```
git pull
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts\run_b1.py --config configs\base.yaml --steps 2500 --out runs\b1_rot
mkdir docs\results\b1_rot -Force
copy runs\b1_rot\results.json docs\results\b1_rot\results.json
git add docs\results\b1_rot
git commit -m "B1 re-run with image-space rotation"
git push
```

6. (Mac, after the push) Write `docs/results/b1_rot/README.md`: the old B1 table (from STATUS.md) next to the new one, including `rot_err_deg` and `rot_err_sym_deg`. Commit and push.

Done when: the new B1 numbers are in git. Expect `rot_err_sym_deg` well below 45. If it is still near chance, report it; do not tune.
Stop if: the oracle test fails after the change. That means the helpers are not inverses. Report it, don't patch the tests.

## Phase 3 — Separate split seed, pose switch, then the main run  ·  Sonnet low  ·  Mac, then Windows
Goal: the full-length run of the chosen pooling, with the plumbing needed for the Phase 5 ablations added first, so the main run is not repeated.

Mac steps:

1. **Split seed** (Part 1.6 #2):
   - In `TrainConfig` (`src/board2cad/train.py`) add `split_seed: int = 0` right after `seed`.
   - Use `base_seed=cfg.split_seed` in `train()`.
   - In `src/board2cad/cli.py` `cmd_eval`, use `base_seed=tc.split_seed`.
   - In `scripts/run_b1.py`, use `base_seed=tc.split_seed`.
   - Grep for any other `split_seeds(` call and do the same.

2. **Pose switch:**
   - In `ModelConfig` (`src/board2cad/model/board2cad.py`) add `use_pose: bool = True`.
   - In `Board2CAD.encode`, first line: `poses = poses if self.cfg.use_pose else torch.zeros_like(poses)`.

3. Test: add to `tests/test_model.py` a check that `_model(use_pose=False)` returns the same `encode` output for two different pose tensors with the same images. Call `m.eval()` first so dropout is off.

4. Create `configs/main.yaml`:
   - an exact copy of `configs/base.yaml` with `train.name: main`,
   - plus a `model:` block with `pool: grid` and `pool_grid: <G chosen at Gate G1>`,
   - plus the batch_size / grad_accum change if G1 needed it for memory.

5. Run the tests, commit "Add split_seed and use_pose; main config", push.

RUN ON WINDOWS:
```
git pull
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m board2cad.cli train --config configs\main.yaml
.venv\Scripts\python.exe -m board2cad.cli eval --config configs\main.yaml --checkpoint runs\main\stage1.pt --K 1 2 4 8 --out docs\results\main\stage1_test.json
.venv\Scripts\python.exe -m board2cad.cli eval --config configs\main.yaml --checkpoint runs\main\stage2.pt --K 1 2 4 8 --out docs\results\main\stage2_test.json
copy runs\main\log.jsonl docs\results\main\log.jsonl
git add docs\results\main
git commit -m "Main run results"
git push
```
Write down the training wall time from the log's `sec` field for the commit/README.

6. (Mac, after the push) Write `docs/results/main/README.md`:
   - stage 1 and stage 2 tables by K (precision, recall, F1, centre, rot, rot_sym, size, exec, sec/board),
   - next to B1 (the new Phase 2 numbers if done, otherwise the old ones, labelled clearly).

   Update the results section of `docs/STATUS.md`. Commit and push.

Done when: the main results are in git.
Stop if: training crashes. Report the traceback and the last log line.

## Gate G2 — does joint generation compete?  ·  Opus  ·  Mac
Read `docs/results/main/README.md` and `docs/results/b1_rot/README.md`. Decide:
- **Main K=4 test F1 ≥ 0.6 × B1 K=4 F1** → go to Phase 5. Ablations are meaningful.
- **Otherwise** → Opus picks from the Phase 4 menu, writes a concrete Phase 4 spec into `docs/PLAN.md` in the same style as Phase 2, then hands it to Sonnet medium.

Write the decision in `docs/STATUS.md`.

## Phase 4 menu (only if G1 or G2 says so; Opus writes the exact spec first)
Ordered by expected gain per effort:
1. **Finer grid:** `pool_grid: 32`, all patches (1025 tokens per view). Config only; limit to `k_choices: [1, 2, 4]` for memory.
2. **Coordinates as "which cell + offset":** predict x and y as a 32-way bin classification plus a residual, instead of plain regression. Plain regression from a transformer tends to collapse to the average position, which matches what we see (coord L1 ~0.08 ≈ 8% of the board ≈ 8 mm).
3. **Order stability:** sort by row buckets (y rounded to 2 mm) then x, so near-equal y does not swap order between runs (STATUS issue 2).
4. **Longer training / more boards:** `n_train` 10000 (proposal) with more steps. Must keep the val/test seeds the same: change only the train count in a way that preserves the val and test lists. **This needs care, because `split_seeds` depends on all three counts. Opus must design this explicitly.**

## Phase 5 — Synthetic ablations  ·  Sonnet low  ·  Mac (configs), Windows (runs)
Only after G2 says go. Every ablation config is a copy of `configs/main.yaml` with ONE change and a new `train.name`. All are evaluated on the same randomised test split with `--K 1 4 8 --out docs\results\ablations\<name>.json`.

| name | change | answers |
|---|---|---|
| `abl_norand` | `data:` add `randomize: {lighting: false, glare: false, blur: false, mask_color: false, background: false, noise: false}` | H3 (synthetic part): does randomisation matter? |
| `abl_nopose` | `model: use_pose: false` | does the camera pose input help? |
| `main_s1`, `main_s2` | `train: seed: 1` / `seed: 2` (split_seed stays 0) | seed variance for the main result |

Frozen vs LoRA needs no new run: it is `stage1_test.json` vs `stage2_test.json` from Phase 3.

**Important for `abl_norand`:** evaluate with `--config configs\main.yaml` (randomisation ON for the test photos) and `--checkpoint runs\abl_norand\stage2.pt`. Otherwise it would be tested on clean photos and the comparison would be meaningless. The model blocks are identical, so the checkpoint loads.

RUN ON WINDOWS: a block per config. Each is train, then eval with the right `--config` as above, then copy the json to `docs\results\ablations\`. Commit and push after each run so partial progress is saved.

(Mac, after the push) Write `docs/results/ablations/README.md`: one table per ablation vs main (mean ± std over seeds 0/1/2 for main). Update STATUS.md, tick items in Part 2, and update the CLAUDE.md "State" and "Where we left off" sections. Commit and push.

Done when: everything in Part 2 is ticked.

## After this plan
Opus writes the real-board plan:
- a KiCad → Board converter,
- ArUco marker capture,
- matching the phone's field of view to the training cameras' 50°,
- the board-corner origin,
- which boards to buy.

---------------------------------------------------------------------------------------------------

# Verification (end to end)
- On the Mac, `.venv/bin/python -m pytest -q` passes after every code phase. On Windows, the same plus `-m slow` once after Phase 3 (`test_overfit_tiny_decoded_programs_score`).
- Every number in STATUS.md has a json source under `docs/results/`.
- The B1 oracle test still gives `rot_err_deg == 0` after Phase 2.
- `runs\main\config.json` shows the chosen `pool` and `pool_grid`, and `split_seed: 0`.

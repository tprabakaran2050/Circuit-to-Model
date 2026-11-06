# What this project is and how it works (plain words)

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


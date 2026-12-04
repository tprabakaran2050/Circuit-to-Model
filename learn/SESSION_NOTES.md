# Learning session notes (2026-12-02)

User is on **section 4** (`board_to_targets`) of `learn/00_one_board_end_to_end.ipynb`.
Sections 1 to 3 are done. The notebook is the beginner version (68 cells, pushed in commit 71b7d83).

## Questions asked so far, with the short answer

| # | Question | Short answer |
|---|---|---|
| 1 | Where do I start learning? Where is the visual end-to-end view? | Start with the notebook (map in cell 2), then `learn/explorer.html`, then `model/board2cad.py`. No `/learn` skill exists. The skills are `/breakout` and `/check`. |
| 2 | The notebook teaches badly. Explain every term and every shape. | Notebook rebuilt. Each section has: where we are in the map, words, formula in plain words, hand-math cell, real function, WHAT THIS MEANS. |
| 3 | What does `board_to_dsl` stand for? | Board to Domain-Specific Language. A tiny text language for one job. `part(pkg, x, y, rot, w, h)` lines. |
| 4 | What are `poses`, `tokens`, `coords`, `rot`, `kind`? Is `tokens` the number of images? | No. Two separate groups. Input: `images (B,K,3,H,W)` and `poses (B,K,12)`. K = views. Target: `tokens (B,L)`, `coords (B,L,4)`, `rot (B,L)`, `kind (B,L)`. L = 43 program slots. Views never appear in the target. |
| 5 | Rejection sampling: per part, per board, or per pipeline? Why can a part be bad if limits are set? | Per candidate part (`_fits`). The edge limit nearly never fails. The overlap check fails, because positions are random and ignore other parts. A whole board is retried only if too few parts fit (up to 50 attempts). |
| 6 | What does `h_rng = np.random.default_rng(SeedSequence([seed, 0]))` do? What is `uniform(40, 120, 2)`? | `h_rng` is a random number generator, not a range. `[seed, 0]` = seed plus attempt number. `uniform(low, high, size)`: the 2 is the count, one number for W and one for L. |

## Facts to keep (verified in the repo)

- Shapes in the notebook: B=8, K=4, H=W=112, T=1, D=384, L=43, V=17.
- `poses` = 12 numbers = flattened rotation matrix (9) + camera centre / 150 mm (3). Source: `synth/render.py` `pose_features`.
- Normalise rule: x/W, y/L, w/32, h/32; board W and L / 120. Parts sorted by (y, x).
- `kind`: 0 = BOS/EOS/PAD, 1 = BOARD, 2 = part.
- Real decoder problem: parts about 19 mm off (START_HERE.md section 4.2). Old docs say "0.078 about 6 to 8 mm". That number is wrong for position.

## Next up

Section 4 of the notebook (cells 16 to 19): tokens, vocabulary, BOS/EOS/PAD, normalise, `kind`.
Then sections 5 to 12. After each function: `/breakout`, then `/check`.

## Handoff prompt (paste after `/clear`)

```
ROLE: Tutor only. Answer my questions about this repo so I can learn it. Do not edit files, run long jobs, or start agents unless I ask.
REPO: /Users/tejes/WA/CodeBase/Git/Circuit-to-Model (Board2CAD: K photos of a PCB -> parts program -> CadQuery).
READ FIRST: learn/SESSION_NOTES.md only. Do not read other files until a question needs them. Then read only the function I ask about (grep, then sed -n on the lines).
I AM ON: learn/00_one_board_end_to_end.ipynb, section 4 (board_to_targets in src/board2cad/grammar.py).

TEACH IN THE STYLE OF THE NOTEBOOK. Open one section of learn/00_one_board_end_to_end.ipynb (for example cell 4, section 1) once, and copy its pattern. For each topic I ask about, use these 6 parts:
1. Where we are: the box in the pipeline map (the ASCII map in notebook cell 2), with input shape -> box -> output shape.
2. Words you need: each new word in plain English, with one tiny example.
3. The math in plain words: the formula, then "Read it as: ...", then a table: Symbol | Means | Value or shape here | Why it is there / what happens if it goes up.
4. The math as code: the same formula by hand with small real numbers, and a check against the real function that prints True.
5. The real function: run it, then a "WHAT THIS MEANS" block that explains each printed value, and "WHERE IT GOES NEXT".
6. "You will see:" and "Why:". Add "ASSUMES:" for any fact the code takes as true without a check.
When I ask a short question, answer in the same style but only with the parts that fit. Skip a part if it does not apply.

STYLE (strict):
- Simple English, sentences of 20 words or fewer, one idea each.
- Start with a small diagram or table, then short text.
- Define every term the first time (token, tensor, softmax, and so on). I forget terms, so repeat short reminders.
- For math: say it in plain words, define each symbol, then show tiny code with real numbers.
- Always give shapes with a label for each axis.
- Point to the file and line, for example [grammar.py:42](src/board2cad/grammar.py#L42).
- Say what is verified and what is a guess. No made-up numbers.
- No intro, no recap, no praise. Keep answers short. Offer depth only if I ask.
- To check a claim, run one small command. Do not open big files or logs.
- No commits or pushes unless I say so. No Co-Authored-By line.
```

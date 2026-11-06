---
name: breakout
description: Turn highlighted code (IDE selection, or a path:lines argument) into a hand-rewrite practice notebook in learn/breakouts/ with callers, math, real traced inputs/outputs, an empty "your turn" cell, a checker and a plot. Use when the user types /breakout.
---

# /breakout: make a practice notebook for the selected code

The user is learning this codebase by rewriting pieces by hand. They want to see the real numbers that go in and come out, the math, and where the piece connects.

**Python:** `PY` below means the project venv's Python: `.venv/bin/python` on Mac/Linux, `.venv\Scripts\python.exe` on Windows (plain `python` is not on PATH there). Check which one exists before running.

## 1. Find the target
- Use the IDE selection (`<ide_selection>`: file + lines). If an argument like `src/board2cad/grammar.py:28-50` or a function name is given, use that instead.
- If neither exists, ask which file/lines to use. Don't guess.
- Expand to the smallest unit worth rewriting: the enclosing function, method, or (for a data table like `packages.py`) the table plus the code that consumes it. Tell the user which unit you picked.

## 2. Read before writing
- Read the target and grep its callers (`grep -rn "name" src tests scripts`) and what it calls.
- Read `learn/trace.py` (`show`, `draw_board`) and reuse them. Read `learn/00_one_board_end_to_end.ipynb` for the setup used to get real inputs (seeds, `GenConfig(parts_range=(4, 8))`, `OFF` randomisation, res=112, `ModelConfig(backbone="tiny", ...)`). Never download DINOv2; everything must run on CPU in under a minute.

## 3. Write `learn/breakouts/<module>__<unit>.ipynb`
Build it with `nbformat` from a scratchpad builder script (not hand-written JSON). Cells in this order:

1. **Title + where it sits**: markdown. One line on what it does. An ASCII tree of upstream callers and downstream users with relative links (`../../src/board2cad/...`) and line numbers, and the shapes/types that cross each edge.
2. **Math**: markdown with LaTeX. The exact computation, using the code's own names. State the units (mm, normalised, pixels, logits).
3. **Setup**: `sys.path.insert(0, "..")` so `from trace import show, draw_board` works, plus imports.
4. **Real inputs**: run the pipeline just far enough to get real arguments for the target and `show()` each one.
5. **Reference, traced**: re-run the real code step by step (copy its body inline with a `show()` after each meaningful line, leetcode-debug style), and assert the final result equals calling the real function.
6. **Your turn**: markdown "Write it yourself", then a code cell with only the imports, the signature/class header, a docstring giving inputs → outputs with shapes, `# TODO` hints that name the library calls needed (e.g. `np.linalg.norm(..., axis=-1)`, `scipy.optimize.linear_sum_assignment`), and `raise NotImplementedError`. Name it `my_<name>`. Never put the solution here.
7. **Check**: a `check()` function that runs `my_<name>` against the real one on the real input plus 2-4 edge cases relevant to this code (empty / one part / boundary values / rotation wrap / batch size 1). Print `PASS name` or `FAIL name` with expected vs got (the first differing element for arrays). Catch `NotImplementedError` and print `TODO: fill in my_<name>`. Call `check()` at the end of the cell.
8. **Picture**: one matplotlib figure that makes the computation visible (board drawing, projected points on an image, a matrix as a heatmap, a distribution as bars, a loss curve). Skip it only if nothing visual applies.
9. **Try next**: 2-3 one-line experiments (change an input, predict the output, then run it).

## 4. Verify, then report
- Execute the notebook headless from `learn/breakouts/` with `PY learn/run_nb.py <nb> --save` (add `--sub <cell> <file>` to test a solution without saving it). Every cell must run; the check cell must print `TODO` (not crash). Save it with outputs.
- Temporarily put the real implementation into `my_<name>`, run the check, and confirm every case says PASS. Then restore the empty cell.
- Reply with the notebook link, the unit you picked, and the 1-2 most surprising numbers from the traced output. Keep it short.

---
name: check
description: Check the user's hand-written "Your turn" cell in a learn/breakouts notebook, run its checker, and explain every mistake and why the real code does it differently. Use when the user types /check.
---

# /check: review what the user wrote in a breakout

**Python:** `PY` below means the project venv's Python: `.venv/bin/python` on Mac/Linux, `.venv\Scripts\python.exe` on Windows (plain `python` is not on PATH there). Check which one exists before running.

## 1. Find the notebook
Use the open/selected notebook under `learn/breakouts/`, or the one named in the argument. If several exist and none is open, ask. You read the file from disk: if the "Your turn" cell still has only `raise NotImplementedError`, tell the user to save the notebook (Cmd+S on Mac, Ctrl+S on Windows) and run /check again.

## 2. Run it
Execute it headless from `learn/breakouts/` (`PY learn/run_nb.py <nb>`; add `--sub <cell> <file>` to try a fix without saving) and read the output of the Check cell plus any traceback. Don't save over the user's notebook yet.

## 3. Review the code, not just the result
Read `my_<name>` line by line against the real implementation. For each problem, give:
- **What**: the line, quoted.
- **Why it's wrong**: the concrete input where it breaks and the number it produces vs the expected one (run it to get the real numbers, don't guess).
- **Why the real code does it this way**: the reason (units, normalisation, broadcasting, off-by-one, dtype, an edge case, a library's argument convention).

Also mention things that pass but are fragile (they'd break on an edge case not yet tested, or differ in dtype or shape) or are needlessly complicated. If everything is correct, say so plainly and point out one thing they did well. Don't invent problems.

## 4. Fix without overwriting
- Never edit the user's `my_<name>` cell.
- Append, after the Check cell, a markdown cell `### Fixed version` that lists the changes, then a code cell `my_<name>_fixed` that keeps their structure and changes only what was wrong (with a `# fixed: <why>` comment on each changed line), then `check()` rerun against the fixed version (pass the function in, or rebind `my_<name> = my_<name>_fixed` in that cell).
- If a test case they hit isn't covered by `check()`, add it to the checker.
- Re-execute and save with outputs. Every case must PASS.

## 5. Reply
A short list of the mistakes (what / why), the PASS/FAIL count before → after, and one "try next" suggestion that would have exposed the bug sooner.

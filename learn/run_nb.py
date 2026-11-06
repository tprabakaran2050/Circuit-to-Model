r"""Execute a notebook from its own folder and print stdout + errors.
  <py> learn/run_nb.py NB.ipynb [--save] [--from CELL] [--sub CELL FILE]
<py> = .venv/bin/python (Mac/Linux) or .venv\Scripts\python.exe (Windows).
--sub swaps one cell's source (e.g. to test a solution); the file only changes with --save."""
import pathlib
import sys

import nbclient
import nbformat

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows pipes default to cp1252 and crash on outputs like ✓
args = sys.argv[1:]
opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d  # noqa: E731
p = pathlib.Path(args[0])
nb = nbformat.read(p, 4)
if "--sub" in args:
    i = args.index("--sub")
    nb.cells[int(args[i + 1])].source = pathlib.Path(args[i + 2]).read_text()
nbclient.NotebookClient(nb, timeout=600, allow_errors=True, resources={"metadata": {"path": str(p.parent)}}).execute()
for n, c in enumerate(nb.cells):
    for o in c.get("outputs", []):
        if o.get("name") == "stdout" and n >= int(opt("--from", 0)):
            print(f"[cell {n}]", o["text"][-1500:])
        if o.output_type == "error":
            print(f"[cell {n}] ERROR", o.ename, o.evalue)
if "--save" in args:
    nbformat.write(nb, p)

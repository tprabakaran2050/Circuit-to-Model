"""Execute programs in CadQuery and export STEP. CadQuery is an optional dependency."""
from __future__ import annotations

from pathlib import Path

from .program import ProgramError, board_to_cadquery_source, dsl_to_board
from .schema import Board


def cadquery_available() -> bool:
    try:
        import cadquery  # noqa: F401
        return True
    except Exception:
        return False


def execute_source(source: str):
    if not cadquery_available():
        raise RuntimeError("cadquery is not installed (pip install board2cad[cad])")
    ns: dict = {}
    exec(compile(source, "<board2cad-program>", "exec"), ns)  # noqa: S102 - our own generated code
    return ns["result"]


def build(board: Board):
    return execute_source(board_to_cadquery_source(board))


def export_step(board: Board, path: str | Path) -> Path:
    import cadquery as cq
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(build(board), str(path))
    return path


def is_executable(text: str, use_cadquery: bool | None = None) -> bool:
    """A decoded program is executable if it parses and, when CadQuery is
    available, builds into a valid solid."""
    try:
        board = dsl_to_board(text)
    except ProgramError:
        return False
    if use_cadquery is None:
        use_cadquery = cadquery_available()
    if not use_cadquery:
        return True
    try:
        return bool(build(board).val().isValid())
    except Exception:
        return False

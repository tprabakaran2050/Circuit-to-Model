import numpy as np
import pytest

from board2cad import grammar as G
from board2cad.builder import cadquery_available, export_step, build
from board2cad.program import ProgramError, board_to_dsl, dsl_to_board
from board2cad.synth.generate import generate_board


def test_program_roundtrip_1000_boards():
    for seed in range(1000):
        b = generate_board(seed)
        assert dsl_to_board(board_to_dsl(b)) == b, seed


def test_canonical_order_is_y_then_x():
    b = generate_board(7)
    keys = [(p.y, p.x) for p in b.parts]
    assert keys == sorted(keys)


def test_bad_programs_rejected():
    for bad in ["", "part(r0603, 1, 1, 0, 1, 1)", "board(10, 10)\npart(nope, 1, 1, 0, 1, 1)",
                "board(10, 10)\npart(r0603, 1, 1, 45, 1, 1)", "board(10, 10)\ngarbage"]:
        with pytest.raises(ProgramError):
            dsl_to_board(bad)


def test_target_roundtrip():
    for seed in range(200):
        b = generate_board(seed)
        t, c, r, _ = G.board_to_targets(b)
        assert dsl_to_board(board_to_dsl(G.targets_to_board(t, c, r))) == b


def test_constrained_sampling_always_yields_valid_program():
    """Property test: ANY sequence sampled under the validity mask parses into a Board."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        toks, n = [G.BOS], 0
        while toks[-1] != G.EOS:
            m = G.allowed_next(toks[-1], n)
            nxt = int(rng.choice(np.flatnonzero(m)))
            n += nxt >= G.PKG_OFFSET
            toks.append(nxt)
        assert G.is_valid_sequence(toks) and n <= G.MAX_PARTS
        coords = rng.uniform(0.05, 0.95, (len(toks), 4))
        coords[1, :2] = rng.uniform(0.3, 0.9, 2)
        board = G.targets_to_board(toks, coords, rng.integers(0, 4, len(toks)))
        assert len(board.parts) == n
        dsl_to_board(board_to_dsl(board))


def test_mask_forbids_invalid_transitions():
    assert not G.allowed_next(G.BOS, 0)[G.EOS]
    assert not G.allowed_next(G.BOARD, 0)[G.EOS]          # need at least one part
    assert not G.allowed_next(G.PKG_OFFSET, G.MAX_PARTS)[G.PKG_OFFSET]  # forced EOS at the cap
    assert not G.is_valid_sequence([G.BOS, G.PKG_OFFSET, G.EOS])


@pytest.mark.skipif(not cadquery_available(), reason="cadquery not installed")
def test_cadquery_execution_and_step_export(tmp_path):
    for seed in (1, 2, 3):
        b = generate_board(seed)
        wp = build(b)
        bb = wp.val().BoundingBox()
        assert wp.val().isValid()
        assert bb.xmin == pytest.approx(0, abs=0.01) and bb.xmax >= b.width - 0.01
        assert bb.zmin == pytest.approx(-b.thickness, abs=0.01)
        out = export_step(b, tmp_path / f"b{seed}.step")
        assert out.stat().st_size > 1000

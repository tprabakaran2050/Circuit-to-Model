import math

from board2cad.eval.match import Scores, circular_rot_error, match_parts, rot_symmetry, sym_rot_error
from board2cad.schema import Board, Part


def B(*parts):
    return Board(100, 100, list(parts))


def test_perfect_prediction_is_f1_one():
    gt = B(Part("r0603", 10, 10, 0, 1.6, 0.8), Part("soic8", 50, 50, 1, 5, 4))
    s = Scores()
    s.add(gt, gt)
    m = s.summary()
    assert m["f1"] == 1 and m["center_err_mm"] == 0 and m["rot_err_deg"] == 0


def test_center_threshold_is_two_mm():
    gt = B(Part("r0603", 10, 10, 0, 1.6, 0.8))
    assert match_parts(B(Part("r0603", 11.9, 10, 0, 1.6, 0.8)), gt)
    assert not match_parts(B(Part("r0603", 12.1, 10, 0, 1.6, 0.8)), gt)


def test_wrong_type_is_a_miss_even_at_zero_distance():
    gt = B(Part("r0603", 10, 10, 0, 1.6, 0.8))
    assert not match_parts(B(Part("c0603", 10, 10, 0, 1.6, 0.8)), gt)


def test_order_invariance_and_one_to_one():
    a, b = Part("r0603", 10, 10, 0, 1.6, 0.8), Part("r0603", 11, 10, 0, 1.6, 0.8)
    gt = B(a, b)
    assert len(match_parts(B(b, a), gt)) == 2
    s = Scores()
    s.add(B(Part("r0603", 10.5, 10, 0, 1.6, 0.8)), gt)  # one prediction can only match one part
    assert (s.tp, s.fp, s.fn) == (1, 0, 1)


def test_circular_rotation_error():
    assert circular_rot_error(3, 0) == 90 and circular_rot_error(0, 2) == 180 and circular_rot_error(1, 1) == 0


def test_symmetry_aware_rotation_error():
    assert sym_rot_error(0, 2, rot_symmetry("r0603")) == 0 and sym_rot_error(0, 1, rot_symmetry("r0603")) == 90
    assert sym_rot_error(0, 2, rot_symmetry("soic8")) == 180
    assert sym_rot_error(0, 1, rot_symmetry("electrolytic")) == 0


def test_f1_counts_and_hidden_recall():
    import numpy as np
    gt = B(Part("r0603", 10, 10, 0, 1.6, 0.8), Part("c0603", 30, 30, 0, 1.6, 0.8))
    pred = B(Part("r0603", 10, 10, 0, 1.6, 0.8), Part("soic8", 60, 60, 0, 5, 4))
    s = Scores()
    s.add(pred, gt, hidden=np.array([False, True]))
    m = s.summary()
    assert (s.tp, s.fp, s.fn) == (1, 1, 1) and math.isclose(m["f1"], 0.5)
    assert m["hidden_recall"] == 0.0


def test_unparseable_prediction_counts_all_missed():
    gt = B(Part("r0603", 10, 10, 0, 1.6, 0.8))
    s = Scores()
    s.add(None, gt)
    assert s.fn == 1 and s.summary()["exec_rate"] == 0

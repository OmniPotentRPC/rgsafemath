# MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

"""Rectangular assignment through the Python module."""

import math

import pytest

import rgsafemath as sm


def test_the_square_minimum_is_the_hand_checked_matching():
    report = sm.solve_assignment([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]])
    assert report["rows"] == [0, 1, 2]
    assert report["columns"] == [1, 0, 2]
    assert report["total"] == 5.0
    assert report["unique"] is None
    assert report["solver"] == "kuhn_munkres"
    assert report["row_duals"] is None and report["column_duals"] is None


def test_a_wide_matrix_uses_shortest_paths():
    report = sm.solve_assignment(
        [[1.0, 2.0, 3.0], [4.0, 0.0, 5.0]],
        solver="shortest_paths",
        detail="uniqueness",
    )
    assert report["columns"] == [0, 1]
    assert report["total"] == 1.0
    assert report["unique"] is True
    assert report["solver"] == "shortest_paths"


def test_maximize_and_a_forbidden_pair():
    high = sm.solve_assignment([[1.0, 5.0], [4.0, 2.0]], objective="maximize")
    assert high["columns"] == [1, 0]
    assert high["total"] == 9.0
    blocked = sm.solve_assignment(
        [[math.inf, 1.0], [2.0, math.inf]],
        solver="crossover",
        crossover_from=1,
        detail="certificate",
        non_finite="forbid",
    )
    assert blocked["columns"] == [1, 0]
    assert blocked["total"] == 3.0
    assert blocked["unique"] is True
    assert blocked["solver"] == "shortest_paths"
    assert blocked["row_duals"] is not None and blocked["column_duals"] is not None


def test_a_tie_has_no_certificate():
    report = sm.solve_assignment(
        [[1.0, 1.0], [1.0, 1.0]], detail="certificate", solver="shortest_paths"
    )
    assert report["total"] == 2.0
    assert report["unique"] is False
    assert report["row_duals"] is None


def test_bad_arguments_and_entries_are_refused():
    with pytest.raises(ValueError, match="costs"):
        sm.solve_assignment([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="objective"):
        sm.solve_assignment([[1.0]], objective="nope")
    with pytest.raises(ValueError, match="crossover_from"):
        sm.solve_assignment([[1.0]], crossover_from=-1)
    with pytest.raises(ValueError, match="index 1"):
        sm.solve_assignment([[1.0, math.nan], [2.0, 3.0]])
    huge = sm.solve_assignment([[1e308, 1e308], [1e308, 1e308]])
    assert huge["columns"] == [1, 0]
    assert math.isinf(huge["total"])
    stalled = [[1e308, -1e308], [1e308, -1e308]]
    with pytest.raises(ValueError, match="stopped"):
        sm.solve_assignment(stalled, solver="kuhn_munkres", stall="refuse")
    with pytest.raises(OverflowError):
        sm.solve_assignment(stalled, solver="kuhn_munkres", stall="fallback")
    with pytest.raises(ValueError, match="Kuhn-Munkres"):
        sm.solve_assignment([[1.0, 2.0, 3.0], [4.0, 0.0, 5.0]], solver="kuhn_munkres")
    empty = sm.solve_assignment([[]], solver="kuhn_munkres")
    assert empty["rows"] == [] and empty["columns"] == [] and empty["total"] == 0.0
    assert empty["solver"] == "kuhn_munkres"
    import numpy as np

    wide = np.zeros((0, 2**40), dtype=np.float64)
    huge = sm.solve_assignment(wide, detail="certificate", solver="kuhn_munkres")
    assert huge["rows"] == [] and huge["columns"] == [] and huge["total"] == 0.0
    assert huge["unique"] is True
    assert huge["row_duals"] is None and huge["column_duals"] is None
    assert huge["solver"] == "kuhn_munkres"
    preserved = sm.solve_assignment([[0.0, 1.0e-12], [1.0e-12, 0.0]], guard="preserve")
    repaired = sm.solve_assignment([[0.0, 1.0e-12], [1.0e-12, 0.0]], guard="repair")
    assert preserved["columns"] == [1, 0]
    assert repaired["columns"] == [0, 1]
    with pytest.raises(ValueError, match="no matching"):
        sm.solve_assignment(
            [[math.inf, math.inf], [math.inf, math.inf]], non_finite="forbid"
        )

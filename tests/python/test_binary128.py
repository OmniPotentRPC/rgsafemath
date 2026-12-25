# MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

import numpy as np

import rgsafemath as rg


def _pairs(*values):
    return np.array([list(v) for v in values], dtype=np.uint64)


def _limbs(pair):
    lo, hi = pair
    return int(lo), int(hi)


def test_binary128_string_constant():
    x = rg.binary128_parse("0.1")
    assert _limbs(x) == (0x999999999999999A, 0x3FFB999999999999)
    assert _limbs(rg.binary128_parse(rg.binary128_format(*x))) == _limbs(x)


def test_binary128_sum_and_dot():
    a = rg.binary128_from_f64(2.0)
    assert _limbs(a) == (0, 0x4000000000000000)
    xs = _pairs(a, a)
    four = (0, 0x4001000000000000)
    eight = (0, 0x4002000000000000)
    for accumulate in (0, 1, 2):
        assert _limbs(rg.binary128_sum(xs, accumulate=accumulate)) == four
        assert _limbs(rg.binary128_dot(xs, xs, accumulate=accumulate)) == eight
    added = rg.binary128_add(xs, xs)
    assert added.shape == (2, 2)
    assert [_limbs(row) for row in added] == [four, four]

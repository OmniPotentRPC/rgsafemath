"""Batched norms must be identical to individual reductions of the same rows."""

import math

import numpy as np
import pytest
import rgsafemath as sm


def test_independent_scales_and_special_values():
    tiny = math.ldexp(1.0, -1074)
    rows = np.array(
        [
            [3e200, -4e200, 0],
            [3e-200, 4e-200, -0.0],
            [3.0, 0, 4.0],
            [3 * tiny, 4 * tiny, 0],
            [-0.0, 0, 0],
            [1.0, -math.inf, 0],
            [math.inf, math.nan, 1.0],
        ]
    )
    result = sm.blue_norm2_rows(rows)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, [sm.blue_norm2(row) for row in rows])
    np.testing.assert_allclose(result[:3], [5e200, 5e-200, 5.0], rtol=3e-16, atol=0.0)
    assert result[3] == 5 * tiny
    assert result[4] == 0 and not np.signbit(result[4])
    assert result[5] == math.inf
    assert math.isnan(result[6])


@pytest.mark.parametrize("width", [1, 2, 3, 17, 257])
def test_strided_batches_match_scalar_reductions(width):
    samples = np.random.default_rng(41).normal(size=(8, 12, width * 2))
    rows = samples[::-2, ::3, 1::2]
    rows.setflags(write=False)
    expected = np.array([[sm.blue_norm2(row) for row in frame] for frame in rows])
    np.testing.assert_array_equal(sm.blue_norm2_rows(rows), expected)
    np.testing.assert_array_equal(sm.blue_norm2_rows(np.asfortranarray(rows)), expected)


def test_last_axis_and_empty_components():
    result = sm.blue_norm2_rows([3, 4])
    assert result.shape == () and result.item() == 5.0
    np.testing.assert_array_equal(sm.blue_norm2_rows([[3, 4], [0, 12]]), [5, 12])
    assert sm.blue_norm2([[3, 4], [0, 12]]) == 13.0
    assert sm.blue_norm2_rows(np.empty((0, 3))).shape == (0,)
    assert sm.blue_norm2_rows(np.empty((2, 0, 3))).shape == (2, 0)
    np.testing.assert_array_equal(sm.blue_norm2_rows(np.empty((3, 2, 0))), np.zeros((3, 2)))
    with pytest.raises(ValueError, match="component axis"):
        sm.blue_norm2_rows(4.0)

"""Independent finite-binary64 contract tests for the native dense residual."""
import math
from fractions import Fraction

import numpy as np
import pytest

import rgsafemath as rg

TINY = float.fromhex("0x0.0000000000001p-1022")
MAX = float.fromhex("0x1.fffffffffffffp+1023")


def bits(x):
    return np.asarray(x, dtype=np.float64).view(np.uint64)


def exact_reference(a, b, c):
    out = c.copy()
    for i in range(a.shape[0]):
        for j in range(b.shape[1]):
            value = Fraction(float(c[i, j])) - sum(
                (Fraction(float(x)) * Fraction(float(y)) for x, y in zip(a[i], b[:, j])),
                Fraction(0),
            )
            try:
                out[i, j] = float(value)
            except OverflowError:
                out[i, j] = math.inf if value > 0 else -math.inf
    return out


@pytest.mark.parametrize(
    "a,b,c,want",
    [
        ([1 + 2.0**-52], [1 - 2.0**-52], 1, 0x3970000000000000),
        ([2.0**1023], [2], MAX, 0xFCA0000000000000),
        ([TINY] * 3, [0.5] * 3, TINY, 0x8000000000000000),
        ([1, 2.0**-52], [1, 0.5], 1, 0xBCA0000000000000),
        ([TINY, -TINY], [0.5, 0.5], -0.0, 0),
        ([-MAX], [1.0], 2.0**970, 0x7FF0000000000000),
        ([MAX], [1.0], -(2.0**970), 0xFFF0000000000000),
        ([-MAX], [1.0], 2.0**969, 0x7FEFFFFFFFFFFFFF),
        ([MAX, -MAX], [MAX, MAX], TINY, 1),
        ([0.5], [TINY], 0.0, 0x8000000000000000),
        ([-0.5], [TINY], 0.0, 0),
        ([-1], [2.0**-53], 1, 0x3FF0000000000000),
        ([-1], [2.0**-52], 1 + 2.0**-52, 0x3FF0000000000002),
        ([1], [1], TINY, 0xBFF0000000000000),
        ([1], [1], 2.0**1023, 0x7FE0000000000000),
        # Refining the product lattice with C must be local even for sparse panels.
        ([TINY, 0, MAX], [0, MAX, 0], TINY, 1),
    ],
)
def test_known_bits(a, b, c, want):
    result = rg.gemm_exact_residual([a], np.array([b]).T, [[c]])
    assert int(bits(result)[0, 0]) == want


def test_fraction_oracle_and_permuted_contraction():
    rng = np.random.default_rng(12241603)
    for width in [0, 16, 37, 59, 65, 120, 420, 2100]:
        for _ in range(32):
            def matrix(shape):
                e = rng.integers(max(-1074, -(width // 2)), min(1024, width // 2 + 1), shape)
                v = np.ldexp(rng.uniform(-1, 1, shape), e)
                v[rng.random(shape) < 0.16] = 0.0
                return v

            m, k, n = rng.integers(1, 9, 3)
            a, b, c = matrix((m, k)), matrix((k, n)), matrix((m, n))
            perm = rng.permutation(k)
            want = bits(exact_reference(a, b, c))
            np.testing.assert_array_equal(bits(rg.gemm_exact_residual(a, b, c)), want)
            np.testing.assert_array_equal(
                bits(rg.gemm_exact_residual(a[:, perm], b[perm, :], c)), want
            )


def test_finite_binary64_raw_bits():
    rng = np.random.default_rng(562)
    choices = rng.integers(0, np.iinfo(np.uint64).max, (64, 4, 11), dtype=np.uint64)
    # Change an all-ones exponent to a finite one, preserving other bits.
    choices ^= np.where(
        ((choices >> np.uint64(52)) & np.uint64(2047)) == np.uint64(2047),
        np.uint64(1 << 52), np.uint64(0),
    )
    for v in choices.view(np.float64):
        a, b, c = v[:, :4], v[:, 4:8], v[:, 8:]
        b = b[:, :3]
        np.testing.assert_array_equal(
            bits(rg.gemm_exact_residual(a, b, c)), bits(exact_reference(a, b, c))
        )


def test_shapes_layout_and_errors():
    np.testing.assert_array_equal(
        bits(rg.gemm_exact_residual(np.empty((2, 0)), np.empty((0, 2)), [[1, -0.0], [TINY, -TINY]])),
        bits([[1, 0.0], [TINY, -TINY]]),
    )
    assert rg.gemm_exact_residual(np.empty((0, 3)), np.zeros((3, 4)), np.empty((0, 4))).shape == (0, 4)
    assert rg.gemm_exact_residual(np.empty((3, 0)), np.empty((0, 0)), np.empty((3, 0))).shape == (3, 0)
    with pytest.raises(ValueError):
        rg.gemm_exact_residual([[1, 0]], [[1, 1]], [[1]])
    with pytest.raises(ValueError):
        rg.gemm_exact_residual([[1]], [[1]], [[1, 1]])
    for i in range(3):
        for invalid in [np.inf, -np.inf, np.nan]:
            args = [[[1.0]], [[2.0]], [[3.0]]]
            args[i][0][0] = invalid
            with pytest.raises(ValueError, match="finite"):
                rg.gemm_exact_residual(*args)


def test_hardware_topology_and_bayesian_dispatcher():
    topo = rg.hardware_topology()
    assert topo["source"] in {"hwloc", "sysfs", "compile_time"}
    assert topo["physical_cores"] >= 1
    assert topo["logical_cpus"] >= topo["physical_cores"]
    assert topo["l1d_bytes"] >= 16384
    assert topo["l2_bytes"] >= topo["l1d_bytes"]

    rng = np.random.default_rng(20261218)
    a = rng.integers(-30, 31, size=(12, 64)).astype(np.float64)
    b = rng.integers(-30, 31, size=(64, 12)).astype(np.float64)
    want = bits(exact_reference(-a, b, np.zeros((12, 12), dtype=np.float64)))

    try:
        for policy in ("analytical", "bayesian_lcb", "thompson"):
            rg.dispatcher_reset()
            rg.dispatcher_set_policy(policy, 0.25)
            out = rg.exact_gemm(a, b, "auto")
            np.testing.assert_array_equal(bits(out), want)
            stats = rg.dispatcher_stats()
            assert stats["policy"] == policy
            assert sum(arm["selects"] for arm in stats["arms"].values()) >= 1
            if policy != "analytical":
                assert sum(arm["observations"] for arm in stats["arms"].values()) >= 1
        with pytest.raises(ValueError):
            rg.dispatcher_set_policy("invalid_policy")
    finally:
        rg.dispatcher_reset()
        rg.dispatcher_set_policy("bayesian_lcb", 0.25)


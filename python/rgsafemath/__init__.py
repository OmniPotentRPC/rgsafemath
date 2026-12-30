"""rgsafemath: certified compensated floating-point, Ozaki-II, and Sollya elementary kernels."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._rgsafemath import (
    OrderedF64,
    __version__,
    py_acos_certified,
    py_acos_certified_slice,
    py_acos_certified_slice_parallel,
    py_asin_certified_slice,
    py_asin_certified_slice_parallel,
    py_atan2_certified_slice,
    py_atan2_certified_slice_parallel,
    py_atan_certified_slice,
    py_atan_certified_slice_parallel,
    py_erf_certified_slice,
    py_erf_certified_slice_parallel,
    py_erfc_certified_slice,
    py_erfc_certified_slice_parallel,
    py_expm1_certified_slice,
    py_expm1_certified_slice_parallel,
    py_ln1p_certified_slice,
    py_ln1p_certified_slice_parallel,
    py_acute_angle_rad,
    py_angle_rad,
    py_asin_certified,
    py_asinc_certified,
    py_asinc_deriv_certified,
    py_atan2_certified,
    py_atan_certified,
    py_blue_norm2,
    py_blue_norm2_rows,
    py_centered_crt_gemm_i64,
    py_chan_merge,
    py_comp_clenshaw,
    py_comp_horner,
    py_cospi_certified,
    py_cospi_certified_slice,
    py_sin_certified,
    py_cos_certified,
    py_tan_certified,
    py_sinh_certified,
    py_cosh_certified,
    py_tanh_certified,
    py_asinh_certified,
    py_acosh_certified,
    py_atanh_certified,
    py_cbrt_certified,
    py_pow_certified,
    py_hypot_certified,
    py_sincos_certified,
    py_sinhcosh_certified,
    py_sin_certified_slice,
    py_cos_certified_slice,
    py_sinh_certified_slice,
    py_cosh_certified_slice,
    py_tanh_certified_slice,
    py_sincos_certified_slice,
    py_sinhcosh_certified_slice,
    py_csr_dot2_residual,
    py_dispatcher_reset,
    py_dispatcher_set_policy,
    py_dispatcher_stats,
    py_dlpack_dot2,
    py_dlpack_repro_dot,
    py_dlpack_repro_sum,
    py_dlpack_sum2,
    py_binary128_add,
    py_binary128_dot,
    py_binary128_format,
    py_binary128_from_f64,
    py_binary128_parse,
    py_binary128_sum,
    py_dot2,
    py_dot2_dekker,
    py_dot_bf16,
    py_dot_f16,
    py_dot_k,
    py_erf_certified,
    py_erfc_certified,
    py_erfcx_certified,
    py_erfcx_certified_slice,
    py_erfcx_deriv_certified,
    py_erfcx_deriv_certified_slice,
    py_erfcx_deriv_slice,
    py_exact_dot,
    py_exact_fma,
    py_exact_gemm,
    py_exact_sum,
    py_exact_sum_sign,
    py_exp_certified,
    py_exp_certified_slice,
    py_expm1_certified,
    py_fab_sum,
    py_fast_acc_sum,
    py_gemm_bf16,
    py_gemm_dot2,
    py_gemm_exact_residual,
    py_gemm_f16,
    py_gemv_dot2,
    py_goal_cert_gp_posterior,
    py_goal_cert_pcg_refine,
    py_goal_cert_unfinished_queries,
    py_gram_upper_f64_simd,
    py_gram_upper_ozaki_ii,
    py_gram_upper_u64,
    py_half_minus_atan_over_pi,
    py_hardware_topology,
    py_kahan_triangle_area,
    py_lambert_w0_certified,
    py_lambert_wm1_certified,
    py_ldexp_f64,
    py_ln1p_certified,
    py_ln_certified,
    py_ln_certified_slice,
    py_ln_fast,
    py_ln_fast_slice,
    py_log10_certified,
    py_log1mexp,
    py_log2_certified,
    py_log1mexp_slice,
    py_log_sigmoid_f32_slice,
    py_log_sigmoid_slice,
    py_log_add_exp_certified,
    py_log_sinh_positive,
    py_log_softmax_rows,
    py_log_sum_exp_certified,
    py_log_sum_exp_rows,
    py_mean2,
    py_mean2_by,
    py_mean2_rows,
    py_mgs2_reorthogonalize,
    py_ogita_aishima_sygev_refine,
    py_one_minus_sum,
    py_ozaki2_dot,
    py_ozaki2_gemm,
    py_phi1_certified,
    py_phi1_certified_slice,
    py_phi2_certified,
    py_phi2_certified_slice,
    py_repro_dot,
    py_repro_sum,
    py_repro_sum_bf16,
    py_repro_sum_f16,
    py_robust_complex_div,
    py_ruiz_equilibrate,
    py_safe_givens,
    py_sigmoid_f32_slice,
    py_sigmoid_slice,
    py_sincospi_certified,
    py_sincospi_certified_slice,
    py_sinhc_pair_certified,
    py_sinpi_certified,
    py_sinpi_certified_slice,
    py_solve_quadratic_real,
    py_spd_solve_refine,
    py_subspace_angles_rad,
    py_dot2_rows,
    py_sum2,
    py_sum2_rows,
    py_sum_bf16,
    py_sum_f16,
    py_sum_k,
    py_sym_gev_b_orthonormalize,
    py_sym_gev_exact_rayleigh,
    py_sym_gev_exact_residual,
    py_sym_gev_subset_refine,
    py_sym_gev_subset_refine_block2,
    py_unit_roundoff,
    py_verify_no_fp_contraction,
    py_welford_stats,
)


def _as_u64_pairs(arr) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.uint64)
    if out.ndim != 2 or out.shape[1] != 2:
        raise ValueError("expected a uint64 array of shape (n, 2) with limbs [lo, hi]")
    return out


def _as_f64_1d(arr) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64).reshape(-1)


def _as_f64_2d(arr) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if out.ndim != 2:
        raise ValueError(f"expected 2D array, got {out.ndim}D")
    return out


def verify_no_fp_contraction() -> bool:
    return py_verify_no_fp_contraction()


def unit_roundoff() -> float:
    return py_unit_roundoff()


def exact_fma(a: float, b: float, c: float) -> float:
    return py_exact_fma(float(a), float(b), float(c))


def sum2(values) -> float:
    return py_sum2(_as_f64_1d(values))


def mean2(values) -> float:
    """Mean of ``values``. The Sum2 pair is divided by the count and rounded once."""
    return py_mean2(_as_f64_1d(values))


def mean2_by(values, count: float) -> float:
    """``mean2`` with an explicit divisor. A zero count returns NaN."""
    return py_mean2_by(_as_f64_1d(values), float(count))


def _as_f64_2d(values) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=np.float64)
    if array.ndim == 1:
        return array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(f"expected a 1D or 2D array, got {array.ndim}D")
    return array


def sum2_rows(values) -> NDArray[np.float64]:
    """One ``sum2`` per row. The reduced axis is the last axis."""
    return py_sum2_rows(_as_f64_2d(values))


def mean2_rows(values) -> NDArray[np.float64]:
    """One ``mean2`` per row. The width divides the accumulator."""
    return py_mean2_rows(_as_f64_2d(values))


def dot2_rows(x, y) -> NDArray[np.float64]:
    """One ``dot2`` per row. Both arrays are ``rows × width``."""
    return py_dot2_rows(_as_f64_2d(x), _as_f64_2d(y))


def log_sum_exp_rows(values) -> NDArray[np.float64]:
    """One certified log-sum-exp per row."""
    return py_log_sum_exp_rows(_as_f64_2d(values))


def log_softmax_rows(values) -> NDArray[np.float64]:
    """Log-softmax along the last axis, one kernel for every row."""
    return py_log_softmax_rows(_as_f64_2d(values))


def sum_k(values, k: int = 3) -> float:
    return py_sum_k(_as_f64_1d(values), int(k))


def binary128_add(a, b, threads: int = 1):
    """Elementwise binary128 add. `a` and `b` are uint64 arrays of shape `(n, 2)`."""
    return py_binary128_add(_as_u64_pairs(a), _as_u64_pairs(b), int(threads))


def binary128_sum(values, threads: int = 1, accumulate: int = 0):
    """Sum binary128 values stored as uint64 limbs `[lo, hi]`."""
    return py_binary128_sum(_as_u64_pairs(values), int(threads), int(accumulate))


def binary128_dot(x, y, threads: int = 1, accumulate: int = 0):
    """Binary128 dot product. `accumulate=2` is the reproducible sum of products."""
    return py_binary128_dot(_as_u64_pairs(x), _as_u64_pairs(y), int(threads), int(accumulate))


def binary128_parse(text: str):
    """Correctly rounded decimal or hexadecimal binary128 literal, as `(lo, hi)`."""
    return py_binary128_parse(text)


def binary128_from_f64(value: float):
    """Widen a binary64 value. A decimal such as `0.1` is not this widening."""
    return py_binary128_from_f64(float(value))


def binary128_format(lo: int, hi: int) -> str:
    """Decimal text of the binary128 value stored in `(lo, hi)`."""
    return py_binary128_format(int(lo), int(hi))


def dot2(x, y) -> float:
    return py_dot2(_as_f64_1d(x), _as_f64_1d(y))


def dot2_dekker(x, y) -> float:
    return py_dot2_dekker(_as_f64_1d(x), _as_f64_1d(y))


def dot_k(x, y, k: int = 3) -> float:
    return py_dot_k(_as_f64_1d(x), _as_f64_1d(y), int(k))


def exact_sum(values) -> float:
    return py_exact_sum(_as_f64_1d(values))


def exact_dot(x, y) -> float:
    return py_exact_dot(_as_f64_1d(x), _as_f64_1d(y))


def gemv_dot2(a, x) -> np.ndarray:
    return py_gemv_dot2(_as_f64_2d(a), _as_f64_1d(x))


def gemm_dot2(a, b) -> np.ndarray:
    return py_gemm_dot2(_as_f64_2d(a), _as_f64_2d(b))


def gemm_exact_residual(a, b, c) -> np.ndarray:
    """Return C - A @ B, rounded once to binary64 nearest-even.

    Inputs are converted to float64 before computation. Nonfinite inputs
    are rejected, and exact zero is returned as +0.0. No broadcasting.
    """
    return py_gemm_exact_residual(_as_f64_2d(a), _as_f64_2d(b), _as_f64_2d(c))


def _as_i64_2d(arr) -> np.ndarray:
    src = np.asarray(arr)
    if src.ndim != 2:
        raise ValueError(f"expected 2D array, got {src.ndim}D")
    if src.dtype == np.int64:
        return np.ascontiguousarray(src)
    if not np.issubdtype(src.dtype, np.integer):
        raise ValueError("centered_crt_gemm_i64 requires an integer matrix")
    info = np.iinfo(np.int64)
    if src.size and (int(src.min()) < info.min or int(src.max()) > info.max):
        raise ValueError("centered_crt_gemm_i64 entries must fit in int64")
    return np.ascontiguousarray(src, dtype=np.int64)


def hardware_topology() -> dict:
    """Runtime CPU topology used by the exact GEMM dispatcher.

    `source` is `hwloc`, `sysfs`, or `compile_time`. Cache sizes are bytes.
    """
    return dict(py_hardware_topology())


def dispatcher_stats() -> dict:
    """Observation counters for the process-wide exact GEMM bandit."""
    return dict(py_dispatcher_stats())


def dispatcher_reset() -> None:
    """Restore the cold-start prior. The current policy is kept."""
    py_dispatcher_reset()


def dispatcher_set_policy(policy: str, beta: float = 0.25) -> None:
    """Set the exact GEMM dispatch policy.

    `policy` is `analytical`, `bayesian_lcb`, or `thompson`.
    `beta` is the LCB exploration weight (default 0.25).
    """
    py_dispatcher_set_policy(policy, beta)


def exact_gemm(a, b, backend: str = "auto") -> np.ndarray:
    """Exact binary64 A @ B with one nearest-even rounding.

    backend is auto, bounded_limbs, sparse_panel, output_lattice_crt,
    or output_lattice_sparse_low_byte. Every finite input agrees across them.
    """
    return py_exact_gemm(_as_f64_2d(a), _as_f64_2d(b), backend)


def centered_crt_gemm_i64(a, b, mode: str = "mean"):
    """Exact integer A @ B for one of the six centering modes.

    Returns `(values, num_moduli)`. A 1x1 product is a Python int.
    Any other shape is an object array of Python ints.
    Modes: zero, fp32, fp64, mean, mean_fp32, mean_fp64.
    """
    aa = _as_i64_2d(a)
    bb = _as_i64_2d(b)
    hi, lo, nmod = py_centered_crt_gemm_i64(aa, bb, mode)
    vals = [(int(h) << 64) + int(l) for h, l in zip(hi.tolist(), lo.tolist(), strict=True)]
    if len(vals) == 1:
        return vals[0], int(nmod)
    return np.asarray(vals, dtype=object).reshape(aa.shape[0], bb.shape[1]), int(nmod)


def goal_cert_gp_posterior(
    k_mat, b_mat, x_mat, noise_floor, k_star_diag
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sharp Loewner-interval posterior mean and variance bounds for K >= diag(noise_floor) > 0.

    Returns `(mean_center, mean_half_width, var_lo, var_hi, var_width)`.
    """
    return py_goal_cert_gp_posterior(
        _as_f64_2d(k_mat),
        _as_f64_2d(b_mat),
        _as_f64_2d(x_mat),
        _as_f64_1d(noise_floor),
        _as_f64_1d(k_star_diag),
    )


def goal_cert_unfinished_queries(
    k_mat, b_mat, x_mat, noise_floor, k_star_diag, tau_mu: float, tau_var: float
) -> np.ndarray:
    """Query columns whose mean or variance interval still exceeds the tolerances."""
    return py_goal_cert_unfinished_queries(
        _as_f64_2d(k_mat),
        _as_f64_2d(b_mat),
        _as_f64_2d(x_mat),
        _as_f64_1d(noise_floor),
        _as_f64_1d(k_star_diag),
        float(tau_mu),
        float(tau_var),
    )


def goal_cert_pcg_refine(
    k_mat,
    sigma2,
    l_mat,
    b_mat,
    k_star_star,
    tau_mu: float,
    tau_var: float,
    max_rounds: int,
):
    """Selective PCG. Returns the five posterior arrays plus rounds, updates, converged."""
    return py_goal_cert_pcg_refine(
        _as_f64_2d(k_mat),
        _as_f64_1d(sigma2),
        _as_f64_2d(l_mat),
        _as_f64_2d(b_mat),
        _as_f64_1d(k_star_star),
        float(tau_mu),
        float(tau_var),
        int(max_rounds),
    )


def ozaki2_dot(x, y, certified: bool = True) -> tuple[float, float | None]:
    return py_ozaki2_dot(_as_f64_1d(x), _as_f64_1d(y), certified)


def ozaki2_gemm(a, b, certified: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
    return py_ozaki2_gemm(_as_f64_2d(a), _as_f64_2d(b), certified)


def gram_upper_u64(rows) -> tuple[np.ndarray, np.ndarray]:
    arr = np.ascontiguousarray(rows, dtype=np.uint16)
    return py_gram_upper_u64(arr)


def gram_upper_f64_simd(rows) -> tuple[np.ndarray, np.ndarray]:
    arr = np.ascontiguousarray(rows, dtype=np.uint16)
    return py_gram_upper_f64_simd(arr)


def gram_upper_ozaki_ii(rows) -> tuple[np.ndarray, np.ndarray]:
    arr = np.ascontiguousarray(rows, dtype=np.uint16)
    return py_gram_upper_ozaki_ii(arr)


def csr_dot2_residual(indptr, indices, data, x, b) -> tuple[np.ndarray, np.ndarray]:
    return py_csr_dot2_residual(
        np.ascontiguousarray(indptr, dtype=np.uintp),
        np.ascontiguousarray(indices, dtype=np.uintp),
        _as_f64_1d(data),
        _as_f64_2d(x),
        _as_f64_2d(b),
    )


def ln_certified(x: float) -> float:
    return py_ln_certified(float(x))


def ln_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched certified ln. The result keeps ``xs.shape`` and the scalar bits."""
    return _preserve_shape(py_ln_certified_slice, xs)


def ln_fast(x: float) -> float:
    """Optional logarithm. It stays within 1 ULP of ``ln_certified``."""
    return py_ln_fast(float(x))


def ln_fast_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched optional logarithm. The result matches ``ln_fast``."""
    return _preserve_shape(py_ln_fast_slice, xs)


def ln1p_certified(t: float) -> float:
    return py_ln1p_certified(float(t))


def log2_certified(x: float) -> float:
    return py_log2_certified(float(x))


def log10_certified(x: float) -> float:
    return py_log10_certified(float(x))


def exp_certified(x: float) -> float:
    return py_exp_certified(float(x))


def expm1_certified(x: float) -> float:
    return py_expm1_certified(float(x))


def atan_certified(x: float) -> float:
    return py_atan_certified(float(x))


def half_minus_atan_over_pi(t: float) -> float:
    return py_half_minus_atan_over_pi(float(t))


def one_minus_sum(probs) -> float:
    return py_one_minus_sum(_as_f64_1d(probs))


def erfcx_certified(x: float) -> float:
    return py_erfcx_certified(float(x))


def erfcx_deriv_certified(x: float) -> float:
    return py_erfcx_deriv_certified(float(x))


def erfc_certified(x: float) -> float:
    return py_erfc_certified(float(x))


def erf_certified(x: float) -> float:
    return py_erf_certified(float(x))


def lambert_w0_certified(z: float) -> float:
    return py_lambert_w0_certified(float(z))


def lambert_wm1_certified(z: float) -> float:
    return py_lambert_wm1_certified(float(z))


def phi1_certified(x: float) -> float:
    return py_phi1_certified(float(x))


def phi2_certified(x: float) -> float:
    return py_phi2_certified(float(x))


def sinpi_certified(x: float) -> float:
    return py_sinpi_certified(float(x))


def cospi_certified(x: float) -> float:
    return py_cospi_certified(float(x))


def log_add_exp_certified(a: float, b: float) -> float:
    return py_log_add_exp_certified(float(a), float(b))


def log_sum_exp_certified(xs) -> float:
    return py_log_sum_exp_certified(_as_f64_1d(xs))


def repro_sum(xs) -> float:
    return py_repro_sum(_as_f64_1d(xs))


def repro_dot(x, y) -> float:
    return py_repro_dot(_as_f64_1d(x), _as_f64_1d(y))


def sum_f16(arr) -> float:
    a = np.ascontiguousarray(arr, dtype=np.float16).view(np.uint16).reshape(-1)
    return py_sum_f16(a)


def sum_bf16(bits) -> float:
    a = np.ascontiguousarray(bits, dtype=np.uint16).reshape(-1)
    return py_sum_bf16(a)


def repro_sum_f16(arr) -> float:
    a = np.ascontiguousarray(arr, dtype=np.float16).view(np.uint16).reshape(-1)
    return py_repro_sum_f16(a)


def repro_sum_bf16(bits) -> float:
    a = np.ascontiguousarray(bits, dtype=np.uint16).reshape(-1)
    return py_repro_sum_bf16(a)


def dot_f16(a, b) -> float:
    xa = np.ascontiguousarray(a, dtype=np.float16).view(np.uint16).reshape(-1)
    xb = np.ascontiguousarray(b, dtype=np.float16).view(np.uint16).reshape(-1)
    return py_dot_f16(xa, xb)


def dot_bf16(a, b) -> float:
    xa = np.ascontiguousarray(a, dtype=np.uint16).reshape(-1)
    xb = np.ascontiguousarray(b, dtype=np.uint16).reshape(-1)
    return py_dot_bf16(xa, xb)


def gemm_f16(a, b) -> np.ndarray:
    xa = np.ascontiguousarray(a, dtype=np.float16).view(np.uint16)
    xb = np.ascontiguousarray(b, dtype=np.float16).view(np.uint16)
    return py_gemm_f16(xa, xb)


def gemm_bf16(a, b) -> np.ndarray:
    xa = np.ascontiguousarray(a, dtype=np.uint16)
    xb = np.ascontiguousarray(b, dtype=np.uint16)
    return py_gemm_bf16(xa, xb)


def dlpack_sum2(tensor) -> float:
    """Zero-copy DLPack compensated reduction (NumPy, PyTorch, JAX, SciPy CPU tensors)."""
    return py_dlpack_sum2(tensor)


def dlpack_repro_sum(tensor) -> float:
    """Zero-copy DLPack bit-exact rank-invariant reduction."""
    return py_dlpack_repro_sum(tensor)


def dlpack_dot2(x, y) -> float:
    """Zero-copy DLPack compensated dot product."""
    return py_dlpack_dot2(x, y)


def dlpack_repro_dot(x, y) -> float:
    """Zero-copy DLPack bit-exact rank-invariant dot product."""
    return py_dlpack_repro_dot(x, y)


def _preserve_shape(kernel, xs: ArrayLike) -> NDArray[np.float64]:
    arr = np.asarray(xs, dtype=np.float64)
    out = kernel(np.ascontiguousarray(arr.reshape(-1)))
    return out.reshape(arr.shape)


def _preserve_pair_shape(kernel, xs: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    arr = np.asarray(xs, dtype=np.float64)
    first, second = kernel(np.ascontiguousarray(arr.reshape(-1)))
    return first.reshape(arr.shape), second.reshape(arr.shape)


def exp_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched certified exp. The result keeps ``xs.shape``."""
    return _preserve_shape(py_exp_certified_slice, xs)


def erfcx_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched certified erfcx. The result keeps ``xs.shape``."""
    return _preserve_shape(py_erfcx_certified_slice, xs)


def erfcx_deriv_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched certified derivative of erfcx. The result keeps ``xs.shape``."""
    return _preserve_shape(py_erfcx_deriv_certified_slice, xs)


def erfcx_deriv_slice(xs: ArrayLike, ys: ArrayLike) -> NDArray[np.float64]:
    """Derivative of erfcx at ``xs``, given ``ys = erfcx(xs)``. Keeps ``xs.shape``."""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"erfcx_deriv_slice needs equal shapes, got {x.shape} and {y.shape}")
    out = py_erfcx_deriv_slice(
        np.ascontiguousarray(x.reshape(-1)), np.ascontiguousarray(y.reshape(-1))
    )
    return out.reshape(x.shape)


def phi1_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched certified phi1. The result keeps ``xs.shape``."""
    return _preserve_shape(py_phi1_certified_slice, xs)


def phi2_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched certified phi2. The result keeps ``xs.shape``."""
    return _preserve_shape(py_phi2_certified_slice, xs)


def sinpi_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched certified sin(pi x). The result keeps ``xs.shape``."""
    return _preserve_shape(py_sinpi_certified_slice, xs)


def cospi_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched certified cos(pi x). The result keeps ``xs.shape``."""
    return _preserve_shape(py_cospi_certified_slice, xs)


def sincospi_certified(x: float) -> tuple[float, float]:
    """Certified ``(sin(pi x), cos(pi x))``."""
    return py_sincospi_certified(float(x))


def sincospi_certified_slice(
    xs: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Batched ``(sin(pi x), cos(pi x))`` with the input shape preserved."""
    return _preserve_pair_shape(py_sincospi_certified_slice, xs)


def sinhc_pair_certified(x: float) -> tuple[float, float]:
    """Certified ``(sinh(x) / x, (x * cosh(x) - sinh(x)) / x**3)``."""
    return py_sinhc_pair_certified(float(x))


def sin_certified(x: float) -> float:
    """Sine of an angle in radians."""
    return py_sin_certified(float(x))


def cos_certified(x: float) -> float:
    """Cosine of an angle in radians."""
    return py_cos_certified(float(x))


def tan_certified(x: float) -> float:
    """Tangent of an angle in radians."""
    return py_tan_certified(float(x))


def sinh_certified(x: float) -> float:
    """Hyperbolic sine."""
    return py_sinh_certified(float(x))


def cosh_certified(x: float) -> float:
    """Hyperbolic cosine."""
    return py_cosh_certified(float(x))


def tanh_certified(x: float) -> float:
    """Hyperbolic tangent."""
    return py_tanh_certified(float(x))


def asinh_certified(x: float) -> float:
    """Inverse hyperbolic sine."""
    return py_asinh_certified(float(x))


def acosh_certified(x: float) -> float:
    """Inverse hyperbolic cosine, NaN below 1."""
    return py_acosh_certified(float(x))


def atanh_certified(x: float) -> float:
    """Inverse hyperbolic tangent, infinite at -1 and 1 and NaN beyond."""
    return py_atanh_certified(float(x))


def cbrt_certified(x: float) -> float:
    """Cube root."""
    return py_cbrt_certified(float(x))


def pow_certified(x: float, y: float) -> float:
    """``x**y`` with the special cases of C99."""
    return py_pow_certified(float(x), float(y))


def hypot_certified(x: float, y: float) -> float:
    """``sqrt(x**2 + y**2)`` without overflow or underflow on the way."""
    return py_hypot_certified(float(x), float(y))


def sincos_certified(x: float) -> tuple[float, float]:
    """``(sin(x), cos(x))`` from one argument reduction."""
    return py_sincos_certified(float(x))


def sinhcosh_certified(x: float) -> tuple[float, float]:
    """``(sinh(x), cosh(x))`` from one exponential."""
    return py_sinhcosh_certified(float(x))


def sin_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched :func:`sin_certified`. The result keeps ``xs.shape``."""
    return _preserve_shape(py_sin_certified_slice, xs)


def cos_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched :func:`cos_certified`. The result keeps ``xs.shape``."""
    return _preserve_shape(py_cos_certified_slice, xs)


def sinh_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched :func:`sinh_certified`. The result keeps ``xs.shape``."""
    return _preserve_shape(py_sinh_certified_slice, xs)


def cosh_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched :func:`cosh_certified`. The result keeps ``xs.shape``."""
    return _preserve_shape(py_cosh_certified_slice, xs)


def tanh_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched :func:`tanh_certified`. The result keeps ``xs.shape``."""
    return _preserve_shape(py_tanh_certified_slice, xs)


def sincos_certified_slice(
    xs: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Batched :func:`sincos_certified`. Both results keep ``xs.shape``."""
    return _preserve_pair_shape(py_sincos_certified_slice, xs)


def sinhcosh_certified_slice(
    xs: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Batched :func:`sinhcosh_certified`. Both results keep ``xs.shape``."""
    return _preserve_pair_shape(py_sinhcosh_certified_slice, xs)


def ldexp_f64(x: float, exp: int) -> float:
    """Return ``x * 2**exp`` without building an intermediate power."""
    return py_ldexp_f64(float(x), int(exp))


def atan2_certified(y: float, x: float) -> float:
    """Certified ``atan2(y, x)``."""
    return py_atan2_certified(float(y), float(x))


def asin_certified(x: float) -> float:
    """Certified ``asin(x)`` for ``abs(x) <= 1`` (NaN outside)."""
    return py_asin_certified(float(x))


def acos_certified(x: float) -> float:
    """Certified ``acos(x)`` for ``abs(x) <= 1`` (NaN outside)."""
    return py_acos_certified(float(x))


def _slice(kernel, xs: ArrayLike) -> NDArray[np.float64]:
    return _preserve_shape(kernel, xs)


def expm1_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched ``expm1_certified``. The result keeps the scalar bits."""
    return _slice(py_expm1_certified_slice, xs)


def expm1_certified_slice_parallel(xs: ArrayLike) -> NDArray[np.float64]:
    """``expm1_certified_slice`` over chunks. The bits match the serial slice."""
    return _slice(py_expm1_certified_slice_parallel, xs)


def ln1p_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched ``ln1p_certified``. The result keeps the scalar bits."""
    return _slice(py_ln1p_certified_slice, xs)


def ln1p_certified_slice_parallel(xs: ArrayLike) -> NDArray[np.float64]:
    """``ln1p_certified_slice`` over chunks. The bits match the serial slice."""
    return _slice(py_ln1p_certified_slice_parallel, xs)


def atan_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched ``atan_certified``. The result keeps the scalar bits."""
    return _slice(py_atan_certified_slice, xs)


def atan_certified_slice_parallel(xs: ArrayLike) -> NDArray[np.float64]:
    """``atan_certified_slice`` over chunks. The bits match the serial slice."""
    return _slice(py_atan_certified_slice_parallel, xs)


def asin_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched ``asin_certified``. The result keeps the scalar bits."""
    return _slice(py_asin_certified_slice, xs)


def asin_certified_slice_parallel(xs: ArrayLike) -> NDArray[np.float64]:
    """``asin_certified_slice`` over chunks. The bits match the serial slice."""
    return _slice(py_asin_certified_slice_parallel, xs)


def acos_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched ``acos_certified``. The result keeps the scalar bits."""
    return _slice(py_acos_certified_slice, xs)


def acos_certified_slice_parallel(xs: ArrayLike) -> NDArray[np.float64]:
    """``acos_certified_slice`` over chunks. The bits match the serial slice."""
    return _slice(py_acos_certified_slice_parallel, xs)


def erf_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched ``erf_certified``. The result keeps the scalar bits."""
    return _slice(py_erf_certified_slice, xs)


def erf_certified_slice_parallel(xs: ArrayLike) -> NDArray[np.float64]:
    """``erf_certified_slice`` over chunks. The bits match the serial slice."""
    return _slice(py_erf_certified_slice_parallel, xs)


def erfc_certified_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """Batched ``erfc_certified``. The result keeps the scalar bits."""
    return _slice(py_erfc_certified_slice, xs)


def erfc_certified_slice_parallel(xs: ArrayLike) -> NDArray[np.float64]:
    """``erfc_certified_slice`` over chunks. The bits match the serial slice."""
    return _slice(py_erfc_certified_slice_parallel, xs)


def atan2_certified_slice(ys: ArrayLike, xs: ArrayLike) -> NDArray[np.float64]:
    """Batched ``atan2_certified``. The result keeps the scalar bits and ``ys.shape``."""
    y = np.asarray(ys, dtype=np.float64)
    return py_atan2_certified_slice(
        np.ascontiguousarray(y.reshape(-1)),
        np.ascontiguousarray(np.asarray(xs, dtype=np.float64).reshape(-1)),
    ).reshape(y.shape)


def atan2_certified_slice_parallel(ys: ArrayLike, xs: ArrayLike) -> NDArray[np.float64]:
    """``atan2_certified_slice`` over chunks. The bits match the serial slice."""
    y = np.asarray(ys, dtype=np.float64)
    return py_atan2_certified_slice_parallel(
        np.ascontiguousarray(y.reshape(-1)),
        np.ascontiguousarray(np.asarray(xs, dtype=np.float64).reshape(-1)),
    ).reshape(y.shape)


def blue_norm2(x: ArrayLike) -> float:
    """Overflow-free Euclidean 2-norm."""
    return py_blue_norm2(_as_f64_1d(x))


def blue_norm2_rows(x: ArrayLike) -> NDArray[np.float64]:
    """Euclidean length along the last axis, with a separate scale for each row.

    For input of shape (..., d) the float64 result has shape (...,).
    A row with zero components has length zero. A vector gives a zero-dimensional
    array. Use blue_norm2 to flatten the whole input into one vector.
    """
    values = np.asarray(x, dtype=np.float64, order="C")
    if values.ndim == 0:
        raise ValueError("expected an array with a component axis")
    shape, width = values.shape[:-1], values.shape[-1]
    if width == 0:
        return np.zeros(shape, dtype=np.float64)
    return py_blue_norm2_rows(values.reshape(-1, width)).reshape(shape)


def angle_rad(x: ArrayLike, y: ArrayLike) -> float:
    """Singularity-free angle in radians between two equal-length vectors."""
    return py_angle_rad(_as_f64_1d(x), _as_f64_1d(y))


def acute_angle_rad(x: ArrayLike, y: ArrayLike) -> float:
    """Acute angle in ``[0, pi/2]`` between two equal-length directions."""
    return py_acute_angle_rad(_as_f64_1d(x), _as_f64_1d(y))


def subspace_angles_rad(q_a: ArrayLike, q_b: ArrayLike) -> NDArray[np.float64]:
    """Principal angles between orthonormal bases of shape ``(m, p)``."""
    return py_subspace_angles_rad(_as_f64_2d(q_a), _as_f64_2d(q_b))


def log1mexp(a: float) -> float:
    """Cancellation-free ``log(1 - exp(-a))`` for ``a > 0``."""
    return py_log1mexp(float(a))


def log1mexp_slice(xs: ArrayLike) -> NDArray[np.float64]:
    """``log1mexp`` on every element. The result keeps ``xs.shape`` and the scalar bits."""
    return _preserve_shape(py_log1mexp_slice, xs)


def _preserve_float32(kernel, kernel_f32, xs: ArrayLike) -> np.ndarray:
    arr = np.asarray(xs)
    if arr.dtype != np.float32:
        return _preserve_shape(kernel, arr)
    return kernel_f32(np.ascontiguousarray(arr.reshape(-1))).reshape(arr.shape)


def log_sigmoid_slice(xs: ArrayLike) -> np.ndarray:
    """``log(1 / (1 + exp(-x)))`` on every element, with its relative precision in both tails.

    A float32 array gives float32: the float64 value rounded once more. Everything else
    gives float64.
    """
    return _preserve_float32(py_log_sigmoid_slice, py_log_sigmoid_f32_slice, xs)


def sigmoid_slice(xs: ArrayLike) -> np.ndarray:
    """``1 / (1 + exp(-x))`` on every element, with the dtypes of ``log_sigmoid_slice``."""
    return _preserve_float32(py_sigmoid_slice, py_sigmoid_f32_slice, xs)


def log_sinh_positive(x: float) -> float:
    """Overflow-free ``log(sinh(x))`` for ``x > 0``."""
    return py_log_sinh_positive(float(x))


def asinc_certified(x: float) -> float:
    """Cancellation-free ``acos(x) / sqrt(1 - x * x)`` on ``(-1, 1]``."""
    return py_asinc_certified(float(x))


def asinc_deriv_certified(x: float) -> float:
    """Analytic derivative of ``asinc_certified``."""
    return py_asinc_deriv_certified(float(x))


def fast_acc_sum(xs: ArrayLike) -> float:
    """Faithfully rounded sum."""
    return py_fast_acc_sum(_as_f64_1d(xs))


def exact_sum_sign(xs: ArrayLike) -> int:
    """Exact sign of ``sum(xs)``: ``-1``, ``0``, or ``+1``."""
    return py_exact_sum_sign(_as_f64_1d(xs))


def fab_sum(xs: ArrayLike, block_size: int = 64) -> float:
    """Block compensated sum. ``block_size`` defaults to 64."""
    return py_fab_sum(_as_f64_1d(xs), int(block_size))


def welford_stats(xs: ArrayLike) -> tuple[int, float, float, float, float]:
    """Return ``(count, mean, m2, variance_pop, variance_sample)``."""
    return py_welford_stats(_as_f64_1d(xs))


def chan_merge(
    a_count: int,
    a_mean: float,
    a_m2: float,
    b_count: int,
    b_mean: float,
    b_m2: float,
) -> tuple[int, float, float]:
    """Merge two Welford states into ``(count, mean, m2)``."""
    return py_chan_merge(
        int(a_count),
        float(a_mean),
        float(a_m2),
        int(b_count),
        float(b_mean),
        float(b_m2),
    )


def ruiz_equilibrate(
    a: ArrayLike,
    max_iters: int = 100,
    tol: float = 1e-12,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], int]:
    """Two-sided Ruiz equilibration. Does not modify ``a``.

    A matrix with a NaN or an infinity gives NaN in every array and 0 iterations.
    """
    eq, dr, dc, iters = py_ruiz_equilibrate(_as_f64_2d(a), int(max_iters), float(tol))
    return eq, dr, dc, int(iters)


def solve_quadratic_real(a: float, b: float, c: float) -> tuple[float, float] | None:
    """Real roots ``(lo, hi)`` of ``a x^2 + b x + c``, or None if none exist."""
    return py_solve_quadratic_real(float(a), float(b), float(c))


def kahan_triangle_area(a: float, b: float, c: float) -> float:
    """Triangle area, stable for needle-shaped side lengths."""
    return py_kahan_triangle_area(float(a), float(b), float(c))


def comp_horner(coeffs: ArrayLike, x: float) -> float:
    """Compensated Horner evaluation. ``coeffs[0]`` is the leading coefficient."""
    return py_comp_horner(_as_f64_1d(coeffs), float(x))


def comp_clenshaw(coeffs: ArrayLike, x: float) -> tuple[float, float]:
    """Compensated Clenshaw value and a nonnegative forward-error bound."""
    return py_comp_clenshaw(_as_f64_1d(coeffs), float(x))


def robust_complex_div(ar: float, ai: float, br: float, bi: float) -> tuple[float, float]:
    """Overflow-safe ``(ar + i ai) / (br + i bi)``."""
    return py_robust_complex_div(float(ar), float(ai), float(br), float(bi))


def safe_givens(f: float, g: float) -> tuple[float, float, float]:
    """Overflow-safe Givens rotation ``(c, s, r)``."""
    return py_safe_givens(float(f), float(g))


def mgs2_reorthogonalize(q: ArrayLike) -> tuple[NDArray[np.float64], int]:
    """Reorthogonalized modified Gram-Schmidt on a row-major ``(m, k)`` basis.

    A column with a NaN or an infinity and every column after it are all NaN. The rank counts
    only the columns before them.
    """
    return py_mgs2_reorthogonalize(_as_f64_2d(q))


def sym_gev_exact_residual(
    a: ArrayLike, b: ArrayLike, x: ArrayLike, lam: ArrayLike
) -> NDArray[np.float64]:
    """Exact residual ``A @ X - B @ X @ diag(lam)``, rounded once.

    ``X`` is row-major ``(n, m)`` and ``lam`` has length ``m``.
    """
    return py_sym_gev_exact_residual(
        _as_f64_2d(a), _as_f64_2d(b), _as_f64_2d(x), _as_f64_1d(lam)
    )


def sym_gev_exact_rayleigh(
    a: ArrayLike, b: ArrayLike, x: ArrayLike
) -> tuple[float, float, float]:
    """Exact Rayleigh quotient ``(lambda, x^T A x, x^T B x)``."""
    lam, xax, xbx = py_sym_gev_exact_rayleigh(_as_f64_2d(a), _as_f64_2d(b), _as_f64_1d(x))
    return float(lam), float(xax), float(xbx)


def sym_gev_b_orthonormalize(
    b: ArrayLike, x: ArrayLike
) -> tuple[NDArray[np.float64], float]:
    """Two-pass ``B``-orthonormalization of a row-major ``(n, m)`` basis.

    Returns the orthonormal basis and ``max |x_i^T B x_j - delta_ij|``.
    """
    x_orth, err = py_sym_gev_b_orthonormalize(_as_f64_2d(b), _as_f64_2d(x))
    return x_orth, float(err)


def sym_gev_subset_refine(
    a: ArrayLike,
    b: ArrayLike,
    x: ArrayLike,
    lam: ArrayLike,
    max_iters: int = 4,
    tol: float = 1e-13,
) -> dict[str, Any]:
    """Refine selected symmetric definite eigenpairs. ``X`` is row-major ``(n, m)``."""
    return py_sym_gev_subset_refine(
        _as_f64_2d(a),
        _as_f64_2d(b),
        _as_f64_2d(x),
        _as_f64_1d(lam),
        int(max_iters),
        float(tol),
    )


def sym_gev_subset_refine_block2(
    a: ArrayLike,
    s11: ArrayLike,
    l11: ArrayLike,
    d_scale: ArrayLike,
    x: ArrayLike,
    lam: ArrayLike,
    max_iters: int = 4,
    tol: float = 1e-13,
) -> dict[str, Any]:
    """Refine eigenpairs for ``B = blkdiag(S11, S11)`` with ``n = 2 * nb``.

    ``l11`` is the lower Cholesky factor of ``D_s @ S11 @ D_s``. ``X`` is
    row-major ``(n, m)``. The report matches ``sym_gev_subset_refine``.
    """
    return py_sym_gev_subset_refine_block2(
        _as_f64_2d(a),
        _as_f64_2d(s11),
        _as_f64_2d(l11),
        _as_f64_1d(d_scale),
        _as_f64_2d(x),
        _as_f64_1d(lam),
        int(max_iters),
        float(tol),
    )


def ogita_aishima_sygev_refine(
    a: ArrayLike,
    b: ArrayLike,
    x: ArrayLike,
    lam: ArrayLike,
    max_iters: int = 8,
    tol: float = 1e-13,
) -> dict[str, Any]:
    """Full-spectrum Ogita-Aishima refinement. ``X`` is row-major ``(n, n)``."""
    return py_ogita_aishima_sygev_refine(
        _as_f64_2d(a),
        _as_f64_2d(b),
        _as_f64_2d(x),
        _as_f64_1d(lam),
        int(max_iters),
        float(tol),
    )


def spd_solve_refine(
    a: ArrayLike,
    b: ArrayLike,
    max_iters: int = 4,
    tol: float = 1e-14,
) -> tuple[NDArray[np.float64], int, float]:
    """Solve ``A X = B`` by equilibrated Cholesky and exact-residual refinement.

    ``b`` may be ``(n,)`` or ``(n, nrhs)``. The solution has the same shape.
    """
    aa = _as_f64_2d(a)
    bb = np.ascontiguousarray(b, dtype=np.float64)
    if bb.ndim == 1:
        solved, iters, err = py_spd_solve_refine(
            aa, bb.reshape(-1, 1), int(max_iters), float(tol)
        )
        return np.reshape(solved, (-1,)), int(iters), float(err)
    if bb.ndim != 2:
        raise ValueError(f"expected 1D or 2D array, got {bb.ndim}D")
    solved, iters, err = py_spd_solve_refine(aa, bb, int(max_iters), float(tol))
    return solved, int(iters), float(err)


__all__ = [
    "OrderedF64",
    "__version__",
    "acos_certified",
    "acos_certified_slice",
    "acos_certified_slice_parallel",
    "asin_certified_slice",
    "asin_certified_slice_parallel",
    "atan2_certified_slice",
    "atan2_certified_slice_parallel",
    "atan_certified_slice",
    "atan_certified_slice_parallel",
    "erf_certified_slice",
    "erf_certified_slice_parallel",
    "erfc_certified_slice",
    "erfc_certified_slice_parallel",
    "expm1_certified_slice",
    "expm1_certified_slice_parallel",
    "ln1p_certified_slice",
    "ln1p_certified_slice_parallel",
    "acute_angle_rad",
    "angle_rad",
    "asin_certified",
    "asinc_certified",
    "asinc_deriv_certified",
    "atan2_certified",
    "atan_certified",
    "binary128_add",
    "binary128_dot",
    "binary128_format",
    "binary128_from_f64",
    "binary128_parse",
    "binary128_sum",
    "blue_norm2",
    "blue_norm2_rows",
    "centered_crt_gemm_i64",
    "chan_merge",
    "comp_clenshaw",
    "comp_horner",
    "cospi_certified",
    "cospi_certified_slice",
    "sin_certified",
    "cos_certified",
    "tan_certified",
    "sinh_certified",
    "cosh_certified",
    "tanh_certified",
    "asinh_certified",
    "acosh_certified",
    "atanh_certified",
    "cbrt_certified",
    "pow_certified",
    "hypot_certified",
    "sincos_certified",
    "sinhcosh_certified",
    "sin_certified_slice",
    "cos_certified_slice",
    "sinh_certified_slice",
    "cosh_certified_slice",
    "tanh_certified_slice",
    "sincos_certified_slice",
    "sinhcosh_certified_slice",
    "csr_dot2_residual",
    "dispatcher_reset",
    "dispatcher_set_policy",
    "dispatcher_stats",
    "dlpack_dot2",
    "dlpack_repro_dot",
    "dlpack_repro_sum",
    "dlpack_sum2",
    "dot2",
    "dot2_rows",
    "dot2_dekker",
    "dot_bf16",
    "dot_f16",
    "dot_k",
    "erf_certified",
    "erfc_certified",
    "erfcx_certified",
    "erfcx_certified_slice",
    "erfcx_deriv_certified",
    "erfcx_deriv_certified_slice",
    "erfcx_deriv_slice",
    "exact_dot",
    "exact_fma",
    "exact_gemm",
    "exact_sum",
    "exact_sum_sign",
    "exp_certified",
    "exp_certified_slice",
    "expm1_certified",
    "fab_sum",
    "fast_acc_sum",
    "gemm_bf16",
    "gemm_dot2",
    "gemm_exact_residual",
    "gemm_f16",
    "gemv_dot2",
    "goal_cert_gp_posterior",
    "goal_cert_pcg_refine",
    "goal_cert_unfinished_queries",
    "gram_upper_f64_simd",
    "gram_upper_ozaki_ii",
    "gram_upper_u64",
    "half_minus_atan_over_pi",
    "hardware_topology",
    "kahan_triangle_area",
    "lambert_w0_certified",
    "lambert_wm1_certified",
    "ldexp_f64",
    "ln1p_certified",
    "ln_certified",
    "ln_certified_slice",
    "ln_fast",
    "ln_fast_slice",
    "log10_certified",
    "log1mexp",
    "log2_certified",
    "log1mexp_slice",
    "log_sigmoid_slice",
    "sigmoid_slice",
    "log_add_exp_certified",
    "log_sinh_positive",
    "log_softmax_rows",
    "log_sum_exp_certified",
    "log_sum_exp_rows",
    "mean2",
    "mean2_by",
    "mean2_rows",
    "mgs2_reorthogonalize",
    "ogita_aishima_sygev_refine",
    "one_minus_sum",
    "ozaki2_dot",
    "ozaki2_gemm",
    "phi1_certified",
    "phi1_certified_slice",
    "phi2_certified",
    "phi2_certified_slice",
    "repro_dot",
    "repro_sum",
    "repro_sum_bf16",
    "repro_sum_f16",
    "robust_complex_div",
    "ruiz_equilibrate",
    "safe_givens",
    "sincospi_certified",
    "sincospi_certified_slice",
    "sinhc_pair_certified",
    "sinpi_certified",
    "sinpi_certified_slice",
    "solve_quadratic_real",
    "spd_solve_refine",
    "subspace_angles_rad",
    "sum2",
    "sum2_rows",
    "sum_bf16",
    "sum_f16",
    "sum_k",
    "sym_gev_b_orthonormalize",
    "sym_gev_exact_rayleigh",
    "sym_gev_exact_residual",
    "sym_gev_subset_refine",
    "sym_gev_subset_refine_block2",
    "unit_roundoff",
    "verify_no_fp_contraction",
    "welford_stats",
]

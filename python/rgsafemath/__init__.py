"""rgsafemath: certified compensated floating-point, Ozaki-II, and Sollya elementary kernels."""

from __future__ import annotations

import numpy as np

from ._rgsafemath import (
    __version__,
    py_atan_certified,
    py_cospi_certified,
    py_csr_dot2_residual,
    py_dlpack_dot2,
    py_dlpack_repro_dot,
    py_dlpack_repro_sum,
    py_dlpack_sum2,
    py_dot2,
    py_dot2_dekker,
    py_dot_bf16,
    py_dot_f16,
    py_dot_k,
    py_erf_certified,
    py_erfc_certified,
    py_erfcx_certified,
    py_exact_dot,
    py_exact_fma,
    py_exact_sum,
    py_exp_certified,
    py_expm1_certified,
    py_gemm_bf16,
    py_gemm_dot2,
    py_gemm_f16,
    py_gemv_dot2,
    py_gram_upper_f64_simd,
    py_gram_upper_ozaki_ii,
    py_gram_upper_u64,
    py_half_minus_atan_over_pi,
    py_lambert_w0_certified,
    py_lambert_wm1_certified,
    py_ln1p_certified,
    py_ln_certified,
    py_log_add_exp_certified,
    py_log_sum_exp_certified,
    py_one_minus_sum,
    py_ozaki2_dot,
    py_ozaki2_gemm,
    py_phi1_certified,
    py_phi2_certified,
    py_repro_dot,
    py_repro_sum,
    py_repro_sum_bf16,
    py_repro_sum_f16,
    py_sinpi_certified,
    py_sum2,
    py_sum_bf16,
    py_sum_f16,
    py_sum_k,
    py_unit_roundoff,
    py_verify_no_fp_contraction,
)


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


def sum_k(values, k: int = 3) -> float:
    return py_sum_k(_as_f64_1d(values), int(k))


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


def ln1p_certified(t: float) -> float:
    return py_ln1p_certified(float(t))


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


__all__ = [
    "__version__",
    "atan_certified",
    "cospi_certified",
    "csr_dot2_residual",
    "dlpack_dot2",
    "dlpack_repro_dot",
    "dlpack_repro_sum",
    "dlpack_sum2",
    "dot2",
    "dot2_dekker",
    "dot_bf16",
    "dot_f16",
    "dot_k",
    "erf_certified",
    "erfc_certified",
    "erfcx_certified",
    "exact_dot",
    "exact_fma",
    "exact_sum",
    "exp_certified",
    "expm1_certified",
    "gemm_bf16",
    "gemm_dot2",
    "gemm_f16",
    "gemv_dot2",
    "gram_upper_f64_simd",
    "gram_upper_ozaki_ii",
    "gram_upper_u64",
    "half_minus_atan_over_pi",
    "lambert_w0_certified",
    "lambert_wm1_certified",
    "ln1p_certified",
    "ln_certified",
    "log_add_exp_certified",
    "log_sum_exp_certified",
    "one_minus_sum",
    "ozaki2_dot",
    "ozaki2_gemm",
    "phi1_certified",
    "phi2_certified",
    "repro_dot",
    "repro_sum",
    "repro_sum_bf16",
    "repro_sum_f16",
    "sinpi_certified",
    "sum2",
    "sum_bf16",
    "sum_f16",
    "sum_k",
    "unit_roundoff",
    "verify_no_fp_contraction",
]

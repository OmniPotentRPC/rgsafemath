"""Types of the Python package rgsafemath. The documentation is that of the compiled module."""

from typing import Any, Literal, TypeAlias, TypedDict, final, type_check_only

import numpy as np
from numpy.typing import ArrayLike, NDArray

__version__: str

ExactBackend: TypeAlias = Literal[
    "auto",
    "bounded_limbs",
    "sparse_panel",
    "output_lattice_crt",
    "output_lattice_sparse_low_byte",
]
CenterModeName: TypeAlias = Literal["zero", "fp32", "fp64", "mean", "mean_fp32", "mean_fp64"]
DispatchPolicyName: TypeAlias = Literal[
    "analytical", "analytical_only", "bayesian_lcb", "lcb", "thompson"
]

@type_check_only
class AssignmentReport(TypedDict):
    rows: list[int]
    columns: list[int]
    total: float
    unique: bool | None
    solver: Literal["kuhn_munkres", "shortest_paths"]
    row_duals: list[float] | None
    column_duals: list[float] | None

@type_check_only
class GevRefineReport(TypedDict):
    x: NDArray[np.float64]
    lam: NDArray[np.float64]
    iters_used: int
    max_rel_residual: float
    max_b_orth_err: float
    weyl_eig_bounds: NDArray[np.float64]
    kato_temple_bounds: NDArray[np.float64]
    converged: bool

# Functions of numbers

def acos_certified(x: float) -> float:
    """Arc cosine of ``x`` in radians. It is NaN outside of ``[-1, 1]``."""

def acosh_certified(x: float) -> float:
    """Inverse hyperbolic cosine of ``x``, NaN below 1."""

def asin_certified(x: float) -> float:
    """Arc sine of ``x`` in radians. It is NaN outside of ``[-1, 1]``."""

def asinc_certified(x: float) -> float:
    """``acos(x) / sqrt(1 - x**2)`` for ``-1 < x <= 1``, with the limit 1 at ``x = 1``."""

def asinc_deriv_certified(x: float) -> float:
    """Derivative of ``asinc_certified``, with the limit -1/3 at ``x = 1``."""

def asinh_certified(x: float) -> float:
    """Inverse hyperbolic sine of ``x``."""

def atan2_certified(y: float, x: float) -> float:
    """Angle of the point ``(x, y)`` in radians, from -pi to pi."""

def atan_certified(x: float) -> float:
    """Arc tangent of ``x`` in radians."""

def atanh_certified(x: float) -> float:
    """Inverse hyperbolic tangent of ``x``, infinite at -1 and 1 and NaN beyond."""

def cbrt_certified(x: float) -> float:
    """Cube root of ``x``."""

def chan_merge(
    a_count: int, a_mean: float, a_m2: float, b_count: int, b_mean: float, b_m2: float
) -> tuple[int, float, float]:
    """Merges the statistics of two samples into those of all their values."""

def cos_certified(x: float) -> float:
    """Cosine of ``x`` in radians."""

def cosh_certified(x: float) -> float:
    """Hyperbolic cosine of ``x``."""

def cospi_certified(x: float) -> float:
    """``cos(pi * x)``, exactly zero for ``x`` halfway between two integers."""

def sin_deg_certified(deg: float) -> float:
    """Certified sine of ``deg`` in degrees with exact quadrant and 30-degree reduction."""

def cos_deg_certified(deg: float) -> float:
    """Certified cosine of ``deg`` in degrees with exact quadrant and 30-degree reduction."""

def sincos_deg_certified(deg: float) -> tuple[float, float]:
    """Certified ``(sin_deg, cos_deg)`` of ``deg`` in degrees from one exact reduction."""

def erf_certified(x: float) -> float:
    """Error function ``erf(x)``."""

def erfc_certified(x: float) -> float:
    """Complementary error function ``1 - erf(x)``, down to the smallest subnormal number."""

def erfcx_certified(x: float) -> float:
    """Scaled complementary error function ``exp(x**2) * erfc(x)``."""

def erfcx_deriv_certified(x: float) -> float:
    """Derivative ``2 * x * erfcx(x) - 2 / sqrt(pi)`` of ``erfcx``, without its cancellation."""

def exact_fma(a: float, b: float, c: float) -> float:
    """``a * b + c`` with a single rounding, also on a machine without such an instruction."""

def exp_certified(x: float) -> float:
    """Exponential function ``e**x``, subnormal results included."""

def expm1_certified(x: float) -> float:
    """``exp(x) - 1`` without cancellation near zero."""

def half_minus_atan_over_pi(t: float) -> float:
    """Upper tail ``0.5 - atan(t) / pi`` of the Cauchy distribution, also for a very large ``t``."""

def hypot_certified(x: float, y: float) -> float:
    """``sqrt(x**2 + y**2)`` without overflow or underflow on the way."""

def kahan_triangle_area(a: float, b: float, c: float) -> float:
    """Area of the triangle with the side lengths ``a``, ``b`` and ``c``, also for a needle."""

def lambert_w0_certified(z: float) -> float:
    """Principal branch of the Lambert function: ``w * exp(w) = z`` for ``z >= -1/e``."""

def lambert_wm1_certified(z: float) -> float:
    """Branch -1 of the Lambert function: ``w * exp(w) = z`` with ``w <= -1`` for
    ``-1/e <= z < 0``.
    """

def ldexp_f64(x: float, exp: int) -> float:
    """``x * 2**exp`` with a single rounding. An overflow gives an infinity."""

def ln1p_certified(t: float) -> float:
    """``ln(1 + t)`` without cancellation near zero."""

def ln_certified(x: float) -> float:
    """Natural logarithm of ``x``, subnormal arguments included."""

def ln_fast(x: float) -> float:
    """Natural logarithm of ``x`` with a shorter series than ``ln_certified``."""

def log10_certified(x: float) -> float:
    """Logarithm of ``x`` to the base 10, exact for the powers of ten from 1 to 1e22."""

def log1mexp(a: float) -> float:
    """``ln(1 - exp(-a))`` for ``a > 0`` without cancellation."""

def log2_certified(x: float) -> float:
    """Logarithm of ``x`` to the base 2, exact for the powers of two."""

def log_add_exp_certified(a: float, b: float) -> float:
    """``ln(exp(a) + exp(b))`` without overflow."""

def log_sinh_positive(x: float) -> float:
    """``ln(sinh(x))`` for ``x > 0`` without overflow."""

def phi1_certified(x: float) -> float:
    """``(exp(x) - 1) / x``, with the limit 1 at zero."""

def phi2_certified(x: float) -> float:
    """``(exp(x) - 1 - x) / x**2``, with the limit 1/2 at zero."""

def pow_certified(x: float, y: float) -> float:
    """``x**y`` with the special cases of C99."""

def robust_complex_div(ar: float, ai: float, br: float, bi: float) -> tuple[float, float]:
    """Real and imaginary part of ``(ar + 1j * ai) / (br + 1j * bi)``, without overflow on the
    way.
    """

def safe_givens(f: float, g: float) -> tuple[float, float, float]:
    """Givens rotation ``(c, s, r)`` with ``c * f + s * g = r`` and ``c * g - s * f = 0``."""

def sin_certified(x: float) -> float:
    """Sine of ``x`` in radians."""

def sincos_certified(x: float) -> tuple[float, float]:
    """``(sin(x), cos(x))`` from one argument reduction, with the bits of ``sin_certified`` and
    ``cos_certified``.
    """

def sincospi_certified(x: float) -> tuple[float, float]:
    """``(sin(pi * x), cos(pi * x))`` with the bits of ``sinpi_certified`` and
    ``cospi_certified``.
    """

def sinh_certified(x: float) -> float:
    """Hyperbolic sine of ``x``."""

def sinhc_pair_certified(x: float) -> tuple[float, float]:
    """``(sinh(x) / x, (x * cosh(x) - sinh(x)) / x**3)``, with the limits 1 and 1/3 at zero."""

def sinhcosh_certified(x: float) -> tuple[float, float]:
    """``(sinh(x), cosh(x))`` from one exponential, with the bits of ``sinh_certified`` and
    ``cosh_certified``.
    """

def sinpi_certified(x: float) -> float:
    """``sin(pi * x)``, exactly zero for an integer ``x``."""

def solve_assignment(
    costs: ArrayLike,
    *,
    objective: Literal["minimize", "maximize"] = "minimize",
    solver: Literal["crossover", "kuhn_munkres", "shortest_paths"] = "crossover",
    crossover_from: int = 98,
    detail: Literal["matching", "uniqueness", "certificate"] = "matching",
    non_finite: Literal["reject", "forbid"] = "reject",
    stall: Literal["refuse", "fallback"] = "fallback",
    guard: Literal["repair", "preserve"] = "repair",
) -> AssignmentReport:
    """Matching of the rows of ``costs`` to distinct columns."""

def solve_quadratic_real(a: float, b: float, c: float) -> tuple[float, float] | None:
    """Real solutions ``(low, high)`` of ``a * x**2 + b * x + c = 0``, or None without any."""

def tan_certified(x: float) -> float:
    """Tangent of ``x`` in radians."""

def tanh_certified(x: float) -> float:
    """Hyperbolic tangent of ``x``."""

def unit_roundoff() -> float:
    """Unit roundoff of a Python float, ``2**-53``."""

def verify_no_fp_contraction() -> bool:
    """True if this build keeps the rounding errors that the exact transformations rely on."""

# Functions of each element of an array

def acos_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``acos_certified`` of each element of ``xs``."""

def acos_certified_slice_parallel(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``acos_certified_slice`` on several threads, with the same bits."""

def asin_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``asin_certified`` of each element of ``xs``."""

def asin_certified_slice_parallel(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``asin_certified_slice`` on several threads, with the same bits."""

def atan2_certified_slice(
    ys: ArrayLike, xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``atan2_certified`` of each pair of elements of ``ys`` and ``xs``, which have equal
    shapes.
    """

def atan2_certified_slice_parallel(
    ys: ArrayLike, xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``atan2_certified_slice`` on several threads, with the same bits."""

def atan_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``atan_certified`` of each element of ``xs``."""

def atan_certified_slice_parallel(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``atan_certified_slice`` on several threads, with the same bits."""

def cos_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``cos_certified`` of each element of ``xs``."""

def cosh_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``cosh_certified`` of each element of ``xs``."""

def cospi_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``cospi_certified`` of each element of ``xs``."""

def erf_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``erf_certified`` of each element of ``xs``."""

def erf_certified_slice_parallel(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``erf_certified_slice`` on several threads, with the same bits."""

def erfc_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``erfc_certified`` of each element of ``xs``."""

def erfc_certified_slice_parallel(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``erfc_certified_slice`` on several threads, with the same bits."""

def erfcx_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``erfcx_certified`` of each element of ``xs``."""

def erfcx_deriv_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``erfcx_deriv_certified`` of each element of ``xs``."""

def erfcx_deriv_slice(
    xs: ArrayLike, ys: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Derivative of ``erfcx`` at each element of ``xs``, given
    ``ys = erfcx_certified_slice(xs)``.
    """

def exp_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``exp_certified`` of each element of ``xs``."""

def expm1_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``expm1_certified`` of each element of ``xs``."""

def expm1_certified_slice_parallel(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``expm1_certified_slice`` on several threads, with the same bits."""

def ln1p_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``ln1p_certified`` of each element of ``xs``."""

def ln1p_certified_slice_parallel(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``ln1p_certified_slice`` on several threads, with the same bits."""

def ln_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``ln_certified`` of each element of ``xs``."""

def ln_fast_slice(xs: ArrayLike, *, out: NDArray[np.float64] | None = None) -> NDArray[np.float64]:
    """``ln_fast`` of each element of ``xs``."""

def log1mexp_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``log1mexp`` of each element of ``xs``."""

def log_sigmoid_slice(
    xs: ArrayLike, *, out: NDArray[np.floating[Any]] | None = None
) -> NDArray[np.floating[Any]]:
    """``log(1 / (1 + exp(-x)))`` of each element of ``xs``, keeping relative precision in both
    tails.
    """

def phi1_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``phi1_certified`` of each element of ``xs``."""

def phi2_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``phi2_certified`` of each element of ``xs``."""

def sigmoid_slice(
    xs: ArrayLike, *, out: NDArray[np.floating[Any]] | None = None
) -> NDArray[np.floating[Any]]:
    """``1 / (1 + exp(-x))`` of each element of ``xs``, with the dtypes of ``log_sigmoid_slice``."""

def sin_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``sin_certified`` of each element of ``xs``."""

def sincos_certified_slice(
    xs: ArrayLike, *, out: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``sin_certified`` and ``cos_certified`` of each element of ``xs``."""

def sincospi_certified_slice(
    xs: ArrayLike, *, out: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``sinpi_certified`` and ``cospi_certified`` of each element of ``xs``."""

def sinh_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``sinh_certified`` of each element of ``xs``."""

def sinhcosh_certified_slice(
    xs: ArrayLike, *, out: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``sinh_certified`` and ``cosh_certified`` of each element of ``xs``."""

def sinpi_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``sinpi_certified`` of each element of ``xs``."""

def tanh_certified_slice(
    xs: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``tanh_certified`` of each element of ``xs``."""

# Sums, dot products and other reductions

def acute_angle_rad(x: ArrayLike, y: ArrayLike) -> float:
    """Angle between the lines along ``x`` and ``y`` in radians, from 0 to pi/2."""

def angle_rad(x: ArrayLike, y: ArrayLike) -> float:
    """Angle between the vectors ``x`` and ``y`` in radians, accurate also for nearly parallel
    ones.
    """

def blue_norm2(x: ArrayLike) -> float:
    """Euclidean length of ``x`` without overflow or underflow on the way."""

def blue_norm2_rows(x: ArrayLike, *, out: NDArray[np.float64] | None = None) -> NDArray[np.float64]:
    """Euclidean length of each row of ``x``, that is along its last axis."""

def blue_norm2_tuned(
    x: ArrayLike,
    twosum_prefix: int = 256,
    norm_tail: int = 1,
    *,
    share: int = 0,
    proof: int = 0,
    merge: int = 0,
    workers: int = 0,
    parallel_from: int = 16384,
    block_elems: int = 0,
    prefetch_bytes: int = 0,
    prefetch: int = 0,
    lane_split: int = 0,
) -> float:
    """Certified Euclidean length of ``x`` with a selectable schedule and tail."""

def comp_clenshaw(coeffs: ArrayLike, x: float) -> tuple[float, float]:
    """Value at ``x`` of the Chebyshev series with the coefficients ``coeffs``, that of ``T_0``
    first.
    """

def comp_horner(coeffs: ArrayLike, x: float) -> float:
    """Value at ``x`` of the polynomial whose coefficients are ``coeffs``, the leading one first."""

def dot2(x: ArrayLike, y: ArrayLike) -> float:
    """Compensated dot product of ``x`` and ``y``: as accurate as in twice the precision."""

def dot2_dekker(x: ArrayLike, y: ArrayLike) -> float:
    """Compensated dot product of ``x`` and ``y`` without a fused multiply-add."""

def dot2_rows(
    x: ArrayLike, y: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Compensated ``dot2`` of each matching row of ``x`` and ``y``."""

def dot2_tuned(
    x: ArrayLike,
    y: ArrayLike,
    twosum_prefix: int = 256,
    norm_tail: int = 1,
    *,
    share: int = 0,
    proof: int = 0,
    merge: int = 0,
    workers: int = 0,
    parallel_from: int = 16384,
    block_elems: int = 0,
    prefetch_bytes: int = 0,
    prefetch: int = 0,
    lane_split: int = 0,
) -> float:
    """Certified dot product of ``x`` and ``y`` with a selectable schedule and tail."""

def dot2_tuned_floor(
    x: ArrayLike,
    y: ArrayLike,
    twosum_prefix: int = 256,
    norm_tail: int = 1,
    *,
    share: int = 0,
    proof: int = 0,
    merge: int = 0,
    workers: int = 0,
    parallel_from: int = 16384,
    block_elems: int = 0,
    prefetch_bytes: int = 0,
    prefetch: int = 0,
    lane_split: int = 0,
    product_floor: int = 3,
) -> float:
    """Certified dot product of ``x`` and ``y`` with a selectable schedule and product floor."""

def dot_bf16(a: ArrayLike, b: ArrayLike) -> float:
    """Compensated dot product of bfloat16 numbers, given by their bits or as bfloat16 arrays."""

def dot_f16(a: ArrayLike, b: ArrayLike) -> float:
    """Compensated dot product of ``a`` and ``b``, which are converted to float16 first."""

def dot_k(x: ArrayLike, y: ArrayLike, k: int = 3) -> float:
    """Dot product of ``x`` and ``y`` as accurate as in ``k`` times the precision."""

def exact_dot(x: ArrayLike, y: ArrayLike) -> float:
    """Exact dot product of ``x`` and ``y``, rounded once to the nearest number."""

def exact_dot3(a: ArrayLike, b: ArrayLike, c: ArrayLike) -> float:
    """Exact 3-factor dot product of ``a``, ``b``, and ``c``, rounded once to the nearest number."""

def entropy_bits_certified(weights: ArrayLike, miller_madow: bool = False) -> float:
    """Rank-invariant certified Shannon entropy in bits, with optional Miller-Madow correction."""

def pebay_cov_stats(
    x: ArrayLike, y: ArrayLike
) -> tuple[int, float, float, float, float, float, float]:
    """Cancellation-free two-pass Pebay covariance and Pearson correlation of ``x`` and ``y``."""

def lag1_autocorr_certified(xs: ArrayLike) -> float:
    """Certified lag-1 autocorrelation computed via cancellation-free Pebay covariance."""

def brier_score_certified(probs: ArrayLike, outcomes: ArrayLike) -> float:
    """Rank-invariant certified Brier score ``sum((p - y)**2) / n``."""

def log_loss_certified(probs: ArrayLike, outcomes: ArrayLike, eps: float = 1e-15) -> float:
    """Rank-invariant certified binary log-loss with optional probability clipping."""

def exact_sum(values: ArrayLike) -> float:
    """Exact sum of ``values``, rounded once to the nearest number."""

def exact_sum_sign(xs: ArrayLike) -> int:
    """Sign of the exact sum of ``xs``: -1, 0 or 1. With a NaN it is 0."""

def fab_sum(xs: ArrayLike, block_size: int = 64) -> float:
    """Sum of ``xs`` with compensation between blocks of ``block_size`` numbers only."""

def fast_acc_sum(xs: ArrayLike) -> float:
    """Sum of ``xs`` from its exact value, also if nearly everything cancels."""

def log_sum_exp_certified(xs: ArrayLike) -> float:
    """``ln(sum(exp(xs)))`` without overflow."""

def log_softmax_rows(
    values: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Certified log-softmax of each row of ``values`` along the last axis."""

def log_sum_exp_rows(
    values: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Certified ``log_sum_exp_certified`` of each row of ``values`` along the last axis."""

def mean2(values: ArrayLike) -> float:
    """Mean of ``values`` with one rounding of the ``sum2`` pair over the count."""

def mean2_by(values: ArrayLike, count: float) -> float:
    """Mean of ``values`` divided by an explicit ``count``. A zero count returns NaN."""

def mean2_rows(
    values: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Compensated ``mean2`` of each row of ``values`` along the last axis."""

def one_minus_sum(probs: ArrayLike) -> float:
    """``1 - sum(probs)`` with a compensated sum, which keeps the digits of a small difference."""

def repro_dot(x: ArrayLike, y: ArrayLike) -> float:
    """Exact dot product of ``x`` and ``y``, rounded once to the nearest number."""

def repro_dot_rows(
    x: ArrayLike, y: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Exact ``repro_dot`` of each matching row of ``x`` and ``y``."""

def repro_dot_rows_broadcast(
    rows: ArrayLike, partner: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Exact ``repro_dot`` of each row of ``rows`` with a 1-D vector ``partner``."""

def repro_sum(xs: ArrayLike) -> float:
    """Exact sum of ``xs``, rounded once to the nearest number."""

def repro_sum_bf16(bits: ArrayLike) -> float:
    """Exact sum of bfloat16 numbers, given by their bits or as a bfloat16 array, rounded once."""

def repro_sum_f16(arr: ArrayLike) -> float:
    """Exact sum of the elements of ``arr``, which are converted to float16 first, rounded once."""

def sum2(values: ArrayLike) -> float:
    """Compensated sum of ``values``: as accurate as in twice the precision, rounded at the end."""

def sum2_rows(
    values: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Compensated ``sum2`` of each row of ``values`` along the last axis."""

def sum_bf16(bits: ArrayLike) -> float:
    """Compensated sum of bfloat16 numbers, given by their bits or as a bfloat16 array."""

def sum_f16(arr: ArrayLike) -> float:
    """Compensated sum of the elements of ``arr``, which are converted to float16 first."""

def sum_k(values: ArrayLike, k: int = 3) -> float:
    """Sum of ``values`` as accurate as in ``k`` times the precision, rounded at the end."""

def welford_stats(xs: ArrayLike) -> tuple[int, float, float, float, float]:
    """Number, mean and variances of ``xs`` without the cancellation of the textbook formula."""

def weighted_welford_stats(
    xs: ArrayLike, ws: ArrayLike
) -> tuple[int, float, float, float, float, float, float, float, float]:
    """Weighted count, weight sums, mean, variances, effective sample size and standard error of
    ``xs`` with non-negative weights ``ws``.
    """

def weighted_chan_merge(
    a_count: int,
    a_w_sum: float,
    a_w_sum2: float,
    a_mean: float,
    a_m2: float,
    b_count: int,
    b_w_sum: float,
    b_w_sum2: float,
    b_mean: float,
    b_m2: float,
) -> tuple[int, float, float, float, float]:
    """Merges two weighted Welford states into those of their combined sample."""

def flyvbjerg_petersen_certified_se(xs: ArrayLike) -> tuple[int, int, float, float, float, float]:
    """Certified Flyvbjerg-Petersen blocking plateau estimate for the time series ``xs``."""

def suffix_scatter_equilibration(xs: ArrayLike) -> tuple[int, int, float, float, float]:
    """Burn-in index and stationary tail statistics of ``xs`` minimizing suffix standard error."""

def l1_distance_certified(x: ArrayLike, y: ArrayLike) -> float:
    """Rank-invariant L1 distance ``sum(abs(x - y))`` without cancellation."""

def lp_norm_certified(x: ArrayLike, p: float) -> float:
    """Overflow- and underflow-free rank-invariant Lp norm of ``x`` for ``p > 0``."""

def lp_distance_certified(x: ArrayLike, y: ArrayLike, p: float) -> float:
    """Overflow- and underflow-free rank-invariant Lp distance between ``x`` and ``y`` for
    ``p > 0``.
    """

# Products of matrices

def centered_crt_gemm_i64(
    a: ArrayLike, b: ArrayLike, mode: CenterModeName = "mean"
) -> tuple[Any, int]:
    """Exact product of the matrices ``a`` and ``b`` of 64-bit integers."""

def csr_dot2_residual(
    indptr: ArrayLike, indices: ArrayLike, data: ArrayLike, x: ArrayLike, b: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compensated ``b - a @ x`` for a sparse matrix ``a``."""

def exact_gemm(
    a: ArrayLike,
    b: ArrayLike,
    backend: ExactBackend = "auto",
    *,
    out: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Product of the matrices ``a`` and ``b``, each element rounded once from its exact value."""

def gemm_bf16(
    a: ArrayLike, b: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Compensated product of bfloat16 matrices, given by their bits or as bfloat16 arrays."""

def gemm_dot2(
    a: ArrayLike, b: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Product of the ``(m, k)`` matrix ``a`` and the ``(k, n)`` matrix ``b``."""

def gemm_exact_residual(
    a: ArrayLike, b: ArrayLike, c: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """``c - a @ b``, each element rounded once from its exact value."""

def gemm_f16(
    a: ArrayLike, b: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Compensated product of the matrices ``a`` and ``b``, which are converted to float16 first."""

def gemv_dot2(
    a: ArrayLike, x: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Product of the ``(m, k)`` matrix ``a`` and the vector ``x`` of ``k`` numbers."""

def gram_upper_f64_simd(rows: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``gram_upper_u64`` with float64 results. They are exact as long as they are below
    ``2**53``.
    """

def gram_upper_ozaki_ii(rows: ArrayLike) -> tuple[NDArray[np.uint64], NDArray[np.uint64]]:
    """``gram_upper_u64`` through products of 8-bit residues, with the same results."""

def gram_upper_u64(rows: ArrayLike) -> tuple[NDArray[np.uint64], NDArray[np.uint64]]:
    """Exact Gram matrix of the columns of ``rows``, whose elements fit in uint16."""

def ozaki2_dot(x: ArrayLike, y: ArrayLike, certified: bool = True) -> tuple[float, float | None]:
    """Dot product of ``x`` and ``y`` through integers modulo several primes."""

def ozaki2_gemm(
    a: ArrayLike, b: ArrayLike, certified: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Product of the matrices ``a`` and ``b`` through integers modulo several primes."""

def plan_ozaki_fp8_slices(target_rel_tol: float, k: int, e5m2: bool = False) -> int:
    """Minimum exact FP8 slice count guaranteeing relative quantization error at most
    ``target_rel_tol`` across inner dimension ``k``.
    """

def ozaki_fp8_e4m3_gemm(
    a: ArrayLike, b: ArrayLike, slices: int = 14, certified: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Product of the matrices ``a`` and ``b`` via adaptive OCP FP8 E4M3-sliced Ozaki summation."""

def ozaki_fp8_e5m2_gemm(
    a: ArrayLike, b: ArrayLike, slices: int = 18, certified: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Product of the matrices ``a`` and ``b`` via adaptive IEEE FP8 E5M2-sliced Ozaki summation."""

# The choice of the algorithm of `exact_gemm`

def dispatcher_reset() -> None:
    """Forgets what ``exact_gemm`` has measured in this process. The policy stays."""

def dispatcher_set_policy(policy: DispatchPolicyName, beta: float = 0.25) -> None:
    """Sets how ``exact_gemm`` chooses its algorithm in this process. Every choice gives the same
    bits.
    """

def dispatcher_stats() -> dict[str, Any]:
    """The policy of ``exact_gemm``, and what it has measured in this process, as a dictionary."""

def hardware_topology() -> dict[str, Any]:
    """The processor as ``exact_gemm`` sees it, as a dictionary."""

# Bounds for Gaussian processes

def goal_cert_gp_posterior(
    k_mat: ArrayLike,
    b_mat: ArrayLike,
    x_mat: ArrayLike,
    noise_floor: ArrayLike,
    k_star_diag: ArrayLike,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Bounds of the mean and the variance of a Gaussian process from an approximate solution."""

def goal_cert_pcg_refine(
    k_mat: ArrayLike,
    sigma2: ArrayLike,
    l_mat: ArrayLike,
    b_mat: ArrayLike,
    k_star_star: ArrayLike,
    tau_mu: float,
    tau_var: float,
    max_rounds: int,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    int,
    int,
    bool,
]:
    """Solves for the mean and the variance of a Gaussian process until their bounds are narrow."""

def goal_cert_unfinished_queries(
    k_mat: ArrayLike,
    b_mat: ArrayLike,
    x_mat: ArrayLike,
    noise_floor: ArrayLike,
    k_star_diag: ArrayLike,
    tau_mu: float,
    tau_var: float,
) -> NDArray[np.int64]:
    """Queries whose bounds are wider than the tolerances."""

# Eigenvalues, linear systems and bases

def mgs2_reorthogonalize(q: ArrayLike) -> tuple[NDArray[np.float64], int]:
    """Orthonormal basis of the columns of ``q``."""

def ogita_aishima_sygev_refine(
    a: ArrayLike, b: ArrayLike, x: ArrayLike, lam: ArrayLike, max_iters: int = 8, tol: float = 1e-13
) -> GevRefineReport:
    """Improves all eigenvalues and eigenvectors of ``a @ x = lam * b @ x`` at once."""

def ruiz_equilibrate(
    a: ArrayLike, max_iters: int = 100, tol: float = 1e-12
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], int]:
    """Scales the rows and the columns of ``a`` until the largest magnitude in each is near 1."""

def spd_solve_refine(
    a: ArrayLike, b: ArrayLike, max_iters: int = 4, tol: float = 1e-14
) -> tuple[NDArray[np.float64], int, float]:
    """Solution ``x`` of ``a @ x = b`` for a symmetric positive definite ``(n, n)`` matrix ``a``."""

def schur_rank1_residual_certified(diag_orig: float, c_row: ArrayLike) -> float:
    """Certified Schur diagonal residual ``max(0.0, diag_orig - ||c_row||_2^2)``."""

def dpp_greedy_map_certified(
    kernel: ArrayLike, max_select: int, min_gain: float = 0.0
) -> tuple[list[int], NDArray[np.float64], float]:
    """Certified greedy MAP selection for a determinantal point process kernel ``kernel``."""

def spd_factor_ozaki_adaptive(
    a: ArrayLike, shift: float = 0.0, target_rel_tol: float = 0.0, block_size: int = 0
) -> tuple[NDArray[np.float64], float, tuple[int, int, int, int, int]]:
    """Blocked Cholesky factor of ``a + shift * I`` with adaptive Ozaki Scheme II Schur updates."""

def subspace_angles_rad(q_a: ArrayLike, q_b: ArrayLike) -> NDArray[np.float64]:
    """Angles in radians between the spaces that the columns of ``q_a`` and of ``q_b`` span."""

def cell_geometry_certified(
    h: ArrayLike, tol: float = 0.0
) -> tuple[float, float, NDArray[np.float64], float, int]:
    """Certified 3x3 lattice cell determinant, volume, singular values, condition, and rank."""

def triclinic_cell_certified(
    a: float, b: float, c: float, alpha_deg: float, beta_deg: float, gamma_deg: float
) -> tuple[NDArray[np.float64], float, NDArray[np.float64], float, int]:
    """Certified 3x3 triclinic cell matrix and geometry from lengths and angles in degrees."""

def sym_gev_b_orthonormalize(b: ArrayLike, x: ArrayLike) -> tuple[NDArray[np.float64], float]:
    """Makes the columns of ``x`` orthonormal in the inner product ``v @ b @ w``."""

def sym_gev_exact_rayleigh(a: ArrayLike, b: ArrayLike, x: ArrayLike) -> tuple[float, float, float]:
    """Rayleigh quotient of the vector ``x`` for the ``(n, n)`` matrices ``a`` and ``b``."""

def sym_gev_exact_residual(
    a: ArrayLike,
    b: ArrayLike,
    x: ArrayLike,
    lam: ArrayLike,
    *,
    out: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """``a @ x - b @ x @ diag(lam)``, each element rounded once from its exact value."""

def sym_gev_subset_refine(
    a: ArrayLike, b: ArrayLike, x: ArrayLike, lam: ArrayLike, max_iters: int = 4, tol: float = 1e-13
) -> GevRefineReport:
    """Improves approximate eigenvalues and eigenvectors of ``a @ x = lam * b @ x``."""

def sym_gev_subset_refine_block2(
    a: ArrayLike,
    s11: ArrayLike,
    l11: ArrayLike,
    d_scale: ArrayLike,
    x: ArrayLike,
    lam: ArrayLike,
    max_iters: int = 4,
    tol: float = 1e-13,
) -> GevRefineReport:
    """``sym_gev_subset_refine`` for a ``b`` that has the matrix ``s11`` twice on its diagonal."""

def erf_diff_certified(a: float, b: float) -> float:
    """Cancellation-free certified difference ``erf(a) - erf(b)``."""

def ewald_split_lambda_certified(alpha: float, beta: float, r: float) -> float:
    """Certified Ewald Coulomb splitting ``(erf(alpha * r) - erf(beta * r)) / r``."""

def sym_matrix_exp_certified(
    a: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    """Certified symmetric matrix exponential ``exp(a)`` with eigenvalue and error bounds."""

def sym_matrix_sqrt_certified(
    a: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    """Certified symmetric positive semidefinite matrix square root ``a ** 0.5``."""

def sym_gev_subset_refine_compact_wy(
    a: ArrayLike, b: ArrayLike, x: ArrayLike, lam: ArrayLike, max_iters: int = 4, tol: float = 1e-13
) -> GevRefineReport:
    """Compact-WY block subset eigenvector refinement for ``a @ x = lam * b @ x``."""

def sym_gev_cluster_subspace_bound(
    a: ArrayLike, b: ArrayLike, x: ArrayLike, lam: ArrayLike, external_gap: float
) -> tuple[float, float, float, float, float, float, bool]:
    """Certified Davis-Kahan ``sin Theta`` bound for an approximate invariant subspace ``x``."""

def gsvd_certified_bounds(
    a: ArrayLike,
    b: ArrayLike,
    u: ArrayLike,
    v: ArrayLike,
    x: ArrayLike,
    c: ArrayLike,
    s: ArrayLike,
) -> tuple[float, float, float, float, float, float, bool]:
    """Certified residual, orthogonality, and angle perturbation bounds for a GSVD."""

def gth_triplet_solve(
    n_mat: ArrayLike,
    u: ArrayLike,
    v: ArrayLike,
    b: ArrayLike,
    trans: bool = False,
    *,
    out: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Subtraction-free GTH solve for a triplet M-matrix ``(n_mat, u, v)``."""

def gth_friedkin_johnsen_solve(
    w: ArrayLike,
    anchor: ArrayLike,
    s0: ArrayLike,
    *,
    out: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Subtraction-free Friedkin-Johnsen opinion dynamics equilibrium solve."""

def gth_degroot_stationary(
    w: ArrayLike, *, out: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Subtraction-free GTH stationary distribution ``pi`` for a transition matrix ``w``."""

def gth_triplet_interval_certify(
    n_lo: ArrayLike,
    n_hi: ArrayLike,
    u: ArrayLike,
    v_lo: ArrayLike,
    v_hi: ArrayLike,
    rhs_lo: ArrayLike,
    rhs_hi: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, bool]:
    """Certified outward interval enclosure for an interval triplet M-matrix system."""

def graph_laplacian_effective_resistance(
    conductances: ArrayLike, s: int, t: int
) -> float:
    """High-relative-accuracy effective resistance ``R_eff(s, t)`` on an undirected graph."""

def weiszfeld_geometric_median_certified(
    points: ArrayLike,
    weights: ArrayLike | None = None,
    max_iters: int = 500,
    tol: float = 1e-12,
) -> tuple[NDArray[np.float64], float, float, float, int, bool]:
    """Certified rank-invariant Vardi-Zhang Weiszfeld geometric median of ``points``."""

# Numbers in the format binary128

def binary128_add(
    a: ArrayLike, b: ArrayLike, threads: int = 1, *, out: NDArray[np.uint64] | None = None
) -> NDArray[np.uint64]:
    """Sum of each pair of the binary128 numbers ``a`` and ``b``, rounded to the nearest one."""

def binary128_dot(
    x: ArrayLike, y: ArrayLike, threads: int = 1, accumulate: Literal[0, 1, 2] = 0
) -> tuple[int, int]:
    """Dot product of the binary128 numbers ``x`` and ``y``, uint64 arrays of the shape
    ``(n, 2)``.
    """

def binary128_format(lo: int, hi: int) -> str:
    """Decimal text of the binary128 number with the low bits ``lo`` and the high bits ``hi``."""

def binary128_from_f64(value: float) -> tuple[int, int]:
    """The low and the high 64 bits of ``value`` in the format binary128, which holds it exactly."""

def binary128_gemm_ozaki2(
    a: ArrayLike, b: ArrayLike, threads: int = 1, *, out: NDArray[np.uint64] | None = None
) -> NDArray[np.uint64]:
    """Matrix product of the binary128 arrays ``a`` of shape ``(m, k, 2)`` and ``b`` of shape
    ``(k, n, 2)`` via Ozaki Scheme II CRT over 15-bit primes.
    """

def binary128_parse(text: str) -> tuple[int, int]:
    """The binary128 number nearest to the decimal or hexadecimal number ``text``."""

def binary128_sum(
    values: ArrayLike, threads: int = 1, accumulate: Literal[0, 1, 2] = 0
) -> tuple[int, int]:
    """Sum of the binary128 numbers in ``values``, a uint64 array of the shape ``(n, 2)``."""

# Tensors of other packages

def dlpack_dot2(x: object, y: object) -> float:
    """Compensated dot product of two tensors of the same dtype, read in place."""

def dlpack_repro_dot(x: object, y: object) -> float:
    """Exact dot product of two tensors of the same dtype, read in place and rounded once."""

def dlpack_repro_sum(tensor: object) -> float:
    """Exact sum of the elements of ``tensor``, read in place and rounded once."""

def dlpack_sum2(tensor: object) -> float:
    """Compensated sum of the elements of ``tensor``, read in place."""

# Sums that depend on the positions of the numbers

@final
class OrderedF64:
    """Reduction of ``length`` numbers in the order of their positions."""

    def __new__(
        cls,
        stream: int,
        length: int,
        operation: Literal["sum", "product", "difference"] = "sum",
    ) -> OrderedF64: ...
    def push(self, index: int, value: float) -> None:
        """Adds the number ``value`` at the position ``index``."""

    def push_bits(self, index: int, bits: int) -> None:
        """Adds the number with the given bits at the position ``index``."""

    def push_span_bits(self, start: int, values: ArrayLike) -> None:
        """Adds the numbers with the bits ``values``, a uint64 array, from the position ``start``
        on.
        """

    def merge(self, other: OrderedF64) -> None:
        """Adds the numbers of ``other``, whose positions must be different."""

    def finish(self) -> float:
        """The result, for which every position needs a number."""

    def finish_bits(self) -> int:
        """Bits of the result, for which every position needs a number."""

    def block_count(self) -> int:
        """Number of partial results that the object stores."""

    def to_wire(self) -> bytes:
        """The object as bytes, the same on every machine."""

    @staticmethod
    def from_wire(data: bytes) -> OrderedF64:
        """The object that ``to_wire`` has turned into ``data``."""

__all__ = [
    "OrderedF64",
    "__version__",
    "acos_certified",
    "acos_certified_slice",
    "acos_certified_slice_parallel",
    "acosh_certified",
    "acute_angle_rad",
    "angle_rad",
    "asin_certified",
    "asin_certified_slice",
    "asin_certified_slice_parallel",
    "asinc_certified",
    "asinc_deriv_certified",
    "asinh_certified",
    "atan2_certified",
    "atan2_certified_slice",
    "atan2_certified_slice_parallel",
    "atan_certified",
    "atan_certified_slice",
    "atan_certified_slice_parallel",
    "atanh_certified",
    "binary128_add",
    "binary128_dot",
    "binary128_format",
    "binary128_from_f64",
    "binary128_gemm_ozaki2",
    "binary128_parse",
    "binary128_sum",
    "blue_norm2",
    "blue_norm2_rows",
    "blue_norm2_tuned",
    "brier_score_certified",
    "cbrt_certified",
    "cell_geometry_certified",
    "centered_crt_gemm_i64",
    "chan_merge",
    "comp_clenshaw",
    "comp_horner",
    "cos_certified",
    "cos_certified_slice",
    "cos_deg_certified",
    "cosh_certified",
    "cosh_certified_slice",
    "cospi_certified",
    "cospi_certified_slice",
    "csr_dot2_residual",
    "dispatcher_reset",
    "dispatcher_set_policy",
    "dispatcher_stats",
    "dlpack_dot2",
    "dlpack_repro_dot",
    "dlpack_repro_sum",
    "dlpack_sum2",
    "dot2",
    "dot2_dekker",
    "dot2_rows",
    "dot2_tuned",
    "dot2_tuned_floor",
    "dot_bf16",
    "dot_f16",
    "dot_k",
    "dpp_greedy_map_certified",
    "entropy_bits_certified",
    "erf_certified",
    "erf_certified_slice",
    "erf_certified_slice_parallel",
    "erf_diff_certified",
    "erfc_certified",
    "erfc_certified_slice",
    "erfc_certified_slice_parallel",
    "erfcx_certified",
    "erfcx_certified_slice",
    "erfcx_deriv_certified",
    "erfcx_deriv_certified_slice",
    "erfcx_deriv_slice",
    "ewald_split_lambda_certified",
    "exact_dot",
    "exact_dot3",
    "exact_fma",
    "exact_gemm",
    "exact_sum",
    "exact_sum_sign",
    "exp_certified",
    "exp_certified_slice",
    "expm1_certified",
    "expm1_certified_slice",
    "expm1_certified_slice_parallel",
    "fab_sum",
    "fast_acc_sum",
    "flyvbjerg_petersen_certified_se",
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
    "graph_laplacian_effective_resistance",
    "gsvd_certified_bounds",
    "gth_degroot_stationary",
    "gth_friedkin_johnsen_solve",
    "gth_triplet_interval_certify",
    "gth_triplet_solve",
    "half_minus_atan_over_pi",
    "hardware_topology",
    "hypot_certified",
    "kahan_triangle_area",
    "l1_distance_certified",
    "lag1_autocorr_certified",
    "lambert_w0_certified",
    "lambert_wm1_certified",
    "ldexp_f64",
    "ln1p_certified",
    "ln1p_certified_slice",
    "ln1p_certified_slice_parallel",
    "ln_certified",
    "ln_certified_slice",
    "ln_fast",
    "ln_fast_slice",
    "log10_certified",
    "log1mexp",
    "log1mexp_slice",
    "log2_certified",
    "log_add_exp_certified",
    "log_loss_certified",
    "log_sigmoid_slice",
    "log_sinh_positive",
    "log_softmax_rows",
    "log_sum_exp_certified",
    "log_sum_exp_rows",
    "lp_distance_certified",
    "lp_norm_certified",
    "mean2",
    "mean2_by",
    "mean2_rows",
    "mgs2_reorthogonalize",
    "ogita_aishima_sygev_refine",
    "one_minus_sum",
    "ozaki2_dot",
    "ozaki2_gemm",
    "ozaki_fp8_e4m3_gemm",
    "ozaki_fp8_e5m2_gemm",
    "pebay_cov_stats",
    "phi1_certified",
    "phi1_certified_slice",
    "phi2_certified",
    "phi2_certified_slice",
    "plan_ozaki_fp8_slices",
    "pow_certified",
    "repro_dot",
    "repro_dot_rows",
    "repro_dot_rows_broadcast",
    "repro_sum",
    "repro_sum_bf16",
    "repro_sum_f16",
    "robust_complex_div",
    "ruiz_equilibrate",
    "safe_givens",
    "schur_rank1_residual_certified",
    "sigmoid_slice",
    "sin_certified",
    "sin_certified_slice",
    "sin_deg_certified",
    "sincos_certified",
    "sincos_certified_slice",
    "sincos_deg_certified",
    "sincospi_certified",
    "sincospi_certified_slice",
    "sinh_certified",
    "sinh_certified_slice",
    "sinhc_pair_certified",
    "sinhcosh_certified",
    "sinhcosh_certified_slice",
    "sinpi_certified",
    "sinpi_certified_slice",
    "solve_assignment",
    "solve_quadratic_real",
    "spd_factor_ozaki_adaptive",
    "spd_solve_refine",
    "subspace_angles_rad",
    "suffix_scatter_equilibration",
    "sum2",
    "sum2_rows",
    "sum_bf16",
    "sum_f16",
    "sum_k",
    "sym_gev_b_orthonormalize",
    "sym_gev_cluster_subspace_bound",
    "sym_gev_exact_rayleigh",
    "sym_gev_exact_residual",
    "sym_gev_subset_refine",
    "sym_gev_subset_refine_block2",
    "sym_gev_subset_refine_compact_wy",
    "sym_matrix_exp_certified",
    "sym_matrix_sqrt_certified",
    "tan_certified",
    "tanh_certified",
    "tanh_certified_slice",
    "triclinic_cell_certified",
    "unit_roundoff",
    "verify_no_fp_contraction",
    "weighted_chan_merge",
    "weighted_welford_stats",
    "weiszfeld_geometric_median_certified",
    "welford_stats",
]

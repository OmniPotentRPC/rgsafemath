// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Stable C11 ABI for `rgsafemath` (usable from C, C++20, Fortran 2008, Julia, etc.).

#![allow(clippy::missing_safety_doc)]

mod assignment;
mod binary128;
mod buffers;
mod ordered;
mod partial;
mod scimap;

use buffers::{
    Span, area, elem_span, load, map_f64_slice, map_f64_slice_parallel, map_slices, optional_span,
    separate, status, store, store_optional, value, view, view_beside, view_mut,
};
use rgsafemath_core::dense::{Op, gemm_raw};
use rgsafemath_core::{
    CenterMode, DenseResidualError, DispatchPolicy, EXACT_TRIPLE_ACC_WIRE_BYTES, ExactGemmSelect,
    ExactGevError, ExactTripleAcc, GevRefineReport, GoalCertError, GoalCertGpBounds,
    GoalCertRefineResult, HardwareTopology, OzakiCholeskyStats, OzakiError, OzakiMode,
    REPRO_ACC_WIRE_BYTES, ReproAcc, SpdFactor, SpdFactorError, StorageOrder, Sum2, TopologySource,
    atan_certified, beta_inc_certified, beta_quantile_certified, bf16_to_f64, blue_norm2_rows,
    centered_crt_gemm_i64, cospi_certified, csr_dot2_residual, dot_bf16_certified,
    dot_f16_certified, dot_k, dot2, dot2_dekker, dot2_rows, dot2_seq, erf_certified,
    erfc_certified, erfcx_certified, exact_dot3, exact_fma_ro, exact_gemm_dispatch_colmajor_into,
    exact_gemm_dispatch_into, exp_certified, expm1_certified, f16_to_f64, f64_to_bf16, f64_to_f16,
    fast_two_sum, gamma_inc_certified, gemm_bf16_certified, gemm_dot2, gemm_dot2_colmajor,
    gemm_exact_residual, gemm_exact_residual_colmajor, gemm_f16_certified, gemv_dot2,
    gemv_dot2_colmajor, global_dispatcher_reset, global_dispatcher_set_policy,
    goal_cert_gp_posterior, goal_cert_gp_posterior_colmajor, goal_cert_pcg_refine,
    goal_cert_pcg_refine_colmajor, gram_upper_f64_simd, gram_upper_ozaki_ii, gram_upper_u64,
    half_minus_atan_over_pi, lambert_w0_certified, lambert_wm1_certified, ln_beta_certified,
    ln_certified, ln_fast, ln_gamma_certified, ln1p_certified, log_add_exp_certified,
    log_softmax_rows, log_sum_exp_certified, log_sum_exp_rows, log2_certified, log10_certified,
    mean2, mean2_by, mean2_rows, normal_cdf_certified, normal_isf_certified, normal_pdf_certified,
    normal_quantile_certified, normal_sf_certified, one_minus_sum,
    output_lattice_finalize_from_residues, output_lattice_mod_add_inplace,
    output_lattice_pack_residues, ozaki2_dot, ozaki2_gemm_into, ozaki2_gemm_into_colmajor,
    packed_lower_len, packed_trsm_dot2, parallel_workers, phi1_certified, phi2_certified,
    proves_noise_floor, proves_noise_floor_packed, proves_positive_definite,
    proves_positive_definite_packed, repro_dot, repro_dot_rows, repro_sum, repro_sum_bf16,
    repro_sum_f16, sinpi_certified, student_t_cdf_certified, student_t_quantile_certified,
    student_t_sf_certified, sum_bf16_certified, sum_f16_certified, sum_k, sum2, sum2_rows,
    sum2_seq, two_prod, two_prod_fma, two_sum, unit_roundoff, verify_no_fp_contraction,
};

/// Status code: operation succeeded.
pub const RGSAFEMATH_OK: i32 = 0;
/// Status code: null pointer or invalid argument.
pub const RGSAFEMATH_ERR_INVALID_ARG: i32 = 1;
/// Status code: output buffer too small or shape mismatch.
pub const RGSAFEMATH_ERR_SHAPE: i32 = 2;
/// Status code: Ozaki-II moduli cannot cover the integer Gram range.
pub const RGSAFEMATH_ERR_RANGE: i32 = 3;
/// Status code: coarse factor has a non-positive or non-finite diagonal pivot.
pub const RGSAFEMATH_ERR_PIVOT: i32 = 4;
/// Status code: bordered symmetric indefinite factor hit a zero pivot.
pub const RGSAFEMATH_ERR_NOT_CONVERGED: i32 = 5;

/// Parse one decimal `CARGO_PKG_VERSION_*` component at compile time.
const fn parse_u32(s: &str) -> u32 {
    let bytes = s.as_bytes();
    assert!(!bytes.is_empty(), "version component is empty");
    let mut value = 0u32;
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        assert!(
            byte.is_ascii_digit(),
            "version component is not a decimal integer"
        );
        let digit = (byte - b'0') as u32;
        let Some(scaled) = value.checked_mul(10) else {
            panic!("version component overflows u32");
        };
        let Some(next) = scaled.checked_add(digit) else {
            panic!("version component overflows u32");
        };
        value = next;
        index += 1;
    }
    value
}

const ABI_MAJOR: u32 = parse_u32(env!("CARGO_PKG_VERSION_MAJOR"));
const ABI_MINOR: u32 = parse_u32(env!("CARGO_PKG_VERSION_MINOR"));
const ABI_PATCH: u32 = parse_u32(env!("CARGO_PKG_VERSION_PATCH"));

/// ABI version tuple returned by `rgsafemath_abi_version`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RgsafemathVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

/// Pair `(hi, lo)` returned by error-free transformations (`two_sum`, `two_prod`, ...).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RgsafemathEftPair {
    pub hi: f64,
    pub lo: f64,
}

/// C-compatible streaming `Sum2` accumulator (matches `rgsafemath_core::Sum2`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RgsafemathSum2 {
    pub sum: f64,
    pub comp: f64,
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_abi_version() -> RgsafemathVersion {
    RgsafemathVersion {
        major: ABI_MAJOR,
        minor: ABI_MINOR,
        patch: ABI_PATCH,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_unit_roundoff() -> f64 {
    unit_roundoff()
}

/// Returns `1` if the FP-contraction guard passes, `0` if broken.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_verify_no_fp_contraction() -> i32 {
    i32::from(verify_no_fp_contraction())
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_two_sum(a: f64, b: f64) -> RgsafemathEftPair {
    let (hi, lo) = two_sum(a, b);
    RgsafemathEftPair { hi, lo }
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_fast_two_sum(a: f64, b: f64) -> RgsafemathEftPair {
    let (hi, lo) = fast_two_sum(a, b);
    RgsafemathEftPair { hi, lo }
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_two_prod(a: f64, b: f64) -> RgsafemathEftPair {
    let (hi, lo) = two_prod(a, b);
    RgsafemathEftPair { hi, lo }
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_two_prod_fma(a: f64, b: f64) -> RgsafemathEftPair {
    let (hi, lo) = two_prod_fma(a, b);
    RgsafemathEftPair { hi, lo }
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_exact_fma(a: f64, b: f64, c: f64) -> f64 {
    exact_fma_ro(a, b, c)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_sum2_init() -> RgsafemathSum2 {
    RgsafemathSum2 {
        sum: 0.0,
        comp: 0.0,
    }
}

/// Adds `x + low` as [`Sum2`] does. In a function of its own, the test of the error is faster than
/// its test of the term. A NaN error means that `x` is `±f64::MAX` or that something is not finite.
#[inline(always)]
fn sum2_step(state: &mut RgsafemathSum2, x: f64, low: f64) {
    let (sum, error) = two_sum(state.sum, x);
    if error.is_nan() {
        let mut s = Sum2::from_parts(state.sum, state.comp);
        s.merge(Sum2::from_parts(x, low));
        state.sum = s.raw_sum();
        state.comp = s.raw_comp();
        return;
    }
    state.sum = sum;
    state.comp += error + low;
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum2_add(acc: *mut RgsafemathSum2, x: f64) {
    if acc.is_null() || !acc.is_aligned() {
        return;
    }
    // Negative zero, because adding it changes nothing.
    sum2_step(unsafe { &mut *acc }, x, -0.0);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum2_add_prod(acc: *mut RgsafemathSum2, a: f64, b: f64) {
    if acc.is_null() || !acc.is_aligned() {
        return;
    }
    let (product, error) = two_prod_fma(a, b);
    sum2_step(unsafe { &mut *acc }, product, error);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum2_merge(dst: *mut RgsafemathSum2, other: RgsafemathSum2) {
    if dst.is_null() || !dst.is_aligned() {
        return;
    }
    sum2_step(unsafe { &mut *dst }, other.sum, other.comp);
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_sum2_value(acc: RgsafemathSum2) -> f64 {
    Sum2::from_parts(acc.sum, acc.comp).value()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum2(values: *const f64, n: usize) -> f64 {
    value(|| Ok(sum2(unsafe { view(values, n) }?)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum2_seq(values: *const f64, n: usize) -> f64 {
    value(|| Ok(sum2_seq(unsafe { view(values, n) }?)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_mean2(values: *const f64, n: usize) -> f64 {
    value(|| Ok(mean2(unsafe { view(values, n) }?)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_mean2_by(values: *const f64, n: usize, count: f64) -> f64 {
    value(|| Ok(mean2_by(unsafe { view(values, n) }?, count)))
}

/// Checks the pointers of one row kernel and runs it on `rows` by `cols` numbers. The output has
/// `out_cols` numbers for each row.
unsafe fn row_kernel(
    data: *const f64,
    rows: usize,
    cols: usize,
    out: *mut f64,
    out_cols: usize,
    kernel: impl FnOnce(&[f64], &mut [f64]),
) -> i32 {
    status(|| {
        let (len, out_len) = (area(rows, cols)?, area(rows, out_cols)?);
        separate(&[elem_span(out, out_len)?], &[elem_span(data, len)?])?;
        let (data, out) = unsafe { (view(data, len)?, view_mut(out, out_len)?) };
        kernel(data, out);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum2_rows(
    data: *const f64,
    rows: usize,
    cols: usize,
    out: *mut f64,
) -> i32 {
    let kernel = |values: &[f64], out: &mut [f64]| sum2_rows(values, cols, out);
    unsafe { row_kernel(data, rows, cols, out, 1, kernel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_mean2_rows(
    data: *const f64,
    rows: usize,
    cols: usize,
    out: *mut f64,
) -> i32 {
    let kernel = |values: &[f64], out: &mut [f64]| mean2_rows(values, cols, out);
    unsafe { row_kernel(data, rows, cols, out, 1, kernel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_log_sum_exp_rows(
    data: *const f64,
    rows: usize,
    cols: usize,
    out: *mut f64,
) -> i32 {
    let kernel = |values: &[f64], out: &mut [f64]| log_sum_exp_rows(values, cols, out);
    unsafe { row_kernel(data, rows, cols, out, 1, kernel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_log_softmax_rows(
    data: *const f64,
    rows: usize,
    cols: usize,
    out: *mut f64,
) -> i32 {
    let kernel = |values: &[f64], out: &mut [f64]| log_softmax_rows(values, cols, out);
    unsafe { row_kernel(data, rows, cols, out, cols, kernel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum_k(values: *const f64, n: usize, k: usize) -> f64 {
    value(|| Ok(sum_k(unsafe { view(values, n) }?, k)))
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_parallel_workers() -> usize {
    parallel_workers()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot2(x: *const f64, y: *const f64, n: usize) -> f64 {
    value(|| unsafe { Ok(dot2(view(x, n)?, view(y, n)?)) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_plain_simd(x: *const f64, y: *const f64, n: usize) -> f64 {
    value(|| unsafe { Ok(rgsafemath_core::dot_plain_simd(view(x, n)?, view(y, n)?)) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot2_seq(x: *const f64, y: *const f64, n: usize) -> f64 {
    value(|| unsafe { Ok(dot2_seq(view(x, n)?, view(y, n)?)) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot2_dekker(x: *const f64, y: *const f64, n: usize) -> f64 {
    value(|| unsafe { Ok(dot2_dekker(view(x, n)?, view(y, n)?)) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_k(x: *const f64, y: *const f64, n: usize, k: usize) -> f64 {
    value(|| unsafe { Ok(dot_k(view(x, n)?, view(y, n)?, k)) })
}

type Gemv = fn(&[f64], usize, usize, &[f64], &mut [f64]);

/// Runs the product `kernel` of an `m x k` matrix and a vector.
///
/// # Safety
/// `a` addresses `m * k` readable values, `x` addresses `k` of them, and `out` addresses `m`
/// writable ones.
unsafe fn gemv(
    a: *const f64,
    m: usize,
    k: usize,
    x: *const f64,
    out: *mut f64,
    kernel: Gemv,
) -> i32 {
    if m == 0 {
        return RGSAFEMATH_OK;
    }
    status(|| {
        let mk = area(m, k)?;
        separate(
            &[elem_span(out, m)?],
            &[elem_span(a, mk)?, elem_span(x, k)?],
        )?;
        let (a, x, out) = unsafe { (view(a, mk)?, view(x, k)?, view_mut(out, m)?) };
        kernel(a, m, k, x, out);
        Ok(())
    })
}

/// Factors and output of a product.
type ProductBuffers<'a, T> = (&'a [T], &'a [T], &'a mut [f64]);

/// Buffers of the product of an `m x k` and a `k x n` matrix.
///
/// # Safety
/// `a` addresses `m * k` readable values, `b` addresses `k * n` of them, and `out` addresses
/// `m * n` writable ones, all for `'a`.
unsafe fn product_buffers<'a, T>(
    a: *const T,
    b: *const T,
    out: *mut f64,
    [m, k, n]: [usize; 3],
) -> Result<ProductBuffers<'a, T>, i32> {
    let [mk, kn, mn] = [area(m, k)?, area(k, n)?, area(m, n)?];
    separate(
        &[elem_span(out, mn)?],
        &[elem_span(a, mk)?, elem_span(b, kn)?],
    )?;
    Ok(unsafe { (view(a, mk)?, view(b, kn)?, view_mut(out, mn)?) })
}

type Gemm<T> = fn(&[T], &[T], usize, usize, usize, &mut [f64]);

/// Runs the product `kernel` of an `m x k` and a `k x n` matrix.
///
/// # Safety
/// Same as [`product_buffers`].
unsafe fn gemm<T>(
    a: *const T,
    b: *const T,
    [m, k, n]: [usize; 3],
    out: *mut f64,
    kernel: Gemm<T>,
) -> i32 {
    if m == 0 || n == 0 {
        return RGSAFEMATH_OK;
    }
    status(|| {
        let (a, b, out) = unsafe { product_buffers(a, b, out, [m, k, n]) }?;
        kernel(a, b, m, k, n, out);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gemv_dot2(
    a: *const f64,
    m: usize,
    k: usize,
    x: *const f64,
    out: *mut f64,
) -> i32 {
    unsafe { gemv(a, m, k, x, out, gemv_dot2) }
}

/// Column-major compensated matrix-vector product `out = A * x`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gemv_dot2_cm(
    a: *const f64,
    m: usize,
    k: usize,
    x: *const f64,
    out: *mut f64,
) -> i32 {
    unsafe { gemv(a, m, k, x, out, gemv_dot2_colmajor) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gemm_dot2(
    a: *const f64,
    b: *const f64,
    m: usize,
    k: usize,
    n: usize,
    out: *mut f64,
) -> i32 {
    unsafe { gemm(a, b, [m, k, n], out, gemm_dot2) }
}

/// Column-major compensated dense matrix multiplication `out = A * B`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gemm_dot2_cm(
    a: *const f64,
    b: *const f64,
    m: usize,
    k: usize,
    n: usize,
    out: *mut f64,
) -> i32 {
    unsafe { gemm(a, b, [m, k, n], out, gemm_dot2_colmajor) }
}

/// Values from the first to the last entry of a column-major matrix.
fn extent(rows: usize, cols: usize, ld: usize) -> Result<usize, i32> {
    if ld < rows.max(1) {
        return Err(RGSAFEMATH_ERR_SHAPE);
    }
    if rows == 0 || cols == 0 {
        return Ok(0);
    }
    area(ld, cols - 1)?
        .checked_add(rows)
        .ok_or(RGSAFEMATH_ERR_SHAPE)
}

/// `C <- alpha * op(A) * op(B) + beta * C` in working precision, column-major.
///
/// `op(A)` is `m` by `k` and `op(B)` is `k` by `n`. A flag of 1 transposes its operand.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gemm_plain(
    trans_a: u32,
    trans_b: u32,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: *const f64,
    lda: usize,
    b: *const f64,
    ldb: usize,
    beta: f64,
    c: *mut f64,
    ldc: usize,
) -> i32 {
    let op = |flag| match flag {
        0 => Ok(Op::NoTrans),
        1 => Ok(Op::Trans),
        _ => Err(RGSAFEMATH_ERR_INVALID_ARG),
    };
    status(|| {
        let (op_a, op_b) = (op(trans_a)?, op(trans_b)?);
        let (a_rows, a_cols) = if op_a == Op::Trans { (k, m) } else { (m, k) };
        let (b_rows, b_cols) = if op_b == Op::Trans { (n, k) } else { (k, n) };
        let a_len = extent(a_rows, a_cols, lda)?;
        let b_len = extent(b_rows, b_cols, ldb)?;
        let c_len = extent(m, n, ldc)?;
        if c_len == 0 {
            return Ok(());
        }
        // Neither operand is read when `alpha` is zero.
        let [a_len, b_len] = if alpha == 0.0 { [0; 2] } else { [a_len, b_len] };
        separate(
            &[elem_span(c, c_len)?],
            &[elem_span(a, a_len)?, elem_span(b, b_len)?],
        )?;
        // SAFETY: the caller gives matrices of these shapes, and `c` overlaps neither operand.
        unsafe { gemm_raw(op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) };
        Ok(())
    })
}

type ExactResidual =
    fn(&[f64], &[f64], &[f64], usize, usize, usize, &mut [f64]) -> Result<(), DenseResidualError>;

/// Runs the residual `kernel` of an `m x n` matrix `c`.
///
/// # Safety
/// `c` addresses `m * n` readable values, and the other pointers are as in [`product_buffers`].
unsafe fn exact_residual(
    a: *const f64,
    b: *const f64,
    c: *const f64,
    [m, k, n]: [usize; 3],
    out: *mut f64,
    kernel: ExactResidual,
) -> i32 {
    status(|| {
        let mn = area(m, n)?;
        separate(&[elem_span(out, mn)?], &[elem_span(c, mn)?])?;
        let c = unsafe { view(c, mn) }?;
        let (a, b, out) = unsafe { product_buffers(a, b, out, [m, k, n]) }?;
        kernel(a, b, c, m, k, n, out).map_err(dense_status)
    })
}

/// Compute the row-major dense residual C - A*B, rounded once to nearest even.
///
/// Nonempty buffers must be aligned, valid for their full lengths, and the
/// output must not overlap an input. A zero-length buffer may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gemm_exact_residual(
    a: *const f64,
    b: *const f64,
    c: *const f64,
    m: usize,
    k: usize,
    n: usize,
    out: *mut f64,
) -> i32 {
    unsafe { exact_residual(a, b, c, [m, k, n], out, gemm_exact_residual) }
}

/// Compute the column-major dense residual C - A*B, rounded once to nearest even.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gemm_exact_residual_cm(
    a: *const f64,
    b: *const f64,
    c: *const f64,
    m: usize,
    k: usize,
    n: usize,
    out: *mut f64,
) -> i32 {
    unsafe { exact_residual(a, b, c, [m, k, n], out, gemm_exact_residual_colmajor) }
}

type ExactGemm = fn(
    &[f64],
    &[f64],
    usize,
    usize,
    usize,
    ExactGemmSelect,
    &mut [f64],
) -> Result<(), DenseResidualError>;

/// Runs the exact product `kernel` with the engine that `backend` names.
///
/// # Safety
/// Same as [`product_buffers`].
unsafe fn exact_gemm(
    a: *const f64,
    b: *const f64,
    [m, k, n]: [usize; 3],
    backend: u32,
    out: *mut f64,
    kernel: ExactGemm,
) -> i32 {
    status(|| {
        let select = match backend {
            0 => ExactGemmSelect::Auto,
            1 => ExactGemmSelect::BoundedLimb,
            2 => ExactGemmSelect::OutputLatticeCrt,
            3 => ExactGemmSelect::OutputLatticeLowByte,
            4 => ExactGemmSelect::SparsePanel,
            _ => return Err(RGSAFEMATH_ERR_INVALID_ARG),
        };
        let (a, b, out) = unsafe { product_buffers(a, b, out, [m, k, n]) }?;
        kernel(a, b, m, k, n, select, out).map_err(dense_status)
    })
}

/// Selectable same-bit exact binary64 GEMM (`A * B`, single nearest-even rounding).
///
/// `backend`:
/// - `0`: automatic crossover (`ExactGemmSelect::Auto`)
/// - `1`: deferred-carry dense bounded-limb engine
/// - `2`: dyadic-to-odd-ring output-lattice CRT (falls back cleanly past the basis)
/// - `3`: output-lattice CRT with the sparse mod-256 channel forced on
/// - `4`: support-aware sparse outer-product panel
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exact_gemm(
    a: *const f64,
    b: *const f64,
    m: usize,
    k: usize,
    n: usize,
    backend: u32,
    out: *mut f64,
) -> i32 {
    unsafe { exact_gemm(a, b, [m, k, n], backend, out, exact_gemm_dispatch_into) }
}

/// Column-major selectable same-bit exact binary64 GEMM (`A * B`, single nearest-even rounding).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exact_gemm_cm(
    a: *const f64,
    b: *const f64,
    m: usize,
    k: usize,
    n: usize,
    backend: u32,
    out: *mut f64,
) -> i32 {
    let kernel = exact_gemm_dispatch_colmajor_into;
    unsafe { exact_gemm(a, b, [m, k, n], backend, out, kernel) }
}

/// C ABI snapshot of detected CPU topology (`libhwloc` / sysfs / CPUID).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RgsafemathHardwareTopology {
    /// 0 = compile_time, 1 = sysfs, 2 = hwloc.
    pub source: u32,
    pub physical_cores: u32,
    pub logical_cpus: u32,
    pub numa_nodes: u32,
    pub l1d_bytes: u64,
    pub l2_bytes: u64,
    pub l3_bytes: u64,
    /// Bitmask: bit0=avx512f, bit1=avx512vnni, bit2=avx2, bit3=fma, bit4=neon, bit5=simd128.
    pub simd_flags: u32,
}

/// Query runtime hardware topology (`libhwloc` with sysfs/CPUID fallback).
///
/// # Safety
/// `out` must be a non-null, aligned writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_hardware_topology(out: *mut RgsafemathHardwareTopology) -> i32 {
    if out.is_null() || !out.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let topo = HardwareTopology::detect();
    let source = match topo.source {
        TopologySource::CompileTime => 0,
        TopologySource::Sysfs => 1,
        TopologySource::Hwloc => 2,
    };
    let mut simd_flags = 0u32;
    if topo.has_avx512f {
        simd_flags |= 1 << 0;
    }
    if topo.has_avx512vnni {
        simd_flags |= 1 << 1;
    }
    if topo.has_avx2 {
        simd_flags |= 1 << 2;
    }
    if topo.has_fma {
        simd_flags |= 1 << 3;
    }
    if topo.has_neon {
        simd_flags |= 1 << 4;
    }
    if topo.has_simd128() {
        simd_flags |= 1 << 5;
    }
    unsafe {
        *out = RgsafemathHardwareTopology {
            source,
            physical_cores: topo.physical_cores as u32,
            logical_cpus: topo.logical_cpus as u32,
            numa_nodes: topo.numa_nodes as u32,
            l1d_bytes: topo.l1d_bytes as u64,
            l2_bytes: topo.l2_bytes as u64,
            l3_bytes: topo.l3_bytes as u64,
            simd_flags,
        };
    }
    RGSAFEMATH_OK
}

/// Reset the process-wide online Bayesian exact-GEMM dispatcher to hardware priors.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_dispatcher_reset() {
    global_dispatcher_reset();
}

/// Configure the exact-GEMM dispatch policy: `0=analytical`, `1=bayesian_lcb`, `2=thompson`.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_dispatcher_set_policy(policy: i32, beta: f64) -> i32 {
    let parsed = match policy {
        0 => DispatchPolicy::AnalyticalOnly,
        1 => {
            if !beta.is_finite() || beta < 0.0 {
                return RGSAFEMATH_ERR_INVALID_ARG;
            }
            DispatchPolicy::BayesianLcb { beta }
        }
        2 => DispatchPolicy::Thompson { seed: 0x5A17_C0DE },
        _ => return RGSAFEMATH_ERR_INVALID_ARG,
    };
    global_dispatcher_set_policy(parsed);
    RGSAFEMATH_OK
}

fn center_mode_from_u32(mode: u32) -> Result<CenterMode, i32> {
    Ok(match mode {
        0 => CenterMode::Zero,
        1 => CenterMode::Fp32,
        2 => CenterMode::Fp64,
        3 => CenterMode::Mean,
        4 => CenterMode::MeanFp32,
        5 => CenterMode::MeanFp64,
        _ => return Err(RGSAFEMATH_ERR_INVALID_ARG),
    })
}

fn crt_status(err: rgsafemath_core::CenteredCrtError) -> i32 {
    match err {
        rgsafemath_core::CenteredCrtError::Shape
        | rgsafemath_core::CenteredCrtError::IncompatibleSplitK => RGSAFEMATH_ERR_SHAPE,
        rgsafemath_core::CenteredCrtError::RadiusExceedsBasis => RGSAFEMATH_ERR_RANGE,
    }
}

fn goal_status(err: GoalCertError) -> i32 {
    match err {
        GoalCertError::Shape => RGSAFEMATH_ERR_SHAPE,
        GoalCertError::InvalidNoiseFloor | GoalCertError::NonFinite => RGSAFEMATH_ERR_INVALID_ARG,
        GoalCertError::PivotBreakdown(_) => RGSAFEMATH_ERR_PIVOT,
    }
}

fn dense_status(err: DenseResidualError) -> i32 {
    match err {
        DenseResidualError::Shape => RGSAFEMATH_ERR_SHAPE,
        DenseResidualError::NonFinite => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

pub(crate) fn gev_status(err: ExactGevError) -> i32 {
    match err {
        ExactGevError::Shape => RGSAFEMATH_ERR_SHAPE,
        ExactGevError::NonFinite => RGSAFEMATH_ERR_INVALID_ARG,
        ExactGevError::NonPositiveOverlap => RGSAFEMATH_ERR_RANGE,
        ExactGevError::PivotBreakdown(_) => RGSAFEMATH_ERR_PIVOT,
        ExactGevError::NotConverged => RGSAFEMATH_ERR_NOT_CONVERGED,
    }
}

/// Exact integer GEMM. Each entry is a two's-complement i128 split into
/// `out_hi` (signed high limb) and `out_lo` (unsigned low limb).
/// `mode` is 0..5: Zero, Fp32, Fp64, Mean, MeanFp32, MeanFp64.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_centered_crt_gemm_i64(
    a: *const i64,
    b: *const i64,
    m: usize,
    k: usize,
    n: usize,
    mode: u32,
    out_hi: *mut i64,
    out_lo: *mut u64,
    out_moduli: *mut usize,
) -> i32 {
    status(|| {
        let moduli_span = elem_span(out_moduli, 1)?;
        let mode = center_mode_from_u32(mode)?;
        let [mk, kn, mn] = [area(m, k)?, area(k, n)?, area(m, n)?];
        separate(
            &[elem_span(out_hi, mn)?, elem_span(out_lo, mn)?, moduli_span],
            &[],
        )?;
        let (a, b) = unsafe { (view(a, mk)?, view(b, kn)?) };
        let product = centered_crt_gemm_i64(a, b, m, k, n, mode).map_err(crt_status)?;
        let (high, low) = unsafe { (view_mut(out_hi, mn)?, view_mut(out_lo, mn)?) };
        for ((high, low), value) in high.iter_mut().zip(low).zip(product.value) {
            *high = (value >> 64) as i64;
            *low = value as u64;
        }
        unsafe { *out_moduli = product.moduli_used };
        Ok(())
    })
}

/// Pack channel-major uint8 output-lattice residues.
///
/// Null `out_packed` and `out_moduli` query `*out_nmod`, `*out_lattice_exp`,
/// and `*out_covered` without writing residues. A short buffer returns
/// `RGSAFEMATH_ERR_SHAPE` after those fields are filled.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_output_lattice_pack_residues(
    a: *const f64,
    b: *const f64,
    m: usize,
    k: usize,
    n: usize,
    use_sparse_low_byte: i32,
    out_packed: *mut u8,
    packed_cap: usize,
    out_moduli: *mut u16,
    moduli_cap: usize,
    out_nmod: *mut usize,
    out_lattice_exp: *mut i32,
    out_covered: *mut i32,
) -> i32 {
    status(|| {
        let fields = [
            elem_span(out_nmod, 1)?,
            optional_span(out_lattice_exp, 1)?,
            optional_span(out_covered, 1)?,
        ];
        separate(&fields, &[])?;
        // The core builds m*n with up to 47 byte channels and one u32 scratch.
        // 64 leaves headroom over that basis. Reject the shape before any read.
        let [mk, kn, mn] = [area(m, k)?, area(k, n)?, area(m, n)?];
        if mn > isize::MAX as usize / 64 {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        let (a, b) = unsafe { (view(a, mk)?, view(b, kn)?) };
        let low_byte = use_sparse_low_byte != 0;
        let packed = output_lattice_pack_residues(a, b, m, k, n, low_byte).map_err(dense_status)?;
        let residues = [
            optional_span(out_packed, packed.packed.len())?,
            optional_span(out_moduli, packed.moduli.len())?,
        ];
        separate(&residues, &fields)?;
        unsafe {
            *out_nmod = packed.moduli.len();
            store_optional(out_lattice_exp, &[packed.plan.lattice_exp])?;
            store_optional(out_covered, &[i32::from(packed.covered)])?;
        }
        if !packed.covered {
            return Ok(());
        }
        if (!out_packed.is_null() && packed_cap < packed.packed.len())
            || (!out_moduli.is_null() && moduli_cap < packed.moduli.len())
        {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        unsafe {
            store_optional(out_packed, &packed.packed)?;
            store_optional(out_moduli, &packed.moduli)
        }
    })
}

/// `acc[i] = (acc[i] + rhs[i]) mod modulus` for packed uint8 residues.
/// Modulus 256 is wrapping byte addition. With any other modulus, both bytes must be below it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_output_lattice_mod_add_inplace(
    acc: *mut u8,
    rhs: *const u8,
    n: usize,
    modulus: u16,
) {
    status(|| {
        let mut copy = Vec::new();
        let rhs = unsafe { view_beside(rhs, n, &[elem_span(acc, n)?], &mut copy) }?;
        output_lattice_mod_add_inplace(unsafe { view_mut(acc, n) }?, rhs, modulus);
        Ok(())
    });
}

/// One nearest-even rounding of channel-major packed residues.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_output_lattice_finalize_from_residues(
    moduli: *const u16,
    nmod: usize,
    packed: *const u8,
    m: usize,
    n: usize,
    lattice_exp: i32,
    out: *mut f64,
) -> i32 {
    status(|| {
        let mn = area(m, n)?;
        elem_span(out, mn)?;
        let (moduli, packed) = unsafe { (view(moduli, nmod)?, view(packed, area(nmod, mn)?)?) };
        let values = output_lattice_finalize_from_residues(moduli, packed, m, n, lattice_exp)
            .map_err(dense_status)?;
        unsafe { store(out, &values) }
    })
}

/// The five outputs of a posterior: center and half-width of the mean, and lower end, upper end
/// and width of the variance.
type PosteriorOut = [*mut f64; 5];

/// Checks that the five outputs for `q` queries share no byte with each other or with the
/// `others`.
fn separate_posterior(out: PosteriorOut, q: usize, others: &[Span]) -> Result<(), i32> {
    let mut spans = [(0, 0); 5];
    for (span, ptr) in spans.iter_mut().zip(out) {
        *span = elem_span(ptr, q)?;
    }
    separate(&spans, others)
}

/// Stores the bounds of all queries.
///
/// # Safety
/// Each pointer addresses as many writable values as there are queries.
unsafe fn store_posterior(out: PosteriorOut, bounds: &GoalCertGpBounds) -> Result<(), i32> {
    let results = [
        &bounds.mean_center,
        &bounds.mean_half_width,
        &bounds.var_lo,
        &bounds.var_hi,
        &bounds.var_width,
    ];
    for (dst, src) in out.into_iter().zip(results) {
        unsafe { store(dst, src) }?;
    }
    Ok(())
}

type Posterior = fn(
    &[f64],
    &[f64],
    &[f64],
    &[f64],
    &[f64],
    usize,
    usize,
) -> Result<GoalCertGpBounds, GoalCertError>;

/// Runs the posterior `kernel` for `m_rhs - 1` queries.
///
/// # Safety
/// `k_mat` addresses `n * n` readable values, `b_mat` and `x_mat` address `n * m_rhs` of them,
/// `noise_floor` addresses `n`, and `k_star_diag` one for each query. The outputs address a
/// writable value for each query, and `unfinished_mask` a byte or is null.
unsafe fn posterior(
    [k_mat, b_mat, x_mat]: [*const f64; 3],
    [noise_floor, k_star_diag]: [*const f64; 2],
    [n, m_rhs]: [usize; 2],
    [tau_mu, tau_var]: [f64; 2],
    out: PosteriorOut,
    unfinished_mask: *mut u8,
    kernel: Posterior,
) -> i32 {
    status(|| {
        if n == 0 || m_rhs < 2 {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        let q = m_rhs - 1;
        let is_tolerance = |tau: f64| tau.is_finite() && tau >= 0.0;
        if !unfinished_mask.is_null() && !(is_tolerance(tau_mu) && is_tolerance(tau_var)) {
            return Err(RGSAFEMATH_ERR_INVALID_ARG);
        }
        separate_posterior(out, q, &[optional_span(unfinished_mask, q)?])?;
        let (nn, nm) = (area(n, n)?, area(n, m_rhs)?);
        let (k_mat, b_mat, x_mat) =
            unsafe { (view(k_mat, nn)?, view(b_mat, nm)?, view(x_mat, nm)?) };
        let (noise_floor, k_star_diag) = unsafe { (view(noise_floor, n)?, view(k_star_diag, q)?) };
        let bounds =
            kernel(k_mat, b_mat, x_mat, noise_floor, k_star_diag, n, m_rhs).map_err(goal_status)?;
        unsafe { store_posterior(out, &bounds) }?;
        if !unfinished_mask.is_null() {
            let mask = unsafe { view_mut(unfinished_mask, q) }?;
            mask.fill(0);
            for query in bounds.unfinished_queries(tau_mu, tau_var) {
                mask[query] = 1;
            }
        }
        Ok(())
    })
}

/// Sharp Loewner posterior bounds. `out_unfinished_mask` may be null.
/// When it is set, it receives `m_rhs - 1` bytes under `(tau_mu, tau_var)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_goal_cert_gp_posterior(
    k_mat: *const f64,
    b_mat: *const f64,
    x_mat: *const f64,
    noise_floor: *const f64,
    k_star_diag: *const f64,
    n: usize,
    m_rhs: usize,
    tau_mu: f64,
    tau_var: f64,
    out_mean_center: *mut f64,
    out_mean_half_width: *mut f64,
    out_var_lo: *mut f64,
    out_var_hi: *mut f64,
    out_var_width: *mut f64,
    out_unfinished_mask: *mut u8,
) -> i32 {
    unsafe {
        posterior(
            [k_mat, b_mat, x_mat],
            [noise_floor, k_star_diag],
            [n, m_rhs],
            [tau_mu, tau_var],
            [
                out_mean_center,
                out_mean_half_width,
                out_var_lo,
                out_var_hi,
                out_var_width,
            ],
            out_unfinished_mask,
            goal_cert_gp_posterior,
        )
    }
}

/// Column-major sharp Loewner posterior bounds (`K`, `B`, `X` column-major).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_goal_cert_gp_posterior_cm(
    k_mat: *const f64,
    b_mat: *const f64,
    x_mat: *const f64,
    noise_floor: *const f64,
    k_star_diag: *const f64,
    n: usize,
    m_rhs: usize,
    tau_mu: f64,
    tau_var: f64,
    out_mean_center: *mut f64,
    out_mean_half_width: *mut f64,
    out_var_lo: *mut f64,
    out_var_hi: *mut f64,
    out_var_width: *mut f64,
    out_unfinished_mask: *mut u8,
) -> i32 {
    unsafe {
        posterior(
            [k_mat, b_mat, x_mat],
            [noise_floor, k_star_diag],
            [n, m_rhs],
            [tau_mu, tau_var],
            [
                out_mean_center,
                out_mean_half_width,
                out_var_lo,
                out_var_hi,
                out_var_width,
            ],
            out_unfinished_mask,
            goal_cert_gp_posterior_colmajor,
        )
    }
}

type PosteriorRefinement = fn(
    &[f64],
    &[f64],
    &[f64],
    &[f64],
    &[f64],
    f64,
    f64,
    usize,
    usize,
    usize,
) -> Result<GoalCertRefineResult, GoalCertError>;

/// Runs the refinement `kernel` for `m_rhs - 1` queries. The last three outputs are the rounds,
/// the column updates, and 1 for a converged iteration.
///
/// # Safety
/// `k_mat` and `l_mat` address `n * n` readable values, `b_mat` addresses `n * m_rhs` of them,
/// `sigma2` addresses `n`, and `k_star_star` one for each query. The outputs `out` address a
/// writable value for each query, and the last three one each.
unsafe fn refine_posterior(
    [k_mat, l_mat, b_mat]: [*const f64; 3],
    [sigma2, k_star_star]: [*const f64; 2],
    [tau_mu, tau_var]: [f64; 2],
    [max_rounds, n, m_rhs]: [usize; 3],
    out: PosteriorOut,
    (rounds, updates, converged): (*mut usize, *mut usize, *mut i32),
    kernel: PosteriorRefinement,
) -> i32 {
    status(|| {
        let counts = [
            elem_span(rounds, 1)?,
            elem_span(updates, 1)?,
            elem_span(converged, 1)?,
        ];
        separate(&counts, &[])?;
        if n == 0 || m_rhs < 2 {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        let q = m_rhs - 1;
        separate_posterior(out, q, &counts)?;
        let (nn, nm) = (area(n, n)?, area(n, m_rhs)?);
        let (k_mat, l_mat, b_mat) =
            unsafe { (view(k_mat, nn)?, view(l_mat, nn)?, view(b_mat, nm)?) };
        let (sigma2, k_star_star) = unsafe { (view(sigma2, n)?, view(k_star_star, q)?) };
        let refined = kernel(
            k_mat,
            sigma2,
            l_mat,
            b_mat,
            k_star_star,
            tau_mu,
            tau_var,
            max_rounds,
            n,
            m_rhs,
        )
        .map_err(goal_status)?;
        unsafe {
            store_posterior(out, &refined.bounds)?;
            *rounds = refined.rounds_used;
            *updates = refined.column_updates;
            *converged = i32::from(refined.converged);
        }
        Ok(())
    })
}

/// Goal-certified PCG. Stops when every query meets `(tau_mu, tau_var)`.
/// A bad coarse pivot returns `RGSAFEMATH_ERR_PIVOT` and does not iterate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_goal_cert_pcg_refine(
    k_mat: *const f64,
    sigma2: *const f64,
    l_mat: *const f64,
    b_mat: *const f64,
    k_star_star: *const f64,
    tau_mu: f64,
    tau_var: f64,
    max_rounds: usize,
    n: usize,
    m_rhs: usize,
    out_mean_center: *mut f64,
    out_mean_half_width: *mut f64,
    out_var_lo: *mut f64,
    out_var_hi: *mut f64,
    out_var_width: *mut f64,
    out_rounds_used: *mut usize,
    out_column_updates: *mut usize,
    out_converged: *mut i32,
) -> i32 {
    unsafe {
        refine_posterior(
            [k_mat, l_mat, b_mat],
            [sigma2, k_star_star],
            [tau_mu, tau_var],
            [max_rounds, n, m_rhs],
            [
                out_mean_center,
                out_mean_half_width,
                out_var_lo,
                out_var_hi,
                out_var_width,
            ],
            (out_rounds_used, out_column_updates, out_converged),
            goal_cert_pcg_refine,
        )
    }
}

/// Column-major goal-certified PCG (`K`, `L`, `B` column-major).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_goal_cert_pcg_refine_cm(
    k_mat: *const f64,
    sigma2: *const f64,
    l_mat: *const f64,
    b_mat: *const f64,
    k_star_star: *const f64,
    tau_mu: f64,
    tau_var: f64,
    max_rounds: usize,
    n: usize,
    m_rhs: usize,
    out_mean_center: *mut f64,
    out_mean_half_width: *mut f64,
    out_var_lo: *mut f64,
    out_var_hi: *mut f64,
    out_var_width: *mut f64,
    out_rounds_used: *mut usize,
    out_column_updates: *mut usize,
    out_converged: *mut i32,
) -> i32 {
    unsafe {
        refine_posterior(
            [k_mat, l_mat, b_mat],
            [sigma2, k_star_star],
            [tau_mu, tau_var],
            [max_rounds, n, m_rhs],
            [
                out_mean_center,
                out_mean_half_width,
                out_var_lo,
                out_var_hi,
                out_var_width,
            ],
            (out_rounds_used, out_column_updates, out_converged),
            goal_cert_pcg_refine_colmajor,
        )
    }
}

/// Checks that the rows of a sparse matrix are ranges of `indices`, and that these are columns.
fn csr_rows_ok(indptr: &[usize], indices: &[usize], n_cols: usize, nnz: usize) -> bool {
    if indptr.len() < 2 {
        return false;
    }
    let m = indptr.len() - 1;
    if indptr[0] != 0 || indptr[m] != nnz {
        return false;
    }
    for row in 0..m {
        let start = indptr[row];
        let end = indptr[row + 1];
        if end < start || end > nnz {
            return false;
        }
        for &col in &indices[start..end] {
            if col >= n_cols {
                return false;
            }
        }
    }
    true
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_csr_dot2_residual(
    indptr: *const usize,
    indices: *const usize,
    data: *const f64,
    nnz: usize,
    x: *const f64,
    b: *const f64,
    m: usize,
    n_cols: usize,
    rhs_cols: usize,
    out_r: *mut f64,
    out_abs: *mut f64,
) -> i32 {
    if m == 0 || rhs_cols == 0 {
        return RGSAFEMATH_OK;
    }
    status(|| {
        let ends = m.checked_add(1).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let (x_len, r_len) = (area(n_cols, rhs_cols)?, area(m, rhs_cols)?);
        separate(
            &[elem_span(out_r, r_len)?, optional_span(out_abs, r_len)?],
            &[
                elem_span(indptr, ends)?,
                elem_span(indices, nnz)?,
                elem_span(data, nnz)?,
                elem_span(x, x_len)?,
                elem_span(b, r_len)?,
            ],
        )?;
        let (indptr, indices) = unsafe { (view(indptr, ends)?, view(indices, nnz)?) };
        if !csr_rows_ok(indptr, indices, n_cols, nnz) {
            return Err(RGSAFEMATH_ERR_INVALID_ARG);
        }
        let (data, x, b) = unsafe { (view(data, nnz)?, view(x, x_len)?, view(b, r_len)?) };
        let out_abs = if out_abs.is_null() {
            None
        } else {
            Some(unsafe { view_mut(out_abs, r_len) }?)
        };
        let out_r = unsafe { view_mut(out_r, r_len) }?;
        csr_dot2_residual(indptr, indices, data, x, b, m, rhs_cols, out_r, out_abs);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ozaki2_dot(
    x: *const f64,
    y: *const f64,
    n: usize,
    out_val: *mut f64,
    out_bound: *mut f64,
) -> i32 {
    status(|| {
        separate(&[elem_span(out_val, 1)?, optional_span(out_bound, 1)?], &[])?;
        let (x, y) = unsafe { (view(x, n)?, view(y, n)?) };
        let (value, bound, _) = ozaki2_dot(x, y, ozaki_mode(out_bound));
        unsafe {
            *out_val = value;
            store_optional(out_bound, bound.as_slice())
        }
    })
}

/// A caller with an output for the error bound asks for the certified mode.
fn ozaki_mode(out_bound: *const f64) -> OzakiMode {
    if out_bound.is_null() {
        OzakiMode::Accurate
    } else {
        OzakiMode::Certified
    }
}

type OzakiProduct =
    fn(&[f64], &[f64], usize, usize, usize, OzakiMode, &mut [f64], Option<&mut [f64]>) -> usize;

/// Runs the product `kernel`, with an error bound of each entry unless `out_bound` is null.
///
/// # Safety
/// Same as [`product_buffers`]. `out_bound` is null or addresses as many values as `out_val`.
unsafe fn ozaki_gemm(
    a: *const f64,
    b: *const f64,
    [m, k, n]: [usize; 3],
    out_val: *mut f64,
    out_bound: *mut f64,
    kernel: OzakiProduct,
) -> i32 {
    if m == 0 || n == 0 {
        return RGSAFEMATH_OK;
    }
    status(|| {
        let [mk, kn, mn] = [area(m, k)?, area(k, n)?, area(m, n)?];
        separate(
            &[optional_span(out_bound, mn)?],
            &[
                elem_span(a, mk)?,
                elem_span(b, kn)?,
                elem_span(out_val, mn)?,
            ],
        )?;
        let (a, b, value) = unsafe { product_buffers(a, b, out_val, [m, k, n]) }?;
        let bound = if out_bound.is_null() {
            None
        } else {
            Some(unsafe { view_mut(out_bound, mn) }?)
        };
        kernel(a, b, m, k, n, ozaki_mode(out_bound), value, bound);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ozaki2_gemm(
    a: *const f64,
    b: *const f64,
    m: usize,
    k: usize,
    n: usize,
    out_val: *mut f64,
    out_bound: *mut f64,
) -> i32 {
    unsafe { ozaki_gemm(a, b, [m, k, n], out_val, out_bound, ozaki2_gemm_into) }
}

/// Column-major Ozaki Scheme II CRT exact-mantissa GEMM (`out_bound` may be null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ozaki2_gemm_cm(
    a: *const f64,
    b: *const f64,
    m: usize,
    k: usize,
    n: usize,
    out_val: *mut f64,
    out_bound: *mut f64,
) -> i32 {
    let kernel = ozaki2_gemm_into_colmajor;
    unsafe { ozaki_gemm(a, b, [m, k, n], out_val, out_bound, kernel) }
}

/// Upper triangle of the Gram matrix, and the sums of the columns.
type Gram<T> = (Vec<T>, Vec<T>);

/// Runs the Gram `kernel` on `n_rows` rows and stores its results.
///
/// # Safety
/// `rows` addresses `n_rows * cols` readable values, `out_gram` addresses `cols * cols`
/// writable ones, and `out_mean` addresses `cols` of them.
unsafe fn gram_upper<T: Copy>(
    rows: *const u16,
    [n_rows, cols]: [usize; 2],
    out_gram: *mut T,
    out_mean: *mut T,
    kernel: fn(&[u16], usize) -> Result<Gram<T>, OzakiError>,
) -> i32 {
    if cols == 0 {
        return RGSAFEMATH_OK;
    }
    status(|| {
        let (len, gram_len) = (area(n_rows, cols)?, area(cols, cols)?);
        separate(
            &[elem_span(out_gram, gram_len)?, elem_span(out_mean, cols)?],
            &[],
        )?;
        let (gram, mean) = kernel(unsafe { view(rows, len) }?, cols).map_err(|err| match err {
            OzakiError::Shape => RGSAFEMATH_ERR_SHAPE,
            OzakiError::Range => RGSAFEMATH_ERR_RANGE,
        })?;
        unsafe {
            store(out_gram, &gram)?;
            store(out_mean, &mean)
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gram_upper_u64(
    rows: *const u16,
    n_rows: usize,
    cols: usize,
    out_gram: *mut u64,
    out_mean: *mut u64,
) -> i32 {
    unsafe {
        gram_upper(rows, [n_rows, cols], out_gram, out_mean, |rows, cols| {
            Ok(gram_upper_u64(rows, cols))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gram_upper_f64_simd(
    rows: *const u16,
    n_rows: usize,
    cols: usize,
    out_gram: *mut f64,
    out_mean: *mut f64,
) -> i32 {
    unsafe {
        gram_upper(rows, [n_rows, cols], out_gram, out_mean, |rows, cols| {
            Ok(gram_upper_f64_simd(rows, cols))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gram_upper_ozaki_ii(
    rows: *const u16,
    n_rows: usize,
    cols: usize,
    out_gram: *mut u64,
    out_mean: *mut u64,
) -> i32 {
    let kernel = gram_upper_ozaki_ii;
    unsafe { gram_upper(rows, [n_rows, cols], out_gram, out_mean, kernel) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_ln_certified(x: f64) -> f64 {
    ln_certified(x)
}

/// Optional logarithm. Same special values as [`rgsafemath_ln_certified`].
/// It stays within 1 ULP of [`rgsafemath_ln_certified`].
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_ln_fast(x: f64) -> f64 {
    ln_fast(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_ln1p_certified(t: f64) -> f64 {
    ln1p_certified(t)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_log2_certified(x: f64) -> f64 {
    log2_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_log10_certified(x: f64) -> f64 {
    log10_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_exp_certified(x: f64) -> f64 {
    exp_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_expm1_certified(x: f64) -> f64 {
    expm1_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_atan_certified(x: f64) -> f64 {
    atan_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_asin_certified(x: f64) -> f64 {
    rgsafemath_core::asin_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_acos_certified(x: f64) -> f64 {
    rgsafemath_core::acos_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_atan2_certified(y: f64, x: f64) -> f64 {
    rgsafemath_core::atan2_certified(y, x)
}

/// `h` and `rotation` hold nine values, row by row. `lambda` can be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_frame_kabsch_rotation(
    h: *const f64,
    rotation: *mut f64,
    lambda: *mut f64,
) -> i32 {
    status(|| {
        separate(&[elem_span(rotation, 9)?, optional_span(lambda, 1)?], &[])?;
        // The fit reads the matrix in place. A copy would hold up its first loads.
        let h = unsafe { view(h.cast::<[[f64; 3]; 3]>(), 1) }?;
        let fit = rgsafemath_core::frameops::frame_kabsch_rotation(&h[0]);
        unsafe {
            store(rotation, fit.rotation.as_flattened())?;
            store_optional(lambda, &[fit.lambda])
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_half_minus_atan_over_pi(t: f64) -> f64 {
    half_minus_atan_over_pi(t)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_one_minus_sum(probs: *const f64, n: usize) -> f64 {
    value(|| Ok(one_minus_sum(unsafe { view(probs, n) }?)))
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_erfcx_certified(x: f64) -> f64 {
    erfcx_certified(x)
}

/// Derivative of `erfcx` at `x`.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_erfcx_deriv_certified(x: f64) -> f64 {
    rgsafemath_core::erfcx_deriv_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_erfc_certified(x: f64) -> f64 {
    erfc_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_erf_certified(x: f64) -> f64 {
    erf_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_lambert_w0_certified(z: f64) -> f64 {
    lambert_w0_certified(z)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_lambert_wm1_certified(z: f64) -> f64 {
    lambert_wm1_certified(z)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_phi1_certified(x: f64) -> f64 {
    phi1_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_phi2_certified(x: f64) -> f64 {
    phi2_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_sinpi_certified(x: f64) -> f64 {
    sinpi_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_cospi_certified(x: f64) -> f64 {
    cospi_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_log_add_exp_certified(a: f64, b: f64) -> f64 {
    log_add_exp_certified(a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_log_sum_exp_certified(xs: *const f64, n: usize) -> f64 {
    value(|| Ok(log_sum_exp_certified(unsafe { view(xs, n) }?)))
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_ln_gamma_certified(x: f64) -> f64 {
    ln_gamma_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_normal_cdf_certified(x: f64) -> f64 {
    normal_cdf_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_normal_sf_certified(x: f64) -> f64 {
    normal_sf_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_normal_pdf_certified(x: f64) -> f64 {
    normal_pdf_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_normal_quantile_certified(p: f64) -> f64 {
    normal_quantile_certified(p)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_normal_isf_certified(q: f64) -> f64 {
    normal_isf_certified(q)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_ln_beta_certified(a: f64, b: f64) -> f64 {
    ln_beta_certified(a, b)
}

/// Writes the two results of a function.
///
/// A null pointer is left untouched. The two outputs are not written when they
/// are the same pointer, which would make the results alias.
///
/// # Safety
/// `first` and `second` are null or writable.
unsafe fn write_pair(results: (f64, f64), first: *mut f64, second: *mut f64) {
    if !first.is_null() && core::ptr::eq(first, second) {
        return;
    }
    for (value, out) in [(results.0, first), (results.1, second)] {
        if !out.is_null() && out.is_aligned() {
            unsafe { *out = value };
        }
    }
}

/// Both tails of the regularized incomplete beta function.
///
/// A null pointer is left untouched. The two outputs are not written when they
/// are the same pointer, which would make the tails alias.
///
/// # Safety
/// `lower` and `upper` are null or writable and aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_beta_inc_certified(
    a: f64,
    b: f64,
    x: f64,
    y: f64,
    lower: *mut f64,
    upper: *mut f64,
) {
    unsafe { write_pair(beta_inc_certified(a, b, x, y), lower, upper) }
}

/// Quantile of the beta distribution, and its difference from 1.
///
/// A null pointer is left untouched. The two outputs are not written when they
/// are the same pointer, which would make the results alias.
///
/// # Safety
/// `x` and `y` are null or writable and aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_beta_quantile_certified(
    a: f64,
    b: f64,
    p: f64,
    q: f64,
    x: *mut f64,
    y: *mut f64,
) {
    unsafe { write_pair(beta_quantile_certified(a, b, p, q), x, y) }
}

/// Both tails of the regularized incomplete gamma function.
///
/// A null pointer is left untouched. The two outputs are not written when they
/// are the same pointer, which would make the tails alias.
///
/// # Safety
/// `lower` and `upper` are null or writable and aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gamma_inc_certified(
    a: f64,
    x: f64,
    lower: *mut f64,
    upper: *mut f64,
) {
    unsafe { write_pair(gamma_inc_certified(a, x), lower, upper) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_student_t_sf_certified(t: f64, nu: f64) -> f64 {
    student_t_sf_certified(t, nu)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_student_t_cdf_certified(t: f64, nu: f64) -> f64 {
    student_t_cdf_certified(t, nu)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_student_t_quantile_certified(p: f64, nu: f64) -> f64 {
    student_t_quantile_certified(p, nu)
}

/* --- v0.3.0: Rank-invariant bit-exact superaccumulator (ReproAcc) --- */

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_repro_acc_init() -> ReproAcc {
    ReproAcc::new()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_acc_add(acc: *mut ReproAcc, x: f64) {
    if acc.is_null() || !acc.is_aligned() {
        return;
    }
    unsafe { (*acc).add(x) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_acc_add_slice(
    acc: *mut ReproAcc,
    xs: *const f64,
    n: usize,
) {
    status(|| {
        let mut copy = Vec::new();
        let xs = unsafe { view_beside(xs, n, &[elem_span(acc, 1)?], &mut copy) }?;
        unsafe { (*acc).add_slice(xs) };
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_acc_add_prod(acc: *mut ReproAcc, a: f64, b: f64) {
    if acc.is_null() || !acc.is_aligned() {
        return;
    }
    unsafe { (*acc).add_prod(a, b) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_acc_add_prod3(
    acc: *mut ReproAcc,
    a: f64,
    b: f64,
    c: f64,
) {
    if acc.is_null() || !acc.is_aligned() {
        return;
    }
    unsafe { (*acc).add_prod3(a, b, c) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_acc_merge(dst: *mut ReproAcc, other: *const ReproAcc) {
    status(|| {
        let mut copy = Vec::new();
        let other = unsafe { view_beside(other, 1, &[elem_span(dst, 1)?], &mut copy) }?;
        unsafe { (*dst).merge(&other[0]) };
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_acc_finalize(acc: *const ReproAcc) -> f64 {
    value(|| Ok(unsafe { view(acc, 1) }?[0].finalize()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_acc_to_bytes(acc: *const ReproAcc, out: *mut u8) -> i32 {
    status(|| {
        let mut copy = Vec::new();
        let src =
            unsafe { view_beside(acc, 1, &[elem_span(out, REPRO_ACC_WIRE_BYTES)?], &mut copy) }?;
        let dst = unsafe { view_mut(out, REPRO_ACC_WIRE_BYTES) }?;
        dst.copy_from_slice(&src[0].to_bytes());
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_acc_from_bytes(
    bytes: *const u8,
    out: *mut ReproAcc,
) -> i32 {
    status(|| {
        let mut copy = Vec::new();
        let raw = unsafe {
            view_beside(
                bytes,
                REPRO_ACC_WIRE_BYTES,
                &[elem_span(out, 1)?],
                &mut copy,
            )
        }?;
        let arr: &[u8; REPRO_ACC_WIRE_BYTES] = raw.try_into().map_err(|_| RGSAFEMATH_ERR_SHAPE)?;
        unsafe { store(out, &[ReproAcc::from_bytes(arr)]) }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_exact_triple_acc_init() -> ExactTripleAcc {
    ExactTripleAcc::new()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exact_triple_acc_add(acc: *mut ExactTripleAcc, x: f64) {
    if acc.is_null() || !acc.is_aligned() {
        return;
    }
    unsafe { (*acc).add(x) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exact_triple_acc_add_prod(
    acc: *mut ExactTripleAcc,
    a: f64,
    b: f64,
) {
    if acc.is_null() || !acc.is_aligned() {
        return;
    }
    unsafe { (*acc).add_prod(a, b) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exact_triple_acc_add_prod3(
    acc: *mut ExactTripleAcc,
    a: f64,
    b: f64,
    c: f64,
) {
    if acc.is_null() || !acc.is_aligned() {
        return;
    }
    unsafe { (*acc).add_prod3(a, b, c) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exact_triple_acc_merge(
    dst: *mut ExactTripleAcc,
    other: *const ExactTripleAcc,
) {
    status(|| {
        let mut copy = Vec::new();
        let other = unsafe { view_beside(other, 1, &[elem_span(dst, 1)?], &mut copy) }?;
        unsafe { (*dst).merge(&other[0]) };
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exact_triple_acc_finalize(acc: *const ExactTripleAcc) -> f64 {
    value(|| Ok(unsafe { view(acc, 1) }?[0].finalize()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exact_triple_acc_to_bytes(
    acc: *const ExactTripleAcc,
    out: *mut u8,
) -> i32 {
    status(|| {
        let mut copy = Vec::new();
        let src = unsafe {
            view_beside(
                acc,
                1,
                &[elem_span(out, EXACT_TRIPLE_ACC_WIRE_BYTES)?],
                &mut copy,
            )
        }?;
        let dst = unsafe { view_mut(out, EXACT_TRIPLE_ACC_WIRE_BYTES) }?;
        dst.copy_from_slice(&src[0].to_bytes());
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exact_triple_acc_from_bytes(
    bytes: *const u8,
    out: *mut ExactTripleAcc,
) -> i32 {
    status(|| {
        let mut copy = Vec::new();
        let raw = unsafe {
            view_beside(
                bytes,
                EXACT_TRIPLE_ACC_WIRE_BYTES,
                &[elem_span(out, 1)?],
                &mut copy,
            )
        }?;
        let arr: &[u8; EXACT_TRIPLE_ACC_WIRE_BYTES] =
            raw.try_into().map_err(|_| RGSAFEMATH_ERR_SHAPE)?;
        unsafe { store(out, &[ExactTripleAcc::from_bytes(arr)]) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exact_dot3(
    a: *const f64,
    b: *const f64,
    c: *const f64,
    n: usize,
) -> f64 {
    value(|| unsafe { Ok(exact_dot3(view(a, n)?, view(b, n)?, view(c, n)?)) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_sum(xs: *const f64, n: usize) -> f64 {
    value(|| Ok(repro_sum(unsafe { view(xs, n) }?)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_dot(x: *const f64, y: *const f64, n: usize) -> f64 {
    value(|| unsafe { Ok(repro_dot(view(x, n)?, view(y, n)?)) })
}

/* --- v0.3.0: IEEE 754 binary16 (f16) & bfloat16 (bf16) kernels --- */

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_f16_to_f64(bits: u16) -> f64 {
    f16_to_f64(bits)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_f64_to_f16(x: f64) -> u16 {
    f64_to_f16(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_bf16_to_f64(bits: u16) -> f64 {
    bf16_to_f64(bits)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_f64_to_bf16(x: f64) -> u16 {
    f64_to_bf16(x)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum_f16(bits: *const u16, n: usize) -> f64 {
    value(|| Ok(sum_f16_certified(unsafe { view(bits, n) }?)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum_bf16(bits: *const u16, n: usize) -> f64 {
    value(|| Ok(sum_bf16_certified(unsafe { view(bits, n) }?)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_sum_f16(bits: *const u16, n: usize) -> f64 {
    value(|| Ok(repro_sum_f16(unsafe { view(bits, n) }?)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_sum_bf16(bits: *const u16, n: usize) -> f64 {
    value(|| Ok(repro_sum_bf16(unsafe { view(bits, n) }?)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_f16(a: *const u16, b: *const u16, n: usize) -> f64 {
    value(|| unsafe { Ok(dot_f16_certified(view(a, n)?, view(b, n)?)) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_bf16(a: *const u16, b: *const u16, n: usize) -> f64 {
    value(|| unsafe { Ok(dot_bf16_certified(view(a, n)?, view(b, n)?)) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gemm_f16(
    a: *const u16,
    b: *const u16,
    m: usize,
    k: usize,
    n: usize,
    out: *mut f64,
) -> i32 {
    unsafe { gemm(a, b, [m, k, n], out, gemm_f16_certified) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gemm_bf16(
    a: *const u16,
    b: *const u16,
    m: usize,
    k: usize,
    n: usize,
    out: *mut f64,
) -> i32 {
    unsafe { gemm(a, b, [m, k, n], out, gemm_bf16_certified) }
}

/* --- v0.3.0: Zero-copy DLPack v0.8/v1.0 CPU tensor dispatch --- */

const K_DL_CPU: i32 = 1;
const K_DL_FLOAT: u8 = 2;
const K_DL_BFLOAT: u8 = 4;

#[repr(C)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

#[repr(C)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

#[repr(C)]
pub struct DLTensor {
    pub data: *mut core::ffi::c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

/// # Safety
/// `tensor` is null, misaligned, or addresses a tensor for `'a`.
unsafe fn dl_tensor<'a>(tensor: *const DLTensor) -> Result<&'a DLTensor, i32> {
    elem_span(tensor, 1)?;
    Ok(unsafe { &*tensor })
}

/// Address of the first element of a tensor.
fn dl_base<T>(t: &DLTensor) -> Result<*const T, i32> {
    let offset = usize::try_from(t.byte_offset).map_err(|_| RGSAFEMATH_ERR_INVALID_ARG)?;
    // An offset from a null pointer or past the end of memory gives no address.
    if offset > 0 && (t.data.is_null() || t.data.addr().checked_add(offset).is_none()) {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    Ok(t.data.cast_const().cast::<u8>().wrapping_add(offset).cast())
}

/// # Safety
/// The data of the tensor are `numel` readable values of type `T` for `'a`.
unsafe fn dl_values<'a, T>(t: &DLTensor, numel: usize) -> Result<&'a [T], i32> {
    unsafe { view(dl_base(t)?, numel) }
}

unsafe fn dl_reduce_sum(t: &DLTensor, numel: usize, repro: bool) -> Result<f64, i32> {
    match (t.dtype.code, t.dtype.bits) {
        (K_DL_FLOAT, 64) => {
            let s = unsafe { dl_values::<f64>(t, numel) }?;
            Ok(if repro { repro_sum(s) } else { sum2(s) })
        }
        (K_DL_FLOAT, 32) => {
            let s = unsafe { dl_values::<f32>(t, numel) }?;
            if repro {
                let mut acc = ReproAcc::new();
                for &x in s {
                    acc.add(x as f64);
                }
                Ok(acc.finalize())
            } else {
                let mut acc = Sum2::new();
                for &x in s {
                    acc.add(x as f64);
                }
                Ok(acc.value())
            }
        }
        (K_DL_FLOAT, 16) => {
            let s = unsafe { dl_values::<u16>(t, numel) }?;
            Ok(if repro {
                repro_sum_f16(s)
            } else {
                sum_f16_certified(s)
            })
        }
        (K_DL_BFLOAT, 16) => {
            let s = unsafe { dl_values::<u16>(t, numel) }?;
            Ok(if repro {
                repro_sum_bf16(s)
            } else {
                sum_bf16_certified(s)
            })
        }
        _ => Err(RGSAFEMATH_ERR_INVALID_ARG),
    }
}

unsafe fn dl_reduce_dot(tx: &DLTensor, ty: &DLTensor, n: usize, repro: bool) -> Result<f64, i32> {
    match (tx.dtype.code, tx.dtype.bits) {
        (K_DL_FLOAT, 64) => {
            let (xs, ys) = unsafe { (dl_values::<f64>(tx, n)?, dl_values::<f64>(ty, n)?) };
            Ok(if repro {
                repro_dot(xs, ys)
            } else {
                dot2(xs, ys)
            })
        }
        (K_DL_FLOAT, 32) => {
            let (xs, ys) = unsafe { (dl_values::<f32>(tx, n)?, dl_values::<f32>(ty, n)?) };
            if repro {
                let mut acc = ReproAcc::new();
                for (&x, &y) in xs.iter().zip(ys) {
                    acc.add_prod(x as f64, y as f64);
                }
                Ok(acc.finalize())
            } else {
                let mut acc = Sum2::new();
                for (&x, &y) in xs.iter().zip(ys) {
                    acc.add_prod(x as f64, y as f64);
                }
                Ok(acc.value())
            }
        }
        (K_DL_FLOAT, 16) => {
            let (xs, ys) = unsafe { (dl_values::<u16>(tx, n)?, dl_values::<u16>(ty, n)?) };
            if repro {
                let mut acc = ReproAcc::new();
                for (&x, &y) in xs.iter().zip(ys) {
                    acc.add_prod(f16_to_f64(x), f16_to_f64(y));
                }
                Ok(acc.finalize())
            } else {
                Ok(dot_f16_certified(xs, ys))
            }
        }
        (K_DL_BFLOAT, 16) => {
            let (xs, ys) = unsafe { (dl_values::<u16>(tx, n)?, dl_values::<u16>(ty, n)?) };
            if repro {
                let mut acc = ReproAcc::new();
                for (&x, &y) in xs.iter().zip(ys) {
                    acc.add_prod(bf16_to_f64(x), bf16_to_f64(y));
                }
                Ok(acc.finalize())
            } else {
                Ok(dot_bf16_certified(xs, ys))
            }
        }
        _ => Err(RGSAFEMATH_ERR_INVALID_ARG),
    }
}

unsafe fn dlpack_contiguous_numel(t: &DLTensor) -> Result<usize, i32> {
    if t.device.device_type != K_DL_CPU || t.dtype.lanes != 1 || t.ndim < 0 {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    let ndim = t.ndim as usize;
    let shape = unsafe { view(t.shape, ndim) }?;
    if shape.iter().any(|&dim| dim < 0) {
        return Err(RGSAFEMATH_ERR_SHAPE);
    }
    // The other sizes of a tensor without elements can have a product that overflows.
    if shape.contains(&0) {
        return Ok(0);
    }
    let strides: &[i64] = if t.strides.is_null() {
        &[]
    } else {
        unsafe { view(t.strides, ndim) }?
    };
    let mut numel = 1_i64;
    for (axis, &dim) in shape.iter().enumerate().rev() {
        if dim > 1 && strides.get(axis).is_some_and(|&stride| stride != numel) {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        numel = numel.checked_mul(dim).ok_or(RGSAFEMATH_ERR_SHAPE)?;
    }
    usize::try_from(numel).map_err(|_| RGSAFEMATH_ERR_SHAPE)
}

/// Sum of the elements of a tensor.
///
/// # Safety
/// `tensor` is null or addresses a tensor whose shape, strides and data are readable. `out` is
/// writable.
unsafe fn dlpack_sum(tensor: *const DLTensor, out: *mut f64, repro: bool) -> i32 {
    status(|| {
        let t = unsafe { dl_tensor(tensor) }?;
        elem_span(out, 1)?;
        let sum = match unsafe { dlpack_contiguous_numel(t) }? {
            0 => 0.0,
            numel => unsafe { dl_reduce_sum(t, numel, repro) }?,
        };
        unsafe { *out = sum };
        Ok(())
    })
}

/// Dot product of the elements of two tensors.
///
/// # Safety
/// Same as [`dlpack_sum`] for both tensors.
unsafe fn dlpack_dot(x: *const DLTensor, y: *const DLTensor, out: *mut f64, repro: bool) -> i32 {
    status(|| {
        let (x, y) = unsafe { (dl_tensor(x)?, dl_tensor(y)?) };
        elem_span(out, 1)?;
        let numel = unsafe { dlpack_contiguous_numel(x) }?;
        if unsafe { dlpack_contiguous_numel(y) }? != numel
            || (x.dtype.code, x.dtype.bits) != (y.dtype.code, y.dtype.bits)
        {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        let dot = match numel {
            0 => 0.0,
            _ => unsafe { dl_reduce_dot(x, y, numel, repro) }?,
        };
        unsafe { *out = dot };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dlpack_sum2(tensor: *const DLTensor, out: *mut f64) -> i32 {
    unsafe { dlpack_sum(tensor, out, false) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dlpack_repro_sum(
    tensor: *const DLTensor,
    out: *mut f64,
) -> i32 {
    unsafe { dlpack_sum(tensor, out, true) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dlpack_dot2(
    x: *const DLTensor,
    y: *const DLTensor,
    out: *mut f64,
) -> i32 {
    unsafe { dlpack_dot(x, y, out, false) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dlpack_repro_dot(
    x: *const DLTensor,
    y: *const DLTensor,
    out: *mut f64,
) -> i32 {
    unsafe { dlpack_dot(x, y, out, true) }
}

/// Entries, rows and columns of a contiguous binary64 matrix.
///
/// # Safety
/// `tensor` is null or addresses a tensor whose shape and strides are readable.
unsafe fn dl_matrix(tensor: *const DLTensor) -> Result<(*const f64, usize, usize), i32> {
    let t = unsafe { dl_tensor(tensor) }?;
    if t.ndim != 2 || (t.dtype.code, t.dtype.bits) != (K_DL_FLOAT, 64) {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    unsafe { dlpack_contiguous_numel(t) }?;
    let shape = unsafe { view(t.shape, 2) }?;
    let size = |axis: usize| usize::try_from(shape[axis]).map_err(|_| RGSAFEMATH_ERR_SHAPE);
    Ok((dl_base(t)?, size(0)?, size(1)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dlpack_ozaki2_gemm(
    a: *const DLTensor,
    b: *const DLTensor,
    out_val: *mut f64,
    out_bound: *mut f64,
) -> i32 {
    status(|| {
        let ((a, m, k), (b, rows_of_b, n)) = unsafe { (dl_matrix(a)?, dl_matrix(b)?) };
        if k != rows_of_b {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        match unsafe { rgsafemath_ozaki2_gemm(a, b, m, k, n, out_val, out_bound) } {
            RGSAFEMATH_OK => Ok(()),
            rc => Err(rc),
        }
    })
}

// ============================================================================
// Batched SIMD slice entry points (v0.4.0, AVX-512F / AVX2+FMA runtime dispatch)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exp_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    // This kernel reads a vector before it writes there, so the same buffer needs no copy.
    if core::ptr::eq(xs, out) {
        return status(|| {
            rgsafemath_core::exp_certified_slice_inplace(unsafe { view_mut(out, n) }?);
            Ok(())
        });
    }
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::exp_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ln_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::ln_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_expm1_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::expm1_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_expm1_slice_parallel(
    xs: *const f64,
    out: *mut f64,
    n: usize,
) -> i32 {
    unsafe { map_f64_slice_parallel(xs, out, n, rgsafemath_core::expm1_certified_slice_parallel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ln1p_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::ln1p_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ln1p_slice_parallel(
    xs: *const f64,
    out: *mut f64,
    n: usize,
) -> i32 {
    unsafe { map_f64_slice_parallel(xs, out, n, rgsafemath_core::ln1p_certified_slice_parallel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_atan_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::atan_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_atan_slice_parallel(
    xs: *const f64,
    out: *mut f64,
    n: usize,
) -> i32 {
    unsafe { map_f64_slice_parallel(xs, out, n, rgsafemath_core::atan_certified_slice_parallel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_asin_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::asin_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_asin_slice_parallel(
    xs: *const f64,
    out: *mut f64,
    n: usize,
) -> i32 {
    unsafe { map_f64_slice_parallel(xs, out, n, rgsafemath_core::asin_certified_slice_parallel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_acos_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::acos_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_acos_slice_parallel(
    xs: *const f64,
    out: *mut f64,
    n: usize,
) -> i32 {
    unsafe { map_f64_slice_parallel(xs, out, n, rgsafemath_core::acos_certified_slice_parallel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_erf_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::erf_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_erf_slice_parallel(
    xs: *const f64,
    out: *mut f64,
    n: usize,
) -> i32 {
    unsafe { map_f64_slice_parallel(xs, out, n, rgsafemath_core::erf_certified_slice_parallel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_erfc_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::erfc_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_erfc_slice_parallel(
    xs: *const f64,
    out: *mut f64,
    n: usize,
) -> i32 {
    unsafe { map_f64_slice_parallel(xs, out, n, rgsafemath_core::erfc_certified_slice_parallel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_atan2_slice(
    ys: *const f64,
    xs: *const f64,
    out: *mut f64,
    n: usize,
) -> i32 {
    unsafe { map_two_slices(ys, xs, out, n, rgsafemath_core::atan2_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_atan2_slice_parallel(
    ys: *const f64,
    xs: *const f64,
    out: *mut f64,
    n: usize,
) -> i32 {
    let kernel = rgsafemath_core::atan2_certified_slice_parallel;
    unsafe { map_two_slices(ys, xs, out, n, kernel) }
}

/// [`map_slices`] for two inputs.
///
/// # Safety
/// Same as [`map_slices`].
unsafe fn map_two_slices(
    xs: *const f64,
    ys: *const f64,
    out: *mut f64,
    n: usize,
    kernel: fn(&[f64], &[f64], &mut [f64]),
) -> i32 {
    let kernel = |[xs, ys]: [&[f64]; 2], out: &mut [f64]| {
        kernel(xs, ys, out);
        Ok(())
    };
    status(|| unsafe { map_slices([xs, ys], out, n, kernel) })
}

/// Same bits as [`rgsafemath_ln_fast`] on each element. Not the certified default.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ln_fast_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::ln_fast_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_erfcx_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::erfcx_certified_slice) }
}

/// Derivative of `erfcx` at `xs`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_erfcx_deriv_certified_slice(
    xs: *const f64,
    out: *mut f64,
    n: usize,
) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::erfcx_deriv_certified_slice) }
}

/// Derivative of `erfcx` at `xs`, given `ys[i] = erfcx(xs[i])`. `out` may alias an input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_erfcx_deriv_slice(
    xs: *const f64,
    ys: *const f64,
    out: *mut f64,
    n: usize,
) -> i32 {
    unsafe { map_two_slices(xs, ys, out, n, rgsafemath_core::erfcx_deriv_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_phi1_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::phi1_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_phi2_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::phi2_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sinpi_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::sinpi_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_cospi_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::cospi_certified_slice) }
}

/// Runs a slice kernel with two results per element. The input may alias an output. Nothing
/// is written if the outputs overlap each other.
unsafe fn map_f64_pair_slice(
    xs: *const f64,
    n: usize,
    first_out: *mut f64,
    second_out: *mut f64,
    kernel: fn(&[f64], &mut [f64], &mut [f64]),
) {
    status(|| {
        let outputs = [elem_span(first_out, n)?, elem_span(second_out, n)?];
        separate(&outputs, &[])?;
        let mut copy = Vec::new();
        let xs = unsafe { view_beside(xs, n, &outputs, &mut copy) }?;
        let (first_out, second_out) =
            unsafe { (view_mut(first_out, n)?, view_mut(second_out, n)?) };
        kernel(xs, first_out, second_out);
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sincospi(x: f64, s_out: *mut f64, c_out: *mut f64) {
    unsafe { write_pair(rgsafemath_core::sincospi_certified(x), s_out, c_out) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sincospi_slice(
    xs: *const f64,
    n: usize,
    s_out: *mut f64,
    c_out: *mut f64,
) {
    let kernel = rgsafemath_core::sincospi_certified_slice;
    unsafe { map_f64_pair_slice(xs, n, s_out, c_out, kernel) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sinhc_pair(x: f64, sinhc_out: *mut f64, e_out: *mut f64) {
    unsafe { write_pair(rgsafemath_core::sinhc_pair_certified(x), sinhc_out, e_out) };
}

// Circular functions of an angle in radians, hyperbolic functions and powers.

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_sin_certified(x: f64) -> f64 {
    rgsafemath_core::sin_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_cos_certified(x: f64) -> f64 {
    rgsafemath_core::cos_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_tan_certified(x: f64) -> f64 {
    rgsafemath_core::tan_certified(x)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sincos(x: f64, s_out: *mut f64, c_out: *mut f64) {
    unsafe { write_pair(rgsafemath_core::sincos_certified(x), s_out, c_out) };
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_sinh_certified(x: f64) -> f64 {
    rgsafemath_core::sinh_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_cosh_certified(x: f64) -> f64 {
    rgsafemath_core::cosh_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_tanh_certified(x: f64) -> f64 {
    rgsafemath_core::tanh_certified(x)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sinhcosh(x: f64, s_out: *mut f64, c_out: *mut f64) {
    unsafe { write_pair(rgsafemath_core::sinhcosh_certified(x), s_out, c_out) };
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_asinh_certified(x: f64) -> f64 {
    rgsafemath_core::asinh_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_acosh_certified(x: f64) -> f64 {
    rgsafemath_core::acosh_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_atanh_certified(x: f64) -> f64 {
    rgsafemath_core::atanh_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_pow_certified(x: f64, y: f64) -> f64 {
    rgsafemath_core::pow_certified(x, y)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_hypot_certified(x: f64, y: f64) -> f64 {
    rgsafemath_core::hypot_certified(x, y)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_cbrt_certified(x: f64) -> f64 {
    rgsafemath_core::cbrt_certified(x)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sin_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::sin_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_cos_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::cos_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sincos_slice(
    xs: *const f64,
    n: usize,
    s_out: *mut f64,
    c_out: *mut f64,
) {
    let kernel = rgsafemath_core::sincos_certified_slice;
    unsafe { map_f64_pair_slice(xs, n, s_out, c_out, kernel) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sinh_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::sinh_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_cosh_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::cosh_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sinhcosh_slice(
    xs: *const f64,
    n: usize,
    s_out: *mut f64,
    c_out: *mut f64,
) {
    let kernel = rgsafemath_core::sinhcosh_certified_slice;
    unsafe { map_f64_pair_slice(xs, n, s_out, c_out, kernel) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_tanh_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::tanh_certified_slice) }
}

// ============================================================================
// Kahan Mindless.pdf & SIAM SISC/SIMAX Primitives (v0.5.1+)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_blue_norm2(x: *const f64, n: usize) -> f64 {
    value(|| Ok(rgsafemath_core::blue_norm2(unsafe { view(x, n) }?)))
}

#[allow(clippy::too_many_arguments)]
fn reduce_options(
    share: u32,
    proof: u32,
    merge: u32,
    workers: u32,
    parallel_from: usize,
    block_elems: usize,
    prefetch_bytes: u32,
    prefetch: u32,
) -> rgsafemath_core::ReduceOptions {
    use rgsafemath_core::{
        ReduceLaneSplit, ReduceMerge, ReduceOptions, ReducePrefetch, ReduceProof, ReduceShare,
    };
    ReduceOptions {
        share: match share {
            1 => ReduceShare::Lanes,
            2 => ReduceShare::Blocks,
            _ => ReduceShare::Serial,
        },
        proof: match proof {
            1 => ReduceProof::Knuth,
            2 => ReduceProof::Dominating,
            _ => ReduceProof::Proved,
        },
        lane_split: ReduceLaneSplit::Auto,
        merge: if merge == 1 {
            ReduceMerge::Pairwise
        } else {
            ReduceMerge::Index
        },
        workers,
        parallel_from,
        block_elems,
        prefetch_bytes,
        prefetch: match prefetch {
            1 => ReducePrefetch::T1,
            2 => ReducePrefetch::T2,
            3 => ReducePrefetch::Nta,
            _ => ReducePrefetch::T0,
        },
        ..ReduceOptions::default()
    }
}

/// Apply the lane split, the two-sum prefix, and the norm tail.
fn tune_options(
    opts: &mut rgsafemath_core::ReduceOptions,
    lane_split: u32,
    twosum_prefix: usize,
    norm_tail: u32,
) {
    if lane_split == 1 {
        opts.lane_split = rgsafemath_core::ReduceLaneSplit::Requested;
    }
    opts.twosum_prefix = twosum_prefix;
    opts.norm_tail = if norm_tail == 0 {
        rgsafemath_core::ReduceNormTail::OneStep
    } else {
        rgsafemath_core::ReduceNormTail::TwoStep
    };
}

/// Certified norm under a chosen schedule.
///
/// `share` 0 is serial, 1 is lanes, and 2 is blocks.
/// Lane workers stay on 8-lane groups for one or two workers, and on
/// 4-lane groups after that. At most four lane workers run.
/// `rgsafemath_blue_norm2_split` can run up to 16 lane workers.
/// `proof` 1 is Knuth's two-sum inside a block.
/// On the serial dot, `proof` 1 keeps the previous two-sum tail.
/// `proof` 2 runs the dominating dot on the calling thread.
/// That dot uses the proved tail.
/// `merge` 1 is a pairwise block merge.
/// `prefetch` 0 to 3 is T0, T1, T2, and non-temporal.
/// A block prefetch warms each cache line of the L1 lead-in.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_blue_norm2_with(
    x: *const f64,
    n: usize,
    share: u32,
    proof: u32,
    merge: u32,
    workers: u32,
    parallel_from: usize,
    block_elems: usize,
    prefetch_bytes: u32,
    prefetch: u32,
) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let Ok(slice) = (unsafe { view(x, n) }) else {
        return f64::NAN;
    };
    let opts = reduce_options(
        share,
        proof,
        merge,
        workers,
        parallel_from,
        block_elems,
        prefetch_bytes,
        prefetch,
    );
    rgsafemath_core::blue_norm2_with(slice, opts)
}

/// Certified dot under a chosen schedule.
///
/// The codes are those of `rgsafemath_blue_norm2_with`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_dot2_with(
    x: *const f64,
    y: *const f64,
    n: usize,
    share: u32,
    proof: u32,
    merge: u32,
    workers: u32,
    parallel_from: usize,
    block_elems: usize,
    prefetch_bytes: u32,
    prefetch: u32,
) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let Ok(xs) = (unsafe { view(x, n) }) else {
        return f64::NAN;
    };
    let Ok(ys) = (unsafe { view(y, n) }) else {
        return f64::NAN;
    };
    let opts = reduce_options(
        share,
        proof,
        merge,
        workers,
        parallel_from,
        block_elems,
        prefetch_bytes,
        prefetch,
    );
    rgsafemath_core::dot2_with(xs, ys, opts)
}

/// Certified norm under a chosen schedule and lane split.
///
/// The codes are those of `rgsafemath_blue_norm2_with`.
/// `lane_split` 0 keeps the SIMD groups.
/// `lane_split` 1 runs the requested lane workers, up to 16.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_blue_norm2_split(
    x: *const f64,
    n: usize,
    share: u32,
    proof: u32,
    merge: u32,
    workers: u32,
    parallel_from: usize,
    block_elems: usize,
    prefetch_bytes: u32,
    prefetch: u32,
    lane_split: u32,
) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let Ok(slice) = (unsafe { view(x, n) }) else {
        return f64::NAN;
    };
    let mut opts = reduce_options(
        share,
        proof,
        merge,
        workers,
        parallel_from,
        block_elems,
        prefetch_bytes,
        prefetch,
    );
    if lane_split == 1 {
        opts.lane_split = rgsafemath_core::ReduceLaneSplit::Requested;
    }
    rgsafemath_core::blue_norm2_with(slice, opts)
}

/// Certified dot under a chosen schedule and lane split.
///
/// The codes are those of `rgsafemath_blue_norm2_split`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_dot2_split(
    x: *const f64,
    y: *const f64,
    n: usize,
    share: u32,
    proof: u32,
    merge: u32,
    workers: u32,
    parallel_from: usize,
    block_elems: usize,
    prefetch_bytes: u32,
    prefetch: u32,
    lane_split: u32,
) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let Ok(xs) = (unsafe { view(x, n) }) else {
        return f64::NAN;
    };
    let Ok(ys) = (unsafe { view(y, n) }) else {
        return f64::NAN;
    };
    let mut opts = reduce_options(
        share,
        proof,
        merge,
        workers,
        parallel_from,
        block_elems,
        prefetch_bytes,
        prefetch,
    );
    if lane_split == 1 {
        opts.lane_split = rgsafemath_core::ReduceLaneSplit::Requested;
    }
    rgsafemath_core::dot2_with(xs, ys, opts)
}

/// Certified norm under a chosen schedule, lane split, two-sum prefix, and tail.
///
/// The codes are those of `rgsafemath_blue_norm2_split`.
/// `twosum_prefix` is the aligned entries on Knuth's two-sum before a proved tail.
/// `norm_tail` 0 is one 16-element step per turn, and any other value is two.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_blue_norm2_tuned(
    x: *const f64,
    n: usize,
    share: u32,
    proof: u32,
    merge: u32,
    workers: u32,
    parallel_from: usize,
    block_elems: usize,
    prefetch_bytes: u32,
    prefetch: u32,
    lane_split: u32,
    twosum_prefix: usize,
    norm_tail: u32,
) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let Ok(slice) = (unsafe { view(x, n) }) else {
        return f64::NAN;
    };
    let mut opts = reduce_options(
        share,
        proof,
        merge,
        workers,
        parallel_from,
        block_elems,
        prefetch_bytes,
        prefetch,
    );
    tune_options(&mut opts, lane_split, twosum_prefix, norm_tail);
    rgsafemath_core::blue_norm2_with(slice, opts)
}

/// Certified dot under the codes of `rgsafemath_blue_norm2_tuned`.
/// The default proof uses the proved tail.
/// A non-default `twosum_prefix` on that proof is honored.
/// `proof` 1 keeps the previous two-sum tail on the serial dot.
/// `proof` 2 runs the dominating dot on the calling thread.
/// That dot uses the proved tail and honors `twosum_prefix`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_dot2_tuned(
    x: *const f64,
    y: *const f64,
    n: usize,
    share: u32,
    proof: u32,
    merge: u32,
    workers: u32,
    parallel_from: usize,
    block_elems: usize,
    prefetch_bytes: u32,
    prefetch: u32,
    lane_split: u32,
    twosum_prefix: usize,
    norm_tail: u32,
) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let Ok(xs) = (unsafe { view(x, n) }) else {
        return f64::NAN;
    };
    let Ok(ys) = (unsafe { view(y, n) }) else {
        return f64::NAN;
    };
    let mut opts = reduce_options(
        share,
        proof,
        merge,
        workers,
        parallel_from,
        block_elems,
        prefetch_bytes,
        prefetch,
    );
    tune_options(&mut opts, lane_split, twosum_prefix, norm_tail);
    rgsafemath_core::dot2_with(xs, ys, opts)
}

/// Certified dot under the codes of `rgsafemath_dot2_tuned` and a product floor.
/// `product_floor` 0 is the decremented-magnitude minimum.
/// `1` compares the product and the two factors.
/// `2` keeps a raw minimum and scans when that minimum is zero.
/// `3` is the repaired product step.
/// `4` records a lane whose sum did not keep the product.
/// `5` xors the magnitude bits of the lane step and the product.
/// Any other code selects the repaired step.
/// `rgsafemath_dot2_tuned` is unchanged.
/// Lane and block shares stay on Knuth's two-sum.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_dot2_tuned_floor(
    x: *const f64,
    y: *const f64,
    n: usize,
    share: u32,
    proof: u32,
    merge: u32,
    workers: u32,
    parallel_from: usize,
    block_elems: usize,
    prefetch_bytes: u32,
    prefetch: u32,
    lane_split: u32,
    twosum_prefix: usize,
    norm_tail: u32,
    product_floor: u32,
) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let Ok(xs) = (unsafe { view(x, n) }) else {
        return f64::NAN;
    };
    let Ok(ys) = (unsafe { view(y, n) }) else {
        return f64::NAN;
    };
    let mut opts = reduce_options(
        share,
        proof,
        merge,
        workers,
        parallel_from,
        block_elems,
        prefetch_bytes,
        prefetch,
    );
    tune_options(&mut opts, lane_split, twosum_prefix, norm_tail);
    opts.product_floor = match product_floor {
        0 => rgsafemath_core::ProductFloor::Magnitude,
        1 => rgsafemath_core::ProductFloor::Mask,
        2 => rgsafemath_core::ProductFloor::Rescan,
        4 => rgsafemath_core::ProductFloor::Dropped,
        5 => rgsafemath_core::ProductFloor::Bits,
        _ => rgsafemath_core::ProductFloor::Repair,
    };
    rgsafemath_core::dot2_with(xs, ys, opts)
}

/// One pass of the certified norm of `x`, the certified norm of `y`, and `dot2`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_fused_norm_dot(
    x: *const f64,
    y: *const f64,
    n: usize,
    norm_x: *mut f64,
    norm_y: *mut f64,
    dot: *mut f64,
) -> i32 {
    unsafe {
        three_results(
            x,
            y,
            n,
            [norm_x, norm_y, dot],
            rgsafemath_core::fused_norm_dot,
        )
    }
}

/// [`rgsafemath_fused_norm_dot`] over chunks. The bits can differ.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_fused_norm_dot_parallel(
    x: *const f64,
    y: *const f64,
    n: usize,
    norm_x: *mut f64,
    norm_y: *mut f64,
    dot: *mut f64,
) -> i32 {
    let kernel = rgsafemath_core::fused_norm_dot_parallel;
    unsafe { three_results(x, y, n, [norm_x, norm_y, dot], kernel) }
}

/// The norms of two vectors and their dot product or angle.
type ThreeResults = fn(&[f64], &[f64]) -> (f64, f64, f64);

/// Stores the three results of `kernel` for two vectors.
///
/// # Safety
/// `x` and `y` address `n` readable values, and each output is writable.
unsafe fn three_results(
    x: *const f64,
    y: *const f64,
    n: usize,
    [a, b, c]: [*mut f64; 3],
    kernel: ThreeResults,
) -> i32 {
    status(|| {
        separate(&[elem_span(a, 1)?, elem_span(b, 1)?, elem_span(c, 1)?], &[])?;
        let results = unsafe { kernel(view(x, n)?, view(y, n)?) };
        unsafe { (*a, *b, *c) = results };
        Ok(())
    })
}

/// Returns 1 when the pages were placed, and 0 otherwise. Values are unchanged.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_place_local(buf: *mut f64, n: usize) -> i32 {
    if n == 0 {
        return 0;
    }
    let slice = match unsafe { view_mut(buf, n) } {
        Ok(slice) => slice,
        Err(_) => return 0,
    };
    i32::from(rgsafemath_core::place_local(slice))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_norm2_plain(x: *const f64, n: usize) -> f64 {
    value(|| Ok(rgsafemath_core::norm2_plain(unsafe { view(x, n) }?)))
}

/// Batched Euclidean 2-norms for each row of a contiguous row-major `rows x cols` matrix.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_blue_norm2_rows(
    data: *const f64,
    rows: usize,
    cols: usize,
    out: *mut f64,
) -> i32 {
    status(|| {
        let len = area(rows, cols)?;
        separate(&[elem_span(out, rows)?], &[elem_span(data, len)?])?;
        let (data, out) = unsafe { (view(data, len)?, view_mut(out, rows)?) };
        blue_norm2_rows(data, rows, cols, out);
        Ok(())
    })
}

/// Checks the pointers of a kernel that reduces each pair of rows to one number, and runs it.
unsafe fn row_pair_kernel(
    x: *const f64,
    y: *const f64,
    rows: usize,
    cols: usize,
    out: *mut f64,
    kernel: impl FnOnce(&[f64], &[f64], &mut [f64]),
) -> i32 {
    status(|| {
        let len = area(rows, cols)?;
        separate(
            &[elem_span(out, rows)?],
            &[elem_span(x, len)?, elem_span(y, len)?],
        )?;
        let (x, y, out) = unsafe { (view(x, len)?, view(y, len)?, view_mut(out, rows)?) };
        kernel(x, y, out);
        Ok(())
    })
}

/// Certified dot of each row. `out[r]` matches `rgsafemath_dot2` on that row.
/// `x` and `y` may alias. `out` must not overlap either input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot2_rows(
    x: *const f64,
    y: *const f64,
    rows: usize,
    cols: usize,
    out: *mut f64,
) -> i32 {
    let kernel = |x: &[f64], y: &[f64], out: &mut [f64]| dot2_rows(x, y, rows, cols, out);
    unsafe { row_pair_kernel(x, y, rows, cols, out, kernel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_dot_rows(
    x: *const f64,
    y: *const f64,
    rows: usize,
    cols: usize,
    out: *mut f64,
) -> i32 {
    let kernel = |x: &[f64], y: &[f64], out: &mut [f64]| repro_dot_rows(x, y, cols, out);
    unsafe { row_pair_kernel(x, y, rows, cols, out, kernel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_angle_rad(x: *const f64, y: *const f64, n: usize) -> f64 {
    value(|| unsafe { Ok(rgsafemath_core::angle_rad(view(x, n)?, view(y, n)?)) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_angle_rad_plain(x: *const f64, y: *const f64, n: usize) -> f64 {
    value(|| unsafe { Ok(rgsafemath_core::angle_rad_plain(view(x, n)?, view(y, n)?)) })
}

/// Angle plus both input norms. The angle matches `rgsafemath_angle_rad`.
/// Each norm matches `rgsafemath_blue_norm2` on that input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_angle_rad_with_norms(
    x: *const f64,
    y: *const f64,
    n: usize,
    angle_out: *mut f64,
    norm_x: *mut f64,
    norm_y: *mut f64,
) -> i32 {
    let kernel = rgsafemath_core::angle_rad_with_norms;
    unsafe { three_results(x, y, n, [angle_out, norm_x, norm_y], kernel) }
}

/// Acute angle plus both input norms.
/// The angle matches `rgsafemath_acute_angle_rad`.
/// Each norm matches `rgsafemath_blue_norm2` on that input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_acute_angle_rad_with_norms(
    x: *const f64,
    y: *const f64,
    n: usize,
    angle_out: *mut f64,
    norm_x: *mut f64,
    norm_y: *mut f64,
) -> i32 {
    let kernel = rgsafemath_core::acute_angle_rad_with_norms;
    unsafe { three_results(x, y, n, [angle_out, norm_x, norm_y], kernel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_acute_angle_rad(x: *const f64, y: *const f64, n: usize) -> f64 {
    value(|| unsafe { Ok(rgsafemath_core::acute_angle_rad(view(x, n)?, view(y, n)?)) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_subspace_angles_rad(
    q_a: *const f64,
    q_b: *const f64,
    m: usize,
    pa: usize,
    pb: usize,
    out_angles: *mut f64,
) -> i32 {
    status(|| {
        if m == 0 || pa == 0 || pb == 0 {
            return Err(RGSAFEMATH_ERR_INVALID_ARG);
        }
        elem_span(out_angles, pa.min(pb))?;
        let (q_a, q_b) = unsafe { (view(q_a, area(m, pa)?)?, view(q_b, area(m, pb)?)?) };
        let angles = rgsafemath_core::subspace_angles_rad(q_a, q_b, m, pa, pb);
        unsafe { store(out_angles, &angles) }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_log1mexp(a: f64) -> f64 {
    rgsafemath_core::log1mexp(a)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_log1mexp_slice(a: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(a, out, n, rgsafemath_core::log1mexp_slice) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_sigmoid_certified(x: f64) -> f64 {
    rgsafemath_core::sigmoid_certified(x)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sigmoid_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::sigmoid_certified_slice) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_log_sigmoid_certified(x: f64) -> f64 {
    rgsafemath_core::log_sigmoid_certified(x)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_log_sigmoid_slice(
    xs: *const f64,
    out: *mut f64,
    n: usize,
) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::log_sigmoid_certified_slice) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_log_sinh_positive(x: f64) -> f64 {
    rgsafemath_core::log_sinh_positive(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_asinc_certified(x: f64) -> f64 {
    rgsafemath_core::asinc_certified(x)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_asinc_deriv_certified(x: f64) -> f64 {
    rgsafemath_core::asinc_deriv_certified(x)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_fast_acc_sum(xs: *const f64, n: usize) -> f64 {
    value(|| Ok(rgsafemath_core::fast_acc_sum(unsafe { view(xs, n) }?)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exact_sum_sign(xs: *const f64, n: usize) -> i8 {
    if n == 0 || xs.is_null() {
        return 0;
    }
    let Ok(slice) = (unsafe { view(xs, n) }) else {
        return 0;
    };
    rgsafemath_core::exact_sum_sign(slice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_fab_sum(xs: *const f64, n: usize, block_size: usize) -> f64 {
    value(|| {
        Ok(rgsafemath_core::fab_sum(
            unsafe { view(xs, n) }?,
            block_size,
        ))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_welford_variance_pop(
    xs: *const f64,
    n: usize,
    out_mean: *mut f64,
    out_var: *mut f64,
) -> i32 {
    status(|| {
        separate(&[elem_span(out_mean, 1)?, elem_span(out_var, 1)?], &[])?;
        let stats = rgsafemath_core::welford_stats(unsafe { view(xs, n) }?);
        unsafe {
            *out_mean = stats.mean;
            *out_var = stats.variance_pop();
        }
        Ok(())
    })
}

type Ruiz = fn(&mut [f64], usize, usize, usize, f64) -> (Vec<f64>, Vec<f64>);

/// Runs the equilibration `kernel` on an `m x n` matrix.
///
/// # Safety
/// `a` addresses `m * n` readable and writable values, `out_dr` addresses `m` writable ones,
/// and `out_dc` addresses `n` of them.
unsafe fn ruiz(
    a: *mut f64,
    [m, n, max_iters]: [usize; 3],
    tol: f64,
    out_dr: *mut f64,
    out_dc: *mut f64,
    kernel: Ruiz,
) -> i32 {
    status(|| {
        if m == 0 || n == 0 {
            return Err(RGSAFEMATH_ERR_INVALID_ARG);
        }
        let mn = area(m, n)?;
        separate(
            &[
                elem_span(a, mn)?,
                elem_span(out_dr, m)?,
                elem_span(out_dc, n)?,
            ],
            &[],
        )?;
        let (dr, dc) = kernel(unsafe { view_mut(a, mn) }?, m, n, max_iters, tol);
        unsafe {
            store(out_dr, &dr)?;
            store(out_dc, &dc)
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ruiz_equilibrate(
    a: *mut f64,
    m: usize,
    n: usize,
    max_iters: usize,
    tol: f64,
    out_dr: *mut f64,
    out_dc: *mut f64,
) -> i32 {
    let kernel = rgsafemath_core::ruiz_equilibrate;
    unsafe { ruiz(a, [m, n, max_iters], tol, out_dr, out_dc, kernel) }
}

/// Two-sided Ruiz infinity-norm equilibration on a column-major `m x n` matrix.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ruiz_equilibrate_cm(
    a: *mut f64,
    m: usize,
    n: usize,
    max_iters: usize,
    tol: f64,
    out_dr: *mut f64,
    out_dc: *mut f64,
) -> i32 {
    let kernel = rgsafemath_core::ruiz_equilibrate_colmajor;
    unsafe { ruiz(a, [m, n, max_iters], tol, out_dr, out_dc, kernel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_solve_quadratic_real(
    a: f64,
    b: f64,
    c: f64,
    out_r1: *mut f64,
    out_r2: *mut f64,
) -> i32 {
    status(|| {
        separate(&[elem_span(out_r1, 1)?, elem_span(out_r2, 1)?], &[])?;
        let roots =
            rgsafemath_core::solve_quadratic_real(a, b, c).ok_or(RGSAFEMATH_ERR_INVALID_ARG)?;
        unsafe { (*out_r1, *out_r2) = roots };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_kahan_triangle_area(a: f64, b: f64, c: f64) -> f64 {
    rgsafemath_core::kahan_triangle_area(a, b, c)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_comp_horner(
    coeffs: *const f64,
    n_coeffs: usize,
    x: f64,
) -> f64 {
    value(|| {
        Ok(rgsafemath_core::comp_horner(
            unsafe { view(coeffs, n_coeffs) }?,
            x,
        ))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_comp_clenshaw(
    coeffs: *const f64,
    n: usize,
    x: f64,
    err_out: *mut f64,
) -> f64 {
    if optional_span(err_out, 1).is_err() {
        return f64::NAN;
    }
    let (value, error) = match unsafe { view(coeffs, n) } {
        Ok(coeffs) => rgsafemath_core::comp_clenshaw(coeffs, x),
        Err(_) => (f64::NAN, f64::NAN),
    };
    if !err_out.is_null() {
        unsafe { *err_out = error };
    }
    value
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_robust_complex_div(
    ar: f64,
    ai: f64,
    br: f64,
    bi: f64,
    out_re: *mut f64,
    out_im: *mut f64,
) -> i32 {
    status(|| {
        separate(&[elem_span(out_re, 1)?, elem_span(out_im, 1)?], &[])?;
        unsafe { (*out_re, *out_im) = rgsafemath_core::robust_complex_div(ar, ai, br, bi) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_safe_givens(
    f: f64,
    g: f64,
    out_c: *mut f64,
    out_s: *mut f64,
    out_r: *mut f64,
) -> i32 {
    status(|| {
        let outputs = [
            elem_span(out_c, 1)?,
            elem_span(out_s, 1)?,
            elem_span(out_r, 1)?,
        ];
        separate(&outputs, &[])?;
        unsafe { (*out_c, *out_s, *out_r) = rgsafemath_core::safe_givens(f, g) };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_mgs2_reorthogonalize(q: *mut f64, m: usize, k: usize) -> usize {
    if m == 0 || k == 0 {
        return 0;
    }
    match area(m, k).and_then(|len| unsafe { view_mut(q, len) }) {
        Ok(q) => rgsafemath_core::mgs2_reorthogonalize(q, m, k),
        Err(_) => 0,
    }
}

type SymGevResidual =
    fn(&[f64], &[f64], &[f64], &[f64], usize, usize, &mut [f64]) -> Result<(), ExactGevError>;

/// Runs the residual `kernel` of `m` pairs of a pencil `[a, b]` of order `n`.
///
/// # Safety
/// `a` and `b` address `n * n` readable values, `x` addresses `n * m` of them, and `lambda`
/// addresses `m`. `r_out` addresses `n * m` writable values.
unsafe fn sym_gev_residual(
    [a, b]: [*const f64; 2],
    x: *const f64,
    lambda: *const f64,
    [n, m]: [usize; 2],
    r_out: *mut f64,
    kernel: SymGevResidual,
) -> i32 {
    status(|| {
        let (nn, nm) = (area(n, n)?, area(n, m)?);
        elem_span(r_out, nm)?;
        let (a, b) = unsafe { (view(a, nn)?, view(b, nn)?) };
        let (x, lambda) = unsafe { (view(x, nm)?, view(lambda, m)?) };
        let mut residual = vec![0.0; nm];
        kernel(a, b, x, lambda, n, m, &mut residual).map_err(gev_status)?;
        unsafe { store(r_out, &residual) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sym_gev_exact_residual(
    a: *const f64,
    b: *const f64,
    x: *const f64,
    lambda: *const f64,
    n: usize,
    m: usize,
    r_out: *mut f64,
) -> i32 {
    let kernel = rgsafemath_core::sym_gev_exact_residual;
    unsafe { sym_gev_residual([a, b], x, lambda, [n, m], r_out, kernel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sym_gev_exact_residual_cm(
    a: *const f64,
    b: *const f64,
    x: *const f64,
    lambda: *const f64,
    n: usize,
    m: usize,
    r_out: *mut f64,
) -> i32 {
    let kernel = rgsafemath_core::sym_gev_exact_residual_colmajor;
    unsafe { sym_gev_residual([a, b], x, lambda, [n, m], r_out, kernel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sym_gev_exact_rayleigh(
    a: *const f64,
    b: *const f64,
    x: *const f64,
    n: usize,
    lambda_out: *mut f64,
    xax_out: *mut f64,
    xbx_out: *mut f64,
) -> i32 {
    status(|| {
        let outputs = [
            elem_span(lambda_out, 1)?,
            elem_span(xax_out, 1)?,
            elem_span(xbx_out, 1)?,
        ];
        separate(&outputs, &[])?;
        let nn = area(n, n)?;
        let (a, b, x) = unsafe { (view(a, nn)?, view(b, nn)?, view(x, n)?) };
        let quotient = rgsafemath_core::sym_gev_exact_rayleigh(a, b, x, n).map_err(gev_status)?;
        unsafe { (*lambda_out, *xax_out, *xbx_out) = quotient };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sym_gev_b_orthonormalize_cm(
    b: *const f64,
    x: *mut f64,
    n: usize,
    m: usize,
    orth_err_out: *mut f64,
) -> i32 {
    status(|| {
        let (nn, nm) = (area(n, n)?, area(n, m)?);
        separate(&[elem_span(orth_err_out, 1)?, elem_span(x, nm)?], &[])?;
        let mut basis = unsafe { view(x, nm) }?.to_vec();
        let b = unsafe { view(b, nn) }?;
        let error = rgsafemath_core::sym_gev_b_orthonormalize_colmajor(b, &mut basis, n, m)
            .map_err(gev_status)?;
        unsafe {
            store(x, &basis)?;
            *orth_err_out = error;
        }
        Ok(())
    })
}

/// Outputs of a refinement that a caller can leave out: two bounds for each vector, the largest
/// relative residual, and the number of iterations.
type RefineOut = (*mut f64, *mut f64, *mut f64, *mut usize);

/// Runs `refine` on copies of `x` and `lambda`. If it succeeds, the refined values take the place
/// of the old ones, and the report goes to the other outputs.
///
/// # Safety
/// `x` addresses `x_len` readable and writable values, and `lambda` addresses `m` of them. The
/// first two outputs address `m` writable values, and the last two one each, unless they are
/// null.
unsafe fn refine_pairs(
    [x, lambda]: [*mut f64; 2],
    [x_len, m]: [usize; 2],
    (weyl, kato, max_rel, iters): RefineOut,
    refine: impl FnOnce(&mut [f64], &mut [f64]) -> Result<GevRefineReport, ExactGevError>,
) -> Result<(), i32> {
    let outputs = [
        elem_span(x, x_len)?,
        elem_span(lambda, m)?,
        optional_span(weyl, m)?,
        optional_span(kato, m)?,
        optional_span(max_rel, 1)?,
        optional_span(iters, 1)?,
    ];
    separate(&outputs, &[])?;
    let mut refined_x = unsafe { view(x, x_len) }?.to_vec();
    let mut refined_lambda = unsafe { view(lambda, m) }?.to_vec();
    let report = refine(&mut refined_x, &mut refined_lambda).map_err(gev_status)?;
    unsafe {
        store(x, &refined_x)?;
        store(lambda, &refined_lambda)?;
        store_optional(weyl, &report.weyl_eig_bounds)?;
        store_optional(kato, &report.kato_temple_bounds)?;
        store_optional(max_rel, &[report.max_rel_residual])?;
        store_optional(iters, &[report.iters_used])
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sym_gev_subset_refine_cm(
    a: *const f64,
    b: *const f64,
    x: *mut f64,
    lambda: *mut f64,
    n: usize,
    m: usize,
    max_iters: usize,
    tol: f64,
    out_weyl_bounds: *mut f64,
    out_kato_bounds: *mut f64,
    out_max_rel_res: *mut f64,
    out_iters: *mut usize,
) -> i32 {
    status(|| {
        let (nn, nm) = (area(n, n)?, area(n, m)?);
        let (a, b) = unsafe { (view(a, nn)?, view(b, nn)?) };
        let out = (out_weyl_bounds, out_kato_bounds, out_max_rel_res, out_iters);
        unsafe {
            refine_pairs([x, lambda], [nm, m], out, |x, lambda| {
                rgsafemath_core::sym_gev_subset_refine_colmajor(
                    a, b, x, lambda, n, m, max_iters, tol,
                )
            })
        }
    })
}

/// Column-major Compact-WY block subset eigenvector refinement.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sym_gev_subset_refine_compact_wy_cm(
    a: *const f64,
    b: *const f64,
    x: *mut f64,
    lambda: *mut f64,
    n: usize,
    m: usize,
    max_iters: usize,
    tol: f64,
    out_weyl_bounds: *mut f64,
    out_kato_bounds: *mut f64,
    out_max_rel_res: *mut f64,
    out_iters: *mut usize,
) -> i32 {
    status(|| {
        let (nn, nm) = (area(n, n)?, area(n, m)?);
        let (a, b) = unsafe { (view(a, nn)?, view(b, nn)?) };
        let out = (out_weyl_bounds, out_kato_bounds, out_max_rel_res, out_iters);
        unsafe {
            refine_pairs([x, lambda], [nm, m], out, |x, lambda| {
                rgsafemath_core::sym_gev_subset_refine_compact_wy_colmajor(
                    a, b, x, lambda, n, m, max_iters, tol,
                )
            })
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sym_gev_subset_refine_block2_cm(
    a: *const f64,
    s11: *const f64,
    l11_cm: *const f64,
    d_scale: *const f64,
    x: *mut f64,
    lambda: *mut f64,
    nb: usize,
    m: usize,
    max_iters: usize,
    tol: f64,
    out_weyl_bounds: *mut f64,
    out_kato_bounds: *mut f64,
    out_max_rel_res: *mut f64,
    out_iters: *mut usize,
) -> i32 {
    status(|| {
        let n = area(nb, 2)?;
        let (nn, bb, nm) = (area(n, n)?, area(nb, nb)?, area(n, m)?);
        let (a, s11) = unsafe { (view(a, nn)?, view(s11, bb)?) };
        let (l11, d_scale) = unsafe { (view(l11_cm, bb)?, view(d_scale, nb)?) };
        let out = (out_weyl_bounds, out_kato_bounds, out_max_rel_res, out_iters);
        unsafe {
            refine_pairs([x, lambda], [nm, m], out, |x, lambda| {
                rgsafemath_core::sym_gev_subset_refine_block2_colmajor(
                    a, s11, l11, d_scale, x, lambda, nb, m, max_iters, tol,
                )
            })
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ogita_aishima_sygev_refine_cm(
    a: *const f64,
    b: *const f64,
    x: *mut f64,
    lambda: *mut f64,
    n: usize,
    max_iters: usize,
    tol: f64,
    out_weyl_bounds: *mut f64,
    out_kato_bounds: *mut f64,
    out_max_rel_res: *mut f64,
    out_iters: *mut usize,
) -> i32 {
    status(|| {
        let nn = area(n, n)?;
        let (a, b) = unsafe { (view(a, nn)?, view(b, nn)?) };
        let out = (out_weyl_bounds, out_kato_bounds, out_max_rel_res, out_iters);
        unsafe {
            refine_pairs([x, lambda], [nn, n], out, |x, lambda| {
                rgsafemath_core::ogita_aishima_sygev_refine_colmajor(
                    a, b, x, lambda, n, max_iters, tol,
                )
            })
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_solve_refine_cm(
    a: *const f64,
    b: *const f64,
    x: *mut f64,
    n: usize,
    nrhs: usize,
    max_iters: usize,
    tol: f64,
    out_max_bwd_err: *mut f64,
    out_iters: *mut usize,
) -> i32 {
    status(|| {
        let (nn, nm) = (area(n, n)?, area(n, nrhs)?);
        let outputs = [
            elem_span(x, nm)?,
            optional_span(out_max_bwd_err, 1)?,
            optional_span(out_iters, 1)?,
        ];
        separate(&outputs, &[])?;
        let mut refined = unsafe { view(x, nm) }?.to_vec();
        let (a, b) = unsafe { (view(a, nn)?, view(b, nm)?) };
        let (iters, backward) =
            rgsafemath_core::spd_solve_refine_colmajor(a, b, &mut refined, n, nrhs, max_iters, tol)
                .map_err(gev_status)?;
        unsafe {
            store(x, &refined)?;
            store_optional(out_max_bwd_err, &[backward])?;
            store_optional(out_iters, &[iters])
        }
    })
}

/// Opaque Cholesky factor of `A + shift I`.
pub struct RgsafemathSpdFactor(SpdFactor);

pub(crate) fn storage_order(order: i32) -> Result<StorageOrder, i32> {
    match order {
        0 => Ok(StorageOrder::RowMajor),
        1 => Ok(StorageOrder::ColMajor),
        _ => Err(RGSAFEMATH_ERR_INVALID_ARG),
    }
}

pub(crate) fn spd_status(err: SpdFactorError) -> i32 {
    match err {
        SpdFactorError::Shape => RGSAFEMATH_ERR_SHAPE,
        SpdFactorError::Pivot { .. } => RGSAFEMATH_ERR_PIVOT,
        SpdFactorError::NonFinite { .. } => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

/// # Safety
/// `factor` is null or a live handle.
unsafe fn spd_factor<'a>(factor: *const RgsafemathSpdFactor) -> Result<&'a SpdFactor, i32> {
    elem_span(factor, 1)?;
    match unsafe { factor.as_ref() } {
        Some(factor) => Ok(&factor.0),
        None => Err(RGSAFEMATH_ERR_INVALID_ARG),
    }
}

/// # Safety
/// `factor` is null or a live, exclusively owned handle.
unsafe fn spd_factor_mut<'a>(factor: *mut RgsafemathSpdFactor) -> Result<&'a mut SpdFactor, i32> {
    elem_span(factor, 1)?;
    match unsafe { factor.as_mut() } {
        Some(factor) => Ok(&mut factor.0),
        None => Err(RGSAFEMATH_ERR_INVALID_ARG),
    }
}

unsafe fn write_pivot_info(
    err: SpdFactorError,
    out_column: *mut usize,
    out_value: *mut f64,
) -> i32 {
    if let SpdFactorError::Pivot { column, value } = err {
        let _ = unsafe { store_optional(out_column, &[column]) };
        let _ = unsafe { store_optional(out_value, &[value]) };
    }
    spd_status(err)
}

/// # Safety
/// `a` addresses `n * n` readable values and `shifts` addresses `n_shifts` of them. `out`
/// is writable. `out_column` and `out_value` are null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_new(
    a: *const f64,
    n: usize,
    order: i32,
    shifts: *const f64,
    n_shifts: usize,
    out: *mut *mut RgsafemathSpdFactor,
    out_column: *mut usize,
    out_value: *mut f64,
) -> i32 {
    status(|| {
        let out_span = elem_span(out, 1)?;
        unsafe { *out = core::ptr::null_mut() };
        let (column, value) = (optional_span(out_column, 1)?, optional_span(out_value, 1)?);
        let nn = area(n, n)?;
        let inputs = [elem_span(a, nn)?, elem_span(shifts, n_shifts)?];
        separate(&[out_span, column, value], &inputs)?;
        let order = storage_order(order)?;
        let a = unsafe { view(a, nn) }?;
        let shifts: &[f64] = match unsafe { view(shifts, n_shifts) }? {
            [] => &[0.0],
            shifts => shifts,
        };
        match SpdFactor::factor_with_shifts(a, n, order, shifts) {
            Ok(factor) => {
                unsafe { *out = Box::into_raw(Box::new(RgsafemathSpdFactor(factor))) };
                Ok(())
            }
            Err(err) => {
                if let SpdFactorError::Pivot { column, value } = err {
                    unsafe {
                        store_optional(out_column, &[column])?;
                        store_optional(out_value, &[value])?;
                    }
                }
                Err(spd_status(err))
            }
        }
    })
}

/// Factors `A + shift I` using blocked Cholesky with adaptive Ozaki Scheme II trailing Schur
/// updates.
///
/// Pass `target_rel_tol <= 0.0` for full binary64 accuracy (`2^-52`) and `block_size == 0` for
/// the default panel width (`64`).
///
/// # Safety
/// `a` addresses `n * n` readable values; `out` is writable. `out_stats`, `out_column`, and
/// `out_value` are null or writable and must not overlap `a` or each other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_new_ozaki_adaptive(
    a: *const f64,
    n: usize,
    order: i32,
    shift: f64,
    target_rel_tol: f64,
    block_size: usize,
    out: *mut *mut RgsafemathSpdFactor,
    out_stats: *mut OzakiCholeskyStats,
    out_column: *mut usize,
    out_value: *mut f64,
) -> i32 {
    status(|| {
        let out_span = elem_span(out, 1)?;
        unsafe { *out = core::ptr::null_mut() };
        let (stats_span, col_span, val_span) = (
            optional_span(out_stats, 1)?,
            optional_span(out_column, 1)?,
            optional_span(out_value, 1)?,
        );
        let nn = area(n, n)?;
        let inputs = [elem_span(a, nn)?];
        separate(&[out_span, stats_span, col_span, val_span], &inputs)?;
        let order = storage_order(order)?;
        let a = unsafe { view(a, nn) }?;
        match SpdFactor::factor_ozaki_adaptive_with_stats(
            a,
            n,
            order,
            shift,
            target_rel_tol,
            block_size,
        ) {
            Ok((factor, stats)) => {
                unsafe {
                    *out = Box::into_raw(Box::new(RgsafemathSpdFactor(factor)));
                    store_optional(out_stats, &[stats])?;
                }
                Ok(())
            }
            Err(err) => {
                if let SpdFactorError::Pivot { column, value } = err {
                    unsafe {
                        store_optional(out_column, &[column])?;
                        store_optional(out_value, &[value])?;
                    }
                }
                Err(spd_status(err))
            }
        }
    })
}

/// # Safety
/// `factor` is null or a live handle, which this call ends.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_free(factor: *mut RgsafemathSpdFactor) {
    if !factor.is_null() {
        drop(unsafe { Box::from_raw(factor) });
    }
}

/// # Safety
/// `factor` is null, which gives 0, or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_dim(factor: *const RgsafemathSpdFactor) -> usize {
    unsafe { spd_factor(factor) }.map_or(0, SpdFactor::dimension)
}

/// # Safety
/// `factor` is null, which gives a NaN, or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_shift(factor: *const RgsafemathSpdFactor) -> f64 {
    unsafe { spd_factor(factor) }.map_or(f64::NAN, SpdFactor::shift)
}

/// # Safety
/// `factor` is null, which gives a NaN, or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_log_det(factor: *const RgsafemathSpdFactor) -> f64 {
    unsafe { spd_factor(factor) }.map_or(f64::NAN, SpdFactor::log_det)
}

/// # Safety
/// `factor` is null, which gives a NaN, or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_cond_one(factor: *const RgsafemathSpdFactor) -> f64 {
    unsafe { spd_factor(factor) }.map_or(f64::NAN, SpdFactor::cond_one_norm)
}

/// # Safety
/// `factor` is null or a live handle. `out` addresses `dim * dim` writable values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_lower(
    factor: *const RgsafemathSpdFactor,
    out: *mut f64,
    order: i32,
) -> i32 {
    status(|| {
        let lower = unsafe { spd_factor(factor) }?.lower(storage_order(order)?);
        unsafe { store(out, &lower) }
    })
}

/// # Safety
/// `factor` is null or a live handle. `out` addresses `dim * dim` writable values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_inverse(
    factor: *const RgsafemathSpdFactor,
    out: *mut f64,
) -> i32 {
    status(|| {
        let inverse = unsafe { spd_factor(factor) }?
            .inverse()
            .map_err(spd_status)?;
        unsafe { store(out, &inverse) }
    })
}

type SpdSolve = fn(&SpdFactor, &mut [f64], usize, StorageOrder) -> Result<(), SpdFactorError>;

/// Moves `b` to `x` and runs `solve` there.
///
/// # Safety
/// `factor` is null or a live handle. `b` addresses `dim * nrhs` readable values and `x` as
/// many writable ones.
unsafe fn spd_solve(
    factor: *const RgsafemathSpdFactor,
    b: *const f64,
    x: *mut f64,
    nrhs: usize,
    order: i32,
    solve: SpdSolve,
) -> i32 {
    status(|| {
        let factor = unsafe { spd_factor(factor) }?;
        let order = storage_order(order)?;
        let len = area(factor.dimension(), nrhs)?;
        elem_span(b, len)?;
        elem_span(x, len)?;
        if len > 0 {
            unsafe { core::ptr::copy(b, x, len) };
        }
        solve(factor, unsafe { view_mut(x, len) }?, nrhs, order).map_err(spd_status)
    })
}

/// # Safety
/// `factor` is null or a live handle. `b` addresses `dim * nrhs` readable values and `x` as
/// many writable ones; both may be the same.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_forward(
    factor: *const RgsafemathSpdFactor,
    b: *const f64,
    x: *mut f64,
    nrhs: usize,
    order: i32,
) -> i32 {
    unsafe { spd_solve(factor, b, x, nrhs, order, SpdFactor::forward) }
}

/// # Safety
/// Same as [`rgsafemath_spd_factor_forward`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_backward(
    factor: *const RgsafemathSpdFactor,
    b: *const f64,
    x: *mut f64,
    nrhs: usize,
    order: i32,
) -> i32 {
    unsafe { spd_solve(factor, b, x, nrhs, order, SpdFactor::backward) }
}

/// # Safety
/// Same as [`rgsafemath_spd_factor_forward`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_solve(
    factor: *const RgsafemathSpdFactor,
    b: *const f64,
    x: *mut f64,
    nrhs: usize,
    order: i32,
) -> i32 {
    unsafe { spd_solve(factor, b, x, nrhs, order, SpdFactor::solve) }
}

/// # Safety
/// `a` addresses `n * n` readable values. `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_proves_positive_definite(
    a: *const f64,
    n: usize,
    order: i32,
    shift: f64,
    out: *mut i32,
) -> i32 {
    status(|| {
        elem_span(out, 1)?;
        let order = storage_order(order)?;
        let a = unsafe { view(a, area(n, n)?) }?;
        let proved = proves_positive_definite(a, n, order, shift).map_err(spd_status)?;
        unsafe { *out = i32::from(proved) };
        Ok(())
    })
}

/// Writes `n * (n + 1) / 2` into `*out_len`, or returns `RGSAFEMATH_ERR_SHAPE` on overflow.
///
/// # Safety
/// `out_len` is writable and aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_packed_len(n: usize, out_len: *mut usize) -> i32 {
    status(|| {
        let len = packed_lower_len(n).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        unsafe { store(out_len, &[len]) }
    })
}

/// Factors a symmetric matrix from its row-major packed lower triangle of length `n * (n + 1) / 2`.
///
/// # Safety
/// `a_packed` addresses `n * (n + 1) / 2` readable values and `shifts` addresses `n_shifts`
/// readable values. `out` is writable. `out_column` and `out_value` are null or writable.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_new_packed(
    a_packed: *const f64,
    n: usize,
    shifts: *const f64,
    n_shifts: usize,
    out: *mut *mut RgsafemathSpdFactor,
    out_column: *mut usize,
    out_value: *mut f64,
) -> i32 {
    status(|| {
        let out_span = elem_span(out, 1)?;
        unsafe { *out = core::ptr::null_mut() };
        let (column, value) = (optional_span(out_column, 1)?, optional_span(out_value, 1)?);
        let len = packed_lower_len(n).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let inputs = [elem_span(a_packed, len)?, elem_span(shifts, n_shifts)?];
        separate(&[out_span, column, value], &inputs)?;
        let a = unsafe { view(a_packed, len) }?;
        let shifts: &[f64] = match unsafe { view(shifts, n_shifts) }? {
            [] => &[0.0],
            shifts => shifts,
        };
        let factor = SpdFactor::factor_packed_with_shifts(a, n, shifts)
            .map_err(|err| unsafe { write_pivot_info(err, out_column, out_value) })?;
        unsafe { *out = Box::into_raw(Box::new(RgsafemathSpdFactor(factor))) };
        Ok(())
    })
}

/// Gives the caller a handle of the factor that `take` makes from the `len` entries of `lower`.
///
/// # Safety
/// `lower` addresses `len` readable values. `out` is writable. `out_column` and `out_value` are
/// null or writable.
unsafe fn spd_factor_from(
    lower: *const f64,
    len: usize,
    out: *mut *mut RgsafemathSpdFactor,
    out_column: *mut usize,
    out_value: *mut f64,
    take: impl Fn(&[f64]) -> Result<SpdFactor, SpdFactorError>,
) -> Result<(), i32> {
    let outputs = [
        elem_span(out, 1)?,
        optional_span(out_column, 1)?,
        optional_span(out_value, 1)?,
    ];
    separate(&outputs, &[elem_span(lower, len)?])?;
    let factor = take(unsafe { view(lower, len) }?)
        .map_err(|err| unsafe { write_pivot_info(err, out_column, out_value) })?;
    unsafe { *out = Box::into_raw(Box::new(RgsafemathSpdFactor(factor))) };
    Ok(())
}

/// Takes over a Cholesky factor `L` that something else has made. Only its lower triangle is
/// read, and the shift is 0.
///
/// # Safety
/// `lower` addresses `n * n` readable values. `out` is writable. `out_column` and `out_value` are
/// null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_from_lower(
    lower: *const f64,
    n: usize,
    order: i32,
    out: *mut *mut RgsafemathSpdFactor,
    out_column: *mut usize,
    out_value: *mut f64,
) -> i32 {
    status(|| {
        elem_span(out, 1)?;
        unsafe { *out = core::ptr::null_mut() };
        let (len, order) = (area(n, n)?, storage_order(order)?);
        let take = |l: &[f64]| SpdFactor::from_lower(l, n, order);
        unsafe { spd_factor_from(lower, len, out, out_column, out_value, take) }
    })
}

/// [`rgsafemath_spd_factor_from_lower`] for a row-major packed lower triangle of length
/// `n * (n + 1) / 2`.
///
/// # Safety
/// `lower_packed` addresses `n * (n + 1) / 2` readable values. `out` is writable. `out_column` and
/// `out_value` are null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_from_lower_packed(
    lower_packed: *const f64,
    n: usize,
    out: *mut *mut RgsafemathSpdFactor,
    out_column: *mut usize,
    out_value: *mut f64,
) -> i32 {
    status(|| {
        elem_span(out, 1)?;
        unsafe { *out = core::ptr::null_mut() };
        let len = packed_lower_len(n).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let take = |l: &[f64]| SpdFactor::from_lower_packed(l, n);
        unsafe { spd_factor_from(lower_packed, len, out, out_column, out_value, take) }
    })
}

/// Upper bound `||L||_1 ||L||_inf` of the 2-norm of `|L| |L^T|`.
///
/// # Safety
/// `factor` is null, which gives a NaN, or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_abs_product_bound(
    factor: *const RgsafemathSpdFactor,
) -> f64 {
    unsafe { spd_factor(factor) }.map_or(f64::NAN, SpdFactor::abs_product_bound)
}

/// Writes the row-major packed lower triangle of `L` (`dim * (dim + 1) / 2` entries) into `out`.
///
/// # Safety
/// `factor` is null or a live handle and `out` addresses `dim * (dim + 1) / 2` writable values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_lower_packed(
    factor: *const RgsafemathSpdFactor,
    out: *mut f64,
) -> i32 {
    status(|| {
        let lower = unsafe { spd_factor(factor) }?.lower_packed();
        unsafe { store(out, &lower) }
    })
}

/// Appends `b` rows and columns to an existing Cholesky factor in place using the `b x dim`
/// cross block `cross` and the `b * (b + 1) / 2` row-major packed lower diagonal block
/// `diag_packed`. On error the factor is unchanged.
///
/// # Safety
/// `factor` is null or a live, exclusively owned handle; `cross` addresses `b * dim` readable
/// values; `diag_packed` addresses `b * (b + 1) / 2` readable values; `out_column` and
/// `out_value` are null or writable.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_border(
    factor: *mut RgsafemathSpdFactor,
    cross: *const f64,
    diag_packed: *const f64,
    b: usize,
    cross_order: i32,
    out_column: *mut usize,
    out_value: *mut f64,
) -> i32 {
    status(|| {
        let (column, value) = (optional_span(out_column, 1)?, optional_span(out_value, 1)?);
        let factor = unsafe { spd_factor_mut(factor) }?;
        let order = storage_order(cross_order)?;
        let old_n = factor.dimension();
        let cross_len = area(old_n, b)?;
        let diag_len = packed_lower_len(b).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let inputs = [
            elem_span(cross, cross_len)?,
            elem_span(diag_packed, diag_len)?,
        ];
        separate(&[column, value], &inputs)?;
        let cross_s = unsafe { view(cross, cross_len) }?;
        let diag_s = unsafe { view(diag_packed, diag_len) }?;
        factor
            .border(cross_s, diag_s, b, order)
            .map_err(|err| unsafe { write_pivot_info(err, out_column, out_value) })
    })
}

/// Appends `b` rows and columns from the contiguous row-major packed lower tail
/// `A_packed[n*(n+1)/2 .. (n+b)*(n+b+1)/2]` in place. On error the factor is unchanged.
///
/// # Safety
/// `factor` is null or a live, exclusively owned handle; `tail` addresses
/// `(dim + b) * (dim + b + 1) / 2 - dim * (dim + 1) / 2` readable values; `out_column` and
/// `out_value` are null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_border_packed_tail(
    factor: *mut RgsafemathSpdFactor,
    tail: *const f64,
    b: usize,
    out_column: *mut usize,
    out_value: *mut f64,
) -> i32 {
    status(|| {
        let (column, value) = (optional_span(out_column, 1)?, optional_span(out_value, 1)?);
        let factor = unsafe { spd_factor_mut(factor) }?;
        let old_n = factor.dimension();
        let new_n = old_n.checked_add(b).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let old_len = packed_lower_len(old_n).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let new_len = packed_lower_len(new_n).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let tail_len = new_len - old_len;
        separate(&[column, value], &[elem_span(tail, tail_len)?])?;
        let tail_s = unsafe { view(tail, tail_len) }?;
        factor
            .border_packed_tail(tail_s, b)
            .map_err(|err| unsafe { write_pivot_info(err, out_column, out_value) })
    })
}

/// Proves that `A + shift I` is positive definite from its row-major packed lower triangle.
///
/// # Safety
/// `a_packed` addresses `n * (n + 1) / 2` readable values and `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_proves_positive_definite_packed(
    a_packed: *const f64,
    n: usize,
    shift: f64,
    out: *mut i32,
) -> i32 {
    status(|| {
        let len = packed_lower_len(n).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        separate(&[elem_span(out, 1)?], &[elem_span(a_packed, len)?])?;
        let a = unsafe { view(a_packed, len) }?;
        let proved = proves_positive_definite_packed(a, n, shift).map_err(spd_status)?;
        unsafe { store(out, &[i32::from(proved)]) }
    })
}

/// Proves that `A - diag(floor)` is strictly positive definite (`A > diag(floor)` in Loewner
/// order), subtracting each `floor[j]` from `A_jj` without rounding error. `0` is no statement.
///
/// # Safety
/// `a` addresses `n * n` readable values, `floor` addresses `n` readable values, and `out` is
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_proves_noise_floor(
    a: *const f64,
    n: usize,
    order: i32,
    floor: *const f64,
    out: *mut i32,
) -> i32 {
    status(|| {
        let out_span = elem_span(out, 1)?;
        let order = storage_order(order)?;
        let a_len = area(n, n)?;
        let inputs = [elem_span(a, a_len)?, elem_span(floor, n)?];
        separate(&[out_span], &inputs)?;
        let a = unsafe { view(a, a_len) }?;
        let floor = unsafe { view(floor, n) }?;
        let proved = proves_noise_floor(a, n, order, floor).map_err(spd_status)?;
        unsafe { store(out, &[i32::from(proved)]) }
    })
}

/// Proves that `A - diag(floor)` is strictly positive definite from its row-major packed lower
/// triangle. `0` is no statement.
///
/// # Safety
/// `a_packed` addresses `n * (n + 1) / 2` readable values, `floor` addresses `n` readable values,
/// and `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_proves_noise_floor_packed(
    a_packed: *const f64,
    n: usize,
    floor: *const f64,
    out: *mut i32,
) -> i32 {
    status(|| {
        let out_span = elem_span(out, 1)?;
        let len = packed_lower_len(n).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let inputs = [elem_span(a_packed, len)?, elem_span(floor, n)?];
        separate(&[out_span], &inputs)?;
        let a = unsafe { view(a_packed, len) }?;
        let floor = unsafe { view(floor, n) }?;
        let proved = proves_noise_floor_packed(a, n, floor).map_err(spd_status)?;
        unsafe { store(out, &[i32::from(proved)]) }
    })
}

/// Compensated `Dot2` triangular solve against a row-major packed lower triangle `L` of length
/// `n * (n + 1) / 2`. `trans`: `0` solves `L x = b`, `1` solves `L^T x = b`. `x` may alias `b`,
/// but `lower_packed` must not overlap `x`.
///
/// # Safety
/// `lower_packed` addresses `n * (n + 1) / 2` readable values, `b` addresses `n * nrhs` readable
/// values, and `x` addresses `n * nrhs` writable values.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_packed_trsm_dot2(
    trans: u32,
    lower_packed: *const f64,
    n: usize,
    b: *const f64,
    x: *mut f64,
    nrhs: usize,
    order: i32,
) -> i32 {
    status(|| {
        let trans = match trans {
            0 => false,
            1 => true,
            _ => return Err(RGSAFEMATH_ERR_INVALID_ARG),
        };
        let order = storage_order(order)?;
        let l_len = packed_lower_len(n).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let x_len = area(n, nrhs)?;
        let l_span = elem_span(lower_packed, l_len)?;
        let x_span = elem_span(x, x_len)?;
        separate(&[x_span], &[l_span])?;
        let mut copy = Vec::new();
        let b_s = unsafe { view_beside(b, x_len, &[x_span], &mut copy) }?;
        let l_s = unsafe { view(lower_packed, l_len) }?;
        let x_s = unsafe { view_mut(x, x_len) }?;
        x_s.copy_from_slice(b_s);
        packed_trsm_dot2(trans, l_s, n, x_s, nrhs, order).map_err(spd_status)
    })
}

/// Memory walk codes for `rgsafemath_norm2_plain_walk` and `rgsafemath_dot_plain_walk`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct rgsafemath_walk_options_t {
    pub walk: u32,
    pub prefetch_bytes: u32,
    pub prefetch_from_profile: u32,
    pub parallel_threshold: usize,
    pub chunk_elems: usize,
    pub l1_block_elems: usize,
}

/// # Safety
/// Same as [`load`].
unsafe fn walk_options_from(
    opts: *const rgsafemath_walk_options_t,
) -> Result<rgsafemath_core::WalkOptions, i32> {
    use rgsafemath_core::{MemoryWalk, PrefetchDistance, WalkOptions};
    if opts.is_null() {
        return Ok(WalkOptions::default());
    }
    let o = unsafe { load(opts) }?;
    Ok(WalkOptions {
        walk: MemoryWalk::from_code(o.walk).ok_or(RGSAFEMATH_ERR_INVALID_ARG)?,
        prefetch: if o.prefetch_from_profile != 0 {
            PrefetchDistance::Profile
        } else {
            PrefetchDistance::Bytes(o.prefetch_bytes)
        },
        parallel_threshold: o.parallel_threshold,
        chunk_elems: o.chunk_elems,
        l1_block_elems: o.l1_block_elems,
    })
}

/// Optional plain norm under a memory walk.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_norm2_plain_walk(
    x: *const f64,
    n: usize,
    opts: *const rgsafemath_walk_options_t,
) -> f64 {
    value(|| {
        let opts = unsafe { walk_options_from(opts) }?;
        Ok(rgsafemath_core::norm2_plain_walk(
            unsafe { view(x, n) }?,
            opts,
        ))
    })
}

/// Optional plain dot under a memory walk.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_plain_walk(
    x: *const f64,
    y: *const f64,
    n: usize,
    opts: *const rgsafemath_walk_options_t,
) -> f64 {
    value(|| {
        let opts = unsafe { walk_options_from(opts) }?;
        let (x, y) = unsafe { (view(x, n)?, view(y, n)?) };
        Ok(rgsafemath_core::dot_plain_walk(x, y, opts))
    })
}

/// Optional masked-tail norm.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_norm2_plain_masked(x: *const f64, n: usize) -> f64 {
    value(|| Ok(rgsafemath_core::norm2_plain_masked(unsafe { view(x, n) }?)))
}

/// Optional masked-tail dot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_plain_masked(
    x: *const f64,
    y: *const f64,
    n: usize,
) -> f64 {
    value(|| unsafe { Ok(rgsafemath_core::dot_plain_masked(view(x, n)?, view(y, n)?)) })
}

/// Optional unguarded length-3 norm.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_norm2_plain_unguarded3(x: *const f64) -> f64 {
    value(|| {
        Ok(rgsafemath_core::norm2_plain_unguarded3(unsafe {
            load(x.cast())
        }?))
    })
}

/// Optional unguarded length-3 dot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_plain_unguarded3(x: *const f64, y: *const f64) -> f64 {
    value(|| unsafe {
        Ok(rgsafemath_core::dot_plain_unguarded3(
            load(x.cast())?,
            load(y.cast())?,
        ))
    })
}

/// Storage layout of a grid.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct rgsafemath_grid_layout_t {
    pub dim: u32,
    pub order: u32,
    pub vector: u32,
    pub extent: [u64; 3],
    pub tile: [u64; 3],
}

/// # Safety
/// Same as [`load`].
unsafe fn grid_from(
    layout: *const rgsafemath_grid_layout_t,
) -> Option<rgsafemath_core::GridLayout> {
    use rgsafemath_core::{GridLayout, GridOrder, VectorLayout};
    let l = unsafe { load(layout) }.ok()?;
    GridLayout::new(
        l.dim,
        l.extent,
        GridOrder::from_code(l.order)?,
        l.tile,
        VectorLayout::from_code(l.vector)?,
    )
}

/// Runs `kernel` on a grid of `src_len` scalars and an output of `dst_len` scalars. It returns
/// false for lengths that do not belong to its layout.
///
/// # Safety
/// `src` addresses `src_len` readable values, and `dst` addresses `dst_len` writable ones.
unsafe fn map_grid(
    src: *const f64,
    src_len: usize,
    dst: *mut f64,
    dst_len: usize,
    kernel: impl FnOnce(&[f64], &mut [f64]) -> bool,
) -> i32 {
    status(|| {
        separate(&[elem_span(dst, dst_len)?], &[elem_span(src, src_len)?])?;
        let (src, dst) = unsafe { (view(src, src_len)?, view_mut(dst, dst_len)?) };
        if kernel(src, dst) {
            Ok(())
        } else {
            Err(RGSAFEMATH_ERR_INVALID_ARG)
        }
    })
}

/// Stored scalars of a grid layout. Zero when the layout is invalid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_grid_scalars(layout: *const rgsafemath_grid_layout_t) -> usize {
    unsafe { grid_from(layout) }.map_or(0, |g| g.scalars().unwrap_or(0))
}

/// Storage index of a cell. Returns `RGSAFEMATH_OK` on success.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_grid_index(
    layout: *const rgsafemath_grid_layout_t,
    c0: u64,
    c1: u64,
    c2: u64,
    out: *mut u64,
) -> i32 {
    status(|| {
        let index = unsafe { grid_from(layout) }
            .and_then(|g| g.index([c0, c1, c2]))
            .ok_or(RGSAFEMATH_ERR_INVALID_ARG)?;
        unsafe { store(out, &[index]) }
    })
}

/// The three coordinates of the cell of a storage index.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_grid_cell(
    layout: *const rgsafemath_grid_layout_t,
    d: u64,
    out: *mut u64,
) -> i32 {
    status(|| {
        let cell = unsafe { grid_from(layout) }
            .and_then(|g| g.cell(d))
            .ok_or(RGSAFEMATH_ERR_INVALID_ARG)?;
        unsafe { store(out, &cell) }
    })
}

/// Copy a row-major grid into the layout's storage order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_grid_from_row_major(
    layout: *const rgsafemath_grid_layout_t,
    src: *const f64,
    src_len: usize,
    dst: *mut f64,
    dst_len: usize,
) -> i32 {
    let Some(g) = (unsafe { grid_from(layout) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    unsafe { map_grid(src, src_len, dst, dst_len, |s, d| g.from_row_major(s, d)) }
}

/// Copy the layout's storage order back into row-major order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_grid_to_row_major(
    layout: *const rgsafemath_grid_layout_t,
    src: *const f64,
    src_len: usize,
    dst: *mut f64,
    dst_len: usize,
) -> i32 {
    let Some(g) = (unsafe { grid_from(layout) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    unsafe { map_grid(src, src_len, dst, dst_len, |s, d| g.to_row_major(s, d)) }
}

/// Face-neighbor stencil over a grid in the layout's storage order.
///
/// A zero `parallel` flag uses `GridLayout::stencil`.
/// A nonzero flag uses `GridLayout::stencil_parallel`.
/// Neither flag runs the decode body.
/// The bits match the decode body.
/// A parallel chunk visits only its own lines and prepared runs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_grid_stencil(
    layout: *const rgsafemath_grid_layout_t,
    src: *const f64,
    dst: *mut f64,
    len: usize,
    boundary: u32,
    parallel: u32,
) -> i32 {
    let (Some(g), Some(b)) = (
        unsafe { grid_from(layout) },
        rgsafemath_core::Boundary::from_code(boundary),
    ) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let kernel = |s: &[f64], d: &mut [f64]| {
        if parallel != 0 {
            g.stencil_parallel(s, d, b)
        } else {
            g.stencil(s, d, b)
        }
    };
    unsafe { map_grid(src, len, dst, len, kernel) }
}

/// Options for a face-neighbor stencil.
///
/// `body` is 0 decode, 1 strided, 2 strided SIMD, 3 table, 4 table SIMD,
/// 5 runs, 6 pairwise, 7 fused, 8 shift, 9 brick, 10 contiguous centers,
/// or 11 curve brick.
/// Pairwise and fused can change bits.
/// Shift, brick, and curve brick keep the decode bits.
/// Contiguous centers keep those bits on a prepared run.
/// Curve brick requires a Morton, Hilbert, or Peano layout whose tile
/// names a contiguous brick.
/// `memory` is 0 cached, 1 prefetch, or 2 streaming.
/// `threads` is 0 serial or 1 parallel.
/// `chunk_cells` is 0 for the default chunk, and a row-major chunk of 0 grows.
/// A blocked chunk grows to whole lines.
/// `table` is 0 rebuild on every call that needs a table, or 1 reuse.
/// Reuse keeps a four-slot process-wide cache for a grid of at most one million cells.
/// Rebuild is the default.
/// The caller-owned neighbor table does not use this cache.
/// A null pointer selects the strided SIMD body on one thread.
/// `reserved` is the step count.
/// Zero and one run one step.
/// A count from 2 to 64 runs that many steps of the same body.
/// Row-major, blocked, and curve-brick layouts keep those steps in a
/// cache tile of contiguous runs.
/// A larger count is rejected.
/// The default count is zero.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct rgsafemath_grid_stencil_options_t {
    pub body: u32,
    pub memory: u32,
    pub threads: u32,
    pub prefetch_bytes: u32,
    pub chunk_cells: usize,
    pub parallel_threshold: usize,
    pub table: u32,
    pub reserved: u32,
}

/// # Safety
/// Same as [`load`].
unsafe fn stencil_options_from(
    opts: *const rgsafemath_grid_stencil_options_t,
) -> Option<rgsafemath_core::StencilOptions> {
    use rgsafemath_core::{
        StencilBody, StencilMemory, StencilOptions, StencilTable, StencilThreads,
    };
    if opts.is_null() {
        return Some(StencilOptions::default());
    }
    let o = unsafe { load(opts) }.ok()?;
    Some(StencilOptions {
        body: StencilBody::from_code(o.body)?,
        memory: StencilMemory::from_code(o.memory)?,
        threads: StencilThreads::from_code(o.threads)?,
        prefetch_bytes: o.prefetch_bytes,
        chunk_cells: o.chunk_cells,
        parallel_threshold: o.parallel_threshold,
        table: StencilTable::from_code(o.table)?,
        steps: if o.reserved > rgsafemath_core::MAX_STENCIL_STEPS {
            return None;
        } else {
            o.reserved
        },
    })
}

/// Face-neighbor stencil with chosen options.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_grid_stencil_with(
    layout: *const rgsafemath_grid_layout_t,
    src: *const f64,
    dst: *mut f64,
    len: usize,
    boundary: u32,
    opts: *const rgsafemath_grid_stencil_options_t,
) -> i32 {
    let (Some(g), Some(b), Some(o)) = (
        unsafe { grid_from(layout) },
        rgsafemath_core::Boundary::from_code(boundary),
        unsafe { stencil_options_from(opts) },
    ) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    unsafe { map_grid(src, len, dst, len, |s, d| g.stencil_with(s, d, b, o)) }
}

/// Prepared face-neighbor table.
#[allow(non_camel_case_types)]
pub struct rgsafemath_grid_neighbors_t {
    inner: rgsafemath_core::GridNeighbors,
}

/// Build a prepared face-neighbor table.
/// Null when the layout or the boundary is invalid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_grid_neighbors_new(
    layout: *const rgsafemath_grid_layout_t,
    boundary: u32,
) -> *mut rgsafemath_grid_neighbors_t {
    unsafe { grid_from(layout) }
        .zip(rgsafemath_core::Boundary::from_code(boundary))
        .and_then(|(g, b)| rgsafemath_core::GridNeighbors::new(g, b))
        .map_or(core::ptr::null_mut(), |inner| {
            Box::into_raw(Box::new(rgsafemath_grid_neighbors_t { inner }))
        })
}

/// Free a prepared face-neighbor table.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_grid_neighbors_free(nb: *mut rgsafemath_grid_neighbors_t) {
    if !nb.is_null() {
        // Safety: nb came from rgsafemath_grid_neighbors_new and is not used again.
        unsafe {
            drop(Box::from_raw(nb));
        }
    }
}

/// Face-neighbor stencil over a prepared table.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_grid_neighbors_stencil(
    nb: *const rgsafemath_grid_neighbors_t,
    src: *const f64,
    dst: *mut f64,
    len: usize,
    opts: *const rgsafemath_grid_stencil_options_t,
) -> i32 {
    // Safety: nb is null or a live table from rgsafemath_grid_neighbors_new.
    let (Some(table), Some(o)) = (unsafe { nb.as_ref() }, unsafe {
        stencil_options_from(opts)
    }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    unsafe { map_grid(src, len, dst, len, |s, d| table.inner.stencil_with(s, d, o)) }
}

/// Default options for a face-neighbor stencil.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_grid_stencil_options_default() -> rgsafemath_grid_stencil_options_t {
    let o = rgsafemath_core::StencilOptions::default();
    rgsafemath_grid_stencil_options_t {
        body: o.body as u32,
        memory: o.memory as u32,
        threads: o.threads as u32,
        prefetch_bytes: o.prefetch_bytes,
        chunk_cells: o.chunk_cells,
        parallel_threshold: o.parallel_threshold,
        table: o.table as u32,
        reserved: 0,
    }
}

pub(crate) fn map_gth_error(err: rgsafemath_core::GthError) -> i32 {
    match err {
        rgsafemath_core::GthError::ShapeMismatch => RGSAFEMATH_ERR_SHAPE,
        rgsafemath_core::GthError::NonFiniteInput | rgsafemath_core::GthError::NegativeInput => {
            RGSAFEMATH_ERR_INVALID_ARG
        }
        rgsafemath_core::GthError::PivotTooSmall { .. }
        | rgsafemath_core::GthError::PivotOverflow { .. } => RGSAFEMATH_ERR_PIVOT,
    }
}

fn map_trsm_error(err: rgsafemath_core::TrsmError) -> i32 {
    match err {
        rgsafemath_core::TrsmError::Shape(_) => RGSAFEMATH_ERR_SHAPE,
        rgsafemath_core::TrsmError::SingularPivot { .. } => RGSAFEMATH_ERR_PIVOT,
    }
}

fn gth_config_for_min_pivot(min_pivot: f64) -> Result<rgsafemath_core::GthConfig, i32> {
    if !min_pivot.is_finite() || min_pivot < 0.0 {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    let cfg = rgsafemath_core::GthConfig::for_host();
    if min_pivot == 0.0 {
        Ok(cfg)
    } else {
        Ok(cfg.with_min_pivot(min_pivot))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_equilibrate_pow2(max_rate: f64) -> f64 {
    rgsafemath_core::equilibrate_pow2(max_rate)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_trsm_dot2_cm(
    uplo: u32,
    diag_unit: u32,
    trans: u32,
    sub_free: u32,
    a: *const f64,
    n: usize,
    lda: usize,
    diag_override: *const f64,
    b: *mut f64,
    nrhs: usize,
    ldb: usize,
) -> i32 {
    status(|| {
        if n == 0 || nrhs == 0 {
            return Ok(());
        }
        if lda < n || ldb < n {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        let uplo_e = match uplo {
            0 => rgsafemath_core::TriUpLo::Lower,
            1 => rgsafemath_core::TriUpLo::Upper,
            _ => return Err(RGSAFEMATH_ERR_INVALID_ARG),
        };
        let diag_e = match diag_unit {
            0 => rgsafemath_core::TriDiag::NonUnit,
            1 => rgsafemath_core::TriDiag::Unit,
            _ => return Err(RGSAFEMATH_ERR_INVALID_ARG),
        };
        let trans_e = match trans {
            0 => rgsafemath_core::TriTrans::NoTrans,
            1 => rgsafemath_core::TriTrans::Trans,
            _ => return Err(RGSAFEMATH_ERR_INVALID_ARG),
        };
        let sign_e = match sub_free {
            0 => rgsafemath_core::TriSign::Standard,
            1 => rgsafemath_core::TriSign::SubtractionFree,
            _ => return Err(RGSAFEMATH_ERR_INVALID_ARG),
        };
        let a_len = area(lda, n)?;
        let b_len = area(ldb, nrhs)?;
        let a_span = elem_span(a, a_len)?;
        let b_span = elem_span(b, b_len)?;
        let d_span = optional_span(diag_override, n)?;
        separate(&[b_span], &[a_span, d_span])?;
        let diag_opt = if diag_override.is_null() {
            None
        } else {
            Some(unsafe { view(diag_override, n) }?)
        };
        let a_s = unsafe { view(a, a_len) }?;
        let b_s = unsafe { view_mut(b, b_len) }?;
        rgsafemath_core::trsm_dot2_colmajor(
            uplo_e, diag_e, trans_e, sign_e, a_s, n, lda, diag_opt, b_s, nrhs, ldb,
        )
        .map_err(map_trsm_error)
    })
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gth_eliminate_front(
    low: *mut f64,
    up: *mut f64,
    p: usize,
    c: usize,
    cols: usize,
    out_cols: usize,
    pivot: *mut f64,
    next: *mut f64,
    min_pivot: f64,
) -> i32 {
    status(|| {
        if out_cols > cols {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        let cfg = gth_config_for_min_pivot(min_pivot)?;
        if p == 0 {
            return Ok(());
        }
        let m = p.checked_add(c).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let low_len = area(m, p)?;
        let up_len = area(p, cols)?;
        let next_len = area(c, cols)?;
        separate(
            &[
                elem_span(low, low_len)?,
                elem_span(pivot, p)?,
                elem_span(up, up_len)?,
                elem_span(next, next_len)?,
            ],
            &[],
        )?;
        let low_s = unsafe { view_mut(low, low_len) }?;
        let piv_s = unsafe { view_mut(pivot, p) }?;
        let up_s = unsafe { view_mut(up, up_len) }?;
        let next_s = unsafe { view_mut(next, next_len) }?;
        let mut work = rgsafemath_core::GthWork::new();
        rgsafemath_core::gth_eliminate_front(low_s, up_s, out_cols, piv_s, next_s, &cfg, &mut work)
            .map_err(map_gth_error)
    })
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gth_sym_eliminate_front(
    low: *mut f64,
    up: *mut f64,
    p: usize,
    c: usize,
    cols: usize,
    out_cols: usize,
    pivot: *mut f64,
    next_low: *mut f64,
    next_up: *mut f64,
    min_pivot: f64,
) -> i32 {
    status(|| {
        if out_cols > cols {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        let cfg = gth_config_for_min_pivot(min_pivot)?;
        if p == 0 {
            return Ok(());
        }
        let m = p.checked_add(c).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let low_len = area(m, p)?;
        let up_len = area(p, cols)?;
        let nlow_len = area(c, c)?;
        let nup_len = area(c, cols)?;
        separate(
            &[
                elem_span(low, low_len)?,
                elem_span(pivot, p)?,
                elem_span(up, up_len)?,
                elem_span(next_low, nlow_len)?,
                elem_span(next_up, nup_len)?,
            ],
            &[],
        )?;
        let low_s = unsafe { view_mut(low, low_len) }?;
        let piv_s = unsafe { view_mut(pivot, p) }?;
        let up_s = unsafe { view_mut(up, up_len) }?;
        let nlow_s = unsafe { view_mut(next_low, nlow_len) }?;
        let nup_s = unsafe { view_mut(next_up, nup_len) }?;
        let mut work = rgsafemath_core::GthWork::new();
        rgsafemath_core::gth_sym_eliminate_front(
            low_s, up_s, out_cols, piv_s, nlow_s, nup_s, &cfg, &mut work,
        )
        .map_err(map_gth_error)
    })
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gth_solve_cm(
    low: *const f64,
    p: usize,
    ld: usize,
    pivot: *const f64,
    b: *mut f64,
    nrhs: usize,
    ldb: usize,
    trans: u32,
) -> i32 {
    status(|| {
        if p == 0 || nrhs == 0 {
            return Ok(());
        }
        if ld < p || ldb < p {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        let trans_e = match trans {
            0 => rgsafemath_core::TriTrans::NoTrans,
            1 => rgsafemath_core::TriTrans::Trans,
            _ => return Err(RGSAFEMATH_ERR_INVALID_ARG),
        };
        let low_len = area(ld, p)?;
        let b_len = area(ldb, nrhs)?;
        separate(
            &[elem_span(b, b_len)?],
            &[elem_span(low, low_len)?, elem_span(pivot, p)?],
        )?;
        let low_s = unsafe { view(low, low_len) }?;
        let piv_s = unsafe { view(pivot, p) }?;
        let b_s = unsafe { view_mut(b, b_len) }?;
        let mut work = rgsafemath_core::TrsmWork::new();
        rgsafemath_core::gth_solve_colmajor(low_s, p, ld, piv_s, b_s, nrhs, ldb, trans_e, &mut work)
            .map_err(map_gth_error)
    })
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gth_sym_solve_cm(
    low: *const f64,
    p: usize,
    ld: usize,
    pivot: *const f64,
    b: *mut f64,
    nrhs: usize,
    ldb: usize,
) -> i32 {
    status(|| {
        if p == 0 || nrhs == 0 {
            return Ok(());
        }
        if ld < p || ldb < p {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        let low_len = area(ld, p)?;
        let b_len = area(ldb, nrhs)?;
        separate(
            &[elem_span(b, b_len)?],
            &[elem_span(low, low_len)?, elem_span(pivot, p)?],
        )?;
        let low_s = unsafe { view(low, low_len) }?;
        let piv_s = unsafe { view(pivot, p) }?;
        let b_s = unsafe { view_mut(b, b_len) }?;
        let mut work = rgsafemath_core::TrsmWork::new();
        rgsafemath_core::gth_sym_solve_colmajor(low_s, p, ld, piv_s, b_s, nrhs, ldb, &mut work)
            .map_err(map_gth_error)
    })
}

#[cfg(all(
    test,
    target_os = "linux",
    target_pointer_width = "64",
    target_endian = "little",
    not(miri)
))]
mod borders;

#[cfg(test)]
mod tests {
    use super::*;
    use core::ptr;

    /// Address inside of `raw` where only a byte can lie.
    fn misaligned<T>(raw: &mut [u64; 8]) -> *mut T {
        raw.as_mut_ptr().cast::<u8>().wrapping_add(1).cast()
    }

    #[test]
    fn three_results_need_three_places() {
        type Three = unsafe extern "C" fn(
            *const f64,
            *const f64,
            usize,
            *mut f64,
            *mut f64,
            *mut f64,
        ) -> i32;
        let functions: [Three; 4] = [
            rgsafemath_fused_norm_dot,
            rgsafemath_fused_norm_dot_parallel,
            rgsafemath_angle_rad_with_norms,
            rgsafemath_acute_angle_rad_with_norms,
        ];
        let values = [3.0, 4.0];
        let x = values.as_ptr();
        let (mut out, mut raw) = ([7.0; 3], [0; 8]);
        let [a, b, c] = out.each_mut().map(ptr::from_mut);
        let (odd, null) = (misaligned(&mut raw), ptr::null_mut());
        let refused = RGSAFEMATH_ERR_INVALID_ARG;
        for f in functions {
            for [p, q, r] in [
                [a, b, a],
                [a, a, b],
                [b, a, a],
                [a, b, odd],
                [odd, a, b],
                [a, null, b],
            ] {
                assert_eq!(unsafe { f(x, x, 2, p, q, r) }, refused);
            }
            assert_eq!(unsafe { f(null, x, 2, a, b, c) }, refused);
            assert_eq!(unsafe { f(x, odd, 2, a, b, c) }, refused);
        }
        assert_eq!((out, raw), ([7.0; 3], [0; 8]));
        let [a, b, c] = out.each_mut().map(ptr::from_mut);
        for f in functions {
            assert_eq!(unsafe { f(x, x, 2, a, b, c) }, RGSAFEMATH_OK);
        }
        assert_eq!(out, [0.0, 5.0, 5.0]);
    }

    fn grid(extent: u64) -> rgsafemath_grid_layout_t {
        rgsafemath_grid_layout_t {
            dim: 2,
            order: 0,
            vector: 0,
            extent: [extent, extent, 1],
            tile: [0; 3],
        }
    }

    #[test]
    fn a_vector_without_elements_needs_no_buffer() {
        type One = unsafe extern "C" fn(*const f64, usize) -> f64;
        type Two = unsafe extern "C" fn(*const f64, *const f64, usize) -> f64;
        let one: [(One, f64); 9] = [
            (rgsafemath_sum2, 0.0),
            (rgsafemath_sum2_seq, 0.0),
            (rgsafemath_repro_sum, 0.0),
            (rgsafemath_fast_acc_sum, 0.0),
            (rgsafemath_blue_norm2, 0.0),
            (rgsafemath_norm2_plain, 0.0),
            (rgsafemath_norm2_plain_masked, 0.0),
            (rgsafemath_one_minus_sum, 1.0),
            (rgsafemath_log_sum_exp_certified, f64::NEG_INFINITY),
        ];
        let two: [(Two, f64); 9] = [
            (rgsafemath_dot2, 0.0),
            (rgsafemath_dot2_seq, 0.0),
            (rgsafemath_dot2_dekker, 0.0),
            (rgsafemath_repro_dot, 0.0),
            (rgsafemath_dot_plain_simd, 0.0),
            (rgsafemath_dot_plain_masked, 0.0),
            (rgsafemath_angle_rad, f64::NAN),
            (rgsafemath_angle_rad_plain, f64::NAN),
            (rgsafemath_acute_angle_rad, f64::NAN),
        ];
        let null = ptr::null();
        for (f, value) in one {
            assert_eq!(unsafe { f(null, 0) }.to_bits(), value.to_bits());
        }
        for (f, value) in two {
            assert_eq!(unsafe { f(null, null, 0) }.to_bits(), value.to_bits());
        }
        let others = unsafe {
            [
                rgsafemath_sum_k(null, 0, 3),
                rgsafemath_dot_k(null, null, 0, 3),
                rgsafemath_fab_sum(null, 0, 8),
                rgsafemath_comp_horner(null, 0, 2.0),
                rgsafemath_comp_clenshaw(null, 0, 2.0, ptr::null_mut()),
                rgsafemath_norm2_plain_walk(null, 0, ptr::null()),
                rgsafemath_dot_plain_walk(null, null, 0, ptr::null()),
            ]
        };
        assert_eq!(others.map(f64::to_bits), [0; 7]);
    }

    #[test]
    fn grid_functions_refuse_buffers_that_they_cannot_use() {
        const N: usize = 16;
        let layout = grid(4);
        let table = unsafe { rgsafemath_grid_neighbors_new(&layout, 1) };
        assert!(!table.is_null());
        let options = ptr::null();
        // Each function on one source and one output of the same length.
        let run = |src: *const f64, dst: *mut f64, n: usize| unsafe {
            [
                rgsafemath_grid_from_row_major(&layout, src, n, dst, n),
                rgsafemath_grid_to_row_major(&layout, src, n, dst, n),
                rgsafemath_grid_stencil(&layout, src, dst, n, 1, 0),
                rgsafemath_grid_stencil(&layout, src, dst, n, 1, 1),
                rgsafemath_grid_stencil_with(&layout, src, dst, n, 1, options),
                rgsafemath_grid_neighbors_stencil(table, src, dst, n, options),
            ]
        };
        let refused = [RGSAFEMATH_ERR_INVALID_ARG; 6];
        let mut buf = [1.0; 2 * N];
        let p = buf.as_mut_ptr();
        let (second, last) = unsafe { (p.add(N), p.add(N - 1)) };
        let (odd, null) = (p.cast::<u8>().wrapping_add(1).cast(), ptr::null_mut());
        assert_eq!(run(null, null, 0), refused);
        assert_eq!(run(null, second, N), refused);
        assert_eq!(run(p, null, N), refused);
        assert_eq!(run(odd, second, N), refused);
        assert_eq!(run(p, odd, N), refused);
        assert_eq!(run(p, second, N - 1), refused);
        // The output lies over the source, or over its last value.
        assert_eq!(run(p, p, N), refused);
        assert_eq!(run(p, last, N), refused);
        assert_eq!(buf, [1.0; 2 * N]);
        let p = buf.as_mut_ptr();
        assert_eq!(run(p, unsafe { p.add(N) }, N), [RGSAFEMATH_OK; 6]);
        unsafe { rgsafemath_grid_neighbors_free(table) };
    }

    #[test]
    fn grid_functions_refuse_places_that_they_cannot_use() {
        let layout = grid(4);
        let mut raw = [0; 8];
        let odd_layout = misaligned::<rgsafemath_grid_layout_t>(&mut raw).cast_const();
        let odd = misaligned(&mut raw);
        let refused = RGSAFEMATH_ERR_INVALID_ARG;
        for out in [ptr::null_mut(), odd] {
            assert_eq!(
                unsafe { rgsafemath_grid_index(&layout, 1, 1, 0, out) },
                refused
            );
            assert_eq!(unsafe { rgsafemath_grid_cell(&layout, 5, out) }, refused);
        }
        let mut cell = [9; 3];
        let out = cell.as_mut_ptr();
        for layout in [ptr::null(), odd_layout] {
            assert_eq!(unsafe { rgsafemath_grid_scalars(layout) }, 0);
            assert_eq!(
                unsafe { rgsafemath_grid_index(layout, 1, 1, 0, out) },
                refused
            );
            assert_eq!(unsafe { rgsafemath_grid_cell(layout, 5, out) }, refused);
            assert!(unsafe { rgsafemath_grid_neighbors_new(layout, 1) }.is_null());
        }
        assert_eq!((raw, cell), ([0; 8], [9; 3]));
        let out = cell.as_mut_ptr();
        assert_eq!(
            unsafe { rgsafemath_grid_cell(&layout, 5, out) },
            RGSAFEMATH_OK
        );
        assert_eq!(cell, [1, 1, 0]);
    }

    #[test]
    fn a_tensor_with_a_size_of_zero_has_no_elements() {
        let mut shape = [0, 4, i64::MAX];
        let tensor = DLTensor {
            data: ptr::null_mut(),
            device: DLDevice {
                device_type: K_DL_CPU,
                device_id: 0,
            },
            ndim: 3,
            dtype: DLDataType {
                code: K_DL_FLOAT,
                bits: 64,
                lanes: 1,
            },
            shape: shape.as_mut_ptr(),
            strides: ptr::null_mut(),
            byte_offset: 0,
        };
        let mut out = [5.0; 2];
        let codes = unsafe {
            [
                rgsafemath_dlpack_repro_sum(&tensor, &mut out[0]),
                rgsafemath_dlpack_dot2(&tensor, &tensor, &mut out[1]),
            ]
        };
        assert_eq!((codes, out), ([RGSAFEMATH_OK; 2], [0.0; 2]));
    }

    #[test]
    fn a_sparse_matrix_without_columns_needs_no_vector() {
        let (ends, b) = ([0; 3], [1.5, -2.0]);
        let mut residual = [0.0; 2];
        let (indices, data, x) = (ptr::null(), ptr::null(), ptr::null());
        let out = residual.as_mut_ptr();
        let abs = ptr::null_mut();
        let rc = unsafe {
            rgsafemath_csr_dot2_residual(
                ends.as_ptr(),
                indices,
                data,
                0,
                x,
                b.as_ptr(),
                2,
                0,
                1,
                out,
                abs,
            )
        };
        assert_eq!((rc, residual), (RGSAFEMATH_OK, b));
    }

    #[test]
    fn exp_slice_identical_buffer_matches_scalar_and_partial_overlap_uses_the_inputs() {
        let values = [
            -746.0,
            -1.0,
            0.0,
            0.5,
            1.0,
            38.11,
            710.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let mut same = values;
        let p = same.as_mut_ptr();
        let rc = unsafe { rgsafemath_exp_slice(p, p, values.len()) };
        assert_eq!(rc, RGSAFEMATH_OK);
        for (i, &x) in values.iter().enumerate() {
            let y = rgsafemath_core::exp_certified(x);
            if y.is_nan() {
                assert!(same[i].is_nan());
            } else {
                assert_eq!(same[i].to_bits(), y.to_bits());
            }
        }

        let mut window = [0.0; 4];
        window[..3].copy_from_slice(&values[..3]);
        let original = [window[0], window[1], window[2]];
        let p = window.as_mut_ptr();
        let rc = unsafe { rgsafemath_exp_slice(p, p.add(1), 3) };
        assert_eq!(rc, RGSAFEMATH_OK);
        for (i, &x) in original.iter().enumerate() {
            assert_eq!(
                window[i + 1].to_bits(),
                rgsafemath_core::exp_certified(x).to_bits()
            );
        }
    }

    #[test]
    fn abi_version_matches_cargo_pkg_version() {
        let version = rgsafemath_abi_version();
        let major = version.major;
        let minor = version.minor;
        let patch = version.patch;
        assert_eq!(
            format!("{major}.{minor}.{patch}"),
            env!("CARGO_PKG_VERSION")
        );
    }

    #[test]
    fn pack_rejects_unrepresentable_mn_before_any_write() {
        let mut nmod = 99usize;
        let rc = unsafe {
            rgsafemath_output_lattice_pack_residues(
                core::ptr::null(),
                core::ptr::null(),
                1usize << 33,
                1,
                1usize << 33,
                0,
                core::ptr::null_mut(),
                0,
                core::ptr::null_mut(),
                0,
                &mut nmod,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            )
        };
        assert_eq!(rc, RGSAFEMATH_ERR_SHAPE);
        assert_eq!(nmod, 99);
    }

    #[test]
    fn erfcx_deriv_slice_allows_aliased_inputs() {
        let xs = [-1.0, 0.5, 9.75, 10.0, 1.0e6];
        let ys = xs.map(rgsafemath_core::erfcx_certified);
        let mut want = [0.0; 5];
        let rc =
            unsafe { rgsafemath_erfcx_deriv_slice(xs.as_ptr(), ys.as_ptr(), want.as_mut_ptr(), 5) };
        assert_eq!(rc, RGSAFEMATH_OK);
        assert_eq!(want[3], rgsafemath_core::erfcx_deriv(xs[3], ys[3]));

        let mut over_x = xs;
        let p = over_x.as_mut_ptr();
        let rc = unsafe { rgsafemath_erfcx_deriv_slice(p, ys.as_ptr(), p, 5) };
        assert_eq!((rc, over_x), (RGSAFEMATH_OK, want));

        let mut over_y = ys;
        let p = over_y.as_mut_ptr();
        let rc = unsafe { rgsafemath_erfcx_deriv_slice(xs.as_ptr(), p, p, 5) };
        assert_eq!((rc, over_y), (RGSAFEMATH_OK, want));

        let rc = unsafe {
            rgsafemath_erfcx_deriv_slice(xs.as_ptr(), core::ptr::null(), want.as_mut_ptr(), 5)
        };
        assert_ne!(rc, RGSAFEMATH_OK);
    }

    #[test]
    fn sincos_slice_rejects_aliased_outputs() {
        let x = [0.0f64];
        let mut slot = 7.0f64;
        unsafe { rgsafemath_sincospi_slice(x.as_ptr(), 1, &mut slot, &mut slot) };
        assert_eq!(slot, 7.0);
        let mut s = 3.0;
        let mut c = 4.0;
        unsafe { rgsafemath_sincospi_slice(x.as_ptr(), 1, &mut s, &mut c) };
        assert_eq!(s, 0.0);
        assert_eq!(c, 1.0);
    }

    #[test]
    fn sum2_add_ignores_unaligned_accumulator() {
        let mut raw = [0u8; 64];
        let ptr = raw.as_mut_ptr().wrapping_add(1) as *mut RgsafemathSum2;
        unsafe { rgsafemath_sum2_add(ptr, 1.0) };
        assert!(raw.iter().all(|b| *b == 0));
    }

    #[test]
    fn welford_rejects_aliased_outputs() {
        let mut slot = 5.0;
        let rc =
            unsafe { rgsafemath_welford_variance_pop(core::ptr::null(), 0, &mut slot, &mut slot) };
        assert_eq!(rc, RGSAFEMATH_ERR_INVALID_ARG);
        assert_eq!(slot, 5.0);
    }

    #[test]
    fn ozaki_dot_rejects_aliased_outputs() {
        let mut slot = 5.0;
        let rc = unsafe {
            rgsafemath_ozaki2_dot(
                core::ptr::null(),
                core::ptr::null(),
                0,
                &mut slot,
                &mut slot,
            )
        };
        assert_eq!(rc, RGSAFEMATH_ERR_INVALID_ARG);
        assert_eq!(slot, 5.0);
        let mut val = 9.0;
        let rc = unsafe {
            rgsafemath_ozaki2_dot(
                core::ptr::null(),
                core::ptr::null(),
                0,
                &mut val,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(rc, RGSAFEMATH_OK);
        assert_eq!(val, 0.0);
    }

    #[test]
    fn gram_rejects_overlapping_outputs() {
        let mut slot = 11u64;
        let rc =
            unsafe { rgsafemath_gram_upper_u64(core::ptr::null(), 0, 1, &mut slot, &mut slot) };
        assert_eq!(rc, RGSAFEMATH_ERR_INVALID_ARG);
        assert_eq!(slot, 11);
    }

    #[test]
    fn pack_misaligned_moduli_does_not_publish_query_fields() {
        let a = [1.0f64];
        let b = [1.0f64];
        let mut nmod = 99usize;
        let mut raw = [0u8; 64];
        let moduli = raw.as_mut_ptr().wrapping_add(1) as *mut u16;
        let rc = unsafe {
            rgsafemath_output_lattice_pack_residues(
                a.as_ptr(),
                b.as_ptr(),
                1,
                1,
                1,
                0,
                core::ptr::null_mut(),
                0,
                moduli,
                8,
                &mut nmod,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            )
        };
        assert_eq!(rc, RGSAFEMATH_ERR_INVALID_ARG);
        assert_eq!(nmod, 99);
    }

    #[test]
    fn repro_acc_wire_and_exact_triple_acc_capi() {
        let p700 = f64::from_bits((1023 + 700) << 52);
        let pm1000 = f64::from_bits((1023 - 1000) << 52);
        let p400 = f64::from_bits((1023 + 400) << 52);
        let mut r1 = rgsafemath_repro_acc_init();
        unsafe {
            rgsafemath_repro_acc_add_prod3(&mut r1, p700, p700, pm1000);
            rgsafemath_repro_acc_add_prod3(&mut r1, -p400, 1.0, 1.0);
            rgsafemath_repro_acc_add(&mut r1, 3.5);
        }
        let mut buf = [0_u8; REPRO_ACC_WIRE_BYTES];
        assert_eq!(
            unsafe { rgsafemath_repro_acc_to_bytes(&r1, buf.as_mut_ptr()) },
            RGSAFEMATH_OK
        );
        let mut r2 = rgsafemath_repro_acc_init();
        assert_eq!(
            unsafe { rgsafemath_repro_acc_from_bytes(buf.as_ptr(), &mut r2) },
            RGSAFEMATH_OK
        );
        assert_eq!(unsafe { rgsafemath_repro_acc_finalize(&r2) }, 3.5);

        let mut t1 = rgsafemath_exact_triple_acc_init();
        let mut t2 = rgsafemath_exact_triple_acc_init();
        unsafe {
            rgsafemath_exact_triple_acc_add_prod3(&mut t1, f64::MAX, f64::MAX, f64::MAX);
            rgsafemath_exact_triple_acc_add_prod(&mut t1, 2.0, 3.0);
            rgsafemath_exact_triple_acc_add_prod3(&mut t2, -f64::MAX, f64::MAX, f64::MAX);
            rgsafemath_exact_triple_acc_add(&mut t2, 1.25);
            rgsafemath_exact_triple_acc_merge(&mut t1, &t2);
        }
        let mut tbuf = [0_u8; EXACT_TRIPLE_ACC_WIRE_BYTES];
        assert_eq!(
            unsafe { rgsafemath_exact_triple_acc_to_bytes(&t1, tbuf.as_mut_ptr()) },
            RGSAFEMATH_OK
        );
        let mut t3 = rgsafemath_exact_triple_acc_init();
        assert_eq!(
            unsafe { rgsafemath_exact_triple_acc_from_bytes(tbuf.as_ptr(), &mut t3) },
            RGSAFEMATH_OK
        );
        assert_eq!(unsafe { rgsafemath_exact_triple_acc_finalize(&t3) }, 7.25);

        let a = [f64::MAX, 1.0, -f64::MAX];
        let b = [f64::MAX, 4.0, f64::MAX];
        let c = [f64::MAX, 0.5, f64::MAX];
        assert_eq!(
            unsafe { rgsafemath_exact_dot3(a.as_ptr(), b.as_ptr(), c.as_ptr(), 3) },
            2.0
        );
    }
}

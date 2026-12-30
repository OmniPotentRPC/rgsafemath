// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Stable C11 ABI for `rgsafemath` (usable from C, C++20, Fortran 2008, Julia, etc.).

#![allow(clippy::missing_safety_doc)]

mod binary128;
mod ordered;
mod scimap;

use core::slice;
use rgsafemath_core::{
    CenterMode, DispatchPolicy, ExactGemmSelect, HardwareTopology, OzakiMode, ReproAcc, SpdFactor,
    SpdFactorError, StorageOrder, Sum2, TopologySource, atan_certified, beta_inc_certified,
    beta_quantile_certified, bf16_to_f64, blue_norm2_rows, centered_crt_gemm_i64, cospi_certified,
    csr_dot2_residual, dot_bf16_certified, dot_f16_certified, dot_k, dot2, dot2_dekker, dot2_rows,
    dot2_seq, erf_certified, erfc_certified, erfcx_certified, exact_fma_ro,
    exact_gemm_dispatch_colmajor_into, exact_gemm_dispatch_into, exp_certified, expm1_certified,
    f16_to_f64, f64_to_bf16, f64_to_f16, fast_two_sum, gamma_inc_certified, gemm_bf16_certified,
    gemm_dot2, gemm_dot2_colmajor, gemm_exact_residual, gemm_exact_residual_colmajor,
    gemm_f16_certified, gemv_dot2, gemv_dot2_colmajor, global_dispatcher_reset,
    global_dispatcher_set_policy, goal_cert_gp_posterior, goal_cert_gp_posterior_colmajor,
    goal_cert_pcg_refine, goal_cert_pcg_refine_colmajor, gram_upper_f64_simd, gram_upper_ozaki_ii,
    gram_upper_u64, half_minus_atan_over_pi, lambert_w0_certified, lambert_wm1_certified,
    ln_beta_certified, ln_certified, ln_fast, ln_gamma_certified, ln1p_certified,
    log_add_exp_certified, log_sum_exp_certified, log2_certified, log10_certified,
    normal_cdf_certified, normal_isf_certified, normal_pdf_certified, normal_quantile_certified,
    normal_sf_certified, one_minus_sum, output_lattice_finalize_from_residues,
    output_lattice_mod_add_inplace, output_lattice_pack_residues, ozaki2_dot, ozaki2_gemm_into,
    ozaki2_gemm_into_colmajor, packed_lower_len, packed_trsm_dot2, parallel_workers,
    phi1_certified, phi2_certified, proves_positive_definite, proves_positive_definite_packed,
    repro_dot, repro_sum, repro_sum_bf16, repro_sum_f16, sinpi_certified, student_t_cdf_certified,
    student_t_quantile_certified, student_t_sf_certified, sum_bf16_certified, sum_f16_certified,
    sum_k, sum2, sum2_seq, two_prod, two_prod_fma, two_sum, unit_roundoff,
    verify_no_fp_contraction,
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
    if n == 0 || values.is_null() {
        return 0.0;
    }
    let Ok(slice) = (unsafe { view_f64(values, n) }) else {
        return f64::NAN;
    };
    sum2(slice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum2_seq(values: *const f64, n: usize) -> f64 {
    if n == 0 || values.is_null() {
        return 0.0;
    }
    let Ok(slice) = (unsafe { view_f64(values, n) }) else {
        return f64::NAN;
    };
    sum2_seq(slice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum_k(values: *const f64, n: usize, k: usize) -> f64 {
    if n == 0 || values.is_null() {
        return 0.0;
    }
    let Ok(slice) = (unsafe { view_f64(values, n) }) else {
        return f64::NAN;
    };
    sum_k(slice, k)
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_parallel_workers() -> usize {
    parallel_workers()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot2(x: *const f64, y: *const f64, n: usize) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return 0.0;
    }
    let Ok(xs) = (unsafe { view_f64(x, n) }) else {
        return f64::NAN;
    };
    let Ok(ys) = (unsafe { view_f64(y, n) }) else {
        return f64::NAN;
    };
    // Lengths below 8 stay on the sequential kernel so the wide frame
    // is not allocated for a 3-element product.
    if n < 8 {
        return dot2_seq(xs, ys);
    }
    dot2(xs, ys)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_plain_simd(x: *const f64, y: *const f64, n: usize) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return 0.0;
    }
    let Ok(xs) = (unsafe { view_f64(x, n) }) else {
        return f64::NAN;
    };
    let Ok(ys) = (unsafe { view_f64(y, n) }) else {
        return f64::NAN;
    };
    rgsafemath_core::dot_plain_simd(xs, ys)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot2_seq(x: *const f64, y: *const f64, n: usize) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return 0.0;
    }
    let Ok(xs) = (unsafe { view_f64(x, n) }) else {
        return f64::NAN;
    };
    let Ok(ys) = (unsafe { view_f64(y, n) }) else {
        return f64::NAN;
    };
    dot2_seq(xs, ys)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot2_dekker(x: *const f64, y: *const f64, n: usize) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return 0.0;
    }
    let Ok(xs) = (unsafe { view_f64(x, n) }) else {
        return f64::NAN;
    };
    let Ok(ys) = (unsafe { view_f64(y, n) }) else {
        return f64::NAN;
    };
    dot2_dekker(xs, ys)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_k(x: *const f64, y: *const f64, n: usize, k: usize) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return 0.0;
    }
    let Ok(xs) = (unsafe { view_f64(x, n) }) else {
        return f64::NAN;
    };
    let Ok(ys) = (unsafe { view_f64(y, n) }) else {
        return f64::NAN;
    };
    dot_k(xs, ys, k)
}

unsafe fn gemv_dot2_impl(
    a: *const f64,
    m: usize,
    k: usize,
    x: *const f64,
    out: *mut f64,
    col_major: bool,
) -> i32 {
    if m == 0 {
        return RGSAFEMATH_OK;
    }
    let elem = core::mem::size_of::<f64>();
    let ak = if k == 0 {
        0
    } else {
        match prod_len(m, k, elem) {
            Ok(n) => n,
            Err(rc) => return rc,
        }
    };
    let xlen = if k == 0 {
        0
    } else {
        match bytes_in_isize(k, elem) {
            Ok(()) => k,
            Err(rc) => return rc,
        }
    };
    if let Err(rc) = bytes_in_isize(m, elem) {
        return rc;
    }
    let a_span = match f64_span(a, ak) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let x_span = match f64_span(x, xlen) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let out_span = match f64_span_mut(out, m) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    if ranges_overlap(a_span, out_span) || ranges_overlap(x_span, out_span) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let a_s = if ak == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(a, ak) }
    };
    let x_s = if xlen == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(x, xlen) }
    };
    let out_s = unsafe { slice::from_raw_parts_mut(out, m) };
    if col_major {
        gemv_dot2_colmajor(a_s, m, k, x_s, out_s);
    } else {
        gemv_dot2(a_s, m, k, x_s, out_s);
    }
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gemv_dot2(
    a: *const f64,
    m: usize,
    k: usize,
    x: *const f64,
    out: *mut f64,
) -> i32 {
    unsafe { gemv_dot2_impl(a, m, k, x, out, false) }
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
    unsafe { gemv_dot2_impl(a, m, k, x, out, true) }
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
    if m == 0 || n == 0 {
        return RGSAFEMATH_OK;
    }
    let (a_s, b_s, out_s) = match unsafe { load_mm_f64(a, b, out, m, k, n) } {
        Ok(bufs) => bufs,
        Err(rc) => return rc,
    };
    gemm_dot2(a_s, b_s, m, k, n, out_s);
    RGSAFEMATH_OK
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
    if m == 0 || n == 0 {
        return RGSAFEMATH_OK;
    }
    let (a_s, b_s, out_s) = match unsafe { load_mm_f64(a, b, out, m, k, n) } {
        Ok(bufs) => bufs,
        Err(rc) => return rc,
    };
    gemm_dot2_colmajor(a_s, b_s, m, k, n, out_s);
    RGSAFEMATH_OK
}

#[allow(clippy::too_many_arguments)]
unsafe fn gemm_exact_residual_impl(
    a: *const f64,
    b: *const f64,
    c: *const f64,
    m: usize,
    k: usize,
    n: usize,
    out: *mut f64,
    col_major: bool,
) -> i32 {
    let (Some(al), Some(bl), Some(cl)) = (m.checked_mul(k), k.checked_mul(n), m.checked_mul(n))
    else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    fn range(ptr: *const f64, len: usize) -> Option<(usize, usize)> {
        if len == 0 {
            return Some((0, 0));
        }
        let bytes = len.checked_mul(core::mem::size_of::<f64>())?;
        if ptr.is_null() || !ptr.is_aligned() || bytes > isize::MAX as usize {
            return None;
        }
        let start = ptr as usize;
        Some((start, start.checked_add(bytes)?))
    }
    let (Some(ar), Some(br), Some(cr), Some(or)) = (
        range(a, al),
        range(b, bl),
        range(c, cl),
        range(out.cast_const(), cl),
    ) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    if [ar, br, cr].iter().any(|&(lo, hi)| lo < or.1 && or.0 < hi) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    // SAFETY: shape/range guards above; caller provides valid nonempty buffers.
    let (a, b, c, out) = unsafe {
        (
            if al == 0 {
                &[]
            } else {
                slice::from_raw_parts(a, al)
            },
            if bl == 0 {
                &[]
            } else {
                slice::from_raw_parts(b, bl)
            },
            if cl == 0 {
                &[]
            } else {
                slice::from_raw_parts(c, cl)
            },
            if cl == 0 {
                &mut []
            } else {
                slice::from_raw_parts_mut(out, cl)
            },
        )
    };
    let res = if col_major {
        gemm_exact_residual_colmajor(a, b, c, m, k, n, out)
    } else {
        gemm_exact_residual(a, b, c, m, k, n, out)
    };
    match res {
        Ok(()) => RGSAFEMATH_OK,
        Err(rgsafemath_core::DenseResidualError::Shape) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::DenseResidualError::NonFinite) => RGSAFEMATH_ERR_INVALID_ARG,
    }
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
    unsafe { gemm_exact_residual_impl(a, b, c, m, k, n, out, false) }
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
    unsafe { gemm_exact_residual_impl(a, b, c, m, k, n, out, true) }
}

#[allow(clippy::too_many_arguments)]
unsafe fn exact_gemm_impl(
    a: *const f64,
    b: *const f64,
    m: usize,
    k: usize,
    n: usize,
    backend: u32,
    out: *mut f64,
    col_major: bool,
) -> i32 {
    let select = match backend {
        0 => ExactGemmSelect::Auto,
        1 => ExactGemmSelect::BoundedLimb,
        2 => ExactGemmSelect::OutputLatticeCrt,
        3 => ExactGemmSelect::OutputLatticeLowByte,
        4 => ExactGemmSelect::SparsePanel,
        _ => return RGSAFEMATH_ERR_INVALID_ARG,
    };
    let (Some(al), Some(bl), Some(ol)) = (m.checked_mul(k), k.checked_mul(n), m.checked_mul(n))
    else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    fn range(ptr: *const f64, len: usize) -> Option<(usize, usize)> {
        if len == 0 {
            return Some((0, 0));
        }
        let bytes = len.checked_mul(core::mem::size_of::<f64>())?;
        if ptr.is_null() || !ptr.is_aligned() || bytes > isize::MAX as usize {
            return None;
        }
        let start = ptr as usize;
        Some((start, start.checked_add(bytes)?))
    }
    let (Some(ar), Some(br), Some(or)) = (range(a, al), range(b, bl), range(out.cast_const(), ol))
    else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    if [ar, br].iter().any(|&(lo, hi)| lo < or.1 && or.0 < hi) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (a_s, b_s, out_s) = unsafe {
        (
            if al == 0 {
                &[]
            } else {
                slice::from_raw_parts(a, al)
            },
            if bl == 0 {
                &[]
            } else {
                slice::from_raw_parts(b, bl)
            },
            if ol == 0 {
                &mut []
            } else {
                slice::from_raw_parts_mut(out, ol)
            },
        )
    };
    let res = if col_major {
        exact_gemm_dispatch_colmajor_into(a_s, b_s, m, k, n, select, out_s)
    } else {
        exact_gemm_dispatch_into(a_s, b_s, m, k, n, select, out_s)
    };
    match res {
        Ok(()) => RGSAFEMATH_OK,
        Err(rgsafemath_core::DenseResidualError::Shape) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::DenseResidualError::NonFinite) => RGSAFEMATH_ERR_INVALID_ARG,
    }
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
    unsafe { exact_gemm_impl(a, b, m, k, n, backend, out, false) }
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
    unsafe { exact_gemm_impl(a, b, m, k, n, backend, out, true) }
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

fn bytes_in_isize(len: usize, elem: usize) -> Result<(), i32> {
    let bytes = len.checked_mul(elem).ok_or(RGSAFEMATH_ERR_SHAPE)?;
    if bytes > isize::MAX as usize {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    Ok(())
}

fn ranges_overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

fn elem_span<T>(ptr: *const T, len: usize) -> Result<(usize, usize), i32> {
    if len == 0 {
        return Ok((0, 0));
    }
    bytes_in_isize(len, core::mem::size_of::<T>())?;
    if ptr.is_null() || !ptr.is_aligned() {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    let start = ptr as usize;
    let bytes = len * core::mem::size_of::<T>();
    let end = start.checked_add(bytes).ok_or(RGSAFEMATH_ERR_INVALID_ARG)?;
    Ok((start, end))
}

fn f64_span(ptr: *const f64, len: usize) -> Result<(usize, usize), i32> {
    elem_span(ptr, len)
}

fn f64_span_mut(ptr: *mut f64, len: usize) -> Result<(usize, usize), i32> {
    f64_span(ptr.cast_const(), len)
}

fn object_span<T>(ptr: *const T) -> Option<(usize, usize)> {
    let start = ptr as usize;
    start
        .checked_add(core::mem::size_of::<T>())
        .map(|end| (start, end))
}

fn addr_in_span(addr: usize, span: (usize, usize)) -> bool {
    span.0 <= addr && addr < span.1
}

fn distinct_f64_spans(ptrs: [*mut f64; 5], len: usize) -> Result<[(usize, usize); 5], i32> {
    let mut spans = [(0usize, 0usize); 5];
    for (i, ptr) in ptrs.into_iter().enumerate() {
        let span = f64_span_mut(ptr, len)?;
        for prev in &spans[..i] {
            if ranges_overlap(*prev, span) {
                return Err(RGSAFEMATH_ERR_INVALID_ARG);
            }
        }
        spans[i] = span;
    }
    Ok(spans)
}

fn optional_f64_avoids(ptr: *mut f64, len: usize, blocked: &[(usize, usize)]) -> Result<(), i32> {
    if ptr.is_null() || len == 0 {
        return Ok(());
    }
    let span = f64_span_mut(ptr, len)?;
    if blocked.iter().any(|other| ranges_overlap(*other, span)) {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    Ok(())
}

fn prod_len(a: usize, b: usize, elem: usize) -> Result<usize, i32> {
    let n = a.checked_mul(b).ok_or(RGSAFEMATH_ERR_SHAPE)?;
    bytes_in_isize(n, elem)?;
    Ok(n)
}

/// Identical buffers of at least 64 elements. Kept out of line so a short
/// slice still inlines the direct path.
#[inline(never)]
unsafe fn map_f64_identical_window(
    xs: *const f64,
    out: *mut f64,
    n: usize,
    kernel: fn(&[f64], &mut [f64]),
) -> i32 {
    const WINDOW: usize = 64;
    let mut done = 0usize;
    while done < n {
        let take = (n - done).min(WINDOW);
        let mut window = [0.0_f64; WINDOW];
        unsafe { core::ptr::copy_nonoverlapping(xs.add(done), window.as_mut_ptr(), take) };
        let dst = match unsafe { view_f64_mut(out.add(done), take) } {
            Ok(buf) => buf,
            Err(rc) => return rc,
        };
        kernel(&window[..take], dst);
        done += take;
    }
    RGSAFEMATH_OK
}

unsafe fn map_f64_slice(
    xs: *const f64,
    out: *mut f64,
    n: usize,
    kernel: fn(&[f64], &mut [f64]),
) -> i32 {
    if n == 0 {
        return RGSAFEMATH_OK;
    }
    let in_span = match f64_span(xs, n) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let out_span = match f64_span_mut(out, n) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    // A short buffer keeps the direct path. The window helps from 64 elements.
    if n >= 64 && in_span == out_span {
        return unsafe { map_f64_identical_window(xs, out, n, kernel) };
    }
    if ranges_overlap(in_span, out_span) {
        let tmp = unsafe { slice::from_raw_parts(xs, n) }.to_vec();
        let dst = match unsafe { view_f64_mut(out, n) } {
            Ok(buf) => buf,
            Err(rc) => return rc,
        };
        kernel(&tmp, dst);
    } else {
        let src = unsafe { slice::from_raw_parts(xs, n) };
        let dst = match unsafe { view_f64_mut(out, n) } {
            Ok(buf) => buf,
            Err(rc) => return rc,
        };
        kernel(src, dst);
    }
    RGSAFEMATH_OK
}

unsafe fn view_u16<'a>(ptr: *const u16, len: usize) -> Result<&'a [u16], i32> {
    let _ = elem_span(ptr, len)?;
    if len == 0 {
        Ok(&[])
    } else {
        Ok(unsafe { slice::from_raw_parts(ptr, len) })
    }
}

type MmSlicesF64<'a> = (&'a [f64], &'a [f64], &'a mut [f64]);
type MmSlicesU16<'a> = (&'a [u16], &'a [u16], &'a mut [f64]);

unsafe fn load_mm_f64<'a>(
    a: *const f64,
    b: *const f64,
    out: *mut f64,
    m: usize,
    k: usize,
    n: usize,
) -> Result<MmSlicesF64<'a>, i32> {
    let elem = core::mem::size_of::<f64>();
    let ak = if k == 0 { 0 } else { prod_len(m, k, elem)? };
    let bk = if k == 0 { 0 } else { prod_len(k, n, elem)? };
    let mn = prod_len(m, n, elem)?;
    let a_span = f64_span(a, ak)?;
    let b_span = f64_span(b, bk)?;
    let out_span = f64_span_mut(out, mn)?;
    if ranges_overlap(a_span, out_span) || ranges_overlap(b_span, out_span) {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    let a_s = if ak == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(a, ak) }
    };
    let b_s = if bk == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(b, bk) }
    };
    let out_s = unsafe { slice::from_raw_parts_mut(out, mn) };
    Ok((a_s, b_s, out_s))
}

unsafe fn load_mm_u16<'a>(
    a: *const u16,
    b: *const u16,
    out: *mut f64,
    m: usize,
    k: usize,
    n: usize,
) -> Result<MmSlicesU16<'a>, i32> {
    let ak = if k == 0 { 0 } else { prod_len(m, k, 2)? };
    let bk = if k == 0 { 0 } else { prod_len(k, n, 2)? };
    let mn = prod_len(m, n, core::mem::size_of::<f64>())?;
    let a_span = elem_span(a, ak)?;
    let b_span = elem_span(b, bk)?;
    let out_span = f64_span_mut(out, mn)?;
    if ranges_overlap(a_span, out_span) || ranges_overlap(b_span, out_span) {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    let a_s = if ak == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(a, ak) }
    };
    let b_s = if bk == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(b, bk) }
    };
    let out_s = unsafe { slice::from_raw_parts_mut(out, mn) };
    Ok((a_s, b_s, out_s))
}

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

/// # Safety
/// When `len > 0`, `ptr` must address `len` readable values for `'a`.
unsafe fn view_f64<'a>(ptr: *const f64, len: usize) -> Result<&'a [f64], i32> {
    let _ = f64_span(ptr, len)?;
    if len == 0 {
        Ok(&[])
    } else {
        Ok(unsafe { slice::from_raw_parts(ptr, len) })
    }
}

/// # Safety
/// When `len > 0`, `ptr` must address `len` writable values for `'a`.
unsafe fn view_f64_mut<'a>(ptr: *mut f64, len: usize) -> Result<&'a mut [f64], i32> {
    let _ = f64_span_mut(ptr, len)?;
    if len == 0 {
        Ok(&mut [])
    } else {
        Ok(unsafe { slice::from_raw_parts_mut(ptr, len) })
    }
}

/// # Safety
/// When `len > 0`, `ptr` must address `len` readable values for `'a`.
unsafe fn view_i64<'a>(ptr: *const i64, len: usize) -> Result<&'a [i64], i32> {
    let _ = elem_span(ptr, len)?;
    if len == 0 {
        Ok(&[])
    } else {
        Ok(unsafe { slice::from_raw_parts(ptr, len) })
    }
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

fn goal_status(err: rgsafemath_core::GoalCertError) -> i32 {
    match err {
        rgsafemath_core::GoalCertError::Shape => RGSAFEMATH_ERR_SHAPE,
        rgsafemath_core::GoalCertError::InvalidNoiseFloor
        | rgsafemath_core::GoalCertError::NonFinite => RGSAFEMATH_ERR_INVALID_ARG,
        rgsafemath_core::GoalCertError::PivotBreakdown(_) => RGSAFEMATH_ERR_PIVOT,
    }
}

fn dense_status(err: rgsafemath_core::DenseResidualError) -> i32 {
    match err {
        rgsafemath_core::DenseResidualError::Shape => RGSAFEMATH_ERR_SHAPE,
        rgsafemath_core::DenseResidualError::NonFinite => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

fn gev_status(err: rgsafemath_core::ExactGevError) -> i32 {
    match err {
        rgsafemath_core::ExactGevError::Shape => RGSAFEMATH_ERR_SHAPE,
        rgsafemath_core::ExactGevError::NonFinite => RGSAFEMATH_ERR_INVALID_ARG,
        rgsafemath_core::ExactGevError::NonPositiveOverlap => RGSAFEMATH_ERR_RANGE,
        rgsafemath_core::ExactGevError::PivotBreakdown(_) => RGSAFEMATH_ERR_PIVOT,
        rgsafemath_core::ExactGevError::NotConverged => RGSAFEMATH_ERR_NOT_CONVERGED,
    }
}

/// # Safety
/// When `src` is nonempty and `ptr` is non-null, `ptr` must address `src.len()` writable values.
unsafe fn store_optional_f64(ptr: *mut f64, src: &[f64]) -> i32 {
    if ptr.is_null() || src.is_empty() {
        return RGSAFEMATH_OK;
    }
    if let Err(rc) = f64_span_mut(ptr, src.len()) {
        return rc;
    }
    unsafe { slice::from_raw_parts_mut(ptr, src.len()) }.copy_from_slice(src);
    RGSAFEMATH_OK
}

/// # Safety
/// `dst` must address `src.len()` writable `f64` values when `src` is nonempty.
unsafe fn store_f64(dst: *mut f64, src: &[f64]) -> i32 {
    if src.is_empty() {
        return RGSAFEMATH_OK;
    }
    if let Err(rc) = f64_span_mut(dst, src.len()) {
        return rc;
    }
    unsafe { slice::from_raw_parts_mut(dst, src.len()) }.copy_from_slice(src);
    RGSAFEMATH_OK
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
    if out_moduli.is_null() || !out_moduli.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let mode = match center_mode_from_u32(mode) {
        Ok(mode) => mode,
        Err(rc) => return rc,
    };
    let (Some(al), Some(bl), Some(ol)) = (m.checked_mul(k), k.checked_mul(n), m.checked_mul(n))
    else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    let hi_span = match elem_span(out_hi.cast_const(), ol) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let lo_span = match elem_span(out_lo.cast_const(), ol) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    if ranges_overlap(hi_span, lo_span) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let mod_at = out_moduli as usize;
    if addr_in_span(mod_at, hi_span) || addr_in_span(mod_at, lo_span) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let a_s = match unsafe { view_i64(a, al) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let b_s = match unsafe { view_i64(b, bl) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    match centered_crt_gemm_i64(a_s, b_s, m, k, n, mode) {
        Ok(gemm) => {
            if gemm.value.len() != ol {
                return RGSAFEMATH_ERR_SHAPE;
            }
            if ol > 0 {
                let hi = unsafe { slice::from_raw_parts_mut(out_hi, ol) };
                let lo = unsafe { slice::from_raw_parts_mut(out_lo, ol) };
                for (slot, value) in hi.iter_mut().zip(lo.iter_mut()).zip(gemm.value) {
                    let (hi_slot, lo_slot) = slot;
                    *hi_slot = (value >> 64) as i64;
                    *lo_slot = value as u64;
                }
            }
            unsafe { *out_moduli = gemm.moduli_used };
            RGSAFEMATH_OK
        }
        Err(err) => crt_status(err),
    }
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
    if out_nmod.is_null() || !out_nmod.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if !out_lattice_exp.is_null() && !out_lattice_exp.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if !out_covered.is_null() && !out_covered.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    // The core builds m*n with up to 47 byte channels and one u32 scratch.
    // 64 leaves headroom over that basis. Reject the shape before any read.
    let Some(mn_shape) = m.checked_mul(n) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    if mn_shape > (isize::MAX as usize) / 64 {
        return RGSAFEMATH_ERR_SHAPE;
    }
    let (Some(al), Some(bl)) = (m.checked_mul(k), k.checked_mul(n)) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    let a_s = match unsafe { view_f64(a, al) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let b_s = match unsafe { view_f64(b, bl) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let packed = match output_lattice_pack_residues(a_s, b_s, m, k, n, use_sparse_low_byte != 0) {
        Ok(packed) => packed,
        Err(err) => return dense_status(err),
    };
    let nmod = packed.moduli.len();
    if !out_moduli.is_null() && nmod > 0 && !out_moduli.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if !out_moduli.is_null() && nmod > 0 {
        if let Err(rc) = bytes_in_isize(nmod, core::mem::size_of::<u16>()) {
            return rc;
        }
        let bytes = nmod * core::mem::size_of::<u16>();
        if (out_moduli as usize).checked_add(bytes).is_none() {
            return RGSAFEMATH_ERR_INVALID_ARG;
        }
    }
    let need = if packed.covered {
        let Some(mn) = m.checked_mul(n) else {
            return RGSAFEMATH_ERR_SHAPE;
        };
        let Some(need) = nmod.checked_mul(mn) else {
            return RGSAFEMATH_ERR_SHAPE;
        };
        if need != packed.packed.len() {
            return RGSAFEMATH_ERR_SHAPE;
        }
        if !out_packed.is_null() && need > 0 {
            if let Err(rc) = bytes_in_isize(need, 1) {
                return rc;
            }
            if (out_packed as usize).checked_add(need).is_none() {
                return RGSAFEMATH_ERR_INVALID_ARG;
            }
        }
        Some(need)
    } else {
        None
    };
    unsafe { *out_nmod = nmod };
    if !out_lattice_exp.is_null() {
        unsafe { *out_lattice_exp = packed.plan.lattice_exp };
    }
    if !out_covered.is_null() {
        unsafe { *out_covered = i32::from(packed.covered) };
    }
    let Some(need) = need else {
        return RGSAFEMATH_OK;
    };
    if !out_packed.is_null() && packed_cap < need {
        return RGSAFEMATH_ERR_SHAPE;
    }
    if !out_moduli.is_null() && moduli_cap < nmod {
        return RGSAFEMATH_ERR_SHAPE;
    }
    if !out_packed.is_null() && need > 0 {
        unsafe { slice::from_raw_parts_mut(out_packed, need) }.copy_from_slice(&packed.packed);
    }
    if !out_moduli.is_null() && nmod > 0 {
        unsafe { slice::from_raw_parts_mut(out_moduli, nmod) }.copy_from_slice(&packed.moduli);
    }
    RGSAFEMATH_OK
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
    if n == 0 || acc.is_null() || rhs.is_null() {
        return;
    }
    if bytes_in_isize(n, 1).is_err() {
        return;
    }
    let acc_span = match elem_span(acc.cast_const(), n) {
        Ok(span) => span,
        Err(_) => return,
    };
    let rhs_span = match elem_span(rhs, n) {
        Ok(span) => span,
        Err(_) => return,
    };
    if ranges_overlap(acc_span, rhs_span) {
        let tmp = unsafe { slice::from_raw_parts(rhs, n) }.to_vec();
        let dst = unsafe { slice::from_raw_parts_mut(acc, n) };
        output_lattice_mod_add_inplace(dst, &tmp, modulus);
    } else {
        let dst = unsafe { slice::from_raw_parts_mut(acc, n) };
        let src = unsafe { slice::from_raw_parts(rhs, n) };
        output_lattice_mod_add_inplace(dst, src, modulus);
    }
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
    let Some(mn) = m.checked_mul(n) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    let Some(packed_len) = nmod.checked_mul(mn) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    if let Err(rc) = bytes_in_isize(mn, core::mem::size_of::<f64>()) {
        return rc;
    }
    if let Err(rc) = bytes_in_isize(nmod, core::mem::size_of::<u16>()) {
        return rc;
    }
    if let Err(rc) = bytes_in_isize(packed_len, 1) {
        return rc;
    }
    if mn > 0 && (out.is_null() || !out.is_aligned()) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if nmod > 0 && (moduli.is_null() || !moduli.is_aligned() || packed.is_null()) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if nmod > 0 {
        let moduli_bytes = nmod * core::mem::size_of::<u16>();
        if (moduli as usize).checked_add(moduli_bytes).is_none() {
            return RGSAFEMATH_ERR_INVALID_ARG;
        }
    }
    if packed_len > 0 && (packed as usize).checked_add(packed_len).is_none() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if mn > 0 {
        let out_bytes = mn * core::mem::size_of::<f64>();
        if (out as usize).checked_add(out_bytes).is_none() {
            return RGSAFEMATH_ERR_INVALID_ARG;
        }
    }
    let moduli_s: &[u16] = if nmod == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(moduli, nmod) }
    };
    let packed_s: &[u8] = if packed_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(packed, packed_len) }
    };
    match output_lattice_finalize_from_residues(moduli_s, packed_s, m, n, lattice_exp) {
        Ok(vals) => unsafe { store_f64(out, &vals) },
        Err(err) => dense_status(err),
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn goal_cert_gp_posterior_impl(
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
    col_major: bool,
) -> i32 {
    if n == 0 || m_rhs < 2 {
        return RGSAFEMATH_ERR_SHAPE;
    }
    let q = m_rhs - 1;
    if !out_unfinished_mask.is_null()
        && (!tau_mu.is_finite() || !tau_var.is_finite() || tau_mu < 0.0 || tau_var < 0.0)
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (Some(nn), Some(nm)) = (n.checked_mul(n), n.checked_mul(m_rhs)) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    let spans = match distinct_f64_spans(
        [
            out_mean_center,
            out_mean_half_width,
            out_var_lo,
            out_var_hi,
            out_var_width,
        ],
        q,
    ) {
        Ok(spans) => spans,
        Err(rc) => return rc,
    };
    if !out_unfinished_mask.is_null() {
        if let Err(rc) = bytes_in_isize(q, 1) {
            return rc;
        }
        let start = out_unfinished_mask as usize;
        let Some(end) = start.checked_add(q) else {
            return RGSAFEMATH_ERR_INVALID_ARG;
        };
        if spans.iter().any(|span| ranges_overlap(*span, (start, end))) {
            return RGSAFEMATH_ERR_INVALID_ARG;
        }
    }
    let k_s = match unsafe { view_f64(k_mat, nn) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let b_s = match unsafe { view_f64(b_mat, nm) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let x_s = match unsafe { view_f64(x_mat, nm) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let noise_s = match unsafe { view_f64(noise_floor, n) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let ks_s = match unsafe { view_f64(k_star_diag, q) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let cert = if col_major {
        goal_cert_gp_posterior_colmajor(k_s, b_s, x_s, noise_s, ks_s, n, m_rhs)
    } else {
        goal_cert_gp_posterior(k_s, b_s, x_s, noise_s, ks_s, n, m_rhs)
    };
    let cert = match cert {
        Ok(cert) => cert,
        Err(err) => return goal_status(err),
    };
    let rc = unsafe { store_f64(out_mean_center, &cert.mean_center) };
    if rc != RGSAFEMATH_OK {
        return rc;
    }
    let rc = unsafe { store_f64(out_mean_half_width, &cert.mean_half_width) };
    if rc != RGSAFEMATH_OK {
        return rc;
    }
    let rc = unsafe { store_f64(out_var_lo, &cert.var_lo) };
    if rc != RGSAFEMATH_OK {
        return rc;
    }
    let rc = unsafe { store_f64(out_var_hi, &cert.var_hi) };
    if rc != RGSAFEMATH_OK {
        return rc;
    }
    let rc = unsafe { store_f64(out_var_width, &cert.var_width) };
    if rc != RGSAFEMATH_OK {
        return rc;
    }
    if !out_unfinished_mask.is_null() {
        let mask = unsafe { slice::from_raw_parts_mut(out_unfinished_mask, q) };
        mask.fill(0);
        for idx in cert.unfinished_queries(tau_mu, tau_var) {
            mask[idx] = 1;
        }
    }
    RGSAFEMATH_OK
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
        goal_cert_gp_posterior_impl(
            k_mat,
            b_mat,
            x_mat,
            noise_floor,
            k_star_diag,
            n,
            m_rhs,
            tau_mu,
            tau_var,
            out_mean_center,
            out_mean_half_width,
            out_var_lo,
            out_var_hi,
            out_var_width,
            out_unfinished_mask,
            false,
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
        goal_cert_gp_posterior_impl(
            k_mat,
            b_mat,
            x_mat,
            noise_floor,
            k_star_diag,
            n,
            m_rhs,
            tau_mu,
            tau_var,
            out_mean_center,
            out_mean_half_width,
            out_var_lo,
            out_var_hi,
            out_var_width,
            out_unfinished_mask,
            true,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn goal_cert_pcg_refine_impl(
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
    col_major: bool,
) -> i32 {
    if out_rounds_used.is_null()
        || out_column_updates.is_null()
        || out_converged.is_null()
        || !out_rounds_used.is_aligned()
        || !out_column_updates.is_aligned()
        || !out_converged.is_aligned()
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if n == 0 || m_rhs < 2 {
        return RGSAFEMATH_ERR_SHAPE;
    }
    let q = m_rhs - 1;
    let spans = match distinct_f64_spans(
        [
            out_mean_center,
            out_mean_half_width,
            out_var_lo,
            out_var_hi,
            out_var_width,
        ],
        q,
    ) {
        Ok(spans) => spans,
        Err(rc) => return rc,
    };
    let Some(rounds_span) = object_span(out_rounds_used) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Some(updates_span) = object_span(out_column_updates) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Some(conv_span) = object_span(out_converged) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    if ranges_overlap(rounds_span, updates_span)
        || ranges_overlap(rounds_span, conv_span)
        || ranges_overlap(updates_span, conv_span)
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if spans.iter().any(|span| {
        ranges_overlap(*span, rounds_span)
            || ranges_overlap(*span, updates_span)
            || ranges_overlap(*span, conv_span)
    }) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (Some(nn), Some(nm)) = (n.checked_mul(n), n.checked_mul(m_rhs)) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    let k_s = match unsafe { view_f64(k_mat, nn) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let l_s = match unsafe { view_f64(l_mat, nn) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let b_s = match unsafe { view_f64(b_mat, nm) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let sigma_s = match unsafe { view_f64(sigma2, n) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let ks_s = match unsafe { view_f64(k_star_star, q) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let refined = if col_major {
        goal_cert_pcg_refine_colmajor(
            k_s, sigma_s, l_s, b_s, ks_s, tau_mu, tau_var, max_rounds, n, m_rhs,
        )
    } else {
        goal_cert_pcg_refine(
            k_s, sigma_s, l_s, b_s, ks_s, tau_mu, tau_var, max_rounds, n, m_rhs,
        )
    };
    let refined = match refined {
        Ok(refined) => refined,
        Err(err) => return goal_status(err),
    };
    let rc = unsafe { store_f64(out_mean_center, &refined.bounds.mean_center) };
    if rc != RGSAFEMATH_OK {
        return rc;
    }
    let rc = unsafe { store_f64(out_mean_half_width, &refined.bounds.mean_half_width) };
    if rc != RGSAFEMATH_OK {
        return rc;
    }
    let rc = unsafe { store_f64(out_var_lo, &refined.bounds.var_lo) };
    if rc != RGSAFEMATH_OK {
        return rc;
    }
    let rc = unsafe { store_f64(out_var_hi, &refined.bounds.var_hi) };
    if rc != RGSAFEMATH_OK {
        return rc;
    }
    let rc = unsafe { store_f64(out_var_width, &refined.bounds.var_width) };
    if rc != RGSAFEMATH_OK {
        return rc;
    }
    unsafe {
        *out_rounds_used = refined.rounds_used;
        *out_column_updates = refined.column_updates;
        *out_converged = i32::from(refined.converged);
    }
    RGSAFEMATH_OK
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
        goal_cert_pcg_refine_impl(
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
            out_mean_center,
            out_mean_half_width,
            out_var_lo,
            out_var_hi,
            out_var_width,
            out_rounds_used,
            out_column_updates,
            out_converged,
            false,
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
        goal_cert_pcg_refine_impl(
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
            out_mean_center,
            out_mean_half_width,
            out_var_lo,
            out_var_hi,
            out_var_width,
            out_rounds_used,
            out_column_updates,
            out_converged,
            true,
        )
    }
}

#[allow(clippy::cognitive_complexity)]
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
    if indptr.is_null()
        || x.is_null()
        || b.is_null()
        || out_r.is_null()
        || (nnz > 0 && (indices.is_null() || data.is_null()))
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let elem = core::mem::size_of::<f64>();
    let ip_len = match m.checked_add(1) {
        Some(n) => n,
        None => return RGSAFEMATH_ERR_SHAPE,
    };
    let x_len = match prod_len(n_cols, rhs_cols, elem) {
        Ok(n) => n,
        Err(rc) => return rc,
    };
    let row_len = match prod_len(m, rhs_cols, elem) {
        Ok(n) => n,
        Err(rc) => return rc,
    };
    if let Err(rc) = bytes_in_isize(nnz, elem) {
        return rc;
    }
    if let Err(rc) = bytes_in_isize(nnz, core::mem::size_of::<usize>()) {
        return rc;
    }
    let ip_span = match elem_span(indptr, ip_len) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let idx_span = match elem_span(indices, nnz) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let data_span = match f64_span(data, nnz) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let x_span = match f64_span(x, x_len) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let b_span = match f64_span(b, row_len) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let r_span = match f64_span_mut(out_r, row_len) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let abs_span = if out_abs.is_null() {
        None
    } else {
        match f64_span_mut(out_abs, row_len) {
            Ok(span) => Some(span),
            Err(rc) => return rc,
        }
    };
    let inputs = [ip_span, idx_span, data_span, x_span, b_span];
    if inputs.iter().any(|span| ranges_overlap(*span, r_span))
        || abs_span.is_some_and(|span| ranges_overlap(span, r_span))
        || abs_span.is_some_and(|span| inputs.iter().any(|src| ranges_overlap(*src, span)))
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let indptr_s = unsafe { slice::from_raw_parts(indptr, ip_len) };
    let indices_s = if nnz == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(indices, nnz) }
    };
    let data_s = if nnz == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(data, nnz) }
    };
    if !csr_rows_ok(indptr_s, indices_s, n_cols, nnz) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let x_s = if x_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(x, x_len) }
    };
    let b_s = unsafe { slice::from_raw_parts(b, row_len) };
    let out_r_s = unsafe { slice::from_raw_parts_mut(out_r, row_len) };
    let out_abs_opt = if out_abs.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts_mut(out_abs, row_len) })
    };
    csr_dot2_residual(
        indptr_s,
        indices_s,
        data_s,
        x_s,
        b_s,
        m,
        rhs_cols,
        out_r_s,
        out_abs_opt,
    );
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ozaki2_dot(
    x: *const f64,
    y: *const f64,
    n: usize,
    out_val: *mut f64,
    out_bound: *mut f64,
) -> i32 {
    if out_val.is_null() || !out_val.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if !out_bound.is_null() && !out_bound.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if !out_bound.is_null() && core::ptr::eq(out_val, out_bound) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let xs = match unsafe { view_f64(x, n) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let ys = match unsafe { view_f64(y, n) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let mode = if out_bound.is_null() {
        OzakiMode::Accurate
    } else {
        OzakiMode::Certified
    };
    let (v, b, _) = ozaki2_dot(xs, ys, mode);
    unsafe {
        *out_val = v;
        if let Some(bv) = b {
            *out_bound = bv;
        }
    }
    RGSAFEMATH_OK
}

#[allow(clippy::too_many_arguments)]
unsafe fn ozaki2_gemm_impl(
    a: *const f64,
    b: *const f64,
    m: usize,
    k: usize,
    n: usize,
    out_val: *mut f64,
    out_bound: *mut f64,
    col_major: bool,
) -> i32 {
    if m == 0 || n == 0 {
        return RGSAFEMATH_OK;
    }
    let elem = core::mem::size_of::<f64>();
    let mn = match prod_len(m, n, elem) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let ak = if k == 0 {
        0
    } else {
        match prod_len(m, k, elem) {
            Ok(v) => v,
            Err(rc) => return rc,
        }
    };
    let bk = if k == 0 {
        0
    } else {
        match prod_len(k, n, elem) {
            Ok(v) => v,
            Err(rc) => return rc,
        }
    };
    let (a_s, b_s, out_val_s) = match unsafe { load_mm_f64(a, b, out_val, m, k, n) } {
        Ok(bufs) => bufs,
        Err(rc) => return rc,
    };
    if out_bound.is_null() {
        if col_major {
            let _ =
                ozaki2_gemm_into_colmajor(a_s, b_s, m, k, n, OzakiMode::Accurate, out_val_s, None);
        } else {
            let _ = ozaki2_gemm_into(a_s, b_s, m, k, n, OzakiMode::Accurate, out_val_s, None);
        }
        return RGSAFEMATH_OK;
    }
    let bound_span = match f64_span_mut(out_bound, mn) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let val_span = match f64_span(out_val, mn) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let a_span = match f64_span(a, ak) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let b_span = match f64_span(b, bk) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    if ranges_overlap(bound_span, val_span)
        || ranges_overlap(bound_span, a_span)
        || ranges_overlap(bound_span, b_span)
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let bound_s = unsafe { slice::from_raw_parts_mut(out_bound, mn) };
    if col_major {
        let _ = ozaki2_gemm_into_colmajor(
            a_s,
            b_s,
            m,
            k,
            n,
            OzakiMode::Certified,
            out_val_s,
            Some(bound_s),
        );
    } else {
        let _ = ozaki2_gemm_into(
            a_s,
            b_s,
            m,
            k,
            n,
            OzakiMode::Certified,
            out_val_s,
            Some(bound_s),
        );
    }
    RGSAFEMATH_OK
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
    unsafe { ozaki2_gemm_impl(a, b, m, k, n, out_val, out_bound, false) }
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
    unsafe { ozaki2_gemm_impl(a, b, m, k, n, out_val, out_bound, true) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gram_upper_u64(
    rows: *const u16,
    n_rows: usize,
    cols: usize,
    out_gram: *mut u64,
    out_mean: *mut u64,
) -> i32 {
    if cols == 0 {
        return RGSAFEMATH_OK;
    }
    let rows_n = if n_rows == 0 {
        0
    } else {
        match prod_len(n_rows, cols, core::mem::size_of::<u16>()) {
            Ok(n) => n,
            Err(rc) => return rc,
        }
    };
    let gram_n = match prod_len(cols, cols, core::mem::size_of::<u64>()) {
        Ok(n) => n,
        Err(rc) => return rc,
    };
    if let Err(rc) = bytes_in_isize(cols, core::mem::size_of::<u64>()) {
        return rc;
    }
    if let Err(rc) = elem_span(rows, rows_n) {
        return rc;
    }
    let gram_span = match elem_span(out_gram.cast_const(), gram_n) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let mean_span = match elem_span(out_mean.cast_const(), cols) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    if ranges_overlap(gram_span, mean_span) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let r_s = if rows_n == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(rows, rows_n) }
    };
    let (g, mean) = gram_upper_u64(r_s, cols);
    if g.len() != gram_n || mean.len() != cols {
        return RGSAFEMATH_ERR_SHAPE;
    }
    unsafe {
        slice::from_raw_parts_mut(out_gram, gram_n).copy_from_slice(&g);
        slice::from_raw_parts_mut(out_mean, cols).copy_from_slice(&mean);
    }
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gram_upper_f64_simd(
    rows: *const u16,
    n_rows: usize,
    cols: usize,
    out_gram: *mut f64,
    out_mean: *mut f64,
) -> i32 {
    if cols == 0 {
        return RGSAFEMATH_OK;
    }
    let rows_n = if n_rows == 0 {
        0
    } else {
        match prod_len(n_rows, cols, core::mem::size_of::<u16>()) {
            Ok(n) => n,
            Err(rc) => return rc,
        }
    };
    let gram_n = match prod_len(cols, cols, core::mem::size_of::<f64>()) {
        Ok(n) => n,
        Err(rc) => return rc,
    };
    if let Err(rc) = bytes_in_isize(cols, core::mem::size_of::<f64>()) {
        return rc;
    }
    if let Err(rc) = elem_span(rows, rows_n) {
        return rc;
    }
    let gram_span = match elem_span(out_gram.cast_const(), gram_n) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let mean_span = match elem_span(out_mean.cast_const(), cols) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    if ranges_overlap(gram_span, mean_span) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let r_s = if rows_n == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(rows, rows_n) }
    };
    let (g, mean) = gram_upper_f64_simd(r_s, cols);
    if g.len() != gram_n || mean.len() != cols {
        return RGSAFEMATH_ERR_SHAPE;
    }
    unsafe {
        slice::from_raw_parts_mut(out_gram, gram_n).copy_from_slice(&g);
        slice::from_raw_parts_mut(out_mean, cols).copy_from_slice(&mean);
    }
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gram_upper_ozaki_ii(
    rows: *const u16,
    n_rows: usize,
    cols: usize,
    out_gram: *mut u64,
    out_mean: *mut u64,
) -> i32 {
    if cols == 0 {
        return RGSAFEMATH_OK;
    }
    let rows_n = if n_rows == 0 {
        0
    } else {
        match prod_len(n_rows, cols, core::mem::size_of::<u16>()) {
            Ok(n) => n,
            Err(rc) => return rc,
        }
    };
    let gram_n = match prod_len(cols, cols, core::mem::size_of::<u64>()) {
        Ok(n) => n,
        Err(rc) => return rc,
    };
    if let Err(rc) = bytes_in_isize(cols, core::mem::size_of::<u64>()) {
        return rc;
    }
    if let Err(rc) = elem_span(rows, rows_n) {
        return rc;
    }
    let gram_span = match elem_span(out_gram.cast_const(), gram_n) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let mean_span = match elem_span(out_mean.cast_const(), cols) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    if ranges_overlap(gram_span, mean_span) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let r_s = if rows_n == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(rows, rows_n) }
    };
    match gram_upper_ozaki_ii(r_s, cols) {
        Ok((g, mean)) => {
            if g.len() != gram_n || mean.len() != cols {
                return RGSAFEMATH_ERR_SHAPE;
            }
            unsafe {
                slice::from_raw_parts_mut(out_gram, gram_n).copy_from_slice(&g);
                slice::from_raw_parts_mut(out_mean, cols).copy_from_slice(&mean);
            }
            RGSAFEMATH_OK
        }
        Err(rgsafemath_core::OzakiError::Shape) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::OzakiError::Range) => RGSAFEMATH_ERR_RANGE,
    }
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
pub extern "C" fn rgsafemath_half_minus_atan_over_pi(t: f64) -> f64 {
    half_minus_atan_over_pi(t)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_one_minus_sum(probs: *const f64, n: usize) -> f64 {
    if n == 0 || probs.is_null() {
        return 1.0;
    }
    let Ok(slice) = (unsafe { view_f64(probs, n) }) else {
        return f64::NAN;
    };
    one_minus_sum(slice)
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
    if n == 0 || xs.is_null() {
        return f64::NEG_INFINITY;
    }
    let Ok(slice) = (unsafe { view_f64(xs, n) }) else {
        return f64::NAN;
    };
    log_sum_exp_certified(slice)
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
    if acc.is_null() || !acc.is_aligned() || n == 0 || xs.is_null() {
        return;
    }
    let Some(acc_span) = object_span(acc.cast_const()) else {
        return;
    };
    let Ok(xs_span) = f64_span(xs, n) else {
        return;
    };
    if ranges_overlap(acc_span, xs_span) {
        let tmp = unsafe { slice::from_raw_parts(xs, n) }.to_vec();
        unsafe { (*acc).add_slice(&tmp) };
        return;
    }
    let Ok(s) = (unsafe { view_f64(xs, n) }) else {
        return;
    };
    unsafe { (*acc).add_slice(s) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_acc_add_prod(acc: *mut ReproAcc, a: f64, b: f64) {
    if acc.is_null() || !acc.is_aligned() {
        return;
    }
    unsafe { (*acc).add_prod(a, b) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_acc_merge(dst: *mut ReproAcc, other: *const ReproAcc) {
    if dst.is_null() || other.is_null() || !dst.is_aligned() || !other.is_aligned() {
        return;
    }
    if core::ptr::eq(dst.cast_const(), other) {
        let tmp = unsafe { other.read() };
        unsafe { (*dst).merge(&tmp) };
        return;
    }
    let (Some(dst_span), Some(other_span)) = (object_span(dst.cast_const()), object_span(other))
    else {
        return;
    };
    if ranges_overlap(dst_span, other_span) {
        return;
    }
    unsafe { (*dst).merge(&*other) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_acc_finalize(acc: *const ReproAcc) -> f64 {
    if acc.is_null() || !acc.is_aligned() {
        return 0.0;
    }
    unsafe { (*acc).finalize() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_sum(xs: *const f64, n: usize) -> f64 {
    if n == 0 || xs.is_null() {
        return 0.0;
    }
    let Ok(slice) = (unsafe { view_f64(xs, n) }) else {
        return f64::NAN;
    };
    repro_sum(slice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_dot(x: *const f64, y: *const f64, n: usize) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return 0.0;
    }
    let Ok(xs) = (unsafe { view_f64(x, n) }) else {
        return f64::NAN;
    };
    let Ok(ys) = (unsafe { view_f64(y, n) }) else {
        return f64::NAN;
    };
    repro_dot(xs, ys)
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
    if n == 0 || bits.is_null() {
        return 0.0;
    }
    let Ok(slice) = (unsafe { view_u16(bits, n) }) else {
        return f64::NAN;
    };
    sum_f16_certified(slice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum_bf16(bits: *const u16, n: usize) -> f64 {
    if n == 0 || bits.is_null() {
        return 0.0;
    }
    let Ok(slice) = (unsafe { view_u16(bits, n) }) else {
        return f64::NAN;
    };
    sum_bf16_certified(slice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_sum_f16(bits: *const u16, n: usize) -> f64 {
    if n == 0 || bits.is_null() {
        return 0.0;
    }
    let Ok(slice) = (unsafe { view_u16(bits, n) }) else {
        return f64::NAN;
    };
    repro_sum_f16(slice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_sum_bf16(bits: *const u16, n: usize) -> f64 {
    if n == 0 || bits.is_null() {
        return 0.0;
    }
    let Ok(slice) = (unsafe { view_u16(bits, n) }) else {
        return f64::NAN;
    };
    repro_sum_bf16(slice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_f16(a: *const u16, b: *const u16, n: usize) -> f64 {
    if n == 0 || a.is_null() || b.is_null() {
        return 0.0;
    }
    let Ok(av) = (unsafe { view_u16(a, n) }) else {
        return f64::NAN;
    };
    let Ok(bv) = (unsafe { view_u16(b, n) }) else {
        return f64::NAN;
    };
    dot_f16_certified(av, bv)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_bf16(a: *const u16, b: *const u16, n: usize) -> f64 {
    if n == 0 || a.is_null() || b.is_null() {
        return 0.0;
    }
    let Ok(av) = (unsafe { view_u16(a, n) }) else {
        return f64::NAN;
    };
    let Ok(bv) = (unsafe { view_u16(b, n) }) else {
        return f64::NAN;
    };
    dot_bf16_certified(av, bv)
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
    if m == 0 || n == 0 {
        return RGSAFEMATH_OK;
    }
    let (a_s, b_s, out_s) = match unsafe { load_mm_u16(a, b, out, m, k, n) } {
        Ok(bufs) => bufs,
        Err(rc) => return rc,
    };
    gemm_f16_certified(a_s, b_s, m, k, n, out_s);
    RGSAFEMATH_OK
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
    if m == 0 || n == 0 {
        return RGSAFEMATH_OK;
    }
    let (a_s, b_s, out_s) = match unsafe { load_mm_u16(a, b, out, m, k, n) } {
        Ok(bufs) => bufs,
        Err(rc) => return rc,
    };
    gemm_bf16_certified(a_s, b_s, m, k, n, out_s);
    RGSAFEMATH_OK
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

fn dl_base(data: *mut core::ffi::c_void, byte_offset: u64, align: usize) -> Result<*const u8, i32> {
    if byte_offset > isize::MAX as u64 {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    if data.is_null() {
        if byte_offset == 0 {
            return Ok(core::ptr::null());
        }
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    let addr = (data as usize)
        .checked_add(byte_offset as usize)
        .ok_or(RGSAFEMATH_ERR_INVALID_ARG)?;
    let ptr = addr as *const u8;
    if align == 0 || (ptr as usize) & (align - 1) != 0 {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    Ok(ptr)
}

unsafe fn dl_i64_slice<'a>(ptr: *const i64, len: usize) -> Result<&'a [i64], i32> {
    if len == 0 {
        return Ok(&[]);
    }
    bytes_in_isize(len, core::mem::size_of::<i64>())?;
    if ptr.is_null() || !ptr.is_aligned() {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    let bytes = len * core::mem::size_of::<i64>();
    if (ptr as usize).checked_add(bytes).is_none() {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

unsafe fn dl_values<'a, T>(
    data: *mut core::ffi::c_void,
    byte_offset: u64,
    numel: usize,
) -> Result<&'a [T], i32> {
    if numel == 0 {
        return Ok(&[]);
    }
    let elem = core::mem::size_of::<T>();
    bytes_in_isize(numel, elem)?;
    let base = dl_base(data, byte_offset, core::mem::align_of::<T>())?;
    if base.is_null() {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    let bytes = numel * elem;
    if (base as usize).checked_add(bytes).is_none() {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    Ok(unsafe { slice::from_raw_parts(base as *const T, numel) })
}

unsafe fn dl_reduce_sum(t: &DLTensor, numel: usize, repro: bool) -> Result<f64, i32> {
    match (t.dtype.code, t.dtype.bits) {
        (K_DL_FLOAT, 64) => {
            let s = unsafe { dl_values::<f64>(t.data, t.byte_offset, numel) }?;
            Ok(if repro { repro_sum(s) } else { sum2(s) })
        }
        (K_DL_FLOAT, 32) => {
            let s = unsafe { dl_values::<f32>(t.data, t.byte_offset, numel) }?;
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
            let s = unsafe { dl_values::<u16>(t.data, t.byte_offset, numel) }?;
            Ok(if repro {
                repro_sum_f16(s)
            } else {
                sum_f16_certified(s)
            })
        }
        (K_DL_BFLOAT, 16) => {
            let s = unsafe { dl_values::<u16>(t.data, t.byte_offset, numel) }?;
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
            let xs = unsafe { dl_values::<f64>(tx.data, tx.byte_offset, n) }?;
            let ys = unsafe { dl_values::<f64>(ty.data, ty.byte_offset, n) }?;
            Ok(if repro {
                repro_dot(xs, ys)
            } else {
                dot2(xs, ys)
            })
        }
        (K_DL_FLOAT, 32) => {
            let xs = unsafe { dl_values::<f32>(tx.data, tx.byte_offset, n) }?;
            let ys = unsafe { dl_values::<f32>(ty.data, ty.byte_offset, n) }?;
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
            let xs = unsafe { dl_values::<u16>(tx.data, tx.byte_offset, n) }?;
            let ys = unsafe { dl_values::<u16>(ty.data, ty.byte_offset, n) }?;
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
            let xs = unsafe { dl_values::<u16>(tx.data, tx.byte_offset, n) }?;
            let ys = unsafe { dl_values::<u16>(ty.data, ty.byte_offset, n) }?;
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
    if ndim == 0 {
        return Ok(1);
    }
    let shape = unsafe { dl_i64_slice(t.shape, ndim) }?;
    let mut numel: usize = 1;
    for &d in shape {
        if d < 0 {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        let dim = usize::try_from(d).map_err(|_| RGSAFEMATH_ERR_SHAPE)?;
        numel = numel.checked_mul(dim).ok_or(RGSAFEMATH_ERR_SHAPE)?;
    }
    if !t.strides.is_null() && numel > 0 {
        let strides = unsafe { dl_i64_slice(t.strides, ndim) }?;
        let mut expected: i64 = 1;
        for i in (0..ndim).rev() {
            if shape[i] > 1 && strides[i] != expected {
                return Err(RGSAFEMATH_ERR_SHAPE);
            }
            expected = expected.checked_mul(shape[i]).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        }
    }
    Ok(numel)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dlpack_sum2(tensor: *const DLTensor, out: *mut f64) -> i32 {
    if tensor.is_null() || !tensor.is_aligned() || out.is_null() || !out.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let t = unsafe { &*tensor };
    let numel = match unsafe { dlpack_contiguous_numel(t) } {
        Ok(n) => n,
        Err(rc) => return rc,
    };
    if numel == 0 {
        unsafe { *out = 0.0 };
        return RGSAFEMATH_OK;
    }
    let val = match unsafe { dl_reduce_sum(t, numel, false) } {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    unsafe { *out = val };
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dlpack_repro_sum(
    tensor: *const DLTensor,
    out: *mut f64,
) -> i32 {
    if tensor.is_null() || !tensor.is_aligned() || out.is_null() || !out.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let t = unsafe { &*tensor };
    let numel = match unsafe { dlpack_contiguous_numel(t) } {
        Ok(n) => n,
        Err(rc) => return rc,
    };
    if numel == 0 {
        unsafe { *out = 0.0 };
        return RGSAFEMATH_OK;
    }
    let val = match unsafe { dl_reduce_sum(t, numel, true) } {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    unsafe { *out = val };
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dlpack_dot2(
    x: *const DLTensor,
    y: *const DLTensor,
    out: *mut f64,
) -> i32 {
    if x.is_null()
        || !x.is_aligned()
        || y.is_null()
        || !y.is_aligned()
        || out.is_null()
        || !out.is_aligned()
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let tx = unsafe { &*x };
    let ty = unsafe { &*y };
    let nx = match unsafe { dlpack_contiguous_numel(tx) } {
        Ok(n) => n,
        Err(rc) => return rc,
    };
    let ny = match unsafe { dlpack_contiguous_numel(ty) } {
        Ok(n) => n,
        Err(rc) => return rc,
    };
    if nx != ny || tx.dtype.code != ty.dtype.code || tx.dtype.bits != ty.dtype.bits {
        return RGSAFEMATH_ERR_SHAPE;
    }
    if nx == 0 {
        unsafe { *out = 0.0 };
        return RGSAFEMATH_OK;
    }
    let val = match unsafe { dl_reduce_dot(tx, ty, nx, false) } {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    unsafe { *out = val };
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dlpack_repro_dot(
    x: *const DLTensor,
    y: *const DLTensor,
    out: *mut f64,
) -> i32 {
    if x.is_null()
        || !x.is_aligned()
        || y.is_null()
        || !y.is_aligned()
        || out.is_null()
        || !out.is_aligned()
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let tx = unsafe { &*x };
    let ty = unsafe { &*y };
    let nx = match unsafe { dlpack_contiguous_numel(tx) } {
        Ok(n) => n,
        Err(rc) => return rc,
    };
    let ny = match unsafe { dlpack_contiguous_numel(ty) } {
        Ok(n) => n,
        Err(rc) => return rc,
    };
    if nx != ny || tx.dtype.code != ty.dtype.code || tx.dtype.bits != ty.dtype.bits {
        return RGSAFEMATH_ERR_SHAPE;
    }
    if nx == 0 {
        unsafe { *out = 0.0 };
        return RGSAFEMATH_OK;
    }
    let val = match unsafe { dl_reduce_dot(tx, ty, nx, true) } {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    unsafe { *out = val };
    RGSAFEMATH_OK
}

fn spans_overlap(a: Option<(usize, usize)>, b: Option<(usize, usize)>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => ranges_overlap(a, b),
        _ => false,
    }
}

fn matrix_span(ptr: *const f64, len: usize) -> Result<Option<(usize, usize)>, i32> {
    if len == 0 {
        return Ok(None);
    }
    Ok(Some(f64_span(ptr, len)?))
}

fn matrix_span_mut(ptr: *mut f64, len: usize) -> Result<Option<(usize, usize)>, i32> {
    if len == 0 {
        return Ok(None);
    }
    Ok(Some(f64_span_mut(ptr, len)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dlpack_ozaki2_gemm(
    a: *const DLTensor,
    b: *const DLTensor,
    out_val: *mut f64,
    out_bound: *mut f64,
) -> i32 {
    if a.is_null()
        || !a.is_aligned()
        || b.is_null()
        || !b.is_aligned()
        || out_val.is_null()
        || !out_val.is_aligned()
        || !out_bound.is_aligned()
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if !out_bound.is_null() && core::ptr::eq(out_val, out_bound) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let ta = unsafe { &*a };
    let tb = unsafe { &*b };
    if ta.ndim != 2
        || tb.ndim != 2
        || ta.dtype.code != K_DL_FLOAT
        || ta.dtype.bits != 64
        || tb.dtype.code != K_DL_FLOAT
        || tb.dtype.bits != 64
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if let Err(rc) = unsafe { dlpack_contiguous_numel(ta) } {
        return rc;
    }
    if let Err(rc) = unsafe { dlpack_contiguous_numel(tb) } {
        return rc;
    }
    let sa = unsafe { slice::from_raw_parts(ta.shape, 2) };
    let sb = unsafe { slice::from_raw_parts(tb.shape, 2) };
    let (m, k) = (sa[0] as usize, sa[1] as usize);
    let (kb, n) = (sb[0] as usize, sb[1] as usize);
    if k != kb {
        return RGSAFEMATH_ERR_SHAPE;
    }
    let (Some(mk), Some(kn), Some(mn)) = (m.checked_mul(k), k.checked_mul(n), m.checked_mul(n))
    else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    if let Err(rc) = bytes_in_isize(mk, core::mem::size_of::<f64>()) {
        return rc;
    }
    if let Err(rc) = bytes_in_isize(kn, core::mem::size_of::<f64>()) {
        return rc;
    }
    if let Err(rc) = bytes_in_isize(mn, core::mem::size_of::<f64>()) {
        return rc;
    }
    let ba = match dl_base(ta.data, ta.byte_offset, core::mem::align_of::<f64>()) {
        Ok(p) => p as *const f64,
        Err(rc) => return rc,
    };
    let bb = match dl_base(tb.data, tb.byte_offset, core::mem::align_of::<f64>()) {
        Ok(p) => p as *const f64,
        Err(rc) => return rc,
    };
    let a_span = match matrix_span(ba, mk) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let b_span = match matrix_span(bb, kn) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let val_span = match matrix_span_mut(out_val, mn) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let bound_span = if out_bound.is_null() {
        None
    } else {
        match matrix_span_mut(out_bound, mn) {
            Ok(span) => span,
            Err(rc) => return rc,
        }
    };
    if spans_overlap(val_span, a_span)
        || spans_overlap(val_span, b_span)
        || spans_overlap(val_span, bound_span)
        || spans_overlap(bound_span, a_span)
        || spans_overlap(bound_span, b_span)
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    unsafe { rgsafemath_ozaki2_gemm(ba, bb, m, k, n, out_val, out_bound) }
}

// ============================================================================
// Batched SIMD slice entry points (v0.4.0, AVX-512F / AVX2+FMA runtime dispatch)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exp_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    // The same buffer is read a vector at a time and then stored. A partial
    // overlap still goes through the temporary in `map_f64_slice`.
    if n > 0 && xs == out.cast_const() {
        let buf = match unsafe { view_f64_mut(out, n) } {
            Ok(buf) => buf,
            Err(rc) => return rc,
        };
        rgsafemath_core::exp_certified_slice_inplace(buf);
        return RGSAFEMATH_OK;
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
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::expm1_certified_slice_parallel) }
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
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::ln1p_certified_slice_parallel) }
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
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::atan_certified_slice_parallel) }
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
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::asin_certified_slice_parallel) }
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
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::acos_certified_slice_parallel) }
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
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::erf_certified_slice_parallel) }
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
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::erfc_certified_slice_parallel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_atan2_slice(
    ys: *const f64,
    xs: *const f64,
    out: *mut f64,
    n: usize,
) -> i32 {
    unsafe { atan2_slice(ys, xs, out, n, rgsafemath_core::atan2_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_atan2_slice_parallel(
    ys: *const f64,
    xs: *const f64,
    out: *mut f64,
    n: usize,
) -> i32 {
    unsafe {
        atan2_slice(
            ys,
            xs,
            out,
            n,
            rgsafemath_core::atan2_certified_slice_parallel,
        )
    }
}

unsafe fn atan2_slice(
    ys: *const f64,
    xs: *const f64,
    out: *mut f64,
    n: usize,
    kernel: fn(&[f64], &[f64], &mut [f64]),
) -> i32 {
    if n == 0 {
        return RGSAFEMATH_OK;
    }
    let (y_span, x_span, out_span) = match (f64_span(ys, n), f64_span(xs, n), f64_span_mut(out, n))
    {
        (Ok(y), Ok(x), Ok(o)) => (y, x, o),
        (Err(rc), _, _) | (_, Err(rc), _) | (_, _, Err(rc)) => return rc,
    };
    let (ys, xs) = unsafe { (slice::from_raw_parts(ys, n), slice::from_raw_parts(xs, n)) };
    if ranges_overlap(y_span, out_span) || ranges_overlap(x_span, out_span) {
        let mut tmp = vec![0.0; n];
        kernel(ys, xs, &mut tmp);
        unsafe { core::ptr::copy_nonoverlapping(tmp.as_ptr(), out, n) };
    } else {
        kernel(ys, xs, unsafe { slice::from_raw_parts_mut(out, n) });
    }
    RGSAFEMATH_OK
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
    if n == 0 {
        return RGSAFEMATH_OK;
    }
    let (x_span, y_span, out_span) = match (f64_span(xs, n), f64_span(ys, n), f64_span_mut(out, n))
    {
        (Ok(x), Ok(y), Ok(o)) => (x, y, o),
        (Err(rc), _, _) | (_, Err(rc), _) | (_, _, Err(rc)) => return rc,
    };
    let (xs, ys) = unsafe { (slice::from_raw_parts(xs, n), slice::from_raw_parts(ys, n)) };
    if ranges_overlap(x_span, out_span) || ranges_overlap(y_span, out_span) {
        let mut tmp = vec![0.0; n];
        rgsafemath_core::erfcx_deriv_slice(xs, ys, &mut tmp);
        unsafe { core::ptr::copy_nonoverlapping(tmp.as_ptr(), out, n) };
    } else {
        rgsafemath_core::erfcx_deriv_slice(xs, ys, unsafe { slice::from_raw_parts_mut(out, n) });
    }
    RGSAFEMATH_OK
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
    if n == 0 {
        return;
    }
    let (Ok(x_span), Ok(first_span), Ok(second_span)) = (
        f64_span(xs, n),
        f64_span_mut(first_out, n),
        f64_span_mut(second_out, n),
    ) else {
        return;
    };
    if ranges_overlap(first_span, second_span) {
        return;
    }
    let src = unsafe { slice::from_raw_parts(xs, n) };
    if ranges_overlap(x_span, first_span) || ranges_overlap(x_span, second_span) {
        let (mut first, mut second) = (vec![0.0; n], vec![0.0; n]);
        kernel(src, &mut first, &mut second);
        unsafe {
            core::ptr::copy_nonoverlapping(first.as_ptr(), first_out, n);
            core::ptr::copy_nonoverlapping(second.as_ptr(), second_out, n);
        }
    } else {
        kernel(
            src,
            unsafe { slice::from_raw_parts_mut(first_out, n) },
            unsafe { slice::from_raw_parts_mut(second_out, n) },
        );
    }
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
    if n == 0 {
        return 0.0;
    }
    let Ok(slice) = (unsafe { view_f64(x, n) }) else {
        return f64::NAN;
    };
    rgsafemath_core::blue_norm2(slice)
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
        fused_out(
            x,
            y,
            n,
            norm_x,
            norm_y,
            dot,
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
    unsafe {
        fused_out(
            x,
            y,
            n,
            norm_x,
            norm_y,
            dot,
            rgsafemath_core::fused_norm_dot_parallel,
        )
    }
}

type FusedKernel = fn(&[f64], &[f64]) -> (f64, f64, f64);

unsafe fn fused_out(
    x: *const f64,
    y: *const f64,
    n: usize,
    norm_x: *mut f64,
    norm_y: *mut f64,
    dot: *mut f64,
    kernel: FusedKernel,
) -> i32 {
    if norm_x.is_null() || norm_y.is_null() || dot.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if n == 0 {
        unsafe {
            *norm_x = 0.0;
            *norm_y = 0.0;
            *dot = 0.0;
        }
        return RGSAFEMATH_OK;
    }
    let xs = match unsafe { view_f64(x, n) } {
        Ok(slice) => slice,
        Err(rc) => return rc,
    };
    let ys = match unsafe { view_f64(y, n) } {
        Ok(slice) => slice,
        Err(rc) => return rc,
    };
    let (a, b, d) = kernel(xs, ys);
    unsafe {
        *norm_x = a;
        *norm_y = b;
        *dot = d;
    }
    RGSAFEMATH_OK
}

/// Returns 1 when the pages were placed, and 0 otherwise. Values are unchanged.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_place_local(buf: *mut f64, n: usize) -> i32 {
    if n == 0 {
        return 0;
    }
    let slice = match unsafe { view_f64_mut(buf, n) } {
        Ok(slice) => slice,
        Err(_) => return 0,
    };
    i32::from(rgsafemath_core::place_local(slice))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_norm2_plain(x: *const f64, n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let Ok(slice) = (unsafe { view_f64(x, n) }) else {
        return f64::NAN;
    };
    rgsafemath_core::norm2_plain(slice)
}

/// Batched Euclidean 2-norms for each row of a contiguous row-major `rows x cols` matrix.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_blue_norm2_rows(
    data: *const f64,
    rows: usize,
    cols: usize,
    out: *mut f64,
) -> i32 {
    if rows == 0 {
        return RGSAFEMATH_OK;
    }
    let out_span = match f64_span_mut(out, rows) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    if cols == 0 {
        unsafe { slice::from_raw_parts_mut(out, rows) }.fill(0.0);
        return RGSAFEMATH_OK;
    }
    let total = match prod_len(rows, cols, core::mem::size_of::<f64>()) {
        Ok(n) => n,
        Err(rc) => return rc,
    };
    let data_span = match f64_span(data, total) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    if ranges_overlap(data_span, out_span) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let data_s = unsafe { slice::from_raw_parts(data, total) };
    let out_s = unsafe { slice::from_raw_parts_mut(out, rows) };
    blue_norm2_rows(data_s, rows, cols, out_s);
    RGSAFEMATH_OK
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
    if rows == 0 {
        return RGSAFEMATH_OK;
    }
    let out_span = match f64_span_mut(out, rows) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    if cols == 0 {
        unsafe { slice::from_raw_parts_mut(out, rows) }.fill(0.0);
        return RGSAFEMATH_OK;
    }
    let total = match prod_len(rows, cols, core::mem::size_of::<f64>()) {
        Ok(n) => n,
        Err(rc) => return rc,
    };
    let x_span = match f64_span(x, total) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let y_span = match f64_span(y, total) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    if ranges_overlap(x_span, out_span) || ranges_overlap(y_span, out_span) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let xs = unsafe { slice::from_raw_parts(x, total) };
    let ys = unsafe { slice::from_raw_parts(y, total) };
    let out_s = unsafe { slice::from_raw_parts_mut(out, rows) };
    dot2_rows(xs, ys, rows, cols, out_s);
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_angle_rad(x: *const f64, y: *const f64, n: usize) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return f64::NAN;
    }
    let Ok(xs) = (unsafe { view_f64(x, n) }) else {
        return f64::NAN;
    };
    let Ok(ys) = (unsafe { view_f64(y, n) }) else {
        return f64::NAN;
    };
    rgsafemath_core::angle_rad(xs, ys)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_angle_rad_plain(x: *const f64, y: *const f64, n: usize) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return f64::NAN;
    }
    let Ok(xs) = (unsafe { view_f64(x, n) }) else {
        return f64::NAN;
    };
    let Ok(ys) = (unsafe { view_f64(y, n) }) else {
        return f64::NAN;
    };
    rgsafemath_core::angle_rad_plain(xs, ys)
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
    if angle_out.is_null() || norm_x.is_null() || norm_y.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if n == 0 {
        unsafe {
            *angle_out = f64::NAN;
            *norm_x = 0.0;
            *norm_y = 0.0;
        }
        return RGSAFEMATH_OK;
    }
    if x.is_null() || y.is_null() {
        unsafe {
            *angle_out = f64::NAN;
            *norm_x = f64::NAN;
            *norm_y = f64::NAN;
        }
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let Ok(xs) = (unsafe { view_f64(x, n) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Ok(ys) = (unsafe { view_f64(y, n) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let (angle, nx, ny) = rgsafemath_core::angle_rad_with_norms(xs, ys);
    unsafe {
        *angle_out = angle;
        *norm_x = nx;
        *norm_y = ny;
    }
    RGSAFEMATH_OK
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
    if angle_out.is_null() || norm_x.is_null() || norm_y.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if n == 0 {
        unsafe {
            *angle_out = f64::NAN;
            *norm_x = 0.0;
            *norm_y = 0.0;
        }
        return RGSAFEMATH_OK;
    }
    if x.is_null() || y.is_null() {
        unsafe {
            *angle_out = f64::NAN;
            *norm_x = f64::NAN;
            *norm_y = f64::NAN;
        }
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let Ok(xs) = (unsafe { view_f64(x, n) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Ok(ys) = (unsafe { view_f64(y, n) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let (angle, nx, ny) = rgsafemath_core::acute_angle_rad_with_norms(xs, ys);
    unsafe {
        *angle_out = angle;
        *norm_x = nx;
        *norm_y = ny;
    }
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_acute_angle_rad(x: *const f64, y: *const f64, n: usize) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return f64::NAN;
    }
    let Ok(xs) = (unsafe { view_f64(x, n) }) else {
        return f64::NAN;
    };
    let Ok(ys) = (unsafe { view_f64(y, n) }) else {
        return f64::NAN;
    };
    rgsafemath_core::acute_angle_rad(xs, ys)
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
    if m == 0 || pa == 0 || pb == 0 || q_a.is_null() || q_b.is_null() || out_angles.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let a_n = match prod_len(m, pa, core::mem::size_of::<f64>()) {
        Ok(n) => n,
        Err(rc) => return rc,
    };
    let b_n = match prod_len(m, pb, core::mem::size_of::<f64>()) {
        Ok(n) => n,
        Err(rc) => return rc,
    };
    let k = pa.min(pb);
    if let Err(rc) = f64_span(q_a, a_n) {
        return rc;
    }
    if let Err(rc) = f64_span(q_b, b_n) {
        return rc;
    }
    if let Err(rc) = f64_span_mut(out_angles, k) {
        return rc;
    }
    let angles = rgsafemath_core::subspace_angles_rad(
        unsafe { slice::from_raw_parts(q_a, a_n) },
        unsafe { slice::from_raw_parts(q_b, b_n) },
        m,
        pa,
        pb,
    );
    if angles.len() != k {
        return RGSAFEMATH_ERR_SHAPE;
    }
    unsafe { slice::from_raw_parts_mut(out_angles, k).copy_from_slice(&angles) };
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_log1mexp(a: f64) -> f64 {
    rgsafemath_core::log1mexp(a)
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
    if n == 0 {
        return 0.0;
    }
    let Ok(slice) = (unsafe { view_f64(xs, n) }) else {
        return f64::NAN;
    };
    rgsafemath_core::fast_acc_sum(slice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exact_sum_sign(xs: *const f64, n: usize) -> i8 {
    if n == 0 || xs.is_null() {
        return 0;
    }
    let Ok(slice) = (unsafe { view_f64(xs, n) }) else {
        return 0;
    };
    rgsafemath_core::exact_sum_sign(slice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_fab_sum(xs: *const f64, n: usize, block_size: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let Ok(slice) = (unsafe { view_f64(xs, n) }) else {
        return f64::NAN;
    };
    rgsafemath_core::fab_sum(slice, block_size)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_welford_variance_pop(
    xs: *const f64,
    n: usize,
    out_mean: *mut f64,
    out_var: *mut f64,
) -> i32 {
    if out_mean.is_null() || out_var.is_null() || !out_mean.is_aligned() || !out_var.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if core::ptr::eq(out_mean, out_var) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let data = match unsafe { view_f64(xs, n) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let st = rgsafemath_core::welford_stats(data);
    unsafe {
        *out_mean = st.mean;
        *out_var = st.variance_pop();
    }
    RGSAFEMATH_OK
}

#[allow(clippy::too_many_arguments)]
unsafe fn ruiz_equilibrate_impl(
    a: *mut f64,
    m: usize,
    n: usize,
    max_iters: usize,
    tol: f64,
    out_dr: *mut f64,
    out_dc: *mut f64,
    col_major: bool,
) -> i32 {
    if m == 0 || n == 0 || a.is_null() || out_dr.is_null() || out_dc.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let mn = match prod_len(m, n, core::mem::size_of::<f64>()) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let a_span = match f64_span_mut(a, mn) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let dr_span = match f64_span_mut(out_dr, m) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let dc_span = match f64_span_mut(out_dc, n) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    if ranges_overlap(a_span, dr_span)
        || ranges_overlap(a_span, dc_span)
        || ranges_overlap(dr_span, dc_span)
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let a_s = unsafe { slice::from_raw_parts_mut(a, mn) };
    let (dr, dc) = if col_major {
        rgsafemath_core::ruiz_equilibrate_colmajor(a_s, m, n, max_iters, tol)
    } else {
        rgsafemath_core::ruiz_equilibrate(a_s, m, n, max_iters, tol)
    };
    if dr.len() != m || dc.len() != n {
        return RGSAFEMATH_ERR_SHAPE;
    }
    unsafe {
        slice::from_raw_parts_mut(out_dr, m).copy_from_slice(&dr);
        slice::from_raw_parts_mut(out_dc, n).copy_from_slice(&dc);
    }
    RGSAFEMATH_OK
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
    unsafe { ruiz_equilibrate_impl(a, m, n, max_iters, tol, out_dr, out_dc, false) }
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
    unsafe { ruiz_equilibrate_impl(a, m, n, max_iters, tol, out_dr, out_dc, true) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_solve_quadratic_real(
    a: f64,
    b: f64,
    c: f64,
    out_r1: *mut f64,
    out_r2: *mut f64,
) -> i32 {
    if out_r1.is_null() || out_r2.is_null() || !out_r1.is_aligned() || !out_r2.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if core::ptr::eq(out_r1, out_r2) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    match rgsafemath_core::solve_quadratic_real(a, b, c) {
        Some((r1, r2)) => {
            unsafe {
                *out_r1 = r1;
                *out_r2 = r2;
            }
            RGSAFEMATH_OK
        }
        None => RGSAFEMATH_ERR_INVALID_ARG,
    }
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
    if n_coeffs == 0 {
        return 0.0;
    }
    let Ok(coeffs_s) = (unsafe { view_f64(coeffs, n_coeffs) }) else {
        return f64::NAN;
    };
    rgsafemath_core::comp_horner(coeffs_s, x)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_comp_clenshaw(
    coeffs: *const f64,
    n: usize,
    x: f64,
    err_out: *mut f64,
) -> f64 {
    if !err_out.is_null() && !err_out.is_aligned() {
        return f64::NAN;
    }
    if n == 0 {
        if !err_out.is_null() {
            unsafe { *err_out = 0.0 };
        }
        return 0.0;
    }
    let coeffs_s = match unsafe { view_f64(coeffs, n) } {
        Ok(buf) => buf,
        Err(_) => {
            if !err_out.is_null() {
                unsafe { *err_out = f64::NAN };
            }
            return f64::NAN;
        }
    };
    let (val, err) = rgsafemath_core::comp_clenshaw(coeffs_s, x);
    if !err_out.is_null() {
        unsafe { *err_out = err };
    }
    val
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
    if out_re.is_null() || out_im.is_null() || !out_re.is_aligned() || !out_im.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if core::ptr::eq(out_re, out_im) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (re, im) = rgsafemath_core::robust_complex_div(ar, ai, br, bi);
    unsafe {
        *out_re = re;
        *out_im = im;
    }
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_safe_givens(
    f: f64,
    g: f64,
    out_c: *mut f64,
    out_s: *mut f64,
    out_r: *mut f64,
) -> i32 {
    if out_c.is_null()
        || out_s.is_null()
        || out_r.is_null()
        || !out_c.is_aligned()
        || !out_s.is_aligned()
        || !out_r.is_aligned()
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let c_at = out_c as usize;
    let s_at = out_s as usize;
    let r_at = out_r as usize;
    if c_at == s_at || c_at == r_at || s_at == r_at {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (c, s, r) = rgsafemath_core::safe_givens(f, g);
    unsafe {
        *out_c = c;
        *out_s = s;
        *out_r = r;
    }
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_mgs2_reorthogonalize(q: *mut f64, m: usize, k: usize) -> usize {
    if m == 0 || k == 0 || q.is_null() || !q.is_aligned() {
        return 0;
    }
    let nk = match prod_len(m, k, core::mem::size_of::<f64>()) {
        Ok(n) => n,
        Err(_) => return 0,
    };
    if f64_span_mut(q, nk).is_err() {
        return 0;
    }
    rgsafemath_core::mgs2_reorthogonalize(unsafe { slice::from_raw_parts_mut(q, nk) }, m, k)
}

unsafe fn sym_pair_views<'a>(
    a: *const f64,
    b: *const f64,
    n: usize,
) -> Result<(&'a [f64], &'a [f64]), i32> {
    let nn = n.checked_mul(n).ok_or(RGSAFEMATH_ERR_SHAPE)?;
    let a_s = unsafe { view_f64(a, nn) }?;
    let b_s = unsafe { view_f64(b, nn) }?;
    Ok((a_s, b_s))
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
    let (a_s, b_s) = match unsafe { sym_pair_views(a, b, n) } {
        Ok(pair) => pair,
        Err(rc) => return rc,
    };
    let nm = match n.checked_mul(m) {
        Some(nm) => nm,
        None => return RGSAFEMATH_ERR_SHAPE,
    };
    let x_s = match unsafe { view_f64(x, nm) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let lam_s = match unsafe { view_f64(lambda, m) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    if let Err(rc) = f64_span_mut(r_out, nm) {
        return rc;
    }
    let mut r_tmp = vec![0.0; nm];
    match rgsafemath_core::sym_gev_exact_residual(a_s, b_s, x_s, lam_s, n, m, &mut r_tmp) {
        Ok(()) => {
            if nm > 0 {
                unsafe { core::ptr::copy_nonoverlapping(r_tmp.as_ptr(), r_out, nm) };
            }
            RGSAFEMATH_OK
        }
        Err(err) => gev_status(err),
    }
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
    let (a_s, b_s) = match unsafe { sym_pair_views(a, b, n) } {
        Ok(pair) => pair,
        Err(rc) => return rc,
    };
    let nm = match n.checked_mul(m) {
        Some(nm) => nm,
        None => return RGSAFEMATH_ERR_SHAPE,
    };
    let x_s = match unsafe { view_f64(x, nm) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    let lam_s = match unsafe { view_f64(lambda, m) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    if let Err(rc) = f64_span_mut(r_out, nm) {
        return rc;
    }
    let mut r_tmp = vec![0.0; nm];
    match rgsafemath_core::sym_gev_exact_residual_colmajor(a_s, b_s, x_s, lam_s, n, m, &mut r_tmp) {
        Ok(()) => {
            if nm > 0 {
                unsafe { core::ptr::copy_nonoverlapping(r_tmp.as_ptr(), r_out, nm) };
            }
            RGSAFEMATH_OK
        }
        Err(err) => gev_status(err),
    }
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
    if lambda_out.is_null()
        || xax_out.is_null()
        || xbx_out.is_null()
        || !lambda_out.is_aligned()
        || !xax_out.is_aligned()
        || !xbx_out.is_aligned()
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let lambda_at = lambda_out as usize;
    let xax_at = xax_out as usize;
    let xbx_at = xbx_out as usize;
    if lambda_at == xax_at || lambda_at == xbx_at || xax_at == xbx_at {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (a_s, b_s) = match unsafe { sym_pair_views(a, b, n) } {
        Ok(pair) => pair,
        Err(rc) => return rc,
    };
    let x_s = match unsafe { view_f64(x, n) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    match rgsafemath_core::sym_gev_exact_rayleigh(a_s, b_s, x_s, n) {
        Ok((lambda, xax, xbx)) => {
            unsafe {
                *lambda_out = lambda;
                *xax_out = xax;
                *xbx_out = xbx;
            }
            RGSAFEMATH_OK
        }
        Err(err) => gev_status(err),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sym_gev_b_orthonormalize_cm(
    b: *const f64,
    x: *mut f64,
    n: usize,
    m: usize,
    orth_err_out: *mut f64,
) -> i32 {
    if orth_err_out.is_null() || !orth_err_out.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let nn = match n.checked_mul(n) {
        Some(nn) => nn,
        None => return RGSAFEMATH_ERR_SHAPE,
    };
    let nm = match n.checked_mul(m) {
        Some(nm) => nm,
        None => return RGSAFEMATH_ERR_SHAPE,
    };
    if let Err(rc) = f64_span(b, nn) {
        return rc;
    }
    let x_span = match f64_span_mut(x, nm) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let err_at = orth_err_out as usize;
    if x_span.0 <= err_at && err_at < x_span.1 {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let mut x_tmp = vec![0.0; nm];
    if nm > 0 {
        unsafe { core::ptr::copy_nonoverlapping(x, x_tmp.as_mut_ptr(), nm) };
    }
    let b_s = match unsafe { view_f64(b, nn) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    match rgsafemath_core::sym_gev_b_orthonormalize_colmajor(b_s, &mut x_tmp, n, m) {
        Ok(err) => {
            if nm > 0 {
                unsafe { core::ptr::copy_nonoverlapping(x_tmp.as_ptr(), x, nm) };
            }
            unsafe { *orth_err_out = err };
            RGSAFEMATH_OK
        }
        Err(err) => gev_status(err),
    }
}

unsafe fn store_refine_report(
    report: &rgsafemath_core::GevRefineReport,
    out_weyl: *mut f64,
    out_kato: *mut f64,
    out_max_rel: *mut f64,
    out_iters: *mut usize,
) -> i32 {
    if (!out_weyl.is_null() && !out_weyl.is_aligned())
        || (!out_kato.is_null() && !out_kato.is_aligned())
        || (!out_max_rel.is_null() && !out_max_rel.is_aligned())
        || (!out_iters.is_null() && !out_iters.is_aligned())
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if !out_max_rel.is_null()
        && !out_iters.is_null()
        && core::ptr::eq(out_max_rel.cast::<u8>(), out_iters.cast::<u8>())
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let weyl_span = if out_weyl.is_null() {
        None
    } else {
        match f64_span_mut(out_weyl, report.weyl_eig_bounds.len()) {
            Ok(span) => Some(span),
            Err(rc) => return rc,
        }
    };
    let kato_span = if out_kato.is_null() {
        None
    } else {
        match f64_span_mut(out_kato, report.kato_temple_bounds.len()) {
            Ok(span) => Some(span),
            Err(rc) => return rc,
        }
    };
    if let (Some(weyl), Some(kato)) = (weyl_span, kato_span)
        && ranges_overlap(weyl, kato)
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    for span in [weyl_span, kato_span].into_iter().flatten() {
        if !out_max_rel.is_null() {
            let at = out_max_rel as usize;
            if span.0 <= at && at < span.1 {
                return RGSAFEMATH_ERR_INVALID_ARG;
            }
        }
        if !out_iters.is_null() {
            let at = out_iters as usize;
            if span.0 <= at && at < span.1 {
                return RGSAFEMATH_ERR_INVALID_ARG;
            }
        }
    }
    let rc = unsafe { store_optional_f64(out_weyl, &report.weyl_eig_bounds) };
    if rc != RGSAFEMATH_OK {
        return rc;
    }
    let rc = unsafe { store_optional_f64(out_kato, &report.kato_temple_bounds) };
    if rc != RGSAFEMATH_OK {
        return rc;
    }
    if !out_max_rel.is_null() {
        unsafe { *out_max_rel = report.max_rel_residual };
    }
    if !out_iters.is_null() {
        unsafe { *out_iters = report.iters_used };
    }
    RGSAFEMATH_OK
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
    let nn = match n.checked_mul(n) {
        Some(nn) => nn,
        None => return RGSAFEMATH_ERR_SHAPE,
    };
    if let Err(rc) = f64_span(a, nn) {
        return rc;
    }
    if let Err(rc) = f64_span(b, nn) {
        return rc;
    }
    let nm = match n.checked_mul(m) {
        Some(nm) => nm,
        None => return RGSAFEMATH_ERR_SHAPE,
    };
    let x_span = match f64_span_mut(x, nm) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let lam_span = match f64_span_mut(lambda, m) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    if ranges_overlap(x_span, lam_span) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    for ptr in [out_weyl_bounds, out_kato_bounds, out_max_rel_res] {
        if ptr.is_null() {
            continue;
        }
        let at = ptr as usize;
        if (x_span.0 <= at && at < x_span.1) || (lam_span.0 <= at && at < lam_span.1) {
            return RGSAFEMATH_ERR_INVALID_ARG;
        }
    }
    if !out_iters.is_null() {
        let at = out_iters as usize;
        if (x_span.0 <= at && at < x_span.1) || (lam_span.0 <= at && at < lam_span.1) {
            return RGSAFEMATH_ERR_INVALID_ARG;
        }
    }
    if (!out_weyl_bounds.is_null() && !out_weyl_bounds.is_aligned())
        || (!out_kato_bounds.is_null() && !out_kato_bounds.is_aligned())
        || (!out_max_rel_res.is_null() && !out_max_rel_res.is_aligned())
        || (!out_iters.is_null() && !out_iters.is_aligned())
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let mut x_tmp = vec![0.0; nm];
    let mut lam_tmp = vec![0.0; m];
    if nm > 0 {
        unsafe { core::ptr::copy_nonoverlapping(x, x_tmp.as_mut_ptr(), nm) };
    }
    if m > 0 {
        unsafe { core::ptr::copy_nonoverlapping(lambda, lam_tmp.as_mut_ptr(), m) };
    }
    let (a_s, b_s) = match unsafe { sym_pair_views(a, b, n) } {
        Ok(pair) => pair,
        Err(rc) => return rc,
    };
    let report = match rgsafemath_core::sym_gev_subset_refine_colmajor(
        a_s,
        b_s,
        &mut x_tmp,
        &mut lam_tmp,
        n,
        m,
        max_iters,
        tol,
    ) {
        Ok(report) => report,
        Err(err) => return gev_status(err),
    };
    if let Err(rc) = optional_f64_avoids(
        out_weyl_bounds,
        report.weyl_eig_bounds.len(),
        &[x_span, lam_span],
    ) {
        return rc;
    }
    if let Err(rc) = optional_f64_avoids(
        out_kato_bounds,
        report.kato_temple_bounds.len(),
        &[x_span, lam_span],
    ) {
        return rc;
    }
    let rc = unsafe {
        store_refine_report(
            &report,
            out_weyl_bounds,
            out_kato_bounds,
            out_max_rel_res,
            out_iters,
        )
    };
    if rc != RGSAFEMATH_OK {
        return rc;
    }
    if nm > 0 {
        unsafe { core::ptr::copy_nonoverlapping(x_tmp.as_ptr(), x, nm) };
    }
    if m > 0 {
        unsafe { core::ptr::copy_nonoverlapping(lam_tmp.as_ptr(), lambda, m) };
    }
    RGSAFEMATH_OK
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
    let n = match nb.checked_mul(2) {
        Some(n) => n,
        None => return RGSAFEMATH_ERR_SHAPE,
    };
    let nn = match n.checked_mul(n) {
        Some(nn) => nn,
        None => return RGSAFEMATH_ERR_SHAPE,
    };
    let nbs = match nb.checked_mul(nb) {
        Some(nbs) => nbs,
        None => return RGSAFEMATH_ERR_SHAPE,
    };
    if let Err(rc) = f64_span(a, nn) {
        return rc;
    }
    if let Err(rc) = f64_span(s11, nbs) {
        return rc;
    }
    if let Err(rc) = f64_span(l11_cm, nbs) {
        return rc;
    }
    if let Err(rc) = f64_span(d_scale, nb) {
        return rc;
    }
    let nm = match n.checked_mul(m) {
        Some(nm) => nm,
        None => return RGSAFEMATH_ERR_SHAPE,
    };
    let x_span = match f64_span_mut(x, nm) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let lam_span = match f64_span_mut(lambda, m) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    if ranges_overlap(x_span, lam_span) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    for ptr in [out_weyl_bounds, out_kato_bounds, out_max_rel_res] {
        if ptr.is_null() {
            continue;
        }
        let at = ptr as usize;
        if (x_span.0 <= at && at < x_span.1) || (lam_span.0 <= at && at < lam_span.1) {
            return RGSAFEMATH_ERR_INVALID_ARG;
        }
    }
    if !out_iters.is_null() {
        let at = out_iters as usize;
        if (x_span.0 <= at && at < x_span.1) || (lam_span.0 <= at && at < lam_span.1) {
            return RGSAFEMATH_ERR_INVALID_ARG;
        }
    }
    if (!out_weyl_bounds.is_null() && !out_weyl_bounds.is_aligned())
        || (!out_kato_bounds.is_null() && !out_kato_bounds.is_aligned())
        || (!out_max_rel_res.is_null() && !out_max_rel_res.is_aligned())
        || (!out_iters.is_null() && !out_iters.is_aligned())
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let mut x_tmp = vec![0.0; nm];
    let mut lam_tmp = vec![0.0; m];
    if nm > 0 {
        unsafe { core::ptr::copy_nonoverlapping(x, x_tmp.as_mut_ptr(), nm) };
    }
    if m > 0 {
        unsafe { core::ptr::copy_nonoverlapping(lambda, lam_tmp.as_mut_ptr(), m) };
    }
    let a_s = match unsafe { view_f64(a, nn) } {
        Ok(view) => view,
        Err(rc) => return rc,
    };
    let s11_s = match unsafe { view_f64(s11, nbs) } {
        Ok(view) => view,
        Err(rc) => return rc,
    };
    let l11_s = match unsafe { view_f64(l11_cm, nbs) } {
        Ok(view) => view,
        Err(rc) => return rc,
    };
    let d_s = match unsafe { view_f64(d_scale, nb) } {
        Ok(view) => view,
        Err(rc) => return rc,
    };
    let report = match rgsafemath_core::sym_gev_subset_refine_block2_colmajor(
        a_s,
        s11_s,
        l11_s,
        d_s,
        &mut x_tmp,
        &mut lam_tmp,
        nb,
        m,
        max_iters,
        tol,
    ) {
        Ok(report) => report,
        Err(err) => return gev_status(err),
    };
    if let Err(rc) = optional_f64_avoids(
        out_weyl_bounds,
        report.weyl_eig_bounds.len(),
        &[x_span, lam_span],
    ) {
        return rc;
    }
    if let Err(rc) = optional_f64_avoids(
        out_kato_bounds,
        report.kato_temple_bounds.len(),
        &[x_span, lam_span],
    ) {
        return rc;
    }
    let rc = unsafe {
        store_refine_report(
            &report,
            out_weyl_bounds,
            out_kato_bounds,
            out_max_rel_res,
            out_iters,
        )
    };
    if rc != RGSAFEMATH_OK {
        return rc;
    }
    if nm > 0 {
        unsafe { core::ptr::copy_nonoverlapping(x_tmp.as_ptr(), x, nm) };
    }
    if m > 0 {
        unsafe { core::ptr::copy_nonoverlapping(lam_tmp.as_ptr(), lambda, m) };
    }
    RGSAFEMATH_OK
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
    let nn = match n.checked_mul(n) {
        Some(nn) => nn,
        None => return RGSAFEMATH_ERR_SHAPE,
    };
    if let Err(rc) = f64_span(a, nn) {
        return rc;
    }
    if let Err(rc) = f64_span(b, nn) {
        return rc;
    }
    let x_span = match f64_span_mut(x, nn) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let lam_span = match f64_span_mut(lambda, n) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    if ranges_overlap(x_span, lam_span) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    for ptr in [out_weyl_bounds, out_kato_bounds, out_max_rel_res] {
        if ptr.is_null() {
            continue;
        }
        let at = ptr as usize;
        if (x_span.0 <= at && at < x_span.1) || (lam_span.0 <= at && at < lam_span.1) {
            return RGSAFEMATH_ERR_INVALID_ARG;
        }
    }
    if !out_iters.is_null() {
        let at = out_iters as usize;
        if (x_span.0 <= at && at < x_span.1) || (lam_span.0 <= at && at < lam_span.1) {
            return RGSAFEMATH_ERR_INVALID_ARG;
        }
    }
    if (!out_weyl_bounds.is_null() && !out_weyl_bounds.is_aligned())
        || (!out_kato_bounds.is_null() && !out_kato_bounds.is_aligned())
        || (!out_max_rel_res.is_null() && !out_max_rel_res.is_aligned())
        || (!out_iters.is_null() && !out_iters.is_aligned())
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let mut x_tmp = vec![0.0; nn];
    let mut lam_tmp = vec![0.0; n];
    if nn > 0 {
        unsafe { core::ptr::copy_nonoverlapping(x, x_tmp.as_mut_ptr(), nn) };
    }
    if n > 0 {
        unsafe { core::ptr::copy_nonoverlapping(lambda, lam_tmp.as_mut_ptr(), n) };
    }
    let (a_s, b_s) = match unsafe { sym_pair_views(a, b, n) } {
        Ok(pair) => pair,
        Err(rc) => return rc,
    };
    let report = match rgsafemath_core::ogita_aishima_sygev_refine_colmajor(
        a_s,
        b_s,
        &mut x_tmp,
        &mut lam_tmp,
        n,
        max_iters,
        tol,
    ) {
        Ok(report) => report,
        Err(err) => return gev_status(err),
    };
    if let Err(rc) = optional_f64_avoids(
        out_weyl_bounds,
        report.weyl_eig_bounds.len(),
        &[x_span, lam_span],
    ) {
        return rc;
    }
    if let Err(rc) = optional_f64_avoids(
        out_kato_bounds,
        report.kato_temple_bounds.len(),
        &[x_span, lam_span],
    ) {
        return rc;
    }
    let rc = unsafe {
        store_refine_report(
            &report,
            out_weyl_bounds,
            out_kato_bounds,
            out_max_rel_res,
            out_iters,
        )
    };
    if rc != RGSAFEMATH_OK {
        return rc;
    }
    if nn > 0 {
        unsafe { core::ptr::copy_nonoverlapping(x_tmp.as_ptr(), x, nn) };
    }
    if n > 0 {
        unsafe { core::ptr::copy_nonoverlapping(lam_tmp.as_ptr(), lambda, n) };
    }
    RGSAFEMATH_OK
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
    let nn = match n.checked_mul(n) {
        Some(nn) => nn,
        None => return RGSAFEMATH_ERR_SHAPE,
    };
    if let Err(rc) = f64_span(a, nn) {
        return rc;
    }
    let nm = match n.checked_mul(nrhs) {
        Some(nm) => nm,
        None => return RGSAFEMATH_ERR_SHAPE,
    };
    if let Err(rc) = f64_span(b, nm) {
        return rc;
    }
    let x_span = match f64_span_mut(x, nm) {
        Ok(span) => span,
        Err(rc) => return rc,
    };
    let bwd_at = out_max_bwd_err as usize;
    let iters_at = out_iters as usize;
    if (!out_max_bwd_err.is_null() && x_span.0 <= bwd_at && bwd_at < x_span.1)
        || (!out_iters.is_null() && x_span.0 <= iters_at && iters_at < x_span.1)
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if (!out_max_bwd_err.is_null() && !out_max_bwd_err.is_aligned())
        || (!out_iters.is_null() && !out_iters.is_aligned())
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if !out_max_bwd_err.is_null()
        && !out_iters.is_null()
        && core::ptr::eq(out_max_bwd_err.cast::<u8>(), out_iters.cast::<u8>())
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let mut x_tmp = vec![0.0; nm];
    if nm > 0 {
        unsafe { core::ptr::copy_nonoverlapping(x, x_tmp.as_mut_ptr(), nm) };
    }
    let (a_s, _) = match unsafe { sym_pair_views(a, a, n) } {
        Ok(pair) => pair,
        Err(rc) => return rc,
    };
    let b_s = match unsafe { view_f64(b, nm) } {
        Ok(buf) => buf,
        Err(rc) => return rc,
    };
    match rgsafemath_core::spd_solve_refine_colmajor(a_s, b_s, &mut x_tmp, n, nrhs, max_iters, tol)
    {
        Ok((iters, backward)) => {
            if nm > 0 {
                unsafe { core::ptr::copy_nonoverlapping(x_tmp.as_ptr(), x, nm) };
            }
            if !out_max_bwd_err.is_null() {
                unsafe { *out_max_bwd_err = backward };
            }
            if !out_iters.is_null() {
                unsafe { *out_iters = iters };
            }
            RGSAFEMATH_OK
        }
        Err(err) => gev_status(err),
    }
}

/// Opaque Cholesky factor of `A + shift I`.
pub struct RgsafemathSpdFactor(SpdFactor);

fn storage_order(order: i32) -> Result<StorageOrder, i32> {
    match order {
        0 => Ok(StorageOrder::RowMajor),
        1 => Ok(StorageOrder::ColMajor),
        _ => Err(RGSAFEMATH_ERR_INVALID_ARG),
    }
}

fn spd_status(err: SpdFactorError) -> i32 {
    match err {
        SpdFactorError::Shape => RGSAFEMATH_ERR_SHAPE,
        SpdFactorError::Pivot { .. } => RGSAFEMATH_ERR_PIVOT,
        SpdFactorError::NonFinite { .. } => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

/// # Safety
/// `factor` is null or a live handle.
unsafe fn spd_factor<'a>(factor: *const RgsafemathSpdFactor) -> Result<&'a SpdFactor, i32> {
    match unsafe { factor.as_ref() } {
        Some(factor) => Ok(&factor.0),
        None => Err(RGSAFEMATH_ERR_INVALID_ARG),
    }
}

/// # Safety
/// `factor` is null or a live, exclusively owned handle.
unsafe fn spd_factor_mut<'a>(factor: *mut RgsafemathSpdFactor) -> Result<&'a mut SpdFactor, i32> {
    match unsafe { factor.as_mut() } {
        Some(factor) => Ok(&mut factor.0),
        None => Err(RGSAFEMATH_ERR_INVALID_ARG),
    }
}

fn write_pivot_info(err: SpdFactorError, out_column: *mut usize, out_value: *mut f64) -> i32 {
    if let SpdFactorError::Pivot { column, value } = err {
        if !out_column.is_null() && out_column.is_aligned() {
            unsafe { *out_column = column };
        }
        if !out_value.is_null() && out_value.is_aligned() {
            unsafe { *out_value = value };
        }
    }
    spd_status(err)
}

/// # Safety
/// `a` addresses `n * n` readable values and `shifts` addresses `n_shifts` of them. `out`
/// is writable. `out_column` and `out_value` are null or writable.
#[allow(clippy::too_many_arguments)]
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
    if out.is_null() || !out.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    unsafe { *out = core::ptr::null_mut() };
    let run = || {
        let order = storage_order(order)?;
        let nn = n.checked_mul(n).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let a = unsafe { view_f64(a, nn) }?;
        let shifts = match unsafe { view_f64(shifts, n_shifts) }? {
            [] => &[0.0],
            shifts => shifts,
        };
        SpdFactor::factor_with_shifts(a, n, order, shifts).map_err(|err| {
            if let SpdFactorError::Pivot { column, value } = err {
                if !out_column.is_null() && out_column.is_aligned() {
                    unsafe { *out_column = column };
                }
                if !out_value.is_null() && out_value.is_aligned() {
                    unsafe { *out_value = value };
                }
            }
            spd_status(err)
        })
    };
    match run() {
        Ok(factor) => {
            unsafe { *out = Box::into_raw(Box::new(RgsafemathSpdFactor(factor))) };
            RGSAFEMATH_OK
        }
        Err(rc) => rc,
    }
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
    let run = || Ok(unsafe { spd_factor(factor) }?.lower(storage_order(order)?));
    match run() {
        Ok(lower) => unsafe { store_f64(out, &lower) },
        Err(rc) => rc,
    }
}

/// # Safety
/// `factor` is null or a live handle. `out` addresses `dim * dim` writable values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_inverse(
    factor: *const RgsafemathSpdFactor,
    out: *mut f64,
) -> i32 {
    match unsafe { spd_factor(factor) }.and_then(|factor| factor.inverse().map_err(spd_status)) {
        Ok(inverse) => unsafe { store_f64(out, &inverse) },
        Err(rc) => rc,
    }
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
    let run = || {
        let factor = unsafe { spd_factor(factor) }?;
        let order = storage_order(order)?;
        let len = factor
            .dimension()
            .checked_mul(nrhs)
            .ok_or(RGSAFEMATH_ERR_SHAPE)?;
        f64_span(b, len)?;
        f64_span_mut(x, len)?;
        if len > 0 {
            unsafe { core::ptr::copy(b, x, len) };
        }
        solve(factor, unsafe { view_f64_mut(x, len) }?, nrhs, order).map_err(spd_status)
    };
    run().err().unwrap_or(RGSAFEMATH_OK)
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
    if out.is_null() || !out.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let run = || {
        let order = storage_order(order)?;
        let nn = n.checked_mul(n).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let a = unsafe { view_f64(a, nn) }?;
        proves_positive_definite(a, n, order, shift).map_err(spd_status)
    };
    match run() {
        Ok(proved) => {
            unsafe { *out = i32::from(proved) };
            RGSAFEMATH_OK
        }
        Err(rc) => rc,
    }
}

/// Writes `n * (n + 1) / 2` into `*out_len`, or returns `RGSAFEMATH_ERR_SHAPE` on overflow.
///
/// # Safety
/// `out_len` is writable and aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_packed_len(n: usize, out_len: *mut usize) -> i32 {
    if out_len.is_null() || !out_len.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let Some(len) = packed_lower_len(n) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    unsafe { *out_len = len };
    RGSAFEMATH_OK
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
    if out.is_null() || !out.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    unsafe { *out = core::ptr::null_mut() };
    let run = || {
        let len = packed_lower_len(n).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let a = unsafe { view_f64(a_packed, len) }?;
        let shifts = match unsafe { view_f64(shifts, n_shifts) }? {
            [] => &[0.0],
            shifts => shifts,
        };
        SpdFactor::factor_packed_with_shifts(a, n, shifts)
            .map_err(|err| write_pivot_info(err, out_column, out_value))
    };
    match run() {
        Ok(factor) => {
            unsafe { *out = Box::into_raw(Box::new(RgsafemathSpdFactor(factor))) };
            RGSAFEMATH_OK
        }
        Err(rc) => rc,
    }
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
    match unsafe { spd_factor(factor) } {
        Ok(factor) => {
            let lower = factor.lower_packed();
            unsafe { store_f64(out, &lower) }
        }
        Err(rc) => rc,
    }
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
    let run = || {
        let factor = unsafe { spd_factor_mut(factor) }?;
        let order = storage_order(cross_order)?;
        let old_n = factor.dimension();
        let cross_len = old_n.checked_mul(b).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let diag_len = packed_lower_len(b).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let cross_s = unsafe { view_f64(cross, cross_len) }?;
        let diag_s = unsafe { view_f64(diag_packed, diag_len) }?;
        factor
            .border(cross_s, diag_s, b, order)
            .map_err(|err| write_pivot_info(err, out_column, out_value))
    };
    run().err().unwrap_or(RGSAFEMATH_OK)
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
    let run = || {
        let factor = unsafe { spd_factor_mut(factor) }?;
        let old_n = factor.dimension();
        let new_n = old_n.checked_add(b).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let old_len = packed_lower_len(old_n).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let new_len = packed_lower_len(new_n).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let tail_s = unsafe { view_f64(tail, new_len - old_len) }?;
        factor
            .border_packed_tail(tail_s, b)
            .map_err(|err| write_pivot_info(err, out_column, out_value))
    };
    run().err().unwrap_or(RGSAFEMATH_OK)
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
    if out.is_null() || !out.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let run = || {
        let len = packed_lower_len(n).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let a = unsafe { view_f64(a_packed, len) }?;
        proves_positive_definite_packed(a, n, shift).map_err(spd_status)
    };
    match run() {
        Ok(proved) => {
            unsafe { *out = i32::from(proved) };
            RGSAFEMATH_OK
        }
        Err(rc) => rc,
    }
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
    let run = || {
        let trans = match trans {
            0 => false,
            1 => true,
            _ => return Err(RGSAFEMATH_ERR_INVALID_ARG),
        };
        let order = storage_order(order)?;
        let l_len = packed_lower_len(n).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let x_len = n.checked_mul(nrhs).ok_or(RGSAFEMATH_ERR_SHAPE)?;
        let l_span = f64_span(lower_packed, l_len)?;
        f64_span(b, x_len)?;
        let x_span = f64_span_mut(x, x_len)?;
        if ranges_overlap(l_span, x_span) {
            return Err(RGSAFEMATH_ERR_INVALID_ARG);
        }
        let l_s = if l_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(lower_packed, l_len) }
        };
        if x_len > 0 {
            unsafe { core::ptr::copy(b, x, x_len) };
        }
        let x_s = unsafe { view_f64_mut(x, x_len) }?;
        packed_trsm_dot2(trans, l_s, n, x_s, nrhs, order).map_err(spd_status)
    };
    run().err().unwrap_or(RGSAFEMATH_OK)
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

fn walk_options_from(
    opts: *const rgsafemath_walk_options_t,
) -> Option<rgsafemath_core::WalkOptions> {
    use rgsafemath_core::{MemoryWalk, PrefetchDistance, WalkOptions};
    if opts.is_null() {
        return Some(WalkOptions::default());
    }
    let o = unsafe { *opts };
    let walk = MemoryWalk::from_code(o.walk)?;
    Some(WalkOptions {
        walk,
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
    if n == 0 {
        return 0.0;
    }
    let Ok(xs) = (unsafe { view_f64(x, n) }) else {
        return f64::NAN;
    };
    let Some(o) = walk_options_from(opts) else {
        return f64::NAN;
    };
    rgsafemath_core::norm2_plain_walk(xs, o)
}

/// Optional plain dot under a memory walk.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_plain_walk(
    x: *const f64,
    y: *const f64,
    n: usize,
    opts: *const rgsafemath_walk_options_t,
) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return 0.0;
    }
    let Ok(xs) = (unsafe { view_f64(x, n) }) else {
        return f64::NAN;
    };
    let Ok(ys) = (unsafe { view_f64(y, n) }) else {
        return f64::NAN;
    };
    let Some(o) = walk_options_from(opts) else {
        return f64::NAN;
    };
    rgsafemath_core::dot_plain_walk(xs, ys, o)
}

/// Optional masked-tail norm.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_norm2_plain_masked(x: *const f64, n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let Ok(xs) = (unsafe { view_f64(x, n) }) else {
        return f64::NAN;
    };
    rgsafemath_core::norm2_plain_masked(xs)
}

/// Optional masked-tail dot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_plain_masked(
    x: *const f64,
    y: *const f64,
    n: usize,
) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return 0.0;
    }
    let Ok(xs) = (unsafe { view_f64(x, n) }) else {
        return f64::NAN;
    };
    let Ok(ys) = (unsafe { view_f64(y, n) }) else {
        return f64::NAN;
    };
    rgsafemath_core::dot_plain_masked(xs, ys)
}

/// Optional unguarded length-3 norm.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_norm2_plain_unguarded3(x: *const f64) -> f64 {
    let Ok(xs) = (unsafe { view_f64(x, 3) }) else {
        return f64::NAN;
    };
    rgsafemath_core::norm2_plain_unguarded3([xs[0], xs[1], xs[2]])
}

/// Optional unguarded length-3 dot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_plain_unguarded3(x: *const f64, y: *const f64) -> f64 {
    let Ok(xs) = (unsafe { view_f64(x, 3) }) else {
        return f64::NAN;
    };
    let Ok(ys) = (unsafe { view_f64(y, 3) }) else {
        return f64::NAN;
    };
    rgsafemath_core::dot_plain_unguarded3([xs[0], xs[1], xs[2]], [ys[0], ys[1], ys[2]])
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

fn grid_from(layout: *const rgsafemath_grid_layout_t) -> Option<rgsafemath_core::GridLayout> {
    use rgsafemath_core::{GridLayout, GridOrder, VectorLayout};
    if layout.is_null() {
        return None;
    }
    let l = unsafe { *layout };
    GridLayout::new(
        l.dim,
        l.extent,
        GridOrder::from_code(l.order)?,
        l.tile,
        VectorLayout::from_code(l.vector)?,
    )
}

/// Stored scalars of a grid layout. Zero when the layout is invalid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_grid_scalars(layout: *const rgsafemath_grid_layout_t) -> usize {
    match grid_from(layout) {
        Some(g) => g.scalars().unwrap_or(0),
        None => 0,
    }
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
    let Some(g) = grid_from(layout) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    if out.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    match g.index([c0, c1, c2]) {
        Some(d) => {
            unsafe { *out = d };
            RGSAFEMATH_OK
        }
        None => RGSAFEMATH_ERR_INVALID_ARG,
    }
}

/// Cell of a storage index.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_grid_cell(
    layout: *const rgsafemath_grid_layout_t,
    d: u64,
    out: *mut u64,
) -> i32 {
    let Some(g) = grid_from(layout) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    if out.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    match g.cell(d) {
        Some(c) => {
            unsafe {
                *out = c[0];
                *out.add(1) = c[1];
                *out.add(2) = c[2];
            }
            RGSAFEMATH_OK
        }
        None => RGSAFEMATH_ERR_INVALID_ARG,
    }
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
    let Some(g) = grid_from(layout) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Ok(s) = (unsafe { view_f64(src, src_len) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Ok(d) = (unsafe { view_f64_mut(dst, dst_len) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    if ranges_overlap(
        (src as usize, (src as usize).wrapping_add(src_len * 8)),
        (dst as usize, (dst as usize).wrapping_add(dst_len * 8)),
    ) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if g.from_row_major(s, d) {
        RGSAFEMATH_OK
    } else {
        RGSAFEMATH_ERR_INVALID_ARG
    }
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
    let Some(g) = grid_from(layout) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Ok(s) = (unsafe { view_f64(src, src_len) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Ok(d) = (unsafe { view_f64_mut(dst, dst_len) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    if ranges_overlap(
        (src as usize, (src as usize).wrapping_add(src_len * 8)),
        (dst as usize, (dst as usize).wrapping_add(dst_len * 8)),
    ) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if g.to_row_major(s, d) {
        RGSAFEMATH_OK
    } else {
        RGSAFEMATH_ERR_INVALID_ARG
    }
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
    let Some(g) = grid_from(layout) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Some(b) = rgsafemath_core::Boundary::from_code(boundary) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Ok(s) = (unsafe { view_f64(src, len) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Ok(d) = (unsafe { view_f64_mut(dst, len) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    if ranges_overlap(
        (src as usize, (src as usize).wrapping_add(len * 8)),
        (dst as usize, (dst as usize).wrapping_add(len * 8)),
    ) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let ok = if parallel != 0 {
        g.stencil_parallel(s, d, b)
    } else {
        g.stencil(s, d, b)
    };
    if ok {
        RGSAFEMATH_OK
    } else {
        RGSAFEMATH_ERR_INVALID_ARG
    }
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

fn stencil_options_from(
    opts: *const rgsafemath_grid_stencil_options_t,
) -> Option<rgsafemath_core::StencilOptions> {
    use rgsafemath_core::{
        StencilBody, StencilMemory, StencilOptions, StencilTable, StencilThreads,
    };
    if opts.is_null() {
        return Some(StencilOptions::default());
    }
    let o = unsafe { *opts };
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
    let Some(g) = grid_from(layout) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Some(b) = rgsafemath_core::Boundary::from_code(boundary) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Some(o) = stencil_options_from(opts) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Ok(s) = (unsafe { view_f64(src, len) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Ok(d) = (unsafe { view_f64_mut(dst, len) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    if ranges_overlap(
        (src as usize, (src as usize).wrapping_add(len * 8)),
        (dst as usize, (dst as usize).wrapping_add(len * 8)),
    ) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if g.stencil_with(s, d, b, o) {
        RGSAFEMATH_OK
    } else {
        RGSAFEMATH_ERR_INVALID_ARG
    }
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
    let Some(g) = grid_from(layout) else {
        return core::ptr::null_mut();
    };
    let Some(b) = rgsafemath_core::Boundary::from_code(boundary) else {
        return core::ptr::null_mut();
    };
    match rgsafemath_core::GridNeighbors::new(g, b) {
        Some(inner) => Box::into_raw(Box::new(rgsafemath_grid_neighbors_t { inner })),
        None => core::ptr::null_mut(),
    }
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
    if nb.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let Some(o) = stencil_options_from(opts) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Ok(s) = (unsafe { view_f64(src, len) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let Ok(d) = (unsafe { view_f64_mut(dst, len) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    if ranges_overlap(
        (src as usize, (src as usize).wrapping_add(len * 8)),
        (dst as usize, (dst as usize).wrapping_add(len * 8)),
    ) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    // Safety: nb is a live table from rgsafemath_grid_neighbors_new.
    let table = unsafe { &*nb };
    if table.inner.stencil_with(s, d, o) {
        RGSAFEMATH_OK
    } else {
        RGSAFEMATH_ERR_INVALID_ARG
    }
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

fn map_gth_error(err: rgsafemath_core::GthError) -> i32 {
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
    if n == 0 || nrhs == 0 {
        return RGSAFEMATH_OK;
    }
    if lda < n || ldb < n {
        return RGSAFEMATH_ERR_SHAPE;
    }
    let uplo_e = match uplo {
        0 => rgsafemath_core::TriUpLo::Lower,
        1 => rgsafemath_core::TriUpLo::Upper,
        _ => return RGSAFEMATH_ERR_INVALID_ARG,
    };
    let diag_e = match diag_unit {
        0 => rgsafemath_core::TriDiag::NonUnit,
        1 => rgsafemath_core::TriDiag::Unit,
        _ => return RGSAFEMATH_ERR_INVALID_ARG,
    };
    let trans_e = match trans {
        0 => rgsafemath_core::TriTrans::NoTrans,
        1 => rgsafemath_core::TriTrans::Trans,
        _ => return RGSAFEMATH_ERR_INVALID_ARG,
    };
    let sign_e = match sub_free {
        0 => rgsafemath_core::TriSign::Standard,
        1 => rgsafemath_core::TriSign::SubtractionFree,
        _ => return RGSAFEMATH_ERR_INVALID_ARG,
    };
    let elem = core::mem::size_of::<f64>();
    let a_len = match prod_len(lda, n, elem) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let b_len = match prod_len(ldb, nrhs, elem) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let a_span = match f64_span(a, a_len) {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let b_span = match f64_span_mut(b, b_len) {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    if ranges_overlap(a_span, b_span) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let diag_opt = if diag_override.is_null() {
        None
    } else {
        let d_span = match f64_span(diag_override, n) {
            Ok(s) => s,
            Err(rc) => return rc,
        };
        if ranges_overlap(d_span, b_span) {
            return RGSAFEMATH_ERR_INVALID_ARG;
        }
        Some(unsafe { slice::from_raw_parts(diag_override, n) })
    };
    let a_s = unsafe { slice::from_raw_parts(a, a_len) };
    let b_s = unsafe { slice::from_raw_parts_mut(b, b_len) };
    match rgsafemath_core::trsm_dot2_colmajor(
        uplo_e, diag_e, trans_e, sign_e, a_s, n, lda, diag_opt, b_s, nrhs, ldb,
    ) {
        Ok(()) => RGSAFEMATH_OK,
        Err(e) => map_trsm_error(e),
    }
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
    if out_cols > cols {
        return RGSAFEMATH_ERR_SHAPE;
    }
    let cfg = match gth_config_for_min_pivot(min_pivot) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    if p == 0 {
        return RGSAFEMATH_OK;
    }
    let Some(m) = p.checked_add(c) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    let elem = core::mem::size_of::<f64>();
    let low_len = match prod_len(m, p, elem) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let up_len = match prod_len(p, cols, elem) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let next_len = match prod_len(c, cols, elem) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let low_span = match f64_span_mut(low, low_len) {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let piv_span = match f64_span_mut(pivot, p) {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let up_span = if up_len == 0 {
        None
    } else {
        match f64_span_mut(up, up_len) {
            Ok(s) => Some(s),
            Err(rc) => return rc,
        }
    };
    let next_span = if next_len == 0 {
        None
    } else {
        match f64_span_mut(next, next_len) {
            Ok(s) => Some(s),
            Err(rc) => return rc,
        }
    };
    let spans = [Some(low_span), Some(piv_span), up_span, next_span];
    for (i, &sa) in spans.iter().enumerate() {
        for &sb in &spans[i + 1..] {
            if spans_overlap(sa, sb) {
                return RGSAFEMATH_ERR_INVALID_ARG;
            }
        }
    }
    let low_s = unsafe { slice::from_raw_parts_mut(low, low_len) };
    let piv_s = unsafe { slice::from_raw_parts_mut(pivot, p) };
    let up_s = if up_len == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(up, up_len) }
    };
    let next_s = if next_len == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(next, next_len) }
    };
    let mut work = rgsafemath_core::GthWork::new();
    match rgsafemath_core::gth_eliminate_front(
        low_s, up_s, out_cols, piv_s, next_s, &cfg, &mut work,
    ) {
        Ok(()) => RGSAFEMATH_OK,
        Err(e) => map_gth_error(e),
    }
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
    if out_cols > cols {
        return RGSAFEMATH_ERR_SHAPE;
    }
    let cfg = match gth_config_for_min_pivot(min_pivot) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    if p == 0 {
        return RGSAFEMATH_OK;
    }
    let Some(m) = p.checked_add(c) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    let elem = core::mem::size_of::<f64>();
    let low_len = match prod_len(m, p, elem) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let up_len = match prod_len(p, cols, elem) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let nlow_len = match prod_len(c, c, elem) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let nup_len = match prod_len(c, cols, elem) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let low_span = match f64_span_mut(low, low_len) {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let piv_span = match f64_span_mut(pivot, p) {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let up_span = if up_len == 0 {
        None
    } else {
        match f64_span_mut(up, up_len) {
            Ok(s) => Some(s),
            Err(rc) => return rc,
        }
    };
    let nlow_span = if nlow_len == 0 {
        None
    } else {
        match f64_span_mut(next_low, nlow_len) {
            Ok(s) => Some(s),
            Err(rc) => return rc,
        }
    };
    let nup_span = if nup_len == 0 {
        None
    } else {
        match f64_span_mut(next_up, nup_len) {
            Ok(s) => Some(s),
            Err(rc) => return rc,
        }
    };
    let spans = [Some(low_span), Some(piv_span), up_span, nlow_span, nup_span];
    for (i, &sa) in spans.iter().enumerate() {
        for &sb in &spans[i + 1..] {
            if spans_overlap(sa, sb) {
                return RGSAFEMATH_ERR_INVALID_ARG;
            }
        }
    }
    let low_s = unsafe { slice::from_raw_parts_mut(low, low_len) };
    let piv_s = unsafe { slice::from_raw_parts_mut(pivot, p) };
    let up_s = if up_len == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(up, up_len) }
    };
    let nlow_s = if nlow_len == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(next_low, nlow_len) }
    };
    let nup_s = if nup_len == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(next_up, nup_len) }
    };
    let mut work = rgsafemath_core::GthWork::new();
    match rgsafemath_core::gth_sym_eliminate_front(
        low_s, up_s, out_cols, piv_s, nlow_s, nup_s, &cfg, &mut work,
    ) {
        Ok(()) => RGSAFEMATH_OK,
        Err(e) => map_gth_error(e),
    }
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
    if p == 0 || nrhs == 0 {
        return RGSAFEMATH_OK;
    }
    if ld < p || ldb < p {
        return RGSAFEMATH_ERR_SHAPE;
    }
    let trans_e = match trans {
        0 => rgsafemath_core::TriTrans::NoTrans,
        1 => rgsafemath_core::TriTrans::Trans,
        _ => return RGSAFEMATH_ERR_INVALID_ARG,
    };
    let elem = core::mem::size_of::<f64>();
    let low_len = match prod_len(ld, p, elem) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let b_len = match prod_len(ldb, nrhs, elem) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let low_span = match f64_span(low, low_len) {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let piv_span = match f64_span(pivot, p) {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let b_span = match f64_span_mut(b, b_len) {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    if ranges_overlap(low_span, b_span) || ranges_overlap(piv_span, b_span) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let low_s = unsafe { slice::from_raw_parts(low, low_len) };
    let piv_s = unsafe { slice::from_raw_parts(pivot, p) };
    let b_s = unsafe { slice::from_raw_parts_mut(b, b_len) };
    let mut work = rgsafemath_core::TrsmWork::new();
    match rgsafemath_core::gth_solve_colmajor(
        low_s, p, ld, piv_s, b_s, nrhs, ldb, trans_e, &mut work,
    ) {
        Ok(()) => RGSAFEMATH_OK,
        Err(e) => map_gth_error(e),
    }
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
    if p == 0 || nrhs == 0 {
        return RGSAFEMATH_OK;
    }
    if ld < p || ldb < p {
        return RGSAFEMATH_ERR_SHAPE;
    }
    let elem = core::mem::size_of::<f64>();
    let low_len = match prod_len(ld, p, elem) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let b_len = match prod_len(ldb, nrhs, elem) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let low_span = match f64_span(low, low_len) {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let piv_span = match f64_span(pivot, p) {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let b_span = match f64_span_mut(b, b_len) {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    if ranges_overlap(low_span, b_span) || ranges_overlap(piv_span, b_span) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let low_s = unsafe { slice::from_raw_parts(low, low_len) };
    let piv_s = unsafe { slice::from_raw_parts(pivot, p) };
    let b_s = unsafe { slice::from_raw_parts_mut(b, b_len) };
    let mut work = rgsafemath_core::TrsmWork::new();
    match rgsafemath_core::gth_sym_solve_colmajor(low_s, p, ld, piv_s, b_s, nrhs, ldb, &mut work) {
        Ok(()) => RGSAFEMATH_OK,
        Err(e) => map_gth_error(e),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        RGSAFEMATH_ERR_INVALID_ARG, RGSAFEMATH_ERR_SHAPE, RGSAFEMATH_OK, RgsafemathSum2,
        rgsafemath_abi_version, rgsafemath_erfcx_deriv_slice, rgsafemath_exp_slice,
        rgsafemath_gram_upper_u64, rgsafemath_output_lattice_pack_residues, rgsafemath_ozaki2_dot,
        rgsafemath_sincospi_slice, rgsafemath_sum2_add, rgsafemath_welford_variance_pop,
    };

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
        let rc = unsafe { rgsafemath_exp_slice(same.as_ptr(), same.as_mut_ptr(), same.len()) };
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
        let rc = unsafe { rgsafemath_exp_slice(window.as_ptr(), window.as_mut_ptr().add(1), 3) };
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
}

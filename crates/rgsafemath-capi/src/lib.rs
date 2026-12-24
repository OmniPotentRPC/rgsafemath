// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Stable C11 ABI for `rgsafemath` (usable from C, C++20, Fortran 2008, Julia, etc.).

#![allow(clippy::missing_safety_doc)]

mod ordered;

use core::slice;
use rgsafemath_core::{
    CenterMode, DispatchPolicy, ExactGemmSelect, HardwareTopology, OzakiMode, ReproAcc, Sum2,
    TopologySource, atan_certified, beta_inc_certified, bf16_to_f64, blue_norm2_rows,
    centered_crt_gemm_i64, cospi_certified, csr_dot2_residual, dot_bf16_certified,
    dot_f16_certified, dot_k, dot2, dot2_dekker, dot2_seq, erf_certified, erfc_certified,
    erfcx_certified, exact_fma_ro, exact_gemm_dispatch_colmajor_into, exact_gemm_dispatch_into,
    exp_certified, expm1_certified, f16_to_f64, f64_to_bf16, f64_to_f16, fast_two_sum,
    gemm_bf16_certified, gemm_dot2, gemm_dot2_colmajor, gemm_exact_residual,
    gemm_exact_residual_colmajor, gemm_f16_certified, gemv_dot2, gemv_dot2_colmajor,
    global_dispatcher_reset, global_dispatcher_set_policy, goal_cert_gp_posterior,
    goal_cert_gp_posterior_colmajor, goal_cert_pcg_refine, goal_cert_pcg_refine_colmajor,
    gram_upper_f64_simd, gram_upper_ozaki_ii, gram_upper_u64, half_minus_atan_over_pi,
    lambert_w0_certified, lambert_wm1_certified, ln_beta_certified, ln_certified,
    ln_gamma_certified, ln1p_certified, log_add_exp_certified, log_sum_exp_certified,
    normal_cdf_certified, normal_isf_certified, normal_pdf_certified, normal_quantile_certified,
    normal_sf_certified, one_minus_sum, output_lattice_finalize_from_residues,
    output_lattice_mod_add_inplace, output_lattice_pack_residues, ozaki2_dot, ozaki2_gemm_into,
    ozaki2_gemm_into_colmajor, phi1_certified, phi2_certified, repro_dot, repro_sum,
    repro_sum_bf16, repro_sum_f16, sinpi_certified, student_t_cdf_certified,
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

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum2_add(acc: *mut RgsafemathSum2, x: f64) {
    if acc.is_null() || !acc.is_aligned() {
        return;
    }
    let state = unsafe { &mut *acc };
    let mut s = Sum2::from_parts(state.sum, state.comp);
    s.add(x);
    state.sum = s.raw_sum();
    state.comp = s.raw_comp();
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum2_add_prod(acc: *mut RgsafemathSum2, a: f64, b: f64) {
    if acc.is_null() || !acc.is_aligned() {
        return;
    }
    let state = unsafe { &mut *acc };
    let mut s = Sum2::from_parts(state.sum, state.comp);
    s.add_prod(a, b);
    state.sum = s.raw_sum();
    state.comp = s.raw_comp();
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum2_merge(dst: *mut RgsafemathSum2, other: RgsafemathSum2) {
    if dst.is_null() || !dst.is_aligned() {
        return;
    }
    let state = unsafe { &mut *dst };
    let mut s = Sum2::from_parts(state.sum, state.comp);
    s.merge(Sum2::from_parts(other.sum, other.comp));
    state.sum = s.raw_sum();
    state.comp = s.raw_comp();
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_sum2_value(acc: RgsafemathSum2) -> f64 {
    acc.sum + acc.comp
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
    dot2(xs, ys)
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
    /// Bitmask: bit0=avx512f, bit1=avx512vnni, bit2=avx2, bit3=fma, bit4=neon.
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
/// Modulus 256 is wrapping byte addition.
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

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_ln1p_certified(t: f64) -> f64 {
    ln1p_certified(t)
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
    if !lower.is_null() && !upper.is_null() && core::ptr::eq(lower, upper) {
        return;
    }
    let (lo, hi) = beta_inc_certified(a, b, x, y);
    if !lower.is_null() && lower.is_aligned() {
        unsafe { *lower = lo };
    }
    if !upper.is_null() && upper.is_aligned() {
        unsafe { *upper = hi };
    }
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
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::exp_certified_slice) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_erfcx_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    unsafe { map_f64_slice(xs, out, n, rgsafemath_core::erfcx_certified_slice) }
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

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sincospi(x: f64, s_out: *mut f64, c_out: *mut f64) {
    if !s_out.is_null() && !c_out.is_null() && core::ptr::eq(s_out, c_out) {
        return;
    }
    let (s, c) = rgsafemath_core::sincospi_certified(x);
    if !s_out.is_null() && s_out.is_aligned() {
        unsafe { *s_out = s };
    }
    if !c_out.is_null() && c_out.is_aligned() {
        unsafe { *c_out = c };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sincospi_slice(
    xs: *const f64,
    n: usize,
    s_out: *mut f64,
    c_out: *mut f64,
) {
    if n == 0 {
        return;
    }
    let x_span = match f64_span(xs, n) {
        Ok(span) => span,
        Err(_) => return,
    };
    let s_span = match f64_span_mut(s_out, n) {
        Ok(span) => span,
        Err(_) => return,
    };
    let c_span = match f64_span_mut(c_out, n) {
        Ok(span) => span,
        Err(_) => return,
    };
    if ranges_overlap(s_span, c_span) {
        return;
    }
    let overlap = ranges_overlap(x_span, s_span) || ranges_overlap(x_span, c_span);
    if overlap {
        let src = unsafe { slice::from_raw_parts(xs, n) }.to_vec();
        let mut s_tmp = vec![0.0; n];
        let mut c_tmp = vec![0.0; n];
        rgsafemath_core::sincospi_certified_slice(&src, &mut s_tmp, &mut c_tmp);
        unsafe {
            core::ptr::copy_nonoverlapping(s_tmp.as_ptr(), s_out, n);
            core::ptr::copy_nonoverlapping(c_tmp.as_ptr(), c_out, n);
        }
    } else {
        rgsafemath_core::sincospi_certified_slice(
            unsafe { slice::from_raw_parts(xs, n) },
            unsafe { slice::from_raw_parts_mut(s_out, n) },
            unsafe { slice::from_raw_parts_mut(c_out, n) },
        );
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sinhc_pair(x: f64, sinhc_out: *mut f64, e_out: *mut f64) {
    if !sinhc_out.is_null() && !e_out.is_null() && core::ptr::eq(sinhc_out, e_out) {
        return;
    }
    let (sh, e) = rgsafemath_core::sinhc_pair_certified(x);
    if !sinhc_out.is_null() && sinhc_out.is_aligned() {
        unsafe { *sinhc_out = sh };
    }
    if !e_out.is_null() && e_out.is_aligned() {
        unsafe { *e_out = e };
    }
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

/// Opaque lower factor of a shifted symmetric matrix.
pub struct RgsafemathSpdFactor {
    inner: rgsafemath_core::SpdFactor,
}

struct PivotOut {
    pivot: *mut usize,
    value: *mut f64,
    bound: *mut f64,
}

fn storage_order(order: i32) -> Result<rgsafemath_core::StorageOrder, i32> {
    match order {
        0 => Ok(rgsafemath_core::StorageOrder::RowMajor),
        1 => Ok(rgsafemath_core::StorageOrder::ColMajor),
        _ => Err(RGSAFEMATH_ERR_INVALID_ARG),
    }
}

fn spd_status(err: rgsafemath_core::SpdFactorError) -> i32 {
    match err {
        rgsafemath_core::SpdFactorError::Shape => RGSAFEMATH_ERR_SHAPE,
        rgsafemath_core::SpdFactorError::Pivot { .. } => RGSAFEMATH_ERR_PIVOT,
    }
}

fn store_pivot(err: rgsafemath_core::SpdFactorError, out: PivotOut) -> i32 {
    if let rgsafemath_core::SpdFactorError::Pivot {
        pivot,
        value,
        bound,
    } = err
    {
        unsafe {
            if !out.pivot.is_null() {
                if !out.pivot.is_aligned() {
                    return RGSAFEMATH_ERR_INVALID_ARG;
                }
                *out.pivot = pivot;
            }
            if !out.value.is_null() {
                if !out.value.is_aligned() {
                    return RGSAFEMATH_ERR_INVALID_ARG;
                }
                *out.value = value;
            }
            if !out.bound.is_null() {
                if !out.bound.is_aligned() {
                    return RGSAFEMATH_ERR_INVALID_ARG;
                }
                *out.bound = bound;
            }
        }
    }
    spd_status(err)
}

fn clear_handle(out: *mut *mut RgsafemathSpdFactor) {
    if !out.is_null() && out.is_aligned() {
        unsafe { *out = core::ptr::null_mut() };
    }
}

fn publish_factor(factor: rgsafemath_core::SpdFactor, out: *mut *mut RgsafemathSpdFactor) -> i32 {
    if out.is_null() || !out.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    unsafe {
        *out = Box::into_raw(Box::new(RgsafemathSpdFactor { inner: factor }));
    }
    RGSAFEMATH_OK
}

fn finish_factor(
    built: Result<rgsafemath_core::SpdFactor, rgsafemath_core::SpdFactorError>,
    out: *mut *mut RgsafemathSpdFactor,
    pivot: PivotOut,
) -> i32 {
    match built {
        Ok(factor) => publish_factor(factor, out),
        Err(err) => {
            clear_handle(out);
            store_pivot(err, pivot)
        }
    }
}

fn factor_ref<'a>(
    factor: *const RgsafemathSpdFactor,
) -> Result<&'a rgsafemath_core::SpdFactor, i32> {
    if factor.is_null() || !factor.is_aligned() {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    Ok(unsafe { &(*factor).inner })
}

/// A panic must not cross the ABI. The caller sees an invalid argument, or NaN
/// when the function returns a number, and no handle is published after a panic.
fn guard_status(body: impl FnOnce() -> i32) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(body))
        .unwrap_or(RGSAFEMATH_ERR_INVALID_ARG)
}

fn guard_f64(body: impl FnOnce() -> f64) -> f64 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)).unwrap_or(f64::NAN)
}

fn guard_usize(body: impl FnOnce() -> usize) -> usize {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)).unwrap_or(0)
}

/// A negative count is not a length. Overflow of a product is a shape error.
fn nonneg(n: isize) -> Result<usize, i32> {
    usize::try_from(n).map_err(|_| RGSAFEMATH_ERR_INVALID_ARG)
}

fn square_len(n: isize) -> Result<usize, i32> {
    let n = nonneg(n)?;
    n.checked_mul(n).ok_or(RGSAFEMATH_ERR_SHAPE)
}

fn rhs_index(
    order: rgsafemath_core::StorageOrder,
    n: usize,
    nrhs: usize,
    row: usize,
    column: usize,
) -> usize {
    match order {
        rgsafemath_core::StorageOrder::RowMajor => row * nrhs + column,
        rgsafemath_core::StorageOrder::ColMajor => column * n + row,
    }
}

fn copy_rhs(ptr: *const f64, len: usize) -> Result<Vec<f64>, i32> {
    let view = unsafe { view_f64(ptr, len) }?;
    Ok(view.to_vec())
}

/// One triangular substitution for each right-hand side. `src` is a private copy,
/// so `src` and `dst` may have aliased in the caller.
fn substitute(
    factor: &rgsafemath_core::SpdFactor,
    src: &[f64],
    dst: &mut [f64],
    nrhs: usize,
    order: rgsafemath_core::StorageOrder,
    forward: bool,
) -> Result<(), rgsafemath_core::SpdFactorError> {
    let n = factor.dimension();
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    let mut column = vec![0.0; n];
    let mut image = vec![0.0; n];
    for column_index in 0..nrhs {
        for row in 0..n {
            column[row] = src[rhs_index(order, n, nrhs, row, column_index)];
        }
        if forward {
            factor.forward(&column, &mut image)?;
        } else {
            factor.backward(&column, &mut image)?;
        }
        for row in 0..n {
            dst[rhs_index(order, n, nrhs, row, column_index)] = image[row];
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn spd_new_shift(
    a: *const f64,
    n: isize,
    order: i32,
    shift: f64,
    out: *mut *mut RgsafemathSpdFactor,
    out_pivot: *mut usize,
    out_value: *mut f64,
    out_bound: *mut f64,
) -> i32 {
    let pivot = PivotOut {
        pivot: out_pivot,
        value: out_value,
        bound: out_bound,
    };
    let order = match storage_order(order) {
        Ok(order) => order,
        Err(rc) => {
            clear_handle(out);
            return rc;
        }
    };
    let nn = match square_len(n) {
        Ok(nn) => nn,
        Err(rc) => {
            clear_handle(out);
            return rc;
        }
    };
    let matrix = match unsafe { view_f64(a, nn) } {
        Ok(matrix) => matrix,
        Err(rc) => {
            clear_handle(out);
            return rc;
        }
    };
    let width = nonneg(n).unwrap_or(0);
    finish_factor(
        rgsafemath_core::SpdFactor::factor_with_shift(matrix, width, order, shift),
        out,
        pivot,
    )
}

/// # Safety
/// `a` addresses `n * n` values when `n > 0`. `out` is writable. Pivot pointers
/// are either null or writable and aligned. A negative `n` is refused.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_new(
    a: *const f64,
    n: isize,
    order: i32,
    out: *mut *mut RgsafemathSpdFactor,
    out_pivot: *mut usize,
    out_value: *mut f64,
    out_bound: *mut f64,
) -> i32 {
    guard_status(|| unsafe {
        spd_new_shift(a, n, order, 0.0, out, out_pivot, out_value, out_bound)
    })
}

/// # Safety
/// Same as [`rgsafemath_spd_factor_new`].
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_new_shift(
    a: *const f64,
    n: isize,
    order: i32,
    shift: f64,
    out: *mut *mut RgsafemathSpdFactor,
    out_pivot: *mut usize,
    out_value: *mut f64,
    out_bound: *mut f64,
) -> i32 {
    guard_status(|| unsafe {
        spd_new_shift(a, n, order, shift, out, out_pivot, out_value, out_bound)
    })
}

/// # Safety
/// `shifts` addresses `n_shifts` values when `n_shifts > 0`. `out_shift` is
/// null or writable. The matrix follows [`rgsafemath_spd_factor_new`].
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_new_shifts(
    a: *const f64,
    n: isize,
    order: i32,
    shifts: *const f64,
    n_shifts: isize,
    out: *mut *mut RgsafemathSpdFactor,
    out_shift: *mut f64,
    out_pivot: *mut usize,
    out_value: *mut f64,
    out_bound: *mut f64,
) -> i32 {
    guard_status(|| unsafe {
        let pivot = PivotOut {
            pivot: out_pivot,
            value: out_value,
            bound: out_bound,
        };
        let order = match storage_order(order) {
            Ok(order) => order,
            Err(rc) => {
                clear_handle(out);
                return rc;
            }
        };
        let nn = match square_len(n) {
            Ok(nn) => nn,
            Err(rc) => {
                clear_handle(out);
                return rc;
            }
        };
        let count = match nonneg(n_shifts) {
            Ok(count) => count,
            Err(rc) => {
                clear_handle(out);
                return rc;
            }
        };
        let matrix = match view_f64(a, nn) {
            Ok(matrix) => matrix,
            Err(rc) => {
                clear_handle(out);
                return rc;
            }
        };
        let ladder = match view_f64(shifts, count) {
            Ok(ladder) => ladder,
            Err(rc) => {
                clear_handle(out);
                return rc;
            }
        };
        let width = nonneg(n).unwrap_or(0);
        match rgsafemath_core::SpdFactor::factor_with_shifts(matrix, width, order, ladder) {
            Ok((factor, shift)) => {
                if !out_shift.is_null() {
                    if !out_shift.is_aligned() {
                        clear_handle(out);
                        return RGSAFEMATH_ERR_INVALID_ARG;
                    }
                    *out_shift = shift;
                }
                publish_factor(factor, out)
            }
            Err(err) => {
                clear_handle(out);
                store_pivot(err, pivot)
            }
        }
    })
}

/// # Safety
/// Same as [`rgsafemath_spd_factor_new`]. A negative iteration count is refused.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_new_equilibrated(
    a: *const f64,
    n: isize,
    order: i32,
    shift: f64,
    max_iters: isize,
    tol: f64,
    out: *mut *mut RgsafemathSpdFactor,
    out_pivot: *mut usize,
    out_value: *mut f64,
    out_bound: *mut f64,
) -> i32 {
    guard_status(|| unsafe {
        let pivot = PivotOut {
            pivot: out_pivot,
            value: out_value,
            bound: out_bound,
        };
        let order = match storage_order(order) {
            Ok(order) => order,
            Err(rc) => {
                clear_handle(out);
                return rc;
            }
        };
        let nn = match square_len(n) {
            Ok(nn) => nn,
            Err(rc) => {
                clear_handle(out);
                return rc;
            }
        };
        let iters = match nonneg(max_iters) {
            Ok(iters) => iters,
            Err(rc) => {
                clear_handle(out);
                return rc;
            }
        };
        let matrix = match view_f64(a, nn) {
            Ok(matrix) => matrix,
            Err(rc) => {
                clear_handle(out);
                return rc;
            }
        };
        let width = nonneg(n).unwrap_or(0);
        finish_factor(
            rgsafemath_core::SpdFactor::factor_equilibrated(
                matrix, width, order, shift, iters, tol,
            ),
            out,
            pivot,
        )
    })
}

/// # Safety
/// `a` is writable for `n * n` values and is overwritten by `L`.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_new_into(
    a: *mut f64,
    n: isize,
    order: i32,
    out: *mut *mut RgsafemathSpdFactor,
    out_pivot: *mut usize,
    out_value: *mut f64,
    out_bound: *mut f64,
) -> i32 {
    guard_status(|| unsafe {
        let pivot = PivotOut {
            pivot: out_pivot,
            value: out_value,
            bound: out_bound,
        };
        let order = match storage_order(order) {
            Ok(order) => order,
            Err(rc) => {
                clear_handle(out);
                return rc;
            }
        };
        let nn = match square_len(n) {
            Ok(nn) => nn,
            Err(rc) => {
                clear_handle(out);
                return rc;
            }
        };
        let matrix = match view_f64_mut(a, nn) {
            Ok(matrix) => matrix,
            Err(rc) => {
                clear_handle(out);
                return rc;
            }
        };
        let width = nonneg(n).unwrap_or(0);
        finish_factor(
            rgsafemath_core::SpdFactor::factor_into(matrix, width, order),
            out,
            pivot,
        )
    })
}

/// # Safety
/// `factor` is null or a handle returned by a new function and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_free(factor: *mut RgsafemathSpdFactor) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !factor.is_null() && factor.is_aligned() {
            drop(unsafe { Box::from_raw(factor) });
        }
    }));
}

/// # Safety
/// `factor` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_dim(factor: *const RgsafemathSpdFactor) -> usize {
    guard_usize(|| factor_ref(factor).map(|f| f.dimension()).unwrap_or(0))
}

/// # Safety
/// `factor` is null or a live handle. A null handle returns `-1`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_order(factor: *const RgsafemathSpdFactor) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match factor_ref(factor) {
        Ok(factor) => match factor.order() {
            rgsafemath_core::StorageOrder::RowMajor => 0,
            rgsafemath_core::StorageOrder::ColMajor => 1,
        },
        Err(_) => -1,
    }))
    .unwrap_or(-1)
}

/// # Safety
/// `factor` is null or a live handle. A null handle returns NaN.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_shift(factor: *const RgsafemathSpdFactor) -> f64 {
    guard_f64(|| factor_ref(factor).map(|f| f.shift()).unwrap_or(f64::NAN))
}

/// # Safety
/// `out` addresses `n` values when the factor has a scale and `out` is non-null.
/// `out_present` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_scale(
    factor: *const RgsafemathSpdFactor,
    out: *mut f64,
    out_present: *mut i32,
) -> i32 {
    guard_status(|| unsafe {
        let factor = match factor_ref(factor) {
            Ok(factor) => factor,
            Err(rc) => return rc,
        };
        let present = match factor.scale() {
            Some(scale) => {
                if let Err(rc) = f64_span_mut(out, scale.len()) {
                    return rc;
                }
                if !scale.is_empty() {
                    core::ptr::copy_nonoverlapping(scale.as_ptr(), out, scale.len());
                }
                1
            }
            None => 0,
        };
        if !out_present.is_null() {
            if !out_present.is_aligned() {
                return RGSAFEMATH_ERR_INVALID_ARG;
            }
            *out_present = present;
        }
        RGSAFEMATH_OK
    })
}

/// # Safety
/// `out` addresses `n * n` writable values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_lower(
    factor: *const RgsafemathSpdFactor,
    out: *mut f64,
) -> i32 {
    guard_status(|| unsafe {
        let factor = match factor_ref(factor) {
            Ok(factor) => factor,
            Err(rc) => return rc,
        };
        let lower = factor.lower();
        if let Err(rc) = f64_span_mut(out, lower.len()) {
            return rc;
        }
        if !lower.is_empty() {
            core::ptr::copy_nonoverlapping(lower.as_ptr(), out, lower.len());
        }
        RGSAFEMATH_OK
    })
}

unsafe fn spd_triangular(
    factor: *const RgsafemathSpdFactor,
    src: *const f64,
    dst: *mut f64,
    nrhs: isize,
    order: i32,
    forward: bool,
) -> i32 {
    let factor = match factor_ref(factor) {
        Ok(factor) => factor,
        Err(rc) => return rc,
    };
    let nrhs = match nonneg(nrhs) {
        Ok(nrhs) => nrhs,
        Err(rc) => return rc,
    };
    let order = match storage_order(order) {
        Ok(order) => order,
        Err(rc) => return rc,
    };
    let need = match factor.dimension().checked_mul(nrhs) {
        Some(need) => need,
        None => return RGSAFEMATH_ERR_SHAPE,
    };
    let rhs = match copy_rhs(src, need) {
        Ok(rhs) => rhs,
        Err(rc) => return rc,
    };
    let out = match unsafe { view_f64_mut(dst, need) } {
        Ok(out) => out,
        Err(rc) => return rc,
    };
    match substitute(factor, &rhs, out, nrhs, order, forward) {
        Ok(()) => RGSAFEMATH_OK,
        Err(err) => spd_status(err),
    }
}

/// # Safety
/// `b` and `y` each address `n * nrhs` values in `order`. They may alias; `b` is copied first.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_forward(
    factor: *const RgsafemathSpdFactor,
    b: *const f64,
    y: *mut f64,
    nrhs: isize,
    order: i32,
) -> i32 {
    guard_status(|| unsafe { spd_triangular(factor, b, y, nrhs, order, true) })
}

/// # Safety
/// `y` and `x` each address `n * nrhs` values in `order`. They may alias; `y` is copied first.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_backward(
    factor: *const RgsafemathSpdFactor,
    y: *const f64,
    x: *mut f64,
    nrhs: isize,
    order: i32,
) -> i32 {
    guard_status(|| unsafe { spd_triangular(factor, y, x, nrhs, order, false) })
}

/// # Safety
/// `b` and `x` each address `n * nrhs` values. They may alias; `b` is copied first.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_solve(
    factor: *const RgsafemathSpdFactor,
    b: *const f64,
    x: *mut f64,
    nrhs: isize,
    order: i32,
) -> i32 {
    guard_status(|| unsafe {
        let factor = match factor_ref(factor) {
            Ok(factor) => factor,
            Err(rc) => return rc,
        };
        let nrhs = match nonneg(nrhs) {
            Ok(nrhs) => nrhs,
            Err(rc) => return rc,
        };
        let order = match storage_order(order) {
            Ok(order) => order,
            Err(rc) => return rc,
        };
        let need = match factor.dimension().checked_mul(nrhs) {
            Some(need) => need,
            None => return RGSAFEMATH_ERR_SHAPE,
        };
        let rhs = match copy_rhs(b, need) {
            Ok(rhs) => rhs,
            Err(rc) => return rc,
        };
        let dst = match view_f64_mut(x, need) {
            Ok(dst) => dst,
            Err(rc) => return rc,
        };
        match factor.solve(&rhs, dst, nrhs, order) {
            Ok(()) => RGSAFEMATH_OK,
            Err(err) => spd_status(err),
        }
    })
}

/// # Safety
/// `factor` is null or a live handle. A null handle returns NaN.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_log_det(factor: *const RgsafemathSpdFactor) -> f64 {
    guard_f64(|| factor_ref(factor).map(|f| f.log_det()).unwrap_or(f64::NAN))
}

/// # Safety
/// `out` addresses `n * n` writable values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_inverse(
    factor: *const RgsafemathSpdFactor,
    out: *mut f64,
    order: i32,
) -> i32 {
    guard_status(|| unsafe {
        let factor = match factor_ref(factor) {
            Ok(factor) => factor,
            Err(rc) => return rc,
        };
        let order = match storage_order(order) {
            Ok(order) => order,
            Err(rc) => return rc,
        };
        let nn = match factor.dimension().checked_mul(factor.dimension()) {
            Some(nn) => nn,
            None => return RGSAFEMATH_ERR_SHAPE,
        };
        let dst = match view_f64_mut(out, nn) {
            Ok(dst) => dst,
            Err(rc) => return rc,
        };
        match factor.inverse(dst, order) {
            Ok(()) => RGSAFEMATH_OK,
            Err(err) => spd_status(err),
        }
    })
}

/// # Safety
/// `out` is writable and aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_cond_one(
    factor: *const RgsafemathSpdFactor,
    out: *mut f64,
) -> i32 {
    guard_status(|| unsafe {
        let factor = match factor_ref(factor) {
            Ok(factor) => factor,
            Err(rc) => return rc,
        };
        if out.is_null() || !out.is_aligned() {
            return RGSAFEMATH_ERR_INVALID_ARG;
        }
        match factor.cond_one_norm() {
            Ok(cond) => {
                *out = cond;
                RGSAFEMATH_OK
            }
            Err(err) => spd_status(err),
        }
    })
}

/// # Safety
/// `out` is writable and aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_proved(
    factor: *const RgsafemathSpdFactor,
    out: *mut i32,
) -> i32 {
    guard_status(|| unsafe {
        let factor = match factor_ref(factor) {
            Ok(factor) => factor,
            Err(rc) => return rc,
        };
        if out.is_null() || !out.is_aligned() {
            return RGSAFEMATH_ERR_INVALID_ARG;
        }
        *out = if factor.proves_positive_definite() {
            1
        } else {
            0
        };
        RGSAFEMATH_OK
    })
}

/// # Safety
/// `out` is null or writable. `out_present` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_spd_factor_lambda_min_lower(
    factor: *const RgsafemathSpdFactor,
    out: *mut f64,
    out_present: *mut i32,
) -> i32 {
    guard_status(|| unsafe {
        let factor = match factor_ref(factor) {
            Ok(factor) => factor,
            Err(rc) => return rc,
        };
        match factor.lambda_min_lower() {
            Some(bound) => {
                if out.is_null() || !out.is_aligned() {
                    return RGSAFEMATH_ERR_INVALID_ARG;
                }
                *out = bound;
                if !out_present.is_null() {
                    if !out_present.is_aligned() {
                        return RGSAFEMATH_ERR_INVALID_ARG;
                    }
                    *out_present = 1;
                }
            }
            None => {
                if !out_present.is_null() {
                    if !out_present.is_aligned() {
                        return RGSAFEMATH_ERR_INVALID_ARG;
                    }
                    *out_present = 0;
                }
            }
        }
        RGSAFEMATH_OK
    })
}
#[cfg(test)]
mod tests {
    use super::{
        RGSAFEMATH_ERR_INVALID_ARG, RGSAFEMATH_ERR_SHAPE, RGSAFEMATH_OK, RgsafemathSum2,
        rgsafemath_abi_version, rgsafemath_erfcx_deriv_slice, rgsafemath_gram_upper_u64,
        rgsafemath_output_lattice_pack_residues, rgsafemath_ozaki2_dot, rgsafemath_sincospi_slice,
        rgsafemath_sum2_add, rgsafemath_welford_variance_pop,
    };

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
    fn spd_factor_reports_a_semidefinite_pivot_and_solves_a_definite_matrix() {
        let semi = [1.0, 1.0, 1.0, 1.0];
        let mut handle = core::ptr::dangling_mut::<super::RgsafemathSpdFactor>();
        let mut pivot = 9usize;
        let mut value = 3.0;
        let mut bound = 4.0;
        let rc = unsafe {
            super::rgsafemath_spd_factor_new(
                semi.as_ptr(),
                2,
                0,
                &mut handle,
                &mut pivot,
                &mut value,
                &mut bound,
            )
        };
        assert_eq!(rc, super::RGSAFEMATH_ERR_PIVOT);
        assert!(handle.is_null());
        assert_eq!((pivot, value, bound), (1, 0.0, 0.0));
        unsafe { super::rgsafemath_spd_factor_free(core::ptr::null_mut()) };
        let rc = unsafe {
            super::rgsafemath_spd_factor_new(
                semi.as_ptr(),
                -1,
                0,
                &mut handle,
                &mut pivot,
                &mut value,
                &mut bound,
            )
        };
        assert_eq!(rc, super::RGSAFEMATH_ERR_INVALID_ARG);

        let a = [4.0, 99.0, 2.0, 5.0];
        let rc = unsafe {
            super::rgsafemath_spd_factor_new(
                a.as_ptr(),
                2,
                0,
                &mut handle,
                &mut pivot,
                &mut value,
                &mut bound,
            )
        };
        assert_eq!(rc, RGSAFEMATH_OK);
        let mut x = [4.0, 2.0];
        let rc =
            unsafe { super::rgsafemath_spd_factor_solve(handle, x.as_ptr(), x.as_mut_ptr(), 1, 0) };
        assert_eq!(rc, RGSAFEMATH_OK);
        assert_eq!(x, [1.0, 0.0]);
        unsafe { super::rgsafemath_spd_factor_free(handle) };
    }
}

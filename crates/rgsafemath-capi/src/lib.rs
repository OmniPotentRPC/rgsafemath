// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Stable C11 ABI for `rgsafemath` (usable from C, C++20, Fortran 2008, Julia, etc.).

#![allow(clippy::missing_safety_doc)]

mod ordered;

use core::slice;
use rgsafemath_core::{
    CenterMode, DispatchPolicy, ExactGemmSelect, HardwareTopology, OzakiMode, ReproAcc, Sum2,
    TopologySource, atan_certified, bf16_to_f64, centered_crt_gemm_i64, cospi_certified,
    csr_dot2_residual, dot_bf16_certified, dot_f16_certified, dot_k, dot2, dot2_dekker, dot2_seq,
    erf_certified, erfc_certified, erfcx_certified, exact_fma_ro, exact_gemm_dispatch,
    exp_certified, expm1_certified, f16_to_f64, f64_to_bf16, f64_to_f16, fast_two_sum,
    gemm_bf16_certified, gemm_dot2, gemm_exact_residual, gemm_f16_certified, gemv_dot2,
    global_dispatcher_reset, global_dispatcher_set_policy, goal_cert_gp_posterior,
    goal_cert_pcg_refine, gram_upper_f64_simd, gram_upper_ozaki_ii, gram_upper_u64,
    half_minus_atan_over_pi, lambert_w0_certified, lambert_wm1_certified, ln_certified,
    ln1p_certified, log_add_exp_certified, log_sum_exp_certified, one_minus_sum,
    output_lattice_finalize_from_residues, output_lattice_mod_add_inplace,
    output_lattice_pack_residues, ozaki2_dot, ozaki2_gemm_into, phi1_certified, phi2_certified,
    repro_dot, repro_sum, repro_sum_bf16, repro_sum_f16, sinpi_certified, sum_bf16_certified,
    sum_f16_certified, sum_k, sum2, sum2_seq, two_prod, two_prod_fma, two_sum, unit_roundoff,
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
    if acc.is_null() {
        return;
    }
    // Safety: caller guarantees valid non-null mutable pointer.
    let state = unsafe { &mut *acc };
    let mut s = Sum2::from_parts(state.sum, state.comp);
    s.add(x);
    state.sum = s.raw_sum();
    state.comp = s.raw_comp();
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum2_add_prod(acc: *mut RgsafemathSum2, a: f64, b: f64) {
    if acc.is_null() {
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
    if dst.is_null() {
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
    // Safety: caller provides at least `n` valid `f64` elements.
    let slice = unsafe { slice::from_raw_parts(values, n) };
    sum2(slice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum2_seq(values: *const f64, n: usize) -> f64 {
    if n == 0 || values.is_null() {
        return 0.0;
    }
    let slice = unsafe { slice::from_raw_parts(values, n) };
    sum2_seq(slice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum_k(values: *const f64, n: usize, k: usize) -> f64 {
    if n == 0 || values.is_null() {
        return 0.0;
    }
    let slice = unsafe { slice::from_raw_parts(values, n) };
    sum_k(slice, k)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot2(x: *const f64, y: *const f64, n: usize) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return 0.0;
    }
    let xs = unsafe { slice::from_raw_parts(x, n) };
    let ys = unsafe { slice::from_raw_parts(y, n) };
    dot2(xs, ys)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot2_seq(x: *const f64, y: *const f64, n: usize) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return 0.0;
    }
    let xs = unsafe { slice::from_raw_parts(x, n) };
    let ys = unsafe { slice::from_raw_parts(y, n) };
    dot2_seq(xs, ys)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot2_dekker(x: *const f64, y: *const f64, n: usize) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return 0.0;
    }
    let xs = unsafe { slice::from_raw_parts(x, n) };
    let ys = unsafe { slice::from_raw_parts(y, n) };
    dot2_dekker(xs, ys)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_k(x: *const f64, y: *const f64, n: usize, k: usize) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return 0.0;
    }
    let xs = unsafe { slice::from_raw_parts(x, n) };
    let ys = unsafe { slice::from_raw_parts(y, n) };
    dot_k(xs, ys, k)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_gemv_dot2(
    a: *const f64,
    m: usize,
    k: usize,
    x: *const f64,
    out: *mut f64,
) -> i32 {
    if m == 0 {
        return RGSAFEMATH_OK;
    }
    if out.is_null() || (k > 0 && (a.is_null() || x.is_null())) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let a_s = if k == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(a, m * k) }
    };
    let x_s = if k == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(x, k) }
    };
    let out_s = unsafe { slice::from_raw_parts_mut(out, m) };
    gemv_dot2(a_s, m, k, x_s, out_s);
    RGSAFEMATH_OK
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
    if out.is_null() || (k > 0 && (a.is_null() || b.is_null())) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let a_s = if k == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(a, m * k) }
    };
    let b_s = if k == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(b, k * n) }
    };
    let out_s = unsafe { slice::from_raw_parts_mut(out, m * n) };
    gemm_dot2(a_s, b_s, m, k, n, out_s);
    RGSAFEMATH_OK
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
    match gemm_exact_residual(a, b, c, m, k, n, out) {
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
    let res = exact_gemm_dispatch(a_s, b_s, m, k, n, select);
    match res {
        Ok(vals) => {
            out_s.copy_from_slice(&vals);
            RGSAFEMATH_OK
        }
        Err(rgsafemath_core::DenseResidualError::Shape) => RGSAFEMATH_ERR_SHAPE,
        Err(rgsafemath_core::DenseResidualError::NonFinite) => RGSAFEMATH_ERR_INVALID_ARG,
    }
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

/// # Safety
/// When `len > 0`, `ptr` must address `len` readable values for `'a`.
unsafe fn view_f64<'a>(ptr: *const f64, len: usize) -> Result<&'a [f64], i32> {
    if len == 0 {
        return Ok(&[]);
    }
    let bytes = len
        .checked_mul(core::mem::size_of::<f64>())
        .ok_or(RGSAFEMATH_ERR_SHAPE)?;
    if ptr.is_null() || !ptr.is_aligned() || bytes > isize::MAX as usize {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

/// # Safety
/// When `len > 0`, `ptr` must address `len` readable values for `'a`.
unsafe fn view_i64<'a>(ptr: *const i64, len: usize) -> Result<&'a [i64], i32> {
    if len == 0 {
        return Ok(&[]);
    }
    let bytes = len
        .checked_mul(core::mem::size_of::<i64>())
        .ok_or(RGSAFEMATH_ERR_SHAPE)?;
    if ptr.is_null() || !ptr.is_aligned() || bytes > isize::MAX as usize {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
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

/// # Safety
/// `dst` must address `src.len()` writable `f64` values when `src` is nonempty.
unsafe fn store_f64(dst: *mut f64, src: &[f64]) -> i32 {
    if src.is_empty() {
        return RGSAFEMATH_OK;
    }
    if dst.is_null() || !dst.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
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
    if out_moduli.is_null() {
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
    if ol > 0
        && (out_hi.is_null() || out_lo.is_null() || !out_hi.is_aligned() || !out_lo.is_aligned())
    {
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
    if out_nmod.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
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
    unsafe { *out_nmod = nmod };
    if !out_lattice_exp.is_null() {
        unsafe { *out_lattice_exp = packed.plan.lattice_exp };
    }
    if !out_covered.is_null() {
        unsafe { *out_covered = i32::from(packed.covered) };
    }
    if !packed.covered {
        return RGSAFEMATH_OK;
    }
    let Some(mn) = m.checked_mul(n) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    let Some(need) = nmod.checked_mul(mn) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    if need != packed.packed.len() {
        return RGSAFEMATH_ERR_SHAPE;
    }
    if !out_packed.is_null() && packed_cap < need {
        return RGSAFEMATH_ERR_SHAPE;
    }
    if !out_moduli.is_null() && moduli_cap < nmod {
        return RGSAFEMATH_ERR_SHAPE;
    }
    if !out_moduli.is_null() && nmod > 0 && !out_moduli.is_aligned() {
        return RGSAFEMATH_ERR_INVALID_ARG;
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
    let acc = unsafe { slice::from_raw_parts_mut(acc, n) };
    let rhs = unsafe { slice::from_raw_parts(rhs, n) };
    output_lattice_mod_add_inplace(acc, rhs, modulus);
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
    if mn > 0 && (out.is_null() || !out.is_aligned()) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if nmod > 0 && (moduli.is_null() || !moduli.is_aligned() || packed.is_null()) {
        return RGSAFEMATH_ERR_INVALID_ARG;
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
    for ptr in [
        out_mean_center,
        out_mean_half_width,
        out_var_lo,
        out_var_hi,
        out_var_width,
    ] {
        if ptr.is_null() || !ptr.is_aligned() {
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
    let cert = match goal_cert_gp_posterior(k_s, b_s, x_s, noise_s, ks_s, n, m_rhs) {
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
    if out_rounds_used.is_null() || out_column_updates.is_null() || out_converged.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if n == 0 || m_rhs < 2 {
        return RGSAFEMATH_ERR_SHAPE;
    }
    let q = m_rhs - 1;
    for ptr in [
        out_mean_center,
        out_mean_half_width,
        out_var_lo,
        out_var_hi,
        out_var_width,
    ] {
        if ptr.is_null() || !ptr.is_aligned() {
            return RGSAFEMATH_ERR_INVALID_ARG;
        }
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
    let refined = match goal_cert_pcg_refine(
        k_s, sigma_s, l_s, b_s, ks_s, tau_mu, tau_var, max_rounds, n, m_rhs,
    ) {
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
    let indptr_s = unsafe { slice::from_raw_parts(indptr, m + 1) };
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
    let x_s = unsafe { slice::from_raw_parts(x, n_cols * rhs_cols) };
    let b_s = unsafe { slice::from_raw_parts(b, m * rhs_cols) };
    let out_r_s = unsafe { slice::from_raw_parts_mut(out_r, m * rhs_cols) };
    let out_abs_opt = if out_abs.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts_mut(out_abs, m * rhs_cols) })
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
    if out_val.is_null() || (n > 0 && (x.is_null() || y.is_null())) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let xs = if n == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(x, n) }
    };
    let ys = if n == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(y, n) }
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
    if m == 0 || n == 0 {
        return RGSAFEMATH_OK;
    }
    if out_val.is_null() || (k > 0 && (a.is_null() || b.is_null())) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let a_s = if k == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(a, m * k) }
    };
    let b_s = if k == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(b, k * n) }
    };
    let mode = if out_bound.is_null() {
        OzakiMode::Accurate
    } else {
        OzakiMode::Certified
    };
    let out_val_s = unsafe { slice::from_raw_parts_mut(out_val, m * n) };
    let out_bound_opt = if out_bound.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts_mut(out_bound, m * n) })
    };
    let _ = ozaki2_gemm_into(a_s, b_s, m, k, n, mode, out_val_s, out_bound_opt);
    RGSAFEMATH_OK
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
    if out_gram.is_null() || out_mean.is_null() || (n_rows > 0 && rows.is_null()) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let r_s = if n_rows == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(rows, n_rows * cols) }
    };
    let (g, m) = gram_upper_u64(r_s, cols);
    unsafe {
        slice::from_raw_parts_mut(out_gram, cols * cols).copy_from_slice(&g);
        slice::from_raw_parts_mut(out_mean, cols).copy_from_slice(&m);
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
    if out_gram.is_null() || out_mean.is_null() || (n_rows > 0 && rows.is_null()) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let r_s = if n_rows == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(rows, n_rows * cols) }
    };
    let (g, m) = gram_upper_f64_simd(r_s, cols);
    unsafe {
        slice::from_raw_parts_mut(out_gram, cols * cols).copy_from_slice(&g);
        slice::from_raw_parts_mut(out_mean, cols).copy_from_slice(&m);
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
    if out_gram.is_null() || out_mean.is_null() || (n_rows > 0 && rows.is_null()) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let r_s = if n_rows == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(rows, n_rows * cols) }
    };
    match gram_upper_ozaki_ii(r_s, cols) {
        Ok((g, m)) => {
            unsafe {
                slice::from_raw_parts_mut(out_gram, cols * cols).copy_from_slice(&g);
                slice::from_raw_parts_mut(out_mean, cols).copy_from_slice(&m);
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
    let ps = unsafe { slice::from_raw_parts(probs, n) };
    one_minus_sum(ps)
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
    let s = unsafe { slice::from_raw_parts(xs, n) };
    log_sum_exp_certified(s)
}

/* --- v0.3.0: Rank-invariant bit-exact superaccumulator (ReproAcc) --- */

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_repro_acc_init() -> ReproAcc {
    ReproAcc::new()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_acc_add(acc: *mut ReproAcc, x: f64) {
    if acc.is_null() {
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
    if acc.is_null() || n == 0 || xs.is_null() {
        return;
    }
    let s = unsafe { slice::from_raw_parts(xs, n) };
    unsafe { (*acc).add_slice(s) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_acc_add_prod(acc: *mut ReproAcc, a: f64, b: f64) {
    if acc.is_null() {
        return;
    }
    unsafe { (*acc).add_prod(a, b) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_acc_merge(dst: *mut ReproAcc, other: *const ReproAcc) {
    if dst.is_null() || other.is_null() {
        return;
    }
    unsafe { (*dst).merge(&*other) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_acc_finalize(acc: *const ReproAcc) -> f64 {
    if acc.is_null() {
        return 0.0;
    }
    unsafe { (*acc).finalize() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_sum(xs: *const f64, n: usize) -> f64 {
    if n == 0 || xs.is_null() {
        return 0.0;
    }
    let s = unsafe { slice::from_raw_parts(xs, n) };
    repro_sum(s)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_dot(x: *const f64, y: *const f64, n: usize) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return 0.0;
    }
    let xs = unsafe { slice::from_raw_parts(x, n) };
    let ys = unsafe { slice::from_raw_parts(y, n) };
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
    sum_f16_certified(unsafe { slice::from_raw_parts(bits, n) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum_bf16(bits: *const u16, n: usize) -> f64 {
    if n == 0 || bits.is_null() {
        return 0.0;
    }
    sum_bf16_certified(unsafe { slice::from_raw_parts(bits, n) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_sum_f16(bits: *const u16, n: usize) -> f64 {
    if n == 0 || bits.is_null() {
        return 0.0;
    }
    repro_sum_f16(unsafe { slice::from_raw_parts(bits, n) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_sum_bf16(bits: *const u16, n: usize) -> f64 {
    if n == 0 || bits.is_null() {
        return 0.0;
    }
    repro_sum_bf16(unsafe { slice::from_raw_parts(bits, n) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_f16(a: *const u16, b: *const u16, n: usize) -> f64 {
    if n == 0 || a.is_null() || b.is_null() {
        return 0.0;
    }
    let as_ = unsafe { slice::from_raw_parts(a, n) };
    let bs = unsafe { slice::from_raw_parts(b, n) };
    dot_f16_certified(as_, bs)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_bf16(a: *const u16, b: *const u16, n: usize) -> f64 {
    if n == 0 || a.is_null() || b.is_null() {
        return 0.0;
    }
    let as_ = unsafe { slice::from_raw_parts(a, n) };
    let bs = unsafe { slice::from_raw_parts(b, n) };
    dot_bf16_certified(as_, bs)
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
    if out.is_null() || (k > 0 && (a.is_null() || b.is_null())) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let as_ = if k == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(a, m * k) }
    };
    let bs = if k == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(b, k * n) }
    };
    let out_s = unsafe { slice::from_raw_parts_mut(out, m * n) };
    gemm_f16_certified(as_, bs, m, k, n, out_s);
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
    if out.is_null() || (k > 0 && (a.is_null() || b.is_null())) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let as_ = if k == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(a, m * k) }
    };
    let bs = if k == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(b, k * n) }
    };
    let out_s = unsafe { slice::from_raw_parts_mut(out, m * n) };
    gemm_bf16_certified(as_, bs, m, k, n, out_s);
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

unsafe fn dlpack_contiguous_numel(t: &DLTensor) -> Result<usize, i32> {
    if t.device.device_type != K_DL_CPU || t.dtype.lanes != 1 || t.ndim < 0 {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    let ndim = t.ndim as usize;
    if ndim == 0 {
        return Ok(1);
    }
    if t.shape.is_null() {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    let shape = unsafe { slice::from_raw_parts(t.shape, ndim) };
    let mut numel: usize = 1;
    for &d in shape {
        if d < 0 {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        numel = numel.checked_mul(d as usize).ok_or(RGSAFEMATH_ERR_SHAPE)?;
    }
    if !t.strides.is_null() && numel > 0 {
        let strides = unsafe { slice::from_raw_parts(t.strides, ndim) };
        let mut expected: i64 = 1;
        for i in (0..ndim).rev() {
            if shape[i] > 1 && strides[i] != expected {
                return Err(RGSAFEMATH_ERR_SHAPE);
            }
            expected *= shape[i];
        }
    }
    Ok(numel)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dlpack_sum2(tensor: *const DLTensor, out: *mut f64) -> i32 {
    if tensor.is_null() || out.is_null() {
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
    if t.data.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let base = unsafe { (t.data as *const u8).add(t.byte_offset as usize) };
    let val = match (t.dtype.code, t.dtype.bits) {
        (K_DL_FLOAT, 64) => sum2(unsafe { slice::from_raw_parts(base as *const f64, numel) }),
        (K_DL_FLOAT, 32) => {
            let s = unsafe { slice::from_raw_parts(base as *const f32, numel) };
            let mut acc = Sum2::new();
            for &x in s {
                acc.add(x as f64);
            }
            acc.value()
        }
        (K_DL_FLOAT, 16) => {
            sum_f16_certified(unsafe { slice::from_raw_parts(base as *const u16, numel) })
        }
        (K_DL_BFLOAT, 16) => {
            sum_bf16_certified(unsafe { slice::from_raw_parts(base as *const u16, numel) })
        }
        _ => return RGSAFEMATH_ERR_INVALID_ARG,
    };
    unsafe { *out = val };
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dlpack_repro_sum(
    tensor: *const DLTensor,
    out: *mut f64,
) -> i32 {
    if tensor.is_null() || out.is_null() {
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
    if t.data.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let base = unsafe { (t.data as *const u8).add(t.byte_offset as usize) };
    let val = match (t.dtype.code, t.dtype.bits) {
        (K_DL_FLOAT, 64) => repro_sum(unsafe { slice::from_raw_parts(base as *const f64, numel) }),
        (K_DL_FLOAT, 32) => {
            let s = unsafe { slice::from_raw_parts(base as *const f32, numel) };
            let mut acc = ReproAcc::new();
            for &x in s {
                acc.add(x as f64);
            }
            acc.finalize()
        }
        (K_DL_FLOAT, 16) => {
            repro_sum_f16(unsafe { slice::from_raw_parts(base as *const u16, numel) })
        }
        (K_DL_BFLOAT, 16) => {
            repro_sum_bf16(unsafe { slice::from_raw_parts(base as *const u16, numel) })
        }
        _ => return RGSAFEMATH_ERR_INVALID_ARG,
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
    if x.is_null() || y.is_null() || out.is_null() {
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
    if tx.data.is_null() || ty.data.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let bx = unsafe { (tx.data as *const u8).add(tx.byte_offset as usize) };
    let by = unsafe { (ty.data as *const u8).add(ty.byte_offset as usize) };
    let val = match (tx.dtype.code, tx.dtype.bits) {
        (K_DL_FLOAT, 64) => dot2(
            unsafe { slice::from_raw_parts(bx as *const f64, nx) },
            unsafe { slice::from_raw_parts(by as *const f64, nx) },
        ),
        (K_DL_FLOAT, 32) => {
            let sx = unsafe { slice::from_raw_parts(bx as *const f32, nx) };
            let sy = unsafe { slice::from_raw_parts(by as *const f32, nx) };
            let mut acc = Sum2::new();
            for i in 0..nx {
                acc.add_prod(sx[i] as f64, sy[i] as f64);
            }
            acc.value()
        }
        (K_DL_FLOAT, 16) => dot_f16_certified(
            unsafe { slice::from_raw_parts(bx as *const u16, nx) },
            unsafe { slice::from_raw_parts(by as *const u16, nx) },
        ),
        (K_DL_BFLOAT, 16) => dot_bf16_certified(
            unsafe { slice::from_raw_parts(bx as *const u16, nx) },
            unsafe { slice::from_raw_parts(by as *const u16, nx) },
        ),
        _ => return RGSAFEMATH_ERR_INVALID_ARG,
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
    if x.is_null() || y.is_null() || out.is_null() {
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
    if tx.data.is_null() || ty.data.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let bx = unsafe { (tx.data as *const u8).add(tx.byte_offset as usize) };
    let by = unsafe { (ty.data as *const u8).add(ty.byte_offset as usize) };
    let val = match (tx.dtype.code, tx.dtype.bits) {
        (K_DL_FLOAT, 64) => repro_dot(
            unsafe { slice::from_raw_parts(bx as *const f64, nx) },
            unsafe { slice::from_raw_parts(by as *const f64, nx) },
        ),
        (K_DL_FLOAT, 32) => {
            let sx = unsafe { slice::from_raw_parts(bx as *const f32, nx) };
            let sy = unsafe { slice::from_raw_parts(by as *const f32, nx) };
            let mut acc = ReproAcc::new();
            for i in 0..nx {
                acc.add_prod(sx[i] as f64, sy[i] as f64);
            }
            acc.finalize()
        }
        (K_DL_FLOAT, 16) => {
            let sx = unsafe { slice::from_raw_parts(bx as *const u16, nx) };
            let sy = unsafe { slice::from_raw_parts(by as *const u16, nx) };
            let mut acc = ReproAcc::new();
            for i in 0..nx {
                acc.add_prod(f16_to_f64(sx[i]), f16_to_f64(sy[i]));
            }
            acc.finalize()
        }
        (K_DL_BFLOAT, 16) => {
            let sx = unsafe { slice::from_raw_parts(bx as *const u16, nx) };
            let sy = unsafe { slice::from_raw_parts(by as *const u16, nx) };
            let mut acc = ReproAcc::new();
            for i in 0..nx {
                acc.add_prod(bf16_to_f64(sx[i]), bf16_to_f64(sy[i]));
            }
            acc.finalize()
        }
        _ => return RGSAFEMATH_ERR_INVALID_ARG,
    };
    unsafe { *out = val };
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dlpack_ozaki2_gemm(
    a: *const DLTensor,
    b: *const DLTensor,
    out_val: *mut f64,
    out_bound: *mut f64,
) -> i32 {
    if a.is_null() || b.is_null() || out_val.is_null() {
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
    if unsafe { dlpack_contiguous_numel(ta) }.is_err()
        || unsafe { dlpack_contiguous_numel(tb) }.is_err()
    {
        return RGSAFEMATH_ERR_SHAPE;
    }
    let sa = unsafe { slice::from_raw_parts(ta.shape, 2) };
    let sb = unsafe { slice::from_raw_parts(tb.shape, 2) };
    let (m, k) = (sa[0] as usize, sa[1] as usize);
    let (kb, n) = (sb[0] as usize, sb[1] as usize);
    if k != kb {
        return RGSAFEMATH_ERR_SHAPE;
    }
    let ba = unsafe { (ta.data as *const u8).add(ta.byte_offset as usize) as *const f64 };
    let bb = unsafe { (tb.data as *const u8).add(tb.byte_offset as usize) as *const f64 };
    unsafe { rgsafemath_ozaki2_gemm(ba, bb, m, k, n, out_val, out_bound) }
}

// ============================================================================
// Batched SIMD slice entry points (v0.4.0, AVX-512F / AVX2+FMA runtime dispatch)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exp_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    if n == 0 {
        return RGSAFEMATH_OK;
    }
    if xs.is_null() || out.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    rgsafemath_core::exp_certified_slice(unsafe { slice::from_raw_parts(xs, n) }, unsafe {
        slice::from_raw_parts_mut(out, n)
    });
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_erfcx_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    if n == 0 {
        return RGSAFEMATH_OK;
    }
    if xs.is_null() || out.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    rgsafemath_core::erfcx_certified_slice(unsafe { slice::from_raw_parts(xs, n) }, unsafe {
        slice::from_raw_parts_mut(out, n)
    });
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_phi1_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    if n == 0 {
        return RGSAFEMATH_OK;
    }
    if xs.is_null() || out.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    rgsafemath_core::phi1_certified_slice(unsafe { slice::from_raw_parts(xs, n) }, unsafe {
        slice::from_raw_parts_mut(out, n)
    });
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_phi2_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    if n == 0 {
        return RGSAFEMATH_OK;
    }
    if xs.is_null() || out.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    rgsafemath_core::phi2_certified_slice(unsafe { slice::from_raw_parts(xs, n) }, unsafe {
        slice::from_raw_parts_mut(out, n)
    });
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sinpi_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    if n == 0 {
        return RGSAFEMATH_OK;
    }
    if xs.is_null() || out.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    rgsafemath_core::sinpi_certified_slice(unsafe { slice::from_raw_parts(xs, n) }, unsafe {
        slice::from_raw_parts_mut(out, n)
    });
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_cospi_slice(xs: *const f64, out: *mut f64, n: usize) -> i32 {
    if n == 0 {
        return RGSAFEMATH_OK;
    }
    if xs.is_null() || out.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    rgsafemath_core::cospi_certified_slice(unsafe { slice::from_raw_parts(xs, n) }, unsafe {
        slice::from_raw_parts_mut(out, n)
    });
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sincospi(x: f64, s_out: *mut f64, c_out: *mut f64) {
    let (s, c) = rgsafemath_core::sincospi_certified(x);
    if !s_out.is_null() {
        unsafe { *s_out = s };
    }
    if !c_out.is_null() {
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
    if n == 0 || xs.is_null() || s_out.is_null() || c_out.is_null() {
        return;
    }
    rgsafemath_core::sincospi_certified_slice(
        unsafe { slice::from_raw_parts(xs, n) },
        unsafe { slice::from_raw_parts_mut(s_out, n) },
        unsafe { slice::from_raw_parts_mut(c_out, n) },
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sinhc_pair(x: f64, sinhc_out: *mut f64, e_out: *mut f64) {
    let (sh, e) = rgsafemath_core::sinhc_pair_certified(x);
    if !sinhc_out.is_null() {
        unsafe { *sinhc_out = sh };
    }
    if !e_out.is_null() {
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
    if x.is_null() {
        return f64::NAN;
    }
    rgsafemath_core::blue_norm2(unsafe { slice::from_raw_parts(x, n) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_angle_rad(x: *const f64, y: *const f64, n: usize) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return f64::NAN;
    }
    rgsafemath_core::angle_rad(unsafe { slice::from_raw_parts(x, n) }, unsafe {
        slice::from_raw_parts(y, n)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_acute_angle_rad(x: *const f64, y: *const f64, n: usize) -> f64 {
    if n == 0 || x.is_null() || y.is_null() {
        return f64::NAN;
    }
    rgsafemath_core::acute_angle_rad(unsafe { slice::from_raw_parts(x, n) }, unsafe {
        slice::from_raw_parts(y, n)
    })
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
    let angles = rgsafemath_core::subspace_angles_rad(
        unsafe { slice::from_raw_parts(q_a, m * pa) },
        unsafe { slice::from_raw_parts(q_b, m * pb) },
        m,
        pa,
        pb,
    );
    let k = pa.min(pb);
    if angles.len() != k {
        return RGSAFEMATH_ERR_SHAPE;
    }
    let out = unsafe { slice::from_raw_parts_mut(out_angles, k) };
    out.copy_from_slice(&angles);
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
    if xs.is_null() {
        return f64::NAN;
    }
    rgsafemath_core::fast_acc_sum(unsafe { slice::from_raw_parts(xs, n) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exact_sum_sign(xs: *const f64, n: usize) -> i8 {
    if n == 0 || xs.is_null() {
        return 0;
    }
    rgsafemath_core::exact_sum_sign(unsafe { slice::from_raw_parts(xs, n) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_fab_sum(xs: *const f64, n: usize, block_size: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    if xs.is_null() {
        return f64::NAN;
    }
    rgsafemath_core::fab_sum(unsafe { slice::from_raw_parts(xs, n) }, block_size)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_welford_variance_pop(
    xs: *const f64,
    n: usize,
    out_mean: *mut f64,
    out_var: *mut f64,
) -> i32 {
    if out_mean.is_null() || out_var.is_null() || (n > 0 && xs.is_null()) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let data = if n == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(xs, n) }
    };
    let st = rgsafemath_core::welford_stats(data);
    unsafe {
        *out_mean = st.mean;
        *out_var = st.variance_pop();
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
    if m == 0 || n == 0 || a.is_null() || out_dr.is_null() || out_dc.is_null() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (dr, dc) = rgsafemath_core::ruiz_equilibrate(
        unsafe { slice::from_raw_parts_mut(a, m * n) },
        m,
        n,
        max_iters,
        tol,
    );
    unsafe {
        slice::from_raw_parts_mut(out_dr, m).copy_from_slice(&dr);
        slice::from_raw_parts_mut(out_dc, n).copy_from_slice(&dc);
    }
    RGSAFEMATH_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_solve_quadratic_real(
    a: f64,
    b: f64,
    c: f64,
    out_r1: *mut f64,
    out_r2: *mut f64,
) -> i32 {
    if out_r1.is_null() || out_r2.is_null() {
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
    if coeffs.is_null() {
        return f64::NAN;
    }
    rgsafemath_core::comp_horner(unsafe { slice::from_raw_parts(coeffs, n_coeffs) }, x)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_comp_clenshaw(
    coeffs: *const f64,
    n: usize,
    x: f64,
    err_out: *mut f64,
) -> f64 {
    if n == 0 {
        if !err_out.is_null() {
            unsafe { *err_out = 0.0 };
        }
        return 0.0;
    }
    if coeffs.is_null() {
        if !err_out.is_null() {
            unsafe { *err_out = f64::NAN };
        }
        return f64::NAN;
    }
    let (val, err) = rgsafemath_core::comp_clenshaw(unsafe { slice::from_raw_parts(coeffs, n) }, x);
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
    if out_re.is_null() || out_im.is_null() {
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
    if out_c.is_null() || out_s.is_null() || out_r.is_null() {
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
    if m == 0 || k == 0 || q.is_null() {
        return 0;
    }
    rgsafemath_core::mgs2_reorthogonalize(unsafe { slice::from_raw_parts_mut(q, m * k) }, m, k)
}

#[cfg(test)]
mod tests {
    use super::rgsafemath_abi_version;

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
}

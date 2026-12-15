// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Stable C11 ABI for `rgsafemath` (usable from C, C++20, Fortran 2008, Julia, etc.).

#![allow(clippy::missing_safety_doc)]

use core::slice;
use rgsafemath_core::{
    OzakiMode, Sum2, atan_certified, cospi_certified, csr_dot2_residual, dot_k, dot2, dot2_dekker,
    dot2_seq, erf_certified, erfc_certified, erfcx_certified, exact_fma_ro, exp_certified,
    expm1_certified, fast_two_sum, gemm_dot2, gemv_dot2, gram_upper_f64_simd, gram_upper_ozaki_ii,
    gram_upper_u64, half_minus_atan_over_pi, lambert_w0_certified, lambert_wm1_certified,
    ln_certified, ln1p_certified, log_add_exp_certified, log_sum_exp_certified, one_minus_sum,
    ozaki2_dot, ozaki2_gemm, phi1_certified, phi2_certified, sinpi_certified, sum_k, sum2,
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
        major: 0,
        minor: 2,
        patch: 0,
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
    let res = ozaki2_gemm(a_s, b_s, m, k, n, mode);
    unsafe {
        slice::from_raw_parts_mut(out_val, m * n).copy_from_slice(&res.value);
        if let Some(ref bnd) = res.abs_bound {
            slice::from_raw_parts_mut(out_bound, m * n).copy_from_slice(bnd);
        }
    }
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

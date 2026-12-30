// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! C11 ABI bindings for certified Layer-1 numerical primitives:
//! - `division_cutoff_ge` (exact binary64 division threshold inversion)
//! - `affine_norm_sq_cmp` (exact full-range 3D affine squared-norm predicate)
//! - `exact_weighted_dot` (exact single-rounding `sum w_i x_i y_i`)
//! - `logdet_moment_bounds` (third-order scalar `ln det(I + E)` residual enclosure)
//! - `erfcx_moments_certified` and `erfcx_gap_certified` (jointly certified erfcx moments up to order 64)
//! - `row_abs_upper_cm`, `fma_residual_bound_cm`, and `inverse_residual_bound` (outward matrix residual envelopes)

use core::cmp::Ordering;
use core::slice;

use rgsafemath_core::{
    ERFCX_MOMENTS_MAX_ORDER, ResidualBoundError, ResidualDims, affine_norm_sq_cmp,
    division_cutoff_ge, erfcx_gap_certified, erfcx_moments_certified, exact_weighted_dot,
    fma_residual_bound_colmajor, inverse_residual_bound, logdet_moment_bounds,
    row_abs_upper_colmajor,
};

use crate::{
    RGSAFEMATH_ERR_INVALID_ARG, RGSAFEMATH_ERR_NOT_CONVERGED, RGSAFEMATH_ERR_RANGE,
    RGSAFEMATH_ERR_SHAPE, RGSAFEMATH_OK,
};

#[inline]
fn check_read<T>(ptr: *const T, len: usize) -> Result<(), i32> {
    if len == 0 {
        return Ok(());
    }
    let Some(bytes) = len.checked_mul(core::mem::size_of::<T>()) else {
        return Err(RGSAFEMATH_ERR_SHAPE);
    };
    if bytes > isize::MAX as usize || ptr.is_null() || !ptr.is_aligned() {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    if (ptr as usize).checked_add(bytes).is_none() {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    Ok(())
}

#[inline]
fn check_write<T>(ptr: *mut T, len: usize) -> Result<(), i32> {
    check_read(ptr.cast_const(), len)
}

#[inline]
unsafe fn read_slice<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], i32> {
    check_read(ptr, len)?;
    if len == 0 {
        Ok(&[])
    } else {
        // SAFETY: `check_read` verified pointer bounds and caller guarantees readable validity for `len` elements.
        Ok(unsafe { slice::from_raw_parts(ptr, len) })
    }
}

#[inline]
unsafe fn write_slice<'a, T>(ptr: *mut T, len: usize) -> Result<&'a mut [T], i32> {
    check_write(ptr, len)?;
    if len == 0 {
        Ok(&mut [])
    } else {
        // SAFETY: `check_write` verified pointer bounds and caller guarantees exclusive writable validity for `len` elements.
        Ok(unsafe { slice::from_raw_parts_mut(ptr, len) })
    }
}

#[inline]
fn map_residual_err(err: ResidualBoundError) -> i32 {
    match err {
        ResidualBoundError::Shape => RGSAFEMATH_ERR_SHAPE,
        ResidualBoundError::InvalidValue => RGSAFEMATH_ERR_INVALID_ARG,
        ResidualBoundError::NotContracting => RGSAFEMATH_ERR_NOT_CONVERGED,
        ResidualBoundError::Overflow => RGSAFEMATH_ERR_RANGE,
    }
}

/// Return the least binary64 `cut` satisfying `fl_RN(x / divisor) >= bound` for `x >= cut`.
#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_division_cutoff_ge(bound: f64, divisor: f64) -> f64 {
    division_cutoff_ge(bound, divisor)
}

/// Compare `||q - p + sum_j s[j] * h[j]||_2^2` against `radius^2` exactly.
///
/// `h` is column-major 3x3 (`[h00, h10, h20, h01, h11, h21, h02, h12, h22]`).
/// Writes `-1` (`<`), `0` (`==`), or `+1` (`>`) into `*out_cmp`.
///
/// # Safety
/// `p`, `q`, and `s` must point to 3 readable elements, `h` to 9 readable elements,
/// and `out_cmp` to 1 writable `i32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_affine_norm_sq_cmp(
    p: *const f64,
    q: *const f64,
    h: *const f64,
    s: *const i32,
    radius: f64,
    out_cmp: *mut i32,
) -> i32 {
    if check_read(p, 3).is_err()
        || check_read(q, 3).is_err()
        || check_read(h, 9).is_err()
        || check_read(s, 3).is_err()
        || check_write(out_cmp, 1).is_err()
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    // SAFETY: pointer validity and alignment were checked above; caller guarantees readability.
    let p_arr = unsafe { *(p as *const [f64; 3]) };
    // SAFETY: pointer validity and alignment were checked above; caller guarantees readability.
    let q_arr = unsafe { *(q as *const [f64; 3]) };
    // SAFETY: pointer validity and alignment were checked above; caller guarantees readability.
    let h_flat = unsafe { *(h as *const [f64; 9]) };
    let h_cols = [
        [h_flat[0], h_flat[1], h_flat[2]],
        [h_flat[3], h_flat[4], h_flat[5]],
        [h_flat[6], h_flat[7], h_flat[8]],
    ];
    // SAFETY: pointer validity and alignment were checked above; caller guarantees readability.
    let s_arr = unsafe { *(s as *const [i32; 3]) };
    let Some(ord) = affine_norm_sq_cmp(p_arr, q_arr, h_cols, s_arr, radius) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let code = match ord {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    };
    // SAFETY: `out_cmp` was validated for writing one `i32`.
    unsafe { out_cmp.write(code) };
    RGSAFEMATH_OK
}

/// Compute exact single-rounding weighted dot product `sum_i w[i] * a[i] * b[i]`.
///
/// # Safety
/// When `n > 0`, `a`, `b`, and `w` must point to `n` readable `f64` elements;
/// `out` must point to 1 writable `f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_exact_weighted_dot(
    a: *const f64,
    b: *const f64,
    w: *const f64,
    n: usize,
    out: *mut f64,
) -> i32 {
    if check_write(out, 1).is_err() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (Ok(sa), Ok(sb), Ok(sw)) = (
        // SAFETY: caller guarantees `a`, `b`, and `w` are readable for `n` elements.
        unsafe { read_slice(a, n) },
        // SAFETY: caller guarantees `b` is readable for `n` elements.
        unsafe { read_slice(b, n) },
        // SAFETY: caller guarantees `w` is readable for `n` elements.
        unsafe { read_slice(w, n) },
    ) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    let val = exact_weighted_dot(sa, sb, sw);
    // SAFETY: `out` was validated for writing one `f64`.
    unsafe { out.write(val) };
    RGSAFEMATH_OK
}

/// Compute outward third-order log-determinant residual moment bounds for `ln det(I + W)`.
///
/// # Safety
/// `out_lo` and `out_hi` must be distinct pointers each writable for one `f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_logdet_moment_bounds(
    trace_lo: f64,
    trace_hi: f64,
    sq_lo: f64,
    sq_hi: f64,
    rho: f64,
    out_lo: *mut f64,
    out_hi: *mut f64,
) -> i32 {
    if check_write(out_lo, 1).is_err() || check_write(out_hi, 1).is_err() || out_lo == out_hi {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let Some(iv) = logdet_moment_bounds(trace_lo, trace_hi, sq_lo, sq_hi, rho) else {
        return RGSAFEMATH_ERR_RANGE;
    };
    // SAFETY: `out_lo` and `out_hi` are distinct and validated for one writable `f64`.
    unsafe {
        out_lo.write(iv.lo);
        out_hi.write(iv.hi);
    }
    RGSAFEMATH_OK
}

/// Compute certified enclosures `[out_lo[j], out_hi[j]]` for `j = 0..=max_order`
/// of `F_j(x) = (-1)^j erfcx^(j)(x)` for `x >= 0` and `max_order <= 64`.
///
/// # Safety
/// `out_lo` and `out_hi` must point to distinct writable buffers of length `max_order + 1`.
/// When non-null, `out_method` must point to 1 writable `u32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_erfcx_moments_certified(
    x: f64,
    max_order: usize,
    out_lo: *mut f64,
    out_hi: *mut f64,
    out_method: *mut u32,
) -> i32 {
    if max_order > ERFCX_MOMENTS_MAX_ORDER {
        return RGSAFEMATH_ERR_RANGE;
    }
    let count = max_order + 1;
    // SAFETY: caller guarantees `out_lo` and `out_hi` are distinct writable buffers of `count` elements.
    let (Ok(slo), Ok(shi)) = (unsafe { write_slice(out_lo, count) }, unsafe {
        write_slice(out_hi, count)
    }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    if !out_method.is_null() && check_write(out_method, 1).is_err() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let Some(res) = erfcx_moments_certified(x, max_order) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    for j in 0..count {
        slo[j] = res.moments[j].lo;
        shi[j] = res.moments[j].hi;
    }
    if !out_method.is_null() {
        // SAFETY: `out_method` is non-null and validated for writing one `u32`.
        unsafe { out_method.write(res.method as u32) };
    }
    RGSAFEMATH_OK
}

/// Compute certified enclosure of the asymptotic gap `erfcx(x) - 1 / (sqrt(pi) x) < 0`
/// for `x > 0`.
///
/// # Safety
/// `out_lo` and `out_hi` must be distinct writable pointers for one `f64`.
/// When non-null, `out_method` must point to 1 writable `u32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_erfcx_gap_certified(
    x: f64,
    out_lo: *mut f64,
    out_hi: *mut f64,
    out_method: *mut u32,
) -> i32 {
    if check_write(out_lo, 1).is_err() || check_write(out_hi, 1).is_err() || out_lo == out_hi {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    if !out_method.is_null() && check_write(out_method, 1).is_err() {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let Some(res) = erfcx_gap_certified(x) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    // SAFETY: `out_lo` and `out_hi` are distinct and validated for one writable `f64`.
    unsafe {
        out_lo.write(res.interval.lo);
        out_hi.write(res.interval.hi);
    }
    if !out_method.is_null() {
        // SAFETY: `out_method` is non-null and validated for writing one `u32`.
        unsafe { out_method.write(res.method as u32) };
    }
    RGSAFEMATH_OK
}

/// Compute outward row-wise absolute sum upper bounds `row_out[i] >= sum_j |A[i, j]|`
/// for a column-major `m x k` matrix `A`.
///
/// # Safety
/// `a` must be readable for `m * k` elements and `row_out` must be writable for `m` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_row_abs_upper_cm(
    m: usize,
    k: usize,
    a: *const f64,
    row_out: *mut f64,
) -> i32 {
    let Some(mk) = m.checked_mul(k) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    // SAFETY: caller guarantees `a` is readable for `m * k` and `row_out` is writable for `m`.
    let (Ok(sa), Ok(srow)) = (unsafe { read_slice(a, mk) }, unsafe {
        write_slice(row_out, m)
    }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    match row_abs_upper_colmajor(m, k, sa, srow) {
        Ok(()) => RGSAFEMATH_OK,
        Err(err) => map_residual_err(err),
    }
}

/// Compute sequential FMA residual `R = C - A * B` (column-major) and outward
/// entrywise absolute error radii `E` using precomputed `row_abs >= |A| * 1`.
///
/// # Safety
/// `a`, `b`, `c`, and `row_abs` must be readable for `m * k`, `k * n`, `m * n`,
/// and `m` elements respectively; `r_out` and `e_out` must be distinct writable
/// buffers of length `m * n`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_fma_residual_bound_cm(
    m: usize,
    k: usize,
    n: usize,
    a: *const f64,
    b: *const f64,
    c: *const f64,
    row_abs: *const f64,
    r_out: *mut f64,
    e_out: *mut f64,
) -> i32 {
    let (Some(mk), Some(kn), Some(mn)) = (m.checked_mul(k), k.checked_mul(n), m.checked_mul(n))
    else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    if mn > 0 && r_out == e_out {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let (Ok(sa), Ok(sb), Ok(sc), Ok(srow), Ok(sr), Ok(se)) = (
        // SAFETY: caller guarantees `a` is readable for `m * k` elements.
        unsafe { read_slice(a, mk) },
        // SAFETY: caller guarantees `b` is readable for `k * n` elements.
        unsafe { read_slice(b, kn) },
        // SAFETY: caller guarantees `c` is readable for `m * n` elements.
        unsafe { read_slice(c, mn) },
        // SAFETY: caller guarantees `row_abs` is readable for `m` elements.
        unsafe { read_slice(row_abs, m) },
        // SAFETY: caller guarantees `r_out` is writable for `m * n` elements.
        unsafe { write_slice(r_out, mn) },
        // SAFETY: caller guarantees `e_out` is writable for `m * n` elements and distinct from `r_out`.
        unsafe { write_slice(e_out, mn) },
    ) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    match fma_residual_bound_colmajor(ResidualDims::new(m, k, n), sa, sb, sc, srow, sr, se) {
        Ok(()) => RGSAFEMATH_OK,
        Err(err) => map_residual_err(err),
    }
}

/// Certify `||I - A Z||_inf < 1` for row-major `n x n` matrices `A` and `Z`,
/// writing outward bounds on `||I - A Z||_inf`, `||Z||_inf`, and `||A^-1 - Z||_inf`.
///
/// # Safety
/// `a` and `z` must be readable for `n * n` elements; `out_r_inf`, `out_z_inf`,
/// and `out_inv_error` must each point to 1 writable `f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_inverse_residual_bound(
    n: usize,
    a: *const f64,
    z: *const f64,
    out_r_inf: *mut f64,
    out_z_inf: *mut f64,
    out_inv_error: *mut f64,
) -> i32 {
    let Some(nn) = n.checked_mul(n) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    if check_write(out_r_inf, 1).is_err()
        || check_write(out_z_inf, 1).is_err()
        || check_write(out_inv_error, 1).is_err()
    {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    // SAFETY: caller guarantees `a` and `z` are readable for `n * n` elements.
    let (Ok(sa), Ok(sz)) = (unsafe { read_slice(a, nn) }, unsafe { read_slice(z, nn) }) else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    match inverse_residual_bound(n, sa, sz) {
        Ok(res) => {
            // SAFETY: all three output pointers were validated for writing one `f64`.
            unsafe {
                out_r_inf.write(res.r_inf);
                out_z_inf.write(res.z_inf);
                out_inv_error.write(res.inv_error);
            }
            RGSAFEMATH_OK
        }
        Err(err) => map_residual_err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scimap_capi_smoke_and_null_guards() {
        let cut = rgsafemath_division_cutoff_ge(1.0, 3.0);
        assert!(cut / 3.0 >= 1.0);

        let p = [3.0, 4.0, 0.0];
        let q = [0.0, 0.0, 0.0];
        let h = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let s = [0i32, 0, 0];
        let mut cmp = 99i32;
        assert_eq!(
            unsafe {
                rgsafemath_affine_norm_sq_cmp(
                    p.as_ptr(),
                    q.as_ptr(),
                    h.as_ptr(),
                    s.as_ptr(),
                    5.0,
                    &mut cmp,
                )
            },
            RGSAFEMATH_OK
        );
        assert_eq!(cmp, 0);
        assert_eq!(
            unsafe {
                rgsafemath_affine_norm_sq_cmp(
                    core::ptr::null(),
                    q.as_ptr(),
                    h.as_ptr(),
                    s.as_ptr(),
                    5.0,
                    &mut cmp,
                )
            },
            RGSAFEMATH_ERR_INVALID_ARG
        );

        let a = [1.0e8, 1.0, -1.0e8];
        let b = [1.0e8, 2.0, 1.0e8];
        let w = [1.0, 3.0, 1.0];
        let mut dot = 0.0;
        assert_eq!(
            unsafe {
                rgsafemath_exact_weighted_dot(a.as_ptr(), b.as_ptr(), w.as_ptr(), 3, &mut dot)
            },
            RGSAFEMATH_OK
        );
        assert_eq!(dot, 6.0);

        let mut lo = 0.0;
        let mut hi = 0.0;
        assert_eq!(
            unsafe { rgsafemath_logdet_moment_bounds(0.1, 0.1, 0.01, 0.01, 0.2, &mut lo, &mut hi) },
            RGSAFEMATH_OK
        );
        assert!(lo <= hi);

        let mut mlo = [0.0; 9];
        let mut mhi = [0.0; 9];
        let mut meth = 99u32;
        assert_eq!(
            unsafe {
                rgsafemath_erfcx_moments_certified(
                    1.25,
                    8,
                    mlo.as_mut_ptr(),
                    mhi.as_mut_ptr(),
                    &mut meth,
                )
            },
            RGSAFEMATH_OK
        );
        assert!(mlo[8] > 0.0 && mlo[8] <= mhi[8]);

        assert_eq!(
            unsafe { rgsafemath_erfcx_gap_certified(1.25, &mut lo, &mut hi, &mut meth) },
            RGSAFEMATH_OK
        );
        assert!(hi < 0.0 && lo <= hi);

        let a2 = [4.0, 1.0, 1.0, 3.0];
        let z2 = [3.0 / 11.0, -1.0 / 11.0, -1.0 / 11.0, 4.0 / 11.0];
        let mut r_inf = 0.0;
        let mut z_inf = 0.0;
        let mut inv_err = 0.0;
        assert_eq!(
            unsafe {
                rgsafemath_inverse_residual_bound(
                    2,
                    a2.as_ptr(),
                    z2.as_ptr(),
                    &mut r_inf,
                    &mut z_inf,
                    &mut inv_err,
                )
            },
            RGSAFEMATH_OK
        );
        assert!(r_inf < 1e-13 && inv_err < 1e-13);

        let mut row_abs = [0.0; 2];
        assert_eq!(
            unsafe { rgsafemath_row_abs_upper_cm(2, 2, a2.as_ptr(), row_abs.as_mut_ptr()) },
            RGSAFEMATH_OK
        );
        assert!(row_abs[0] >= 5.0 && row_abs[1] >= 4.0);

        let id2 = [1.0, 0.0, 0.0, 1.0];
        let mut res = [0.0; 4];
        let mut err = [0.0; 4];
        assert_eq!(
            unsafe {
                rgsafemath_fma_residual_bound_cm(
                    2,
                    2,
                    2,
                    a2.as_ptr(),
                    z2.as_ptr(),
                    id2.as_ptr(),
                    row_abs.as_ptr(),
                    res.as_mut_ptr(),
                    err.as_mut_ptr(),
                )
            },
            RGSAFEMATH_OK
        );
        for i in 0..4 {
            assert!(res[i].abs() <= err[i] + 1e-14);
        }
    }
}

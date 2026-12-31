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

use rgsafemath_core::{
    ERFCX_MOMENTS_MAX_ORDER, ResidualBoundError, ResidualDims, affine_norm_sq_cmp,
    division_cutoff_ge, erfcx_gap_certified, erfcx_moments_certified, exact_weighted_dot,
    fma_residual_bound_colmajor, inverse_residual_bound, logdet_moment_bounds,
    row_abs_upper_colmajor,
};

use crate::buffers::{
    area, elem_span, optional_span, separate, status, store, store_optional, view, view_mut,
};
use crate::{
    RGSAFEMATH_ERR_INVALID_ARG, RGSAFEMATH_ERR_NOT_CONVERGED, RGSAFEMATH_ERR_RANGE,
    RGSAFEMATH_ERR_SHAPE,
};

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
    status(|| {
        separate(
            &[elem_span(out_cmp, 1)?],
            &[
                elem_span(p, 3)?,
                elem_span(q, 3)?,
                elem_span(h, 9)?,
                elem_span(s, 3)?,
            ],
        )?;
        let p_s = unsafe { view(p, 3) }?;
        let q_s = unsafe { view(q, 3) }?;
        let h_s = unsafe { view(h, 9) }?;
        let s_s = unsafe { view(s, 3) }?;
        let p_arr = [p_s[0], p_s[1], p_s[2]];
        let q_arr = [q_s[0], q_s[1], q_s[2]];
        let h_cols = [
            [h_s[0], h_s[1], h_s[2]],
            [h_s[3], h_s[4], h_s[5]],
            [h_s[6], h_s[7], h_s[8]],
        ];
        let s_arr = [s_s[0], s_s[1], s_s[2]];
        let ord = affine_norm_sq_cmp(p_arr, q_arr, h_cols, s_arr, radius)
            .ok_or(RGSAFEMATH_ERR_INVALID_ARG)?;
        let code = match ord {
            Ordering::Less => -1,
            Ordering::Equal => 0,
            Ordering::Greater => 1,
        };
        unsafe { store(out_cmp, &[code]) }
    })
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
    status(|| {
        separate(
            &[elem_span(out, 1)?],
            &[elem_span(a, n)?, elem_span(b, n)?, elem_span(w, n)?],
        )?;
        let sa = unsafe { view(a, n) }?;
        let sb = unsafe { view(b, n) }?;
        let sw = unsafe { view(w, n) }?;
        let val = exact_weighted_dot(sa, sb, sw);
        unsafe { store(out, &[val]) }
    })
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
    status(|| {
        separate(&[elem_span(out_lo, 1)?, elem_span(out_hi, 1)?], &[])?;
        let iv = logdet_moment_bounds(trace_lo, trace_hi, sq_lo, sq_hi, rho)
            .ok_or(RGSAFEMATH_ERR_RANGE)?;
        unsafe {
            store(out_lo, &[iv.lo])?;
            store(out_hi, &[iv.hi])
        }
    })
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
    status(|| {
        if max_order > ERFCX_MOMENTS_MAX_ORDER {
            return Err(RGSAFEMATH_ERR_RANGE);
        }
        let count = max_order + 1;
        separate(
            &[
                elem_span(out_lo, count)?,
                elem_span(out_hi, count)?,
                optional_span(out_method, 1)?,
            ],
            &[],
        )?;
        let res = erfcx_moments_certified(x, max_order).ok_or(RGSAFEMATH_ERR_INVALID_ARG)?;
        let slo = unsafe { view_mut(out_lo, count) }?;
        let shi = unsafe { view_mut(out_hi, count) }?;
        for j in 0..count {
            slo[j] = res.moments[j].lo;
            shi[j] = res.moments[j].hi;
        }
        unsafe { store_optional(out_method, &[res.method as u32]) }
    })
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
    status(|| {
        separate(
            &[
                elem_span(out_lo, 1)?,
                elem_span(out_hi, 1)?,
                optional_span(out_method, 1)?,
            ],
            &[],
        )?;
        let res = erfcx_gap_certified(x).ok_or(RGSAFEMATH_ERR_INVALID_ARG)?;
        unsafe {
            store(out_lo, &[res.interval.lo])?;
            store(out_hi, &[res.interval.hi])?;
            store_optional(out_method, &[res.method as u32])
        }
    })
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
    status(|| {
        let mk = area(m, k)?;
        separate(&[elem_span(row_out, m)?], &[elem_span(a, mk)?])?;
        let sa = unsafe { view(a, mk) }?;
        let srow = unsafe { view_mut(row_out, m) }?;
        row_abs_upper_colmajor(m, k, sa, srow).map_err(map_residual_err)
    })
}

/// Compute sequential FMA residual `R = C - A * B` (column-major) and outward
/// entrywise absolute error radii `E` using precomputed `row_abs >= |A| * 1`.
///
/// # Safety
/// `a`, `b`, `c`, and `row_abs` must be readable for `m * k`, `k * n`, `m * n`,
/// and `m` elements respectively; `r_out` and `e_out` must be distinct writable
/// buffers of length `m * n`.
#[allow(clippy::too_many_arguments)]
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
    status(|| {
        let mk = area(m, k)?;
        let kn = area(k, n)?;
        let mn = area(m, n)?;
        separate(
            &[elem_span(r_out, mn)?, elem_span(e_out, mn)?],
            &[
                elem_span(a, mk)?,
                elem_span(b, kn)?,
                elem_span(c, mn)?,
                elem_span(row_abs, m)?,
            ],
        )?;
        let sa = unsafe { view(a, mk) }?;
        let sb = unsafe { view(b, kn) }?;
        let sc = unsafe { view(c, mn) }?;
        let srow = unsafe { view(row_abs, m) }?;
        let sr = unsafe { view_mut(r_out, mn) }?;
        let se = unsafe { view_mut(e_out, mn) }?;
        fma_residual_bound_colmajor(ResidualDims::new(m, k, n), sa, sb, sc, srow, sr, se)
            .map_err(map_residual_err)
    })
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
    status(|| {
        let nn = area(n, n)?;
        separate(
            &[
                elem_span(out_r_inf, 1)?,
                elem_span(out_z_inf, 1)?,
                elem_span(out_inv_error, 1)?,
            ],
            &[elem_span(a, nn)?, elem_span(z, nn)?],
        )?;
        let sa = unsafe { view(a, nn) }?;
        let sz = unsafe { view(z, nn) }?;
        let res = inverse_residual_bound(n, sa, sz).map_err(map_residual_err)?;
        unsafe {
            store(out_r_inf, &[res.r_inf])?;
            store(out_z_inf, &[res.z_inf])?;
            store(out_inv_error, &[res.inv_error])
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RGSAFEMATH_OK;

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

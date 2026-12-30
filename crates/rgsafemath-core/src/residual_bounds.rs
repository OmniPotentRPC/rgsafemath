// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Generic outward-rounded matrix residual and Neumann inverse error bounds.
//!
//! Provides solver-free, domain-independent floating-point residual envelopes
//! intended as Layer-1 building blocks for downstream certified linear algebra:
//!
//! - [`row_abs_upper_colmajor`]: outward row-wise `|A| * 1` upper bounds for a
//!   column-major matrix `A`, cacheable across repeated right-hand sides.
//! - [`fma_residual_bound_colmajor`]: sequential explicit FMA residual
//!   `R = C - A * B` together with outward entrywise absolute error radii `E`.
//! - [`inverse_residual_bound`]: outward `||I - A Z||_inf` and Neumann-series
//!   inverse error bound
//!   `||A^-1 - Z||_inf <= ||Z||_inf ||I - A Z||_inf / (1 - ||I - A Z||_inf)`.

use alloc::vec::Vec;

use crate::eft::fma_f64;
use crate::elem::abs_f64;
use crate::outward::{add_up, div_up, mul_up, sub_down, sub_up};

const MAX_INNER_DIM: u64 = 1u64 << 32;
const MAX_INVERSE_DIM: usize = 46_340;
const SUBMIN: f64 = f64::from_bits(1);

/// Error returned by the outward matrix residual and inverse bound primitives.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidualBoundError {
    /// Incompatible slice lengths or unsupported dimensions.
    Shape,
    /// Non-finite input or negative entry where a nonnegative bound is required.
    InvalidValue,
    /// Neumann contraction failed (`||I - A Z||_inf >= 1`).
    NotContracting,
    /// Intermediate or final outward bound overflowed binary64 range.
    Overflow,
}

impl core::fmt::Display for ResidualBoundError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("incompatible residual-bound buffer lengths or dimensions"),
            Self::InvalidValue => f.write_str("non-finite or negative input in residual bound"),
            Self::NotContracting => {
                f.write_str("inverse residual is not contracting (||I - A Z||_inf >= 1)")
            }
            Self::Overflow => f.write_str("outward residual bound overflowed binary64 range"),
        }
    }
}

impl core::error::Error for ResidualBoundError {}

/// Certified infinity-norm residual and Neumann inverse error bound from
/// [`inverse_residual_bound`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InverseResidualBound {
    /// Outward upper bound on `||I - A Z||_inf`.
    pub r_inf: f64,
    /// Outward upper bound on `||Z||_inf`.
    pub z_inf: f64,
    /// Outward upper bound on `||A^-1 - Z||_inf <= z_inf * r_inf / (1 - r_inf)`.
    pub inv_error: f64,
}

#[inline]
fn gamma_sub(n: usize) -> Option<(f64, f64)> {
    if (n as u64) > MAX_INNER_DIM {
        return None;
    }
    let u = 0.5 * f64::EPSILON;
    let nu = mul_up(n as f64, u);
    let den = sub_down(1.0, nu);
    if den <= 0.0 || den.is_nan() {
        return None;
    }
    let gamma = div_up(nu, den);
    let sub = div_up(mul_up(n as f64, SUBMIN), den);
    if gamma.is_finite() && sub.is_finite() {
        Some((gamma, sub))
    } else {
        None
    }
}

#[inline(always)]
fn pos_upper(s: f64, gamma: f64, sub: f64) -> f64 {
    div_up(add_up(s, sub), sub_down(1.0, gamma))
}

/// Column-major matrix dimensions `(m, k, n)` for `R = C - A * B`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResidualDims {
    /// Row count of `A`, `C`, `R`, and `E`.
    pub m: usize,
    /// Shared inner dimension of `A` and `B`.
    pub k: usize,
    /// Column count of `B`, `C`, `R`, and `E`.
    pub n: usize,
}

impl ResidualDims {
    /// Construct a column-major residual dimension triple `(m, k, n)`.
    #[inline]
    #[must_use]
    pub const fn new(m: usize, k: usize, n: usize) -> Self {
        Self { m, k, n }
    }
}

/// Compute outward row-wise absolute sum upper bounds `row_out[i] >= sum_j |A[i, j]|`
/// for a column-major `m x k` matrix `A`.
///
/// The result can be cached across repeated query batches against the same
/// matrix `A`.
///
/// # Errors
/// Returns [`ResidualBoundError::Shape`] when `m * k` overflows or buffer
/// lengths do not match, [`ResidualBoundError::InvalidValue`] when `k` exceeds
/// the supported inner dimension or `a` contains a non-finite entry, and
/// [`ResidualBoundError::Overflow`] when an outward row sum overflows binary64.
pub fn row_abs_upper_colmajor(
    m: usize,
    k: usize,
    a: &[f64],
    row_out: &mut [f64],
) -> Result<(), ResidualBoundError> {
    let mk = m.checked_mul(k).ok_or(ResidualBoundError::Shape)?;
    if a.len() != mk || row_out.len() != m {
        return Err(ResidualBoundError::Shape);
    }
    let (gamma, sub) = gamma_sub(k).ok_or(ResidualBoundError::InvalidValue)?;
    row_out.fill(0.0);
    for j in 0..k {
        let col = &a[j * m..(j + 1) * m];
        for i in 0..m {
            let v = col[i];
            if !v.is_finite() {
                return Err(ResidualBoundError::InvalidValue);
            }
            row_out[i] += abs_f64(v);
        }
    }
    for r in row_out.iter_mut() {
        *r = pos_upper(*r, gamma, sub);
        if !r.is_finite() {
            return Err(ResidualBoundError::Overflow);
        }
    }
    Ok(())
}

/// Compute sequential explicit FMA residual `R = C - A * B` (column-major) and
/// outward entrywise absolute error radii `E` using precomputed
/// `row_abs >= |A| * 1`.
///
/// Dimensions are `A: (m, k)`, `B: (k, n)`, `C/R/E: (m, n)`, `row_abs: (m)`.
///
/// # Errors
/// Returns [`ResidualBoundError::Shape`] when dimensions overflow or slice
/// lengths disagree, [`ResidualBoundError::InvalidValue`] on negative or
/// non-finite inputs, and [`ResidualBoundError::Overflow`] when any residual
/// or radius overflows binary64.
pub fn fma_residual_bound_colmajor(
    dims: ResidualDims,
    a: &[f64],
    b: &[f64],
    c: &[f64],
    row_abs: &[f64],
    r_out: &mut [f64],
    e_out: &mut [f64],
) -> Result<(), ResidualBoundError> {
    let ResidualDims { m, k, n } = dims;
    let mk = m.checked_mul(k).ok_or(ResidualBoundError::Shape)?;
    let kn = k.checked_mul(n).ok_or(ResidualBoundError::Shape)?;
    let mn = m.checked_mul(n).ok_or(ResidualBoundError::Shape)?;
    if a.len() != mk
        || b.len() != kn
        || c.len() != mn
        || row_abs.len() != m
        || r_out.len() != mn
        || e_out.len() != mn
    {
        return Err(ResidualBoundError::Shape);
    }
    for &rv in row_abs {
        if rv < 0.0 || !rv.is_finite() {
            return Err(ResidualBoundError::InvalidValue);
        }
    }
    let (gamma, sub) = gamma_sub(k).ok_or(ResidualBoundError::InvalidValue)?;
    for j in 0..n {
        let b_col = &b[j * k..(j + 1) * k];
        let mut bmax = 0.0_f64;
        for &bv in b_col {
            let ab = abs_f64(bv);
            if !ab.is_finite() {
                return Err(ResidualBoundError::InvalidValue);
            }
            if ab > bmax {
                bmax = ab;
            }
        }
        let c_col = &c[j * m..(j + 1) * m];
        let r_col = &mut r_out[j * m..(j + 1) * m];
        let e_col = &mut e_out[j * m..(j + 1) * m];
        for i in 0..m {
            let cv = c_col[i];
            if !cv.is_finite() {
                return Err(ResidualBoundError::InvalidValue);
            }
            let scale = add_up(abs_f64(cv), mul_up(row_abs[i], bmax));
            let radius = add_up(mul_up(gamma, scale), sub);
            if !scale.is_finite() || !radius.is_finite() || !add_up(scale, radius).is_finite() {
                return Err(ResidualBoundError::Overflow);
            }
            r_col[i] = cv;
            e_col[i] = radius;
        }
        for l in 0..k {
            let v = -b_col[l];
            let a_col = &a[l * m..(l + 1) * m];
            for i in 0..m {
                r_col[i] = fma_f64(a_col[i], v, r_col[i]);
            }
        }
        for &rv in r_col.iter() {
            if !rv.is_finite() {
                return Err(ResidualBoundError::Overflow);
            }
        }
    }
    Ok(())
}

/// Certify `||I - A Z||_inf < 1` for row-major `n x n` matrices `A` and `Z`,
/// returning the outward Neumann inverse error bound
/// `||A^-1 - Z||_inf <= ||Z||_inf ||I - A Z||_inf / (1 - ||I - A Z||_inf)`.
///
/// Exploits row sparsity in `A` to tighten the per-row error factor `gamma`.
///
/// # Errors
/// Returns [`ResidualBoundError::Shape`] when `n` is zero, exceeds the maximum
/// dimension, or slice lengths disagree; [`ResidualBoundError::InvalidValue`]
/// on non-finite entries; [`ResidualBoundError::NotContracting`] when the
/// certified residual norm is at least `1`; and [`ResidualBoundError::Overflow`]
/// when intermediate or final bounds overflow binary64.
pub fn inverse_residual_bound(
    n: usize,
    a: &[f64],
    z: &[f64],
) -> Result<InverseResidualBound, ResidualBoundError> {
    if n == 0 || n > MAX_INVERSE_DIM {
        return Err(ResidualBoundError::Shape);
    }
    let nn = n.checked_mul(n).ok_or(ResidualBoundError::Shape)?;
    if a.len() != nn || z.len() != nn {
        return Err(ResidualBoundError::Shape);
    }

    let u = 0.5 * f64::EPSILON;
    let mut vals = Vec::with_capacity(n);
    let mut cols = Vec::with_capacity(n);
    let mut r_inf = 0.0_f64;
    let mut z_inf = 0.0_f64;

    for i in 0..n {
        vals.clear();
        cols.clear();
        let mut zn = 0.0_f64;
        for k in 0..n {
            let aik = a[i * n + k];
            let zik = z[i * n + k];
            if !aik.is_finite() || !zik.is_finite() {
                return Err(ResidualBoundError::InvalidValue);
            }
            if aik != 0.0 {
                vals.push(aik);
                cols.push(k);
            }
            zn = add_up(zn, abs_f64(zik));
        }
        if zn > z_inf {
            z_inf = zn;
        }
        let nz = vals.len();
        let tx = mul_up((2 * nz + 4) as f64, u);
        let g = div_up(tx, sub_down(1.0, tx));
        let g_den = sub_down(1.0, g);
        let under = mul_up((4 * nz + 16) as f64, SUBMIN);
        let mut rr = 0.0_f64;
        for j in 0..n {
            let mut s = 0.0_f64;
            let mut sa = 0.0_f64;
            for idx in 0..nz {
                let pr = vals[idx] * z[cols[idx] * n + j];
                s += pr;
                sa += abs_f64(pr);
            }
            if !s.is_finite() || !sa.is_finite() {
                return Err(ResidualBoundError::Overflow);
            }
            let er = add_up(mul_up(g, div_up(add_up(sa, under), g_den)), under);
            let mag = if i == j {
                sub_up(1.0, s).max(sub_up(s, 1.0))
            } else {
                abs_f64(s)
            };
            rr = add_up(rr, add_up(mag, er));
        }
        if rr > r_inf {
            r_inf = rr;
        }
    }

    if r_inf >= 1.0 || r_inf.is_nan() {
        return Err(ResidualBoundError::NotContracting);
    }
    let inv_error = div_up(mul_up(z_inf, r_inf), sub_down(1.0, r_inf));
    if !inv_error.is_finite() {
        return Err(ResidualBoundError::Overflow);
    }
    Ok(InverseResidualBound {
        r_inf,
        z_inf,
        inv_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact::gemm_exact_residual_colmajor;

    #[test]
    fn fma_residual_bound_encloses_exact_residual() {
        let a = [1.0e8, 1.0, 2.0, 3.0, -1.0e8, 4.0];
        let b = [1.0e8, 1.5, 1.0e8, 1.0, 2.0, 1.0];
        let c = [3.0, 1.0e8 + 4.5 + 4.0e8, 4.0, 11.0];

        let mut row_abs = [0.0; 2];
        row_abs_upper_colmajor(2, 3, &a, &mut row_abs).unwrap();
        assert!(row_abs[0] >= 2.0e8 + 2.0);
        assert!(row_abs[1] >= 8.0);

        let mut r = [0.0; 4];
        let mut e = [0.0; 4];
        fma_residual_bound_colmajor(
            ResidualDims::new(2, 3, 2),
            &a,
            &b,
            &c,
            &row_abs,
            &mut r,
            &mut e,
        )
        .unwrap();

        let mut r_exact = [0.0; 4];
        gemm_exact_residual_colmajor(&a, &b, &c, 2, 3, 2, &mut r_exact).unwrap();
        for i in 0..4 {
            assert!(
                (r[i] - r_exact[i]).abs() <= e[i],
                "idx={i}: |{} - {}| > {}",
                r[i],
                r_exact[i],
                e[i]
            );
        }
    }

    #[test]
    fn inverse_residual_bound_encloses_true_inverse_error() {
        let a = [4.0, 1.0, 1.0, 3.0];
        let z = [
            3.0 / 11.0 + 1.0e-5,
            -1.0 / 11.0,
            -1.0 / 11.0,
            4.0 / 11.0 - 2.0e-5,
        ];
        let bnd = inverse_residual_bound(2, &a, &z).unwrap();
        assert!(bnd.inv_error >= 2.0e-5);
        assert!(bnd.inv_error < 1.0e-4);

        let z_bad = [0.0, 0.0, 0.0, 0.0];
        assert_eq!(
            inverse_residual_bound(2, &a, &z_bad),
            Err(ResidualBoundError::NotContracting)
        );
    }
}

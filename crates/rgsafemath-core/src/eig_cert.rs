// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Certified symmetric generalized eigenpair refinement and SPD iterative refinement.
//!
//! Symmetric pencils `A x = lambda B x` (`B` SPD) are refined with an exact
//! 159-bit triple-product superaccumulator, a symmetrically equilibrated
//! bordered Newton step factored by Bunch-Kaufman `LDL^T`, and a posteriori
//! Weyl and Kato-Temple bounds. The Weyl radius is an upper bound of
//! `||r||_{B^{-1}} / sqrt(x^T B x)`, see the module `radius`. Kato-Temple
//! replaces it only for a complete eigen-set whose Weyl disks are pairwise
//! disjoint. Full-spectrum
//! Ogita-Aishima refinement and equilibrated SPD iterative refinement use the
//! same factor and the single-rounding residual from
//! [`crate::exact::gemm_exact_residual`].
//!
//! Layouts:
//! - `A` and `B` are full symmetric `n x n`, row-major. A symmetric matrix has
//!   the same entries in column-major order.
//! - Column-major `X` stores column `k` contiguously at `x[k * n..(k + 1) * n]`.
//! - Row-major `X` stores row `i` at `x[i * m..(i + 1) * m]`.

#![allow(
    clippy::cognitive_complexity,
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord
)]

use crate::cert::decode_f64;
use crate::eft::{Sum2, fma_f64, unit_roundoff};
use crate::elem::exp_certified;
use crate::environment::in_default;
use crate::exact::{
    DenseResidualError, FULL_BASE, FULL_LIMBS, add_shifted, gemm_exact_residual, round_signed,
};
use crate::power::hypot_certified;
use crate::repro::ReproAcc;
use crate::residual_bounds::inverse_residual_bound;
use crate::siam::{blue_norm2, ldexp_f64, sqrt_f64};
use crate::spd::{SpdFactor as DenseSpdFactor, StorageOrder};
use crate::wide_sum::exact_weighted_dot;
use alloc::{vec, vec::Vec};

mod factor;
mod radius;
mod skew;

use factor::{SpdFactor, factor_spd};
use radius::Radii;
pub(crate) use skew::{add_skew, is_symmetric};

/// Limbs of the signed superaccumulator for a product of three binary64 values.
///
/// `100 * 64 = 6400` bits. With [`TRIPLE_BASE`] this covers every finite
/// `a * b * c`, including three subnormals and three `f64::MAX` values, and
/// leaves more than 100 bits of headroom above the largest product.
pub const TRIPLE_LIMBS: usize = 100;

/// Lowest bit of [`TRIPLE_LIMBS`], `3 * (-1074)`.
pub(crate) const TRIPLE_BASE: i32 = -3222;

/// Errors from certified symmetric GEV and SPD refinement.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExactGevError {
    /// Buffer lengths are incompatible with `n` and `m`.
    Shape,
    /// A matrix, vector, eigenvalue, or tolerance is not finite.
    NonFinite,
    /// A `B`-inner product or a diagonal pivot is not strictly positive.
    NonPositiveOverlap,
    /// Equilibrated Cholesky (or `B`-orthonormalization) broke down at this column.
    PivotBreakdown(usize),
    /// The bordered symmetric indefinite factor has a zero pivot.
    NotConverged,
}

impl core::fmt::Display for ExactGevError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("incompatible dimensions for certified symmetric GEV"),
            Self::NonFinite => f.write_str("certified symmetric GEV requires finite inputs"),
            Self::NonPositiveOverlap => {
                f.write_str("B-inner product or diagonal overlap is not strictly positive")
            }
            Self::PivotBreakdown(idx) => {
                f.write_fmt(format_args!("SPD pivot breakdown at column {idx}"))
            }
            Self::NotConverged => {
                f.write_str("bordered eigen-correction hit a zero symmetric pivot")
            }
        }
    }
}

impl core::error::Error for ExactGevError {}

/// Certified refinement summary for a symmetric definite pencil.
#[derive(Clone, Debug, PartialEq)]
pub struct GevRefineReport {
    /// Newton or Ogita-Aishima iterations actually applied.
    pub iters_used: usize,
    /// Largest relative residual after the final Rayleigh update.
    pub max_rel_residual: f64,
    /// Largest `|x_i^T B x_j - delta_ij|` on the returned basis.
    pub max_b_orth_err: f64,
    /// For each column a number that is proven to be no less than the distance between `lambda`
    /// and the nearest eigenvalue: `||r||_{B^{-1}} / sqrt(x^T B x)` and all rounding errors.
    ///
    /// It is infinite if the residual overflows, or if there is no proof that `B` is positive
    /// definite. For matrices that are not symmetric, it is about the eigenvalues of their
    /// symmetric parts.
    pub weyl_eig_bounds: Vec<f64>,
    /// Recentered Kato-Temple bound for each column, for the same distance. Falls back to the
    /// Weyl bound when the spectrum or exact Rayleigh center cannot be isolated.
    pub kato_temple_bounds: Vec<f64>,
    /// Every column meets `tol` and the normalization test.
    pub converged: bool,
}

#[derive(Clone, Copy)]
struct Pivot {
    k: usize,
    two: bool,
    partner: usize,
}

#[inline]
fn map_dense(err: DenseResidualError) -> ExactGevError {
    match err {
        DenseResidualError::Shape => ExactGevError::Shape,
        DenseResidualError::NonFinite => ExactGevError::NonFinite,
    }
}

#[inline]
fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite())
}

#[inline]
fn square_len(n: usize) -> Result<usize, ExactGevError> {
    n.checked_mul(n).ok_or(ExactGevError::Shape)
}

fn check_pair(a: &[f64], b: &[f64], n: usize) -> Result<(), ExactGevError> {
    let nn = square_len(n)?;
    if a.len() != nn || b.len() != nn {
        return Err(ExactGevError::Shape);
    }
    if !all_finite(a) || !all_finite(b) {
        return Err(ExactGevError::NonFinite);
    }
    Ok(())
}

fn check_tol(tol: f64) -> Result<(), ExactGevError> {
    if tol.is_finite() && tol >= 0.0 {
        Ok(())
    } else {
        Err(ExactGevError::NonFinite)
    }
}

/// Add the exact product `a * b` into a superaccumulator whose bit 0 is `2^base`.
#[inline]
fn add_exact_prod<const N: usize>(acc: &mut [u64; N], a: f64, b: f64, base: i32) {
    if a == 0.0 || b == 0.0 {
        return;
    }
    let (neg_a, m_a, e_a) = decode_f64(a);
    let (neg_b, m_b, e_b) = decode_f64(b);
    if m_a == 0 || m_b == 0 {
        return;
    }
    let prod = u128::from(m_a) * u128::from(m_b);
    debug_assert!(prod < (1_u128 << 126));
    let shift_i = e_a + e_b - base;
    debug_assert!(shift_i >= 0);
    let term = if neg_a ^ neg_b {
        -(prod as i128)
    } else {
        prod as i128
    };
    add_shifted(acc, term, shift_i as usize);
}

/// Add the exact product `a * b * c` into the triple-product accumulator.
///
/// `m_a * m_b` is split into two 53-bit chunks so each chunk times `m_c`
/// fits in a signed 128-bit word (`53 + 53 = 106`).
#[inline]
pub(crate) fn add_exact_triple(acc: &mut [u64; TRIPLE_LIMBS], a: f64, b: f64, c: f64) {
    add_exact_triple_exp(acc, a, b, c, 0);
}

/// Add `2 * a * b * c` by lifting the product exponent one bit.
///
/// The limb adder is exact integer arithmetic, so one shifted add matches two
/// identical triple products and the final single rounding is unchanged.
#[inline]
fn add_exact_triple_twice(acc: &mut [u64; TRIPLE_LIMBS], a: f64, b: f64, c: f64) {
    add_exact_triple_exp(acc, a, b, c, 1);
}

#[inline]
fn add_exact_triple_exp(acc: &mut [u64; TRIPLE_LIMBS], a: f64, b: f64, c: f64, extra_exp: i32) {
    if a == 0.0 || b == 0.0 || c == 0.0 {
        return;
    }
    let (neg_a, m_a, e_a) = decode_f64(a);
    let (neg_b, m_b, e_b) = decode_f64(b);
    let (neg_c, m_c, e_c) = decode_f64(c);
    if m_a == 0 || m_b == 0 || m_c == 0 {
        return;
    }
    let ab = u128::from(m_a) * u128::from(m_b);
    let ab_lo = ab & ((1_u128 << 53) - 1);
    let ab_hi = ab >> 53;
    let p_lo = ab_lo * u128::from(m_c);
    let p_hi = ab_hi * u128::from(m_c);
    debug_assert!(p_lo < (1_u128 << 126) && p_hi < (1_u128 << 126));
    let neg = neg_a ^ neg_b ^ neg_c;
    let shift_lo_i = e_a + e_b + e_c + extra_exp - TRIPLE_BASE;
    debug_assert!(shift_lo_i >= 0);
    let shift_lo = shift_lo_i as usize;
    let s_lo = if neg { -(p_lo as i128) } else { p_lo as i128 };
    add_shifted(acc, s_lo, shift_lo);
    if p_hi != 0 {
        let s_hi = if neg { -(p_hi as i128) } else { p_hi as i128 };
        add_shifted(acc, s_hi, shift_lo + 53);
    }
}

#[inline]
pub(crate) fn add_f64_triple(acc: &mut [u64; TRIPLE_LIMBS], x: f64) {
    if x == 0.0 {
        return;
    }
    let (neg, m, e) = decode_f64(x);
    if m == 0 {
        return;
    }
    let shift_i = e - TRIPLE_BASE;
    debug_assert!(shift_i >= 0);
    let term = if neg { -i128::from(m) } else { i128::from(m) };
    add_shifted(acc, term, shift_i as usize);
}

/// Exact `x^T M x` into `acc`.
///
/// The diagonal is accumulated once. An off-diagonal pair stored as the same
/// bits is one product with exponent `+1` (`2 * x_i M_ij x_j`). Different
/// bits are both accumulated, so the single rounding matches the full sum.
fn accumulate_symmetric_quad(acc: &mut [u64; TRIPLE_LIMBS], mat: &[f64], x: &[f64], n: usize) {
    for i in 0..n {
        let xi = x[i];
        if xi == 0.0 {
            continue;
        }
        let row = i * n;
        let aii = mat[row + i];
        if aii != 0.0 {
            add_exact_triple(acc, xi, aii, xi);
        }
        for j in (i + 1)..n {
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            let aij = mat[row + j];
            let aji = mat[j * n + i];
            if aij.to_bits() == aji.to_bits() && aij != 0.0 {
                add_exact_triple_twice(acc, xi, aij, xj);
            } else if aij.to_bits() != aji.to_bits() {
                if aij != 0.0 {
                    add_exact_triple(acc, xi, aij, xj);
                }
                if aji != 0.0 {
                    add_exact_triple(acc, xj, aji, xi);
                }
            }
        }
    }
}

fn accum_quad(mat: &[f64], x: &[f64], n: usize) -> [u64; TRIPLE_LIMBS] {
    let mut acc = [0_u64; TRIPLE_LIMBS];
    accumulate_symmetric_quad(&mut acc, mat, x, n);
    acc
}

fn acc_is_negative(acc: &[u64; TRIPLE_LIMBS]) -> bool {
    acc[TRIPLE_LIMBS - 1] >> 63 != 0
}

/// `floor(log2(|value|))` of a nonnegative superaccumulator, or `None` if it is zero.
fn acc_floor_log2(acc: &[u64; TRIPLE_LIMBS]) -> Option<i32> {
    debug_assert!(!acc_is_negative(acc));
    let top = acc.iter().rposition(|&word| word != 0)?;
    let bit_len = top * 64 + (64 - acc[top].leading_zeros() as usize);
    Some(TRIPLE_BASE + (bit_len as i32) - 1)
}

/// Single rounding of `xAx / xBx` from the exact quadratic forms.
///
/// Rounding each form on its own maps an underflowed product to zero and an
/// overflowed product to infinity, so a moderate quotient such as `2^{-150}`
/// becomes `0 / subnormal`. Both forms are scaled by the denominator's
/// leading power of two before the only division.
fn rayleigh_quotient(
    xax: [u64; TRIPLE_LIMBS],
    xbx: [u64; TRIPLE_LIMBS],
) -> Result<f64, ExactGevError> {
    if acc_is_negative(&xbx) || xbx.iter().all(|&word| word == 0) {
        return Err(ExactGevError::NonPositiveOverlap);
    }
    let Some(eb) = acc_floor_log2(&xbx) else {
        return Err(ExactGevError::NonPositiveOverlap);
    };
    let xax_s = round_signed(xax, TRIPLE_BASE - eb);
    let xbx_s = round_signed(xbx, TRIPLE_BASE - eb);
    if !xbx_s.is_finite() || xbx_s <= 0.0 {
        return Err(ExactGevError::NonPositiveOverlap);
    }
    let lambda = xax_s / xbx_s;
    if lambda.is_finite() {
        Ok(lambda)
    } else {
        Err(ExactGevError::NonFinite)
    }
}

/// Replace `x` by `x / sqrt(x^T B x)` using the exact overlap exponent.
///
/// The scale is applied as a power-of-two `ldexp` plus a mantissa in `[1, 2)`,
/// so a factor such as `2^{1100}` still normalizes a vector whose entries
/// survive, even though that factor is not itself a finite `f64`.
fn normalize_by_overlap(x: &mut [f64], xbx: [u64; TRIPLE_LIMBS]) -> Result<(), ExactGevError> {
    if acc_is_negative(&xbx) || xbx.iter().all(|&word| word == 0) {
        return Err(ExactGevError::NonPositiveOverlap);
    }
    let Some(eb) = acc_floor_log2(&xbx) else {
        return Err(ExactGevError::NonPositiveOverlap);
    };
    let xbx_s = round_signed(xbx, TRIPLE_BASE - eb);
    if !xbx_s.is_finite() || xbx_s <= 0.0 {
        return Err(ExactGevError::NonPositiveOverlap);
    }
    let root = sqrt_f64(xbx_s);
    if !root.is_finite() || root <= 0.0 {
        return Err(ExactGevError::NonFinite);
    }
    let mut mant = 1.0 / root;
    if eb.rem_euclid(2) == 1 {
        mant /= sqrt_f64(2.0);
    }
    // `mant` is in `[0.5, 1]`. A finite entry times that factor stays finite,
    // so an upward `ldexp` can be applied after the multiply and a downward
    // `ldexp` before it, without a split that overflows a representable result.
    if !mant.is_finite() || mant <= 0.0 {
        return Err(ExactGevError::NonFinite);
    }
    let shift = -eb.div_euclid(2);
    if x.iter()
        .any(|&value| !overlap_scale(value, shift, mant).is_finite())
    {
        return Err(ExactGevError::NonFinite);
    }
    for value in x.iter_mut() {
        *value = overlap_scale(*value, shift, mant);
    }
    Ok(())
}

#[inline]
fn overlap_scale(value: f64, shift: i32, mant: f64) -> f64 {
    if shift >= 0 {
        ldexp_f64(value * mant, shift)
    } else {
        ldexp_f64(value, shift) * mant
    }
}

/// Divide by a power of two so the largest finite entry lies in `[1, 2)`.
///
/// Inner products of a `2^{600}` column overflow binary64. This scaling is
/// exact, and the following `B`-normalization removes it.
fn scale_to_unit_exp(x: &mut [f64]) {
    let mut max_e: Option<i32> = None;
    for &value in x.iter() {
        if let Some(exp) = ilogb_floor(value) {
            max_e = Some(max_e.map_or(exp, |cur| cur.max(exp)));
        }
    }
    let Some(max_e) = max_e else {
        return;
    };
    for value in x.iter_mut() {
        *value = ldexp_f64(*value, -max_e);
    }
}

fn accumulate_bilinear(acc: &mut [u64; TRIPLE_LIMBS], mat: &[f64], x: &[f64], y: &[f64], n: usize) {
    for i in 0..n {
        let xi = x[i];
        if xi == 0.0 {
            continue;
        }
        let row = i * n;
        for j in 0..n {
            let yj = y[j];
            let aij = mat[row + j];
            if yj == 0.0 || aij == 0.0 {
                continue;
            }
            add_exact_triple(acc, xi, aij, yj);
        }
    }
}

fn bilinear(mat: &[f64], x: &[f64], y: &[f64], n: usize) -> f64 {
    let mut acc = [0_u64; TRIPLE_LIMBS];
    accumulate_bilinear(&mut acc, mat, x, y, n);
    round_signed(acc, TRIPLE_BASE)
}

fn matvec_exact(mat: &[f64], x: &[f64], n: usize, out: &mut [f64]) {
    for i in 0..n {
        let mut acc = [0_u64; FULL_LIMBS];
        let row = i * n;
        for j in 0..n {
            let aij = mat[row + j];
            if aij == 0.0 {
                continue;
            }
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            add_exact_prod(&mut acc, aij, xj, FULL_BASE);
        }
        out[i] = round_signed(acc, FULL_BASE);
    }
}

/// Power of two that keeps an entry representable when its rounded value underflows to zero.
const LIFT: i32 = 2000;

/// `acc * 2^LIFT`, rounded once, if the entry `acc` was rounded to zero. Zero for every other
/// entry and for an entry that is exactly zero. An entry that is too small even after the lift
/// gives the smallest positive number, which is above it.
fn lost_to_underflow(acc: &[u64; TRIPLE_LIMBS], rounded: f64) -> f64 {
    if rounded != 0.0 || acc.iter().all(|&limb| limb == 0) {
        return 0.0;
    }
    let lifted = round_signed(*acc, TRIPLE_BASE + LIFT);
    if lifted == 0.0 {
        f64::from_bits(1)
    } else {
        lifted
    }
}

/// Gives `put` the index and the exact value of each entry of `A x - lambda B x`.
fn residual_into(
    a: &[f64],
    b: &[f64],
    x: &[f64],
    lambda: f64,
    n: usize,
    mut put: impl FnMut(usize, &[u64; TRIPLE_LIMBS]),
) {
    for i in 0..n {
        let mut acc = [0_u64; TRIPLE_LIMBS];
        let row = i * n;
        for j in 0..n {
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            let aij = a[row + j];
            let bij = b[row + j];
            if aij == 0.0 && (lambda == 0.0 || bij == 0.0) {
                continue;
            }
            if aij != 0.0 {
                add_exact_prod(&mut acc, aij, xj, TRIPLE_BASE);
            }
            if lambda != 0.0 && bij != 0.0 {
                add_exact_triple(&mut acc, -lambda, bij, xj);
            }
        }
        put(i, &acc);
    }
}

fn scale_copy(d: &[f64], v: &[f64], out: &mut [f64]) {
    for (dst, (&di, &vi)) in out.iter_mut().zip(d.iter().zip(v.iter())) {
        *dst = di * vi;
    }
}

fn forward_scaled(f: &SpdFactor, rhs: &[f64], y: &mut [f64]) -> Result<(), ExactGevError> {
    let n = f.d.len();
    for i in 0..n {
        let mut acc = [0_u64; FULL_LIMBS];
        add_exact_prod(&mut acc, f.d[i], rhs[i], FULL_BASE);
        let i_row = i * n;
        for k in 0..i {
            let lik = f.l[i_row + k];
            if lik != 0.0 {
                add_exact_prod(&mut acc, -lik, y[k], FULL_BASE);
            }
        }
        let sum = round_signed(acc, FULL_BASE);
        let lii = f.l[i_row + i];
        if lii == 0.0 || !sum.is_finite() {
            return Err(ExactGevError::PivotBreakdown(i));
        }
        y[i] = sum / lii;
    }
    Ok(())
}

fn solve_spd(
    f: &SpdFactor,
    rhs: &[f64],
    x: &mut [f64],
    y: &mut [f64],
) -> Result<(), ExactGevError> {
    let n = f.d.len();
    forward_scaled(f, rhs, &mut y[..n])?;
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            let lki = f.l[k * n + i];
            if lki != 0.0 {
                sum -= lki * y[k];
            }
        }
        let lii = f.l[i * n + i];
        if lii == 0.0 || !sum.is_finite() {
            return Err(ExactGevError::PivotBreakdown(i));
        }
        y[i] = sum / lii;
    }
    for i in 0..n {
        x[i] = f.d[i] * y[i];
    }
    Ok(())
}

/// Floor binary exponent of a finite nonzero value, `floor(log2(|x|))`.
#[inline]
fn ilogb_floor(x: f64) -> Option<i32> {
    if !x.is_finite() {
        return None;
    }
    let bits = x.abs().to_bits();
    let frac = bits & ((1_u64 << 52) - 1);
    let raw = ((bits >> 52) & 0x7ff) as i32;
    if raw == 0 {
        if frac == 0 {
            return None;
        }
        let width = 64 - frac.leading_zeros() as i32;
        Some((width - 1) - 1074)
    } else {
        Some(raw - 1023)
    }
}

fn max_finite_exp(values: &[f64]) -> Option<i32> {
    let mut max_e: Option<i32> = None;
    for &value in values {
        if let Some(exp) = ilogb_floor(value) {
            max_e = Some(max_e.map_or(exp, |cur| cur.max(exp)));
        }
    }
    max_e
}

#[derive(Clone, Copy)]
struct ScaledNorm {
    mant: f64,
    exp: i32,
}

/// Norm of the products `d_i v_i`. `lost`, if it is not empty, has `v_i * 2^LIFT` for each `v_i`
/// that was rounded to zero.
fn scaled_product_norm(d: &[f64], v: &[f64], lost: &[f64], buf: &mut [f64]) -> ScaledNorm {
    let n = d.len().min(v.len()).min(buf.len());
    let entry = |i: usize| match lost.get(i) {
        Some(&lifted) if v[i] == 0.0 => (lifted, LIFT),
        _ => (v[i], 0),
    };
    let mut max_e: Option<i32> = None;
    for i in 0..n {
        let (vi, lift) = entry(i);
        if let (Some(ed), Some(ev)) = (ilogb_floor(d[i]), ilogb_floor(vi)) {
            let e = ed + ev - lift;
            max_e = Some(max_e.map_or(e, |m| m.max(e)));
        }
    }
    let Some(max_e) = max_e else {
        return ScaledNorm { mant: 0.0, exp: 0 };
    };
    for i in 0..n {
        let (vi, lift) = entry(i);
        buf[i] = match (ilogb_floor(d[i]), ilogb_floor(vi)) {
            (Some(ed), Some(ev)) => {
                let di_u = ldexp_f64(d[i].abs(), -ed);
                let vi_u = ldexp_f64(vi.abs(), -ev);
                ldexp_f64(di_u * vi_u, ed + ev - lift - max_e)
            }
            _ => 0.0,
        };
    }
    ScaledNorm {
        mant: blue_norm2(&buf[..n]),
        exp: max_e,
    }
}

fn scaled_norm_add(a: ScaledNorm, b: ScaledNorm) -> ScaledNorm {
    if a.mant == 0.0 || !a.mant.is_finite() {
        return b;
    }
    if b.mant == 0.0 || !b.mant.is_finite() {
        return a;
    }
    let (hi, lo) = if a.exp > b.exp || (a.exp == b.exp && a.mant >= b.mant) {
        (a, b)
    } else {
        (b, a)
    };
    let de = hi.exp.saturating_sub(lo.exp);
    if de > 2100 {
        return hi;
    }
    let mant = hi.mant + ldexp_f64(lo.mant, -de);
    if !mant.is_finite() {
        return ScaledNorm {
            mant: f64::INFINITY,
            exp: hi.exp,
        };
    }
    ScaledNorm { mant, exp: hi.exp }
}

fn scaled_norm_mul_abs(p: ScaledNorm, lam_abs: f64) -> ScaledNorm {
    if p.mant == 0.0 || lam_abs == 0.0 {
        return ScaledNorm { mant: 0.0, exp: 0 };
    }
    if !p.mant.is_finite() || !lam_abs.is_finite() {
        return ScaledNorm {
            mant: f64::INFINITY,
            exp: 0,
        };
    }
    let Some(el) = ilogb_floor(lam_abs) else {
        return ScaledNorm { mant: 0.0, exp: 0 };
    };
    let mant = p.mant * ldexp_f64(lam_abs, -el);
    let exp = p.exp.saturating_add(el);
    if !mant.is_finite() {
        return ScaledNorm {
            mant: f64::INFINITY,
            exp,
        };
    }
    ScaledNorm { mant, exp }
}

fn scaled_norm_div(num: ScaledNorm, den: ScaledNorm) -> f64 {
    if !num.mant.is_finite() || !den.mant.is_finite() {
        return f64::INFINITY;
    }
    if num.mant == 0.0 {
        return 0.0;
    }
    if den.mant == 0.0 {
        return f64::INFINITY;
    }
    let exp = num.exp.saturating_sub(den.exp);
    let q = num.mant / den.mant;
    if !q.is_finite() {
        return f64::INFINITY;
    }
    let out = ldexp_f64(q, exp);
    if out == 0.0 && q != 0.0 {
        // A positive ratio flushed to zero. tol == 0 must not treat it as exact.
        return f64::from_bits(1);
    }
    if !out.is_finite() { f64::INFINITY } else { out }
}

/// Equilibrated residual norm and `||D r||_2` from caller-owned buffers.
///
/// The relative residual is formed from exponent-scaled norms so a ratio of
/// two subnormal products stays O(1) instead of collapsing through `1e-300`.
#[allow(clippy::too_many_arguments)]
fn scaled_pair_residual(
    d: &[f64],
    residual: &[f64],
    lost: &[f64],
    ax: &[f64],
    bx: &[f64],
    lambda: f64,
    dr: &mut [f64],
    dax: &mut [f64],
    dbx: &mut [f64],
) -> (f64, f64) {
    let rel = if !all_finite(residual) || !all_finite(ax) || !all_finite(bx) || !lambda.is_finite()
    {
        f64::INFINITY
    } else {
        let num_s = scaled_product_norm(d, residual, lost, dr);
        let ax_s = scaled_product_norm(d, ax, &[], dax);
        let bx_s = scaled_norm_mul_abs(scaled_product_norm(d, bx, &[], dbx), lambda.abs());
        let den_s = scaled_norm_add(ax_s, bx_s);
        if den_s.mant == 0.0 && num_s.mant > 0.0 {
            // `A x` and `B x` underflowed too. The exact ratio is at most one.
            1.0
        } else {
            scaled_norm_div(num_s, den_s)
        }
    };
    scale_copy(d, residual, dr);
    scale_copy(d, ax, dax);
    scale_copy(d, bx, dbx);
    (rel, blue_norm2(dr))
}

/// Congruence permutation of indices `p` and `q`.
///
/// Row swaps followed by column swaps preserve exact symmetry, including the
/// mirrored multipliers written by [`eliminate_1x1`] and [`eliminate_2x2`].
/// [`bk_solve`] therefore reads the unit-stride row `a[k * n + i]`.
fn swap_sym(a: &mut [f64], n: usize, p: usize, q: usize) {
    if p == q {
        return;
    }
    for j in 0..n {
        a.swap(p * n + j, q * n + j);
    }
    for i in 0..n {
        a.swap(i * n + p, i * n + q);
    }
}

fn bk_alpha() -> f64 {
    (1.0 + sqrt_f64(17.0)) / 8.0
}

fn column_abs_max(a: &[f64], n: usize, col: usize, start: usize, skip: usize) -> f64 {
    let mut max_v = 0.0_f64;
    for i in start..n {
        if i == skip {
            continue;
        }
        max_v = max_v.max(a[i * n + col].abs());
    }
    max_v
}

fn argmax_abs(a: &[f64], n: usize, col: usize, start: usize) -> (usize, f64) {
    let mut imax = start;
    let mut max_v = 0.0_f64;
    for i in start..n {
        let v = a[i * n + col].abs();
        if v > max_v {
            max_v = v;
            imax = i;
        }
    }
    (imax, max_v)
}

/// `None` is a structurally zero column (record a 1x1 pivot and move on).
fn choose_pivot(a: &[f64], n: usize, k: usize, alpha: f64) -> Option<(bool, usize)> {
    let (imax, colmax) = argmax_abs(a, n, k, k + 1);
    let abskk = a[k * n + k].abs();
    if abskk.max(colmax) == 0.0 || !abskk.is_finite() || !colmax.is_finite() {
        return None;
    }
    if abskk >= alpha * colmax {
        return Some((false, k));
    }
    let rowmax = column_abs_max(a, n, imax, k, imax);
    if rowmax == 0.0 || (abskk / colmax) >= alpha * (colmax / rowmax) {
        Some((false, k))
    } else if a[imax * n + imax].abs() >= alpha * rowmax {
        Some((false, imax))
    } else {
        Some((true, imax))
    }
}

fn eliminate_1x1(
    a: &mut [f64],
    n: usize,
    k: usize,
    nz: &mut Vec<(usize, f64)>,
) -> Result<(), ExactGevError> {
    let akk = a[k * n + k];
    if akk == 0.0 || !akk.is_finite() {
        return Err(ExactGevError::NotConverged);
    }
    let trailing = n - (k + 1);
    nz.clear();
    for i in (k + 1)..n {
        let aik = a[i * n + k];
        if aik != 0.0 {
            nz.push((i, aik));
        }
    }
    if nz.len() == trailing {
        eliminate_1x1_panel(a, n, k, akk);
        return Ok(());
    }
    let k_row = k * n;
    for (pos_i, &(i, aik)) in nz.iter().enumerate() {
        let g = aik / akk;
        let i_row = i * n;
        for &(j, akj) in &nz[pos_i..] {
            let v = a[i_row + j] - g * akj;
            a[i_row + j] = v;
            a[j * n + i] = v;
        }
    }
    for &(i, aik) in nz.iter() {
        let g = aik / akk;
        a[i * n + k] = g;
        a[k_row + i] = g;
    }
    Ok(())
}

/// Contiguous Schur update for a dense pivot column.
///
/// `row_k` is consumed before multipliers overwrite it. A second pass copies
/// the updated upper triangle into the lower triangle.
fn eliminate_1x1_panel(a: &mut [f64], n: usize, k: usize, akk: f64) {
    for i in (k + 1)..n {
        let g = a[i * n + k] / akk;
        let (head, tail) = a.split_at_mut(i * n);
        let row_k = &head[k * n..k * n + n];
        let row_i = &mut tail[..n];
        for j in i..n {
            row_i[j] -= g * row_k[j];
        }
    }
    for i in (k + 1)..n {
        for j in (i + 1)..n {
            a[j * n + i] = a[i * n + j];
        }
    }
    let k_row = k * n;
    for i in (k + 1)..n {
        let g = a[i * n + k] / akk;
        a[i * n + k] = g;
        a[k_row + i] = g;
    }
}

/// Solve `D [l1, l2]^T = [b1, b2]^T` for a symmetric 2x2 pivot.
///
/// The plain determinant `d11*d22 - d21^2` underflows to zero for
/// `d21 = 2^{-664}` and overflows for `d21 = 2^{664}`, even though the
/// solution of `[[0, s], [s, 0]]` is representable. Entries are scaled into
/// the binade of the pivot before that product, and the unscaled formula is
/// kept whenever it is already finite so moderate pivots do not change.
fn sym2x2_apply(d11: f64, d22: f64, d21: f64, b1: f64, b2: f64) -> Option<(f64, f64)> {
    if !(d11.is_finite() && d22.is_finite() && d21.is_finite() && b1.is_finite() && b2.is_finite())
    {
        return None;
    }
    let det = fma_f64(d11, d22, -(d21 * d21));
    if det.is_finite() && det != 0.0 {
        let l1 = (d22 * b1 - d21 * b2) / det;
        let l2 = (-d21 * b1 + d11 * b2) / det;
        if l1.is_finite() && l2.is_finite() {
            return Some((l1, l2));
        }
    }
    let ed = max_finite_exp(&[d11, d22, d21])?;
    let a = ldexp_f64(d11, -ed);
    let c = ldexp_f64(d22, -ed);
    let g = ldexp_f64(d21, -ed);
    let det_s = fma_f64(a, c, -(g * g));
    if !(det_s.is_finite() && det_s != 0.0) {
        return None;
    }
    if b1 == 0.0 && b2 == 0.0 {
        return Some((0.0, 0.0));
    }
    let er = max_finite_exp(&[b1, b2])?;
    let p1 = ldexp_f64(b1, -er);
    let p2 = ldexp_f64(b2, -er);
    let n1 = c * p1 - g * p2;
    let n2 = -g * p1 + a * p2;
    if !(n1.is_finite() && n2.is_finite()) {
        return None;
    }
    let l1 = ldexp_f64(n1 / det_s, er - ed);
    let l2 = ldexp_f64(n2 / det_s, er - ed);
    if l1.is_finite() && l2.is_finite() {
        Some((l1, l2))
    } else {
        None
    }
}

fn eliminate_2x2(
    a: &mut [f64],
    n: usize,
    k: usize,
    nz2: &mut Vec<(usize, f64, f64, f64, f64)>,
    l1s: &mut Vec<f64>,
    l2s: &mut Vec<f64>,
) -> Result<(), ExactGevError> {
    let d11 = a[k * n + k];
    let d22 = a[(k + 1) * n + (k + 1)];
    let d21 = a[(k + 1) * n + k];
    if sym2x2_apply(d11, d22, d21, 0.0, 0.0).is_none() {
        return Err(ExactGevError::NotConverged);
    }
    nz2.clear();
    for row in (k + 2)..n {
        let b1 = a[row * n + k];
        let b2 = a[row * n + k + 1];
        if b1 != 0.0 || b2 != 0.0 {
            let (l1, l2) =
                sym2x2_apply(d11, d22, d21, b1, b2).ok_or(ExactGevError::NotConverged)?;
            nz2.push((row, b1, b2, l1, l2));
        }
    }
    let trailing = n - (k + 2);
    if nz2.len() == trailing {
        l1s.clear();
        l2s.clear();
        for &(row, _, _, l1, l2) in nz2.iter() {
            debug_assert_eq!(row, k + 2 + l1s.len());
            l1s.push(l1);
            l2s.push(l2);
        }
        eliminate_2x2_panel(a, n, k, l1s, l2s);
        return Ok(());
    }
    for (pos_i, &(row, _, _, l1, l2)) in nz2.iter().enumerate() {
        let r_off = row * n;
        for &(brow, bj1, bj2, _, _) in &nz2[pos_i..] {
            let v = a[r_off + brow] - (l1 * bj1 + l2 * bj2);
            a[r_off + brow] = v;
            a[brow * n + row] = v;
        }
    }
    for &(row, _, _, l1, l2) in nz2.iter() {
        a[row * n + k] = l1;
        a[row * n + k + 1] = l2;
        a[k * n + row] = l1;
        a[(k + 1) * n + row] = l2;
    }
    Ok(())
}

/// Two contiguous axpys for a dense 2x2 pivot panel, then a mirror.
///
/// Multipliers live in `l1s` and `l2s` so the pivot rows stay readable for
/// the whole trailing update.
fn eliminate_2x2_panel(a: &mut [f64], n: usize, k: usize, l1s: &[f64], l2s: &[f64]) {
    let trailing = l1s.len();
    for t in 0..trailing {
        let row = k + 2 + t;
        let l1 = l1s[t];
        let l2 = l2s[t];
        let (head, tail) = a.split_at_mut(row * n);
        let row_k = &head[k * n..k * n + n];
        let row_k1 = &head[(k + 1) * n..(k + 1) * n + n];
        let row_i = &mut tail[..n];
        for j in row..n {
            row_i[j] -= l1 * row_k[j];
        }
        for j in row..n {
            row_i[j] -= l2 * row_k1[j];
        }
    }
    for i in (k + 2)..n {
        for j in (i + 1)..n {
            a[j * n + i] = a[i * n + j];
        }
    }
    for t in 0..trailing {
        let row = k + 2 + t;
        let l1 = l1s[t];
        let l2 = l2s[t];
        a[row * n + k] = l1;
        a[row * n + k + 1] = l2;
        a[k * n + row] = l1;
        a[(k + 1) * n + row] = l2;
    }
}

fn push_1x1(pivots: &mut Vec<Pivot>, k: usize, partner: usize) {
    pivots.push(Pivot {
        k,
        two: false,
        partner,
    });
}

fn bk_factor(
    a: &mut [f64],
    n: usize,
    pivots: &mut Vec<Pivot>,
    nz1: &mut Vec<(usize, f64)>,
    nz2: &mut Vec<(usize, f64, f64, f64, f64)>,
    l1s: &mut Vec<f64>,
    l2s: &mut Vec<f64>,
) -> Result<(), ExactGevError> {
    if !all_finite(a) {
        return Err(ExactGevError::NotConverged);
    }
    let alpha = bk_alpha();
    pivots.clear();
    let mut k = 0_usize;
    while k < n {
        if k + 1 == n {
            push_1x1(pivots, k, k);
            break;
        }
        match choose_pivot(a, n, k, alpha) {
            None => {
                push_1x1(pivots, k, k);
                k += 1;
            }
            Some((false, partner)) => {
                swap_sym(a, n, k, partner);
                eliminate_1x1(a, n, k, nz1)?;
                push_1x1(pivots, k, partner);
                k += 1;
            }
            Some((true, partner)) => {
                if partner != k + 1 {
                    swap_sym(a, n, k + 1, partner);
                }
                eliminate_2x2(a, n, k, nz2, l1s, l2s)?;
                pivots.push(Pivot {
                    k,
                    two: true,
                    partner,
                });
                k += 2;
            }
        }
    }
    if !all_finite(a) {
        return Err(ExactGevError::NotConverged);
    }
    #[cfg(debug_assertions)]
    {
        debug_assert!(factor_is_mirrored(a, n));
    }
    Ok(())
}

/// Both triangles store the same bits after [`swap_sym`] and elimination.
#[cfg(debug_assertions)]
fn factor_is_mirrored(a: &[f64], n: usize) -> bool {
    for i in 0..n {
        for j in (i + 1)..n {
            if a[i * n + j].to_bits() != a[j * n + i].to_bits() {
                return false;
            }
        }
    }
    true
}

fn apply_pivot(y: &mut [f64], pivot: Pivot, two_swaps_k1: bool) {
    if two_swaps_k1 {
        y.swap(pivot.k + 1, pivot.partner);
    } else {
        y.swap(pivot.k, pivot.partner);
    }
}

fn bk_row_matches(a: &[f64], n: usize, row: usize, col: usize, i: usize) -> bool {
    a[row + i].to_bits() == a[i * n + col].to_bits()
}

/// Solve `L D L^T x = P rhs` in `y`.
///
/// `eliminate_1x1` and `eliminate_2x2` store each multiplier in both triangles,
/// so the row `a[k * n + i]` is the same bits as the strided column entry.
fn bk_solve(a: &[f64], pivots: &[Pivot], rhs: &[f64], y: &mut [f64]) -> Result<(), ExactGevError> {
    let n = rhs.len();
    y[..n].copy_from_slice(rhs);
    for pivot in pivots {
        apply_pivot(&mut y[..n], *pivot, pivot.two);
    }
    for pivot in pivots {
        if !pivot.two {
            let yk = y[pivot.k];
            let row = pivot.k * n;
            for i in (pivot.k + 1)..n {
                debug_assert!(bk_row_matches(a, n, row, pivot.k, i));
                y[i] -= a[row + i] * yk;
            }
        } else {
            let y0 = y[pivot.k];
            let y1 = y[pivot.k + 1];
            let row0 = pivot.k * n;
            let row1 = row0 + n;
            for i in (pivot.k + 2)..n {
                debug_assert!(bk_row_matches(a, n, row0, pivot.k, i));
                debug_assert!(bk_row_matches(a, n, row1, pivot.k + 1, i));
                y[i] -= a[row0 + i] * y0 + a[row1 + i] * y1;
            }
        }
    }
    for pivot in pivots {
        if !pivot.two {
            let akk = a[pivot.k * n + pivot.k];
            if akk == 0.0 || !akk.is_finite() {
                return Err(ExactGevError::NotConverged);
            }
            y[pivot.k] /= akk;
        } else {
            let k = pivot.k;
            let d11 = a[k * n + k];
            let d22 = a[(k + 1) * n + (k + 1)];
            let d21 = a[(k + 1) * n + k];
            let b1 = y[k];
            let b2 = y[k + 1];
            let (z1, z2) =
                sym2x2_apply(d11, d22, d21, b1, b2).ok_or(ExactGevError::NotConverged)?;
            y[k] = z1;
            y[k + 1] = z2;
        }
    }
    for pivot in pivots.iter().rev() {
        if !pivot.two {
            let mut sum = y[pivot.k];
            let row = pivot.k * n;
            for i in (pivot.k + 1)..n {
                debug_assert!(bk_row_matches(a, n, row, pivot.k, i));
                sum -= a[row + i] * y[i];
            }
            y[pivot.k] = sum;
        } else {
            let mut s0 = y[pivot.k];
            let mut s1 = y[pivot.k + 1];
            let row0 = pivot.k * n;
            let row1 = row0 + n;
            for i in (pivot.k + 2)..n {
                debug_assert!(bk_row_matches(a, n, row0, pivot.k, i));
                debug_assert!(bk_row_matches(a, n, row1, pivot.k + 1, i));
                s0 -= a[row0 + i] * y[i];
                s1 -= a[row1 + i] * y[i];
            }
            y[pivot.k] = s0;
            y[pivot.k + 1] = s1;
        }
    }
    for pivot in pivots.iter().rev() {
        apply_pivot(&mut y[..n], *pivot, pivot.two);
    }
    if !all_finite(&y[..n]) {
        return Err(ExactGevError::NotConverged);
    }
    Ok(())
}

/// Overlap `B` either as a dense SPD matrix or as `blkdiag(S11, S11)`.
///
/// `Block2` never materializes the `n x n` matrix. Its factor is that of `S11`.
#[derive(Clone, Copy)]
enum OverlapKind<'a> {
    Dense {
        b: &'a [f64],
        factor: &'a SpdFactor,
    },
    Block2 {
        s11: &'a [f64],
        factor: &'a SpdFactor,
        nb: usize,
    },
}

fn overlap_quad_acc(overlap: OverlapKind<'_>, x: &[f64], acc: &mut [u64; TRIPLE_LIMBS]) {
    match overlap {
        OverlapKind::Dense { b, .. } => accumulate_symmetric_quad(acc, b, x, x.len()),
        OverlapKind::Block2 { s11, nb, .. } => {
            accumulate_symmetric_quad(acc, s11, &x[..nb], nb);
            accumulate_symmetric_quad(acc, s11, &x[nb..nb * 2], nb);
        }
    }
}

fn overlap_bilinear_value(overlap: OverlapKind<'_>, x: &[f64], y: &[f64]) -> f64 {
    let mut acc = [0_u64; TRIPLE_LIMBS];
    match overlap {
        OverlapKind::Dense { b, .. } => accumulate_bilinear(&mut acc, b, x, y, x.len()),
        OverlapKind::Block2 { s11, nb, .. } => {
            accumulate_bilinear(&mut acc, s11, &x[..nb], &y[..nb], nb);
            accumulate_bilinear(&mut acc, s11, &x[nb..nb * 2], &y[nb..nb * 2], nb);
        }
    }
    round_signed(acc, TRIPLE_BASE)
}

fn overlap_matvec(overlap: OverlapKind<'_>, x: &[f64], out: &mut [f64]) {
    match overlap {
        OverlapKind::Dense { b, .. } => matvec_exact(b, x, x.len(), out),
        OverlapKind::Block2 { s11, nb, .. } => {
            let (out1, out2) = out.split_at_mut(nb);
            matvec_exact(s11, &x[..nb], nb, out1);
            matvec_exact(s11, &x[nb..nb * 2], nb, out2);
        }
    }
}

fn residual_block2(
    a: &[f64],
    s11: &[f64],
    x: &[f64],
    lambda: f64,
    nb: usize,
    mut put: impl FnMut(usize, &[u64; TRIPLE_LIMBS]),
) {
    let n = nb * 2;
    for i in 0..n {
        let mut acc = [0_u64; TRIPLE_LIMBS];
        let row = i * n;
        let local_i = if i < nb { i } else { i - nb };
        for j in 0..n {
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            let aij = a[row + j];
            if aij != 0.0 {
                add_exact_prod(&mut acc, aij, xj, TRIPLE_BASE);
            }
            let same = (i < nb && j < nb) || (i >= nb && j >= nb);
            if same && lambda != 0.0 {
                let local_j = if j < nb { j } else { j - nb };
                let sij = s11[local_i * nb + local_j];
                if sij != 0.0 {
                    add_exact_triple(&mut acc, -lambda, sij, xj);
                }
            }
        }
        put(i, &acc);
    }
}

fn overlap_residual(
    a: &[f64],
    overlap: OverlapKind<'_>,
    x: &[f64],
    lambda: f64,
    n: usize,
    put: impl FnMut(usize, &[u64; TRIPLE_LIMBS]),
) {
    match overlap {
        OverlapKind::Dense { b, .. } => residual_into(a, b, x, lambda, n, put),
        OverlapKind::Block2 { s11, nb, .. } => residual_block2(a, s11, x, lambda, nb, put),
    }
}

fn overlap_deficit_kind(overlap: OverlapKind<'_>, x: &[f64]) -> f64 {
    let mut acc = [0_u64; TRIPLE_LIMBS];
    overlap_quad_acc(overlap, x, &mut acc);
    add_f64_triple(&mut acc, -1.0);
    round_signed(acc, TRIPLE_BASE)
}

fn rayleigh_forms(
    a: &[f64],
    overlap: OverlapKind<'_>,
    x: &[f64],
    n: usize,
) -> Result<(f64, f64, f64), ExactGevError> {
    let xax = accum_quad(a, x, n);
    let mut xbx = [0_u64; TRIPLE_LIMBS];
    overlap_quad_acc(overlap, x, &mut xbx);
    let lambda = rayleigh_quotient(xax, xbx)?;
    Ok((
        lambda,
        round_signed(xax, TRIPLE_BASE),
        round_signed(xbx, TRIPLE_BASE),
    ))
}

fn prepare_scale(ws: &mut RefineWorkspace, overlap: OverlapKind<'_>) {
    ws.scale.clear();
    match overlap {
        OverlapKind::Dense { factor, .. } => ws.scale.extend_from_slice(&factor.d),
        OverlapKind::Block2 { factor, .. } => {
            ws.scale.extend_from_slice(&factor.d);
            ws.scale.extend_from_slice(&factor.d);
        }
    }
}

fn lower_cm_finite(l_cm: &[f64], nb: usize) -> bool {
    for col in 0..nb {
        for row in col..nb {
            if !l_cm[col * nb + row].is_finite() {
                return false;
            }
        }
    }
    true
}

fn chord_lambda_close(lam: f64, factored: f64) -> bool {
    (lam - factored).abs() <= 1e-8 * factored.abs().max(1.0)
}

#[cfg(test)]
static CHORD_HITS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
static CHORD_FALLBACKS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
fn note_chord_hit() {
    CHORD_HITS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(test))]
fn note_chord_hit() {}

#[cfg(test)]
fn note_chord_fallback() {
    CHORD_FALLBACKS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(test))]
fn note_chord_fallback() {}

fn write_newton_rhs(ws: &mut RefineWorkspace, n: usize, eta: f64) {
    for i in 0..n {
        ws.rhs[i] = -ws.scale[i] * ws.residual[i];
    }
    ws.rhs[n] = 0.5 * eta;
}

fn assemble_bordered_jac(
    a: &[f64],
    overlap: OverlapKind<'_>,
    ws: &mut RefineWorkspace,
    lam: f64,
    n: usize,
) {
    let np = n + 1;
    match overlap {
        OverlapKind::Dense { b, .. } => {
            for i in 0..n {
                for j in 0..=i {
                    let diff = fma_f64(-lam, b[i * n + j], a[i * n + j]);
                    let mij = ws.scale[i] * diff * ws.scale[j];
                    ws.jac[i * np + j] = mij;
                    ws.jac[j * np + i] = mij;
                }
                let g = -ws.scale[i] * ws.bx[i];
                ws.jac[i * np + n] = g;
                ws.jac[n * np + i] = g;
            }
        }
        OverlapKind::Block2 { s11, nb, .. } => {
            for i in 0..n {
                let i_local = if i < nb { i } else { i - nb };
                for j in 0..=i {
                    let off = j < nb && i >= nb;
                    let mij = if off {
                        ws.scale[i] * a[i * n + j] * ws.scale[j]
                    } else {
                        let j_local = if j < nb { j } else { j - nb };
                        let diff = fma_f64(-lam, s11[i_local * nb + j_local], a[i * n + j]);
                        ws.scale[i] * diff * ws.scale[j]
                    };
                    ws.jac[i * np + j] = mij;
                    ws.jac[j * np + i] = mij;
                }
                let g = -ws.scale[i] * ws.bx[i];
                ws.jac[i * np + n] = g;
                ws.jac[n * np + i] = g;
            }
        }
    }
    ws.jac[n * np + n] = 0.0;
}

#[allow(clippy::too_many_arguments)]
fn line_search(
    a: &[f64],
    overlap: OverlapKind<'_>,
    ws: &mut RefineWorkspace,
    lambda: &mut f64,
    n: usize,
    first_step: bool,
    eta: f64,
    dr_now: f64,
) -> Result<Option<bool>, ExactGevError> {
    for i in 0..n {
        ws.dx[i] = ws.scale[i] * ws.y[i];
    }
    let mut scale = 1.0_f64;
    let mut full_step = true;
    for attempt in 0..3 {
        ws.trial.copy_from_slice(&ws.column);
        for i in 0..n {
            let step = ws.dx[i];
            ws.trial[i] += scale * step;
        }
        if all_finite(&ws.trial)
            && let Ok((lam_try, _, xbx_try)) = rayleigh_forms(a, overlap, &ws.trial, n)
            && xbx_try > 0.0
            && lam_try.is_finite()
        {
            overlap_residual(a, overlap, &ws.trial, lam_try, n, |i, acc| {
                ws.r_try[i] = round_signed(*acc, TRIPLE_BASE);
            });
            scale_copy(&ws.scale, &ws.r_try, &mut ws.dr);
            let dr_try = blue_norm2(&ws.dr);
            let force = first_step && attempt == 0 && eta.abs() > 1e-12;
            if dr_try.is_finite() && (dr_try <= dr_now * 1.05 || force) {
                ws.column.copy_from_slice(&ws.trial);
                *lambda = lam_try;
                return Ok(Some(full_step));
            }
        }
        scale *= 0.5;
        full_step = false;
    }
    Ok(None)
}

fn column_gram_err_overlap(overlap: OverlapKind<'_>, x_cm: &[f64], n: usize, m: usize) -> f64 {
    let mut max_err = 0.0_f64;
    for i in 0..m {
        let xi = &x_cm[i * n..(i + 1) * n];
        for j in i..m {
            let xj = &x_cm[j * n..(j + 1) * n];
            let g = overlap_bilinear_value(overlap, xi, xj);
            let target = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((g - target).abs());
        }
    }
    max_err
}

fn b_orthonormalize_overlap(
    overlap: OverlapKind<'_>,
    x_cm: &mut [f64],
    n: usize,
    m: usize,
) -> Result<f64, ExactGevError> {
    if m == 0 {
        return Ok(0.0);
    }
    if n == 0 {
        return Err(ExactGevError::NonPositiveOverlap);
    }
    for j in 0..m {
        scale_to_unit_exp(&mut x_cm[j * n..(j + 1) * n]);
        for _pass in 0..2 {
            for i in 0..j {
                let p = overlap_bilinear_value(
                    overlap,
                    &x_cm[i * n..(i + 1) * n],
                    &x_cm[j * n..(j + 1) * n],
                );
                let (left, right) = x_cm.split_at_mut(j * n);
                let xi = &left[i * n..(i + 1) * n];
                let xj = &mut right[..n];
                for row in 0..n {
                    xj[row] -= p * xi[row];
                }
            }
        }
        let start = j * n;
        let mut acc = [0_u64; TRIPLE_LIMBS];
        overlap_quad_acc(overlap, &x_cm[start..start + n], &mut acc);
        normalize_by_overlap(&mut x_cm[start..start + n], acc)
            .map_err(|_| ExactGevError::PivotBreakdown(j))?;
    }
    Ok(column_gram_err_overlap(overlap, x_cm, n, m))
}

fn column_gram_err(b: &[f64], x_cm: &[f64], n: usize, m: usize) -> f64 {
    let mut max_err = 0.0_f64;
    for i in 0..m {
        let xi = &x_cm[i * n..(i + 1) * n];
        for j in i..m {
            let xj = &x_cm[j * n..(j + 1) * n];
            let g = bilinear(b, xi, xj, n);
            let target = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((g - target).abs());
        }
    }
    max_err
}

#[inline]
fn next_up(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f64::from_bits(1);
    }
    let bits = x.to_bits();
    if x > 0.0 {
        f64::from_bits(bits.saturating_add(1))
    } else {
        f64::from_bits(bits - 1)
    }
}

#[inline]
fn next_down(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return x;
    }
    if x == 0.0 {
        return -f64::from_bits(1);
    }
    let bits = x.to_bits();
    if x > 0.0 {
        f64::from_bits(bits - 1)
    } else {
        f64::from_bits(bits.saturating_add(1))
    }
}

#[inline]
fn div_up(a: f64, b: f64) -> f64 {
    if !(a.is_finite() && b > 0.0 && b.is_finite()) {
        return if a == 0.0 { 0.0 } else { f64::INFINITY };
    }
    let q = a / b;
    if q == 0.0 {
        return if a == 0.0 { 0.0 } else { f64::from_bits(1) };
    }
    if !q.is_finite() {
        return f64::INFINITY;
    }
    next_up(q)
}

#[inline]
fn mul_up(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    if !a.is_finite() || !b.is_finite() || a < 0.0 || b < 0.0 {
        return f64::INFINITY;
    }
    let p = a * b;
    if p == 0.0 {
        return f64::from_bits(1);
    }
    if !p.is_finite() {
        return f64::INFINITY;
    }
    next_up(p)
}

#[inline]
fn add_up(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return f64::INFINITY;
    }
    let s = a + b;
    if !s.is_finite() {
        return f64::INFINITY;
    }
    next_up(s)
}

#[inline]
fn sub_down(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return f64::NEG_INFINITY;
    }
    let d = a - b;
    if !d.is_finite() {
        return d;
    }
    next_down(d)
}

fn abs_diff_down(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return 0.0;
    }
    let d = (a - b).abs();
    if !d.is_finite() {
        return f64::MAX;
    }
    if d == 0.0 {
        return 0.0;
    }
    let lo = next_down(d);
    if lo < 0.0 { 0.0 } else { lo }
}

/// Upper bound on |x^T A x / x^T B x - center| from the rounded forms.
/// Both quadratic forms have each been accumulated exactly and rounded once.
/// Use fused endpoint differences to avoid cancellation in a ratio minus center.
fn rayleigh_shift_bound(center: f64, a: f64, b: f64) -> f64 {
    if !center.is_finite() || !a.is_finite() || !b.is_finite() {
        return f64::INFINITY;
    }
    let (a_lo, a_hi) = (next_down(a), next_up(a));
    let (b_lo, b_hi) = (next_down(b), next_up(b));
    if b_lo <= 0.0 || !b_hi.is_finite() || !a_lo.is_finite() || !a_hi.is_finite() {
        return f64::INFINITY;
    }
    let (q_lo, q_hi) = if center >= 0.0 {
        (b_hi, b_lo)
    } else {
        (b_lo, b_hi)
    };
    let lo = fma_f64(-center, q_lo, a_lo);
    let hi = fma_f64(-center, q_hi, a_hi);
    if !lo.is_finite() || !hi.is_finite() {
        return f64::INFINITY;
    }
    div_up(next_up(lo.abs().max(hi.abs())), b_lo)
}

/// Tighten only when distinct Weyl disks enclose the full spectrum. Once
/// ordered by center, disjoint intervals have strictly ordered endpoints:
/// the closest exterior interval must then be a neighbor on either side.
fn recentered_kato_temple(lambda: &[f64], weyl: &[f64], shift: &[f64]) -> Vec<f64> {
    let mut out = weyl.to_vec();
    let n = lambda.len();
    if n < 2
        || weyl.len() != n
        || shift.len() != n
        || !all_finite(lambda)
        || weyl.iter().any(|&r| !r.is_finite() || r < 0.0)
    {
        return out;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&i, &j| lambda[i].total_cmp(&lambda[j]));
    if !order.windows(2).all(|pair| {
        let (i, j) = (pair[0], pair[1]);
        abs_diff_down(lambda[i], lambda[j]) > add_up(weyl[i], weyl[j])
    }) {
        return out;
    }
    for (slot, &i) in order.iter().enumerate() {
        let rho = weyl[i];
        let d = shift[i];
        if !d.is_finite() || d < 0.0 || d >= rho {
            continue;
        }
        let distance = |j| sub_down(abs_diff_down(lambda[i], lambda[j]), weyl[j]);
        let left = if slot > 0 {
            distance(order[slot - 1])
        } else {
            f64::INFINITY
        };
        let right = if slot + 1 < n {
            distance(order[slot + 1])
        } else {
            f64::INFINITY
        };
        let gap = sub_down(left.min(right), d);
        // The target is within rho+d of the exact expectation, while all
        // other eigenvalues are at least gap away. Centering at the exact
        // expectation cannot increase the residual variance.
        if gap > add_up(rho, d) {
            let bound = add_up(d, div_up(mul_up(rho, rho), gap));
            if bound.is_finite() {
                out[i] = rho.min(bound);
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
struct ColMetric {
    rel: f64,
    eta: f64,
    dr_now: f64,
}

/// Scratch reused across columns and Newton iterations.
struct RefineWorkspace {
    column: Vec<f64>,
    residual: Vec<f64>,
    /// Residual entries that were rounded to zero, times `2^LIFT`.
    lost: Vec<f64>,
    ax: Vec<f64>,
    bx: Vec<f64>,
    dr: Vec<f64>,
    dax: Vec<f64>,
    dbx: Vec<f64>,
    jac: Vec<f64>,
    rhs: Vec<f64>,
    dx: Vec<f64>,
    trial: Vec<f64>,
    r_try: Vec<f64>,
    y: Vec<f64>,
    nz1: Vec<(usize, f64)>,
    nz2: Vec<(usize, f64, f64, f64, f64)>,
    pivots: Vec<Pivot>,
    /// Multipliers for a dense 2x2 Bunch-Kaufman panel. Kept here so the
    /// trailing axpy does not allocate.
    l1_panel: Vec<f64>,
    l2_panel: Vec<f64>,
    /// Equilibration diagonal, length `n`. Block-2 stores the one of its block twice.
    scale: Vec<f64>,
    /// The bordered factor in `jac` matches `lam_factored`.
    jac_valid: bool,
    lam_factored: f64,
}

impl RefineWorkspace {
    fn new(n: usize) -> Result<Self, ExactGevError> {
        let np = n.checked_add(1).ok_or(ExactGevError::Shape)?;
        let np2 = np.checked_mul(np).ok_or(ExactGevError::Shape)?;
        Ok(Self {
            column: vec![0.0; n],
            residual: vec![0.0; n],
            lost: vec![0.0; n],
            ax: vec![0.0; n],
            bx: vec![0.0; n],
            dr: vec![0.0; n],
            dax: vec![0.0; n],
            dbx: vec![0.0; n],
            jac: vec![0.0; np2],
            rhs: vec![0.0; np],
            dx: vec![0.0; n],
            trial: vec![0.0; n],
            r_try: vec![0.0; n],
            y: vec![0.0; np],
            nz1: Vec::with_capacity(np),
            nz2: Vec::with_capacity(np),
            pivots: Vec::with_capacity(np),
            l1_panel: Vec::with_capacity(np),
            l2_panel: Vec::with_capacity(np),
            scale: vec![0.0; n],
            jac_valid: false,
            lam_factored: 0.0,
        })
    }
}

fn load_column(ws: &mut RefineWorkspace, x_cm: &[f64], col: usize, n: usize) {
    let start = col * n;
    ws.column.copy_from_slice(&x_cm[start..start + n]);
    ws.jac_valid = false;
    ws.lam_factored = 0.0;
}

fn store_column(ws: &RefineWorkspace, x_cm: &mut [f64], col: usize, n: usize) {
    let start = col * n;
    x_cm[start..start + n].copy_from_slice(&ws.column);
}

/// Residual, `A x`, `B x`, overlap deficit, and `||D r||_2` for the vector in `ws.column`.
fn measure_column(
    a: &[f64],
    overlap: OverlapKind<'_>,
    ws: &mut RefineWorkspace,
    lambda: f64,
    n: usize,
) -> ColMetric {
    overlap_residual(a, overlap, &ws.column, lambda, n, |i, acc| {
        ws.residual[i] = round_signed(*acc, TRIPLE_BASE);
        ws.lost[i] = lost_to_underflow(acc, ws.residual[i]);
    });
    matvec_exact(a, &ws.column, n, &mut ws.ax);
    overlap_matvec(overlap, &ws.column, &mut ws.bx);
    let (rel, dr_now) = scaled_pair_residual(
        &ws.scale,
        &ws.residual,
        &ws.lost,
        &ws.ax,
        &ws.bx,
        lambda,
        &mut ws.dr,
        &mut ws.dax,
        &mut ws.dbx,
    );
    let eta = overlap_deficit_kind(overlap, &ws.column);
    ColMetric { rel, eta, dr_now }
}

fn converged_metric(metric: ColMetric, tol: f64, limit: f64) -> bool {
    metric.rel.is_finite()
        && metric.eta.is_finite()
        && metric.rel <= tol
        && metric.eta.abs() <= limit
}

fn newton_stopped(err: &ExactGevError) -> bool {
    matches!(err, ExactGevError::NotConverged)
}

/// One bordered Newton step on the residual already stored in `ws`.
///
/// A full step (`scale == 1`) keeps the Bunch-Kaufman factor. The next
/// iteration reuses it when `lambda` and the relative residual are both
/// still inside `1e-8`. A rejected chord step clears the factor and
/// refactorizes.
#[allow(clippy::too_many_arguments)]
fn newton_apply(
    a: &[f64],
    overlap: OverlapKind<'_>,
    ws: &mut RefineWorkspace,
    lambda: &mut f64,
    n: usize,
    first_step: bool,
    metric: ColMetric,
) -> Result<(), ExactGevError> {
    let lam = *lambda;
    let eta = metric.eta;
    let dr_now = metric.dr_now;
    let np = n + 1;
    let try_chord = ws.jac_valid
        && metric.rel.is_finite()
        && metric.rel <= 1e-8
        && chord_lambda_close(lam, ws.lam_factored);
    if try_chord {
        write_newton_rhs(ws, n, eta);
        match bk_solve(&ws.jac, &ws.pivots, &ws.rhs, &mut ws.y) {
            Ok(()) => {
                if let Some(full_step) =
                    line_search(a, overlap, ws, lambda, n, first_step, eta, dr_now)?
                {
                    ws.jac_valid = full_step;
                    if full_step {
                        note_chord_hit();
                    }
                    return Ok(());
                }
                ws.jac_valid = false;
                note_chord_fallback();
            }
            Err(err) if newton_stopped(&err) => {
                ws.jac_valid = false;
                return normalize_column(a, overlap, &mut ws.column, lambda, n);
            }
            Err(err) => return Err(err),
        }
    }
    assemble_bordered_jac(a, overlap, ws, lam, n);
    write_newton_rhs(ws, n, eta);
    if let Err(err) = bk_factor(
        &mut ws.jac,
        np,
        &mut ws.pivots,
        &mut ws.nz1,
        &mut ws.nz2,
        &mut ws.l1_panel,
        &mut ws.l2_panel,
    ) {
        ws.jac_valid = false;
        if newton_stopped(&err) {
            return normalize_column(a, overlap, &mut ws.column, lambda, n);
        }
        return Err(err);
    }
    ws.lam_factored = lam;
    ws.jac_valid = false;
    if let Err(err) = bk_solve(&ws.jac, &ws.pivots, &ws.rhs, &mut ws.y) {
        ws.jac_valid = false;
        if newton_stopped(&err) {
            return normalize_column(a, overlap, &mut ws.column, lambda, n);
        }
        return Err(err);
    }
    if let Some(full_step) = line_search(a, overlap, ws, lambda, n, first_step, eta, dr_now)? {
        ws.jac_valid = full_step;
        return Ok(());
    }
    ws.jac_valid = false;
    normalize_column(a, overlap, &mut ws.column, lambda, n)
}

fn normalize_column(
    a: &[f64],
    overlap: OverlapKind<'_>,
    x: &mut [f64],
    lambda: &mut f64,
    n: usize,
) -> Result<(), ExactGevError> {
    let mut acc = [0_u64; TRIPLE_LIMBS];
    overlap_quad_acc(overlap, x, &mut acc);
    normalize_by_overlap(x, acc)?;
    let (lam, _, _) = rayleigh_forms(a, overlap, x, n)?;
    *lambda = lam;
    Ok(())
}

fn checked_columns(x: &[f64], lambda: &[f64], n: usize, m: usize) -> Result<(), ExactGevError> {
    let nm = n.checked_mul(m).ok_or(ExactGevError::Shape)?;
    if x.len() != nm || lambda.len() != m {
        return Err(ExactGevError::Shape);
    }
    if !all_finite(x) || !all_finite(lambda) {
        return Err(ExactGevError::NonFinite);
    }
    Ok(())
}

fn checked_residual_buffers(
    x: &[f64],
    lambda: &[f64],
    r_out: &[f64],
    n: usize,
    m: usize,
) -> Result<(), ExactGevError> {
    checked_columns(x, lambda, n, m)?;
    if r_out.len() != x.len() {
        return Err(ExactGevError::Shape);
    }
    Ok(())
}

fn empty_report() -> GevRefineReport {
    GevRefineReport {
        iters_used: 0,
        max_rel_residual: 0.0,
        max_b_orth_err: 0.0,
        weyl_eig_bounds: Vec::new(),
        kato_temple_bounds: Vec::new(),
        converged: true,
    }
}

fn col_major_to_row(x_cm: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; n * m];
    for col in 0..m {
        for row in 0..n {
            out[row * m + col] = x_cm[col * n + row];
        }
    }
    out
}

fn row_major_to_col(x: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; n * m];
    for row in 0..n {
        for col in 0..m {
            out[col * n + row] = x[row * m + col];
        }
    }
    out
}

fn write_row_major(x_cm: &[f64], n: usize, m: usize, x: &mut [f64]) {
    for row in 0..n {
        for col in 0..m {
            x[row * m + col] = x_cm[col * n + row];
        }
    }
}

fn identity(n: usize) -> Vec<f64> {
    let mut eye = vec![0.0_f64; n * n];
    for i in 0..n {
        eye[i * n + i] = 1.0;
    }
    eye
}

fn gemm_product(
    left: &[f64],
    right: &[f64],
    m: usize,
    k: usize,
    n: usize,
) -> Result<Vec<f64>, ExactGevError> {
    let mut neg = vec![0.0_f64; m * n];
    let zeros = vec![0.0_f64; m * n];
    gemm_exact_residual(left, right, &zeros, m, k, n, &mut neg).map_err(map_dense)?;
    for value in &mut neg {
        *value = -*value;
    }
    Ok(neg)
}

fn normalization_tol() -> f64 {
    8.0 * unit_roundoff()
}

#[allow(clippy::too_many_arguments)]
fn finish_report(
    a: &[f64],
    overlap: OverlapKind<'_>,
    x_cm: &[f64],
    lambda: &mut [f64],
    n: usize,
    m: usize,
    iters_used: usize,
    orth_err: f64,
    tol: f64,
    ws: &mut RefineWorkspace,
) -> Result<GevRefineReport, ExactGevError> {
    let mut weyl = vec![0.0_f64; m];
    let mut rayleigh_shift = if m == n && m >= 2 {
        vec![0.0_f64; m]
    } else {
        Vec::new()
    };
    let mut max_rel = 0.0_f64;
    let mut converged = true;
    let limit = normalization_tol();
    let radii = match overlap {
        OverlapKind::Dense { b, factor } => Radii::new(a, n, b, factor),
        OverlapKind::Block2 { s11, factor, .. } => Radii::new(a, n, s11, factor),
    };
    for k in 0..m {
        load_column(ws, x_cm, k, n);
        let (lam, xax, xbx) = rayleigh_forms(a, overlap, &ws.column, n)?;
        lambda[k] = lam;
        if !rayleigh_shift.is_empty() {
            rayleigh_shift[k] = rayleigh_shift_bound(lam, xax, xbx);
        }
        let view = measure_column(a, overlap, ws, lam, n);
        weyl[k] = radii.radius(&ws.column, lam, [&ws.residual, &ws.lost], xbx);
        max_rel = max_rel.max(view.rel);
        if !converged_metric(view, tol, limit) {
            converged = false;
        }
    }
    let kato = if rayleigh_shift.is_empty() {
        weyl.clone()
    } else {
        recentered_kato_temple(lambda, &weyl, &rayleigh_shift)
    };
    Ok(GevRefineReport {
        iters_used,
        max_rel_residual: max_rel,
        max_b_orth_err: orth_err,
        weyl_eig_bounds: weyl,
        kato_temple_bounds: kato,
        converged,
    })
}

#[allow(clippy::too_many_arguments)]
fn refine_column(
    a: &[f64],
    overlap: OverlapKind<'_>,
    ws: &mut RefineWorkspace,
    lambda: &mut f64,
    n: usize,
    max_iters: usize,
    tol: f64,
) -> Result<usize, ExactGevError> {
    let limit = normalization_tol();
    let mut acc = [0_u64; TRIPLE_LIMBS];
    overlap_quad_acc(overlap, &ws.column, &mut acc);
    normalize_by_overlap(&mut ws.column, acc)?;
    let mut iters = 0_usize;
    for step in 0..max_iters {
        let (lam, _, _) = rayleigh_forms(a, overlap, &ws.column, n)?;
        *lambda = lam;
        let view = measure_column(a, overlap, ws, lam, n);
        if converged_metric(view, tol, limit) {
            return Ok(iters);
        }
        newton_apply(a, overlap, ws, lambda, n, step == 0, view)?;
        iters += 1;
    }
    let (lam, _, _) = rayleigh_forms(a, overlap, &ws.column, n)?;
    *lambda = lam;
    Ok(iters)
}

/// Exact single-rounding residual `r = A X - B X diag(lambda)`, row-major `X` and `r`.
#[allow(clippy::too_many_arguments)]
pub fn sym_gev_exact_residual(
    a: &[f64],
    b: &[f64],
    x: &[f64],
    lambda: &[f64],
    n: usize,
    m: usize,
    r_out: &mut [f64],
) -> Result<(), ExactGevError> {
    check_pair(a, b, n)?;
    checked_residual_buffers(x, lambda, r_out, n, m)?;
    let mut column = vec![0.0_f64; n];
    let mut entry = vec![0.0_f64; n];
    for k in 0..m {
        for (j, slot) in column.iter_mut().enumerate() {
            *slot = x[j * m + k];
        }
        in_default(|| {
            residual_into(a, b, &column, lambda[k], n, |i, acc| {
                entry[i] = round_signed(*acc, TRIPLE_BASE);
            });
        });
        for (i, value) in entry.iter().enumerate() {
            r_out[i * m + k] = *value;
        }
    }
    Ok(())
}

/// Exact single-rounding residual `r = A X - B X diag(lambda)` with column-major `X` and `r`.
#[allow(clippy::too_many_arguments)]
pub fn sym_gev_exact_residual_colmajor(
    a: &[f64],
    b: &[f64],
    x_cm: &[f64],
    lambda: &[f64],
    n: usize,
    m: usize,
    r_cm_out: &mut [f64],
) -> Result<(), ExactGevError> {
    check_pair(a, b, n)?;
    checked_residual_buffers(x_cm, lambda, r_cm_out, n, m)?;
    for k in 0..m {
        let column = k * n..(k + 1) * n;
        let (x, r) = (&x_cm[column.clone()], &mut r_cm_out[column]);
        in_default(|| {
            residual_into(a, b, x, lambda[k], n, |i, acc| {
                r[i] = round_signed(*acc, TRIPLE_BASE);
            });
        });
    }
    Ok(())
}

/// Exact Rayleigh quotient `(x^T A x) / (x^T B x)` and the two quadratic forms.
///
/// The returned forms are the single roundings of the exact sums and may be
/// zero or infinite. The quotient is scaled by the denominator's leading
/// power of two before that division, so it stays finite when the ratio does.
pub fn sym_gev_exact_rayleigh(
    a: &[f64],
    b: &[f64],
    x: &[f64],
    n: usize,
) -> Result<(f64, f64, f64), ExactGevError> {
    check_pair(a, b, n)?;
    if x.len() != n {
        return Err(ExactGevError::Shape);
    }
    if !all_finite(x) {
        return Err(ExactGevError::NonFinite);
    }
    let [xax, xbx] = in_default(|| [a, b].map(|mat| accum_quad(mat, x, n)));
    let lambda = in_default(|| rayleigh_quotient(xax, xbx))?;
    Ok((
        lambda,
        round_signed(xax, TRIPLE_BASE),
        round_signed(xbx, TRIPLE_BASE),
    ))
}

/// Two-pass modified Gram-Schmidt in the exact `B`-inner product.
///
/// Returns `max |x_i^T B x_j - delta_ij|` after normalization.
pub fn sym_gev_b_orthonormalize_colmajor(
    b: &[f64],
    x_cm: &mut [f64],
    n: usize,
    m: usize,
) -> Result<f64, ExactGevError> {
    in_default(|| {
        let nn = square_len(n)?;
        if b.len() != nn {
            return Err(ExactGevError::Shape);
        }
        let nm = n.checked_mul(m).ok_or(ExactGevError::Shape)?;
        if x_cm.len() != nm {
            return Err(ExactGevError::Shape);
        }
        if !all_finite(b) || !all_finite(x_cm) {
            return Err(ExactGevError::NonFinite);
        }
        if m == 0 {
            return Ok(0.0);
        }
        if n == 0 {
            return Err(ExactGevError::NonPositiveOverlap);
        }
        for j in 0..m {
            scale_to_unit_exp(&mut x_cm[j * n..(j + 1) * n]);
            for _pass in 0..2 {
                for i in 0..j {
                    let p = bilinear(b, &x_cm[i * n..(i + 1) * n], &x_cm[j * n..(j + 1) * n], n);
                    let (left, right) = x_cm.split_at_mut(j * n);
                    let xi = &left[i * n..(i + 1) * n];
                    let xj = &mut right[..n];
                    for row in 0..n {
                        xj[row] -= p * xi[row];
                    }
                }
            }
            let overlap = accum_quad(b, &x_cm[j * n..(j + 1) * n], n);
            normalize_by_overlap(&mut x_cm[j * n..(j + 1) * n], overlap)
                .map_err(|_| ExactGevError::PivotBreakdown(j))?;
        }
        Ok(column_gram_err(b, x_cm, n, m))
    })
}

/// Column-major symmetric definite subset refinement.
#[allow(clippy::too_many_arguments)]
pub fn sym_gev_subset_refine_colmajor(
    a: &[f64],
    b: &[f64],
    x_cm: &mut [f64],
    lambda: &mut [f64],
    n: usize,
    m: usize,
    max_iters: usize,
    tol: f64,
) -> Result<GevRefineReport, ExactGevError> {
    in_default(|| {
        check_pair(a, b, n)?;
        check_tol(tol)?;
        checked_columns(x_cm, lambda, n, m)?;
        if m == 0 {
            return Ok(empty_report());
        }
        if n == 0 {
            return Err(ExactGevError::NonPositiveOverlap);
        }
        let factor = factor_spd(b, n)?;
        let mut ws = RefineWorkspace::new(n)?;
        let kind = OverlapKind::Dense { b, factor: &factor };
        prepare_scale(&mut ws, kind);
        let mut iters_used = 0_usize;
        if max_iters > 0 {
            for k in 0..m {
                load_column(&mut ws, x_cm, k, n);
                let used = refine_column(a, kind, &mut ws, &mut lambda[k], n, max_iters, tol)?;
                iters_used = iters_used.max(used);
                store_column(&ws, x_cm, k, n);
            }
        }
        let orth_err = if m > 1 && max_iters > 0 {
            sym_gev_b_orthonormalize_colmajor(b, x_cm, n, m)?
        } else {
            column_gram_err(b, x_cm, n, m)
        };
        finish_report(
            a, kind, x_cm, lambda, n, m, iters_used, orth_err, tol, &mut ws,
        )
    })
}

/// Column-major subset refinement for `B = blkdiag(S11, S11)`.
///
/// `n = 2 * nb`. `l11_cm` is the column-major lower Cholesky factor of
/// `D_s S11 D_s` (`L[i, k]` at `l11_cm[k * nb + i]`). `d_scale` is positive
/// and is applied to both diagonal blocks. The `n x n` overlap is never
/// allocated.
#[allow(clippy::too_many_arguments)]
pub fn sym_gev_subset_refine_block2_colmajor(
    a: &[f64],
    s11: &[f64],
    l11_cm: &[f64],
    d_scale: &[f64],
    x_cm: &mut [f64],
    lambda: &mut [f64],
    nb: usize,
    m: usize,
    max_iters: usize,
    tol: f64,
) -> Result<GevRefineReport, ExactGevError> {
    in_default(|| {
        let n = nb.checked_mul(2).ok_or(ExactGevError::Shape)?;
        let nn = square_len(n)?;
        let nb2 = square_len(nb)?;
        if a.len() != nn || s11.len() != nb2 || l11_cm.len() != nb2 || d_scale.len() != nb {
            return Err(ExactGevError::Shape);
        }
        checked_columns(x_cm, lambda, n, m)?;
        check_tol(tol)?;
        if !all_finite(a)
            || !all_finite(s11)
            || !lower_cm_finite(l11_cm, nb)
            || !all_finite(d_scale)
        {
            return Err(ExactGevError::NonFinite);
        }
        for &di in d_scale {
            if di <= 0.0 {
                return Err(ExactGevError::NonPositiveOverlap);
            }
        }
        if m == 0 {
            return Ok(empty_report());
        }
        if nb == 0 {
            return Err(ExactGevError::Shape);
        }
        let mut l = vec![0.0; nb2];
        for i in 0..nb {
            for j in 0..=i {
                l[i * nb + j] = l11_cm[j * nb + i];
            }
            if l[i * nb + i] <= 0.0 {
                return Err(ExactGevError::PivotBreakdown(i));
            }
        }
        let factor = SpdFactor {
            d: d_scale.to_vec(),
            l,
        };
        let mut ws = RefineWorkspace::new(n)?;
        let kind = OverlapKind::Block2 {
            s11,
            factor: &factor,
            nb,
        };
        prepare_scale(&mut ws, kind);
        let mut iters_used = 0_usize;
        if max_iters > 0 {
            for k in 0..m {
                load_column(&mut ws, x_cm, k, n);
                let used = refine_column(a, kind, &mut ws, &mut lambda[k], n, max_iters, tol)?;
                iters_used = iters_used.max(used);
                store_column(&ws, x_cm, k, n);
            }
        }
        let orth_err = if m > 1 && max_iters > 0 {
            b_orthonormalize_overlap(kind, x_cm, n, m)?
        } else {
            column_gram_err_overlap(kind, x_cm, n, m)
        };
        finish_report(
            a, kind, x_cm, lambda, n, m, iters_used, orth_err, tol, &mut ws,
        )
    })
}

/// Row-major wrapper around [`sym_gev_subset_refine_colmajor`].
#[allow(clippy::too_many_arguments)]
pub fn sym_gev_subset_refine(
    a: &[f64],
    b: &[f64],
    x: &mut [f64],
    lambda: &mut [f64],
    n: usize,
    m: usize,
    max_iters: usize,
    tol: f64,
) -> Result<GevRefineReport, ExactGevError> {
    let nm = n.checked_mul(m).ok_or(ExactGevError::Shape)?;
    if x.len() != nm || lambda.len() != m {
        return Err(ExactGevError::Shape);
    }
    let mut x_cm = row_major_to_col(x, n, m);
    let report = sym_gev_subset_refine_colmajor(a, b, &mut x_cm, lambda, n, m, max_iters, tol)?;
    write_row_major(&x_cm, n, m, x);
    Ok(report)
}

fn projected_grams(
    a: &[f64],
    b: &[f64],
    x_cm: &[f64],
    n: usize,
) -> Result<(Vec<f64>, Vec<f64>), ExactGevError> {
    let x_rm = col_major_to_row(x_cm, n, n);
    let ax = gemm_product(a, &x_rm, n, n, n)?;
    let bx = gemm_product(b, &x_rm, n, n, n)?;
    let s = gemm_product(x_cm, &ax, n, n, n)?;
    let mut r = vec![0.0_f64; n * n];
    gemm_exact_residual(x_cm, &bx, &identity(n), n, n, n, &mut r).map_err(map_dense)?;
    Ok((s, r))
}

fn ogita_correction(s: &[f64], r: &[f64], lambda: &[f64], xbx: &[f64], n: usize, e: &mut [f64]) {
    for i in 0..n {
        let rii = r[i * n + i];
        let overlap = xbx[i];
        e[i * n + i] = if rii.is_finite() && rii.abs() < 0.5 {
            0.5 * rii
        } else if overlap.is_finite() && overlap > 0.0 {
            let inv = 1.0 / sqrt_f64(overlap);
            if inv.is_finite() { inv - 1.0 } else { 0.0 }
        } else {
            0.0
        };
        let lam_i = lambda[i];
        for j in 0..n {
            if i == j {
                continue;
            }
            let sij = s[i * n + j];
            let rij = r[i * n + j];
            let lam_j = lambda[j];
            let numer = sij + lam_j * rij;
            let gap = (lam_j - lam_i).abs();
            let thresh = 2.0 * (sij.abs() + (lam_j * rij).abs());
            e[i * n + j] = if gap > thresh {
                numer / (lam_j - lam_i)
            } else {
                0.5 * rij
            };
        }
    }
}

fn apply_right_update(x_cm: &mut [f64], e: &[f64], n: usize) {
    let mut updated = vec![0.0_f64; n * n];
    for col in 0..n {
        for row in 0..n {
            let mut sum = x_cm[col * n + row];
            for k in 0..n {
                sum += x_cm[k * n + row] * e[k * n + col];
            }
            updated[col * n + row] = sum;
        }
    }
    x_cm.copy_from_slice(&updated);
}

#[allow(clippy::too_many_arguments)]
fn all_columns_converged(
    a: &[f64],
    overlap: OverlapKind<'_>,
    x_cm: &[f64],
    lambda: &mut [f64],
    n: usize,
    tol: f64,
    ws: &mut RefineWorkspace,
) -> Result<bool, ExactGevError> {
    let limit = normalization_tol();
    for k in 0..n {
        load_column(ws, x_cm, k, n);
        let (lam, _, _) = rayleigh_forms(a, overlap, &ws.column, n)?;
        lambda[k] = lam;
        let view = measure_column(a, overlap, ws, lam, n);
        if !converged_metric(view, tol, limit) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Full-spectrum Ogita-Aishima refinement, column-major eigenvectors.
#[allow(clippy::too_many_arguments)]
pub fn ogita_aishima_sygev_refine_colmajor(
    a: &[f64],
    b: &[f64],
    x_cm: &mut [f64],
    lambda: &mut [f64],
    n: usize,
    max_iters: usize,
    tol: f64,
) -> Result<GevRefineReport, ExactGevError> {
    in_default(|| {
        check_pair(a, b, n)?;
        check_tol(tol)?;
        checked_columns(x_cm, lambda, n, n)?;
        if n == 0 {
            return Ok(empty_report());
        }
        let factor = factor_spd(b, n)?;
        let mut ws = RefineWorkspace::new(n)?;
        let kind = OverlapKind::Dense { b, factor: &factor };
        prepare_scale(&mut ws, kind);
        let mut iters = 0_usize;
        for _ in 0..max_iters {
            for k in 0..n {
                load_column(&mut ws, x_cm, k, n);
                let overlap = accum_quad(b, &ws.column, n);
                normalize_by_overlap(&mut ws.column, overlap)?;
                store_column(&ws, x_cm, k, n);
            }
            let (s, r) = projected_grams(a, b, x_cm, n)?;
            let mut overlap = vec![0.0_f64; n];
            for k in 0..n {
                load_column(&mut ws, x_cm, k, n);
                let (lam, _, xbx) = sym_gev_exact_rayleigh(a, b, &ws.column, n)?;
                lambda[k] = lam;
                overlap[k] = xbx;
            }
            let mut correction = vec![0.0_f64; n * n];
            ogita_correction(&s, &r, lambda, &overlap, n, &mut correction);
            apply_right_update(x_cm, &correction, n);
            if !all_finite(x_cm) || !all_finite(lambda) {
                return Err(ExactGevError::NonFinite);
            }
            iters += 1;
            if all_columns_converged(a, kind, x_cm, lambda, n, tol, &mut ws)? {
                break;
            }
        }
        let orth_err = column_gram_err(b, x_cm, n, n);
        finish_report(a, kind, x_cm, lambda, n, n, iters, orth_err, tol, &mut ws)
    })
}

/// Row-major wrapper around [`ogita_aishima_sygev_refine_colmajor`].
#[allow(clippy::too_many_arguments)]
pub fn ogita_aishima_sygev_refine(
    a: &[f64],
    b: &[f64],
    x: &mut [f64],
    lambda: &mut [f64],
    n: usize,
    max_iters: usize,
    tol: f64,
) -> Result<GevRefineReport, ExactGevError> {
    let nn = square_len(n)?;
    if x.len() != nn || lambda.len() != n {
        return Err(ExactGevError::Shape);
    }
    let mut x_cm = row_major_to_col(x, n, n);
    let report = ogita_aishima_sygev_refine_colmajor(a, b, &mut x_cm, lambda, n, max_iters, tol)?;
    write_row_major(&x_cm, n, n, x);
    Ok(report)
}

/// `(rhs - a^T x) * 2^LIFT`, rounded once.
fn lifted_residual(a: &[f64], x: &[f64], rhs: f64) -> f64 {
    let mut acc = [0_u64; FULL_LIMBS];
    add_exact_prod(&mut acc, rhs, 1.0, FULL_BASE);
    for (&aij, &xj) in a.iter().zip(x) {
        add_exact_prod(&mut acc, -aij, xj, FULL_BASE);
    }
    round_signed(acc, FULL_BASE + LIFT)
}

/// Backward error `|r_i| / (|b_i| + sum_j |a_ij x_j|)` of one row. Zero only for a residual that
/// is exactly zero.
fn row_backward(a: &[f64], x: &[f64], rhs: f64, residual: f64, i: usize, n: usize) -> f64 {
    if !residual.is_finite() || !rhs.is_finite() {
        return f64::INFINITY;
    }
    let row = i * n;
    let (residual, lift) = if residual == 0.0 {
        if !all_finite(&a[row..row + n]) || !all_finite(&x[..n]) {
            return f64::INFINITY;
        }
        (lifted_residual(&a[row..row + n], &x[..n], rhs), LIFT)
    } else {
        (residual, 0)
    };
    if residual == 0.0 {
        return 0.0;
    }
    let mut max_e = ilogb_floor(rhs);
    for j in 0..n {
        if !a[row + j].is_finite() || !x[j].is_finite() {
            return f64::INFINITY;
        }
        if let (Some(ea), Some(ex)) = (ilogb_floor(a[row + j]), ilogb_floor(x[j])) {
            let e = ea.saturating_add(ex);
            max_e = Some(max_e.map_or(e, |m| m.max(e)));
        }
    }
    let Some(max_e) = max_e else {
        return f64::INFINITY;
    };
    let mut acc = 0.0_f64;
    if let Some(er) = ilogb_floor(rhs) {
        let mant = ldexp_f64(rhs.abs(), -er);
        acc += ldexp_f64(mant, er.saturating_sub(max_e));
    }
    for j in 0..n {
        if let (Some(ea), Some(ex)) = (ilogb_floor(a[row + j]), ilogb_floor(x[j])) {
            let mant = ldexp_f64(a[row + j].abs(), -ea) * ldexp_f64(x[j].abs(), -ex);
            acc += ldexp_f64(mant, ea.saturating_add(ex).saturating_sub(max_e));
        }
    }
    let Some(er) = ilogb_floor(residual) else {
        return f64::INFINITY;
    };
    if acc == 0.0 || !acc.is_finite() {
        return f64::INFINITY;
    }
    let num = ldexp_f64(
        ldexp_f64(residual.abs(), -er),
        (er - lift).saturating_sub(max_e),
    );
    let contrib = num / acc;
    if !contrib.is_finite() {
        f64::INFINITY
    } else {
        next_up(contrib)
    }
}

fn component_backward(a: &[f64], x: &[f64], rhs: &[f64], residual: &[f64], n: usize) -> f64 {
    let mut worst = 0.0_f64;
    for i in 0..n {
        let contrib = row_backward(a, x, rhs[i], residual[i], i, n);
        if !contrib.is_finite() {
            return f64::INFINITY;
        }
        worst = worst.max(contrib);
    }
    worst
}

#[allow(clippy::too_many_arguments)]
fn spd_residual_and_backward(
    a: &[f64],
    a_t: &[f64],
    b_cm: &[f64],
    x_cm: &[f64],
    n: usize,
    nrhs: usize,
    residuals_cm: &mut [f64],
) -> Result<f64, ExactGevError> {
    // `(B - A X)^T = B^T - X^T A^T`; column-major `B`/`X`/`R` are row-major `B^T`/`X^T`/`R^T`.
    gemm_exact_residual(x_cm, a_t, b_cm, nrhs, n, n, residuals_cm).map_err(map_dense)?;
    let mut worst = 0.0_f64;
    for col in 0..nrhs {
        let start = col * n;
        worst = worst.max(component_backward(
            a,
            &x_cm[start..start + n],
            &b_cm[start..start + n],
            &residuals_cm[start..start + n],
            n,
        ));
    }
    Ok(worst)
}

#[allow(clippy::too_many_arguments)]
fn refine_spd_columns_from_residuals(
    x_cm: &mut [f64],
    residuals_cm: &[f64],
    factor: &SpdFactor,
    n: usize,
    nrhs: usize,
    dx: &mut [f64],
    y: &mut [f64],
) -> Result<f64, ExactGevError> {
    let mut max_rel_step = 0.0_f64;
    for col in 0..nrhs {
        let start = col * n;
        solve_spd(factor, &residuals_cm[start..start + n], dx, y)?;
        let mut dx_inf = 0.0_f64;
        let mut x_inf = 0.0_f64;
        for i in 0..n {
            x_cm[start + i] += dx[i];
            dx_inf = dx_inf.max(dx[i].abs());
            x_inf = x_inf.max(x_cm[start + i].abs());
        }
        let col_rel = if dx_inf == 0.0 {
            0.0
        } else if x_inf > 0.0 {
            dx_inf / x_inf
        } else {
            f64::INFINITY
        };
        max_rel_step = max_rel_step.max(col_rel);
    }
    if !all_finite(x_cm) {
        return Err(ExactGevError::NonFinite);
    }
    Ok(max_rel_step)
}

/// Equilibrated Cholesky solve of `A X = B` plus exact-residual iterative refinement.
///
/// `b_cm` and `x_cm` are column-major `n x nrhs`. Returns `(iters_used, max_backward_err)`.
#[allow(clippy::too_many_arguments)]
pub fn spd_solve_refine_colmajor(
    a: &[f64],
    b_cm: &[f64],
    x_cm: &mut [f64],
    n: usize,
    nrhs: usize,
    max_iters: usize,
    tol: f64,
) -> Result<(usize, f64), ExactGevError> {
    in_default(|| {
        check_pair(a, a, n)?;
        check_tol(tol)?;
        let nm = n.checked_mul(nrhs).ok_or(ExactGevError::Shape)?;
        if b_cm.len() != nm || x_cm.len() != nm {
            return Err(ExactGevError::Shape);
        }
        if !all_finite(b_cm) || !all_finite(x_cm) {
            return Err(ExactGevError::NonFinite);
        }
        if n == 0 || nrhs == 0 {
            return Ok((0, 0.0));
        }
        let factor = factor_spd(a, n)?;
        let a_t_buf;
        let a_t: &[f64] = if is_symmetric(a, n) {
            a
        } else {
            a_t_buf = col_major_to_row(a, n, n);
            &a_t_buf
        };
        let mut residuals_cm = vec![0.0_f64; nm];
        let mut dx = vec![0.0_f64; n];
        let mut y = vec![0.0_f64; n];
        for col in 0..nrhs {
            let start = col * n;
            solve_spd(
                &factor,
                &b_cm[start..start + n],
                &mut x_cm[start..start + n],
                &mut y,
            )?;
        }
        let mut backward =
            spd_residual_and_backward(a, a_t, b_cm, x_cm, n, nrhs, &mut residuals_cm)?;
        let mut iters = 0_usize;
        let mut rel_step = f64::INFINITY;
        // Cholesky is already normwise backward-stable (~u), so stopping on
        // backward error alone skips forward-error refinement on ill-conditioned
        // systems. Refine while the residual is non-zero and either the backward
        // error or the relative correction step exceeds `tol`.
        while iters < max_iters && (!(backward <= tol) || (backward > 0.0 && rel_step > tol)) {
            rel_step = refine_spd_columns_from_residuals(
                x_cm,
                &residuals_cm,
                &factor,
                n,
                nrhs,
                &mut dx,
                &mut y,
            )?;
            iters += 1;
            backward = spd_residual_and_backward(a, a_t, b_cm, x_cm, n, nrhs, &mut residuals_cm)?;
        }
        if !backward.is_finite() {
            return Err(ExactGevError::NonFinite);
        }
        Ok((iters, backward))
    })
}

/// Row-major wrapper around [`spd_solve_refine_colmajor`].
#[allow(clippy::too_many_arguments)]
pub fn spd_solve_refine(
    a: &[f64],
    b: &[f64],
    x: &mut [f64],
    n: usize,
    nrhs: usize,
    max_iters: usize,
    tol: f64,
) -> Result<(usize, f64), ExactGevError> {
    let nm = n.checked_mul(nrhs).ok_or(ExactGevError::Shape)?;
    if b.len() != nm || x.len() != nm {
        return Err(ExactGevError::Shape);
    }
    let b_cm = row_major_to_col(b, n, nrhs);
    let mut x_cm = row_major_to_col(x, n, nrhs);
    let solved = spd_solve_refine_colmajor(a, &b_cm, &mut x_cm, n, nrhs, max_iters, tol)?;
    write_row_major(&x_cm, n, nrhs, x);
    Ok(solved)
}

/// Exact inner product `x^T M y` for symmetric `M` (`n x n`) via [`ReproAcc`].
fn accum_bilinear(mat: &[f64], x: &[f64], y: &[f64], n: usize) -> f64 {
    let mut acc = ReproAcc::new();
    for i in 0..n {
        let row = &mat[i * n..(i + 1) * n];
        let xi = x[i];
        if xi == 0.0 {
            continue;
        }
        let mut row_acc = ReproAcc::new();
        for j in 0..n {
            row_acc.add_prod(row[j], y[j]);
        }
        acc.add_prod(xi, row_acc.finalize());
    }
    acc.finalize()
}

/// Classical cyclic Jacobi eigendecomposition of a symmetric `n x n` matrix `a` (row-major).
///
/// Returns `(q_cm, eigenvalues)` sorted in ascending order of eigenvalue, where column `k` of
/// `q_cm` (`q_cm[k * n..(k + 1) * n]`) is the unit eigenvector for `eigenvalues[k]`.
fn jacobi_sym_eig(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), ExactGevError> {
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if n == 1 {
        return Ok((vec![1.0], vec![a[0]]));
    }
    let mut w = vec![0.0_f64; n * n];
    let mut max_abs = 0.0_f64;
    for i in 0..n {
        for j in 0..=i {
            let v = 0.5 * (a[i * n + j] + a[j * n + i]);
            if !v.is_finite() {
                return Err(ExactGevError::NonFinite);
            }
            w[i * n + j] = v;
            w[j * n + i] = v;
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
    }
    let mut q_cm = vec![0.0_f64; n * n];
    for i in 0..n {
        q_cm[i * n + i] = 1.0;
    }
    if max_abs == 0.0 {
        return Ok((q_cm, vec![0.0; n]));
    }

    let tol = 4.0 * unit_roundoff() * max_abs;
    for _sweep in 0..64 {
        let mut off_max = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = w[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > off_max {
                    off_max = abs_apq;
                }
                if abs_apq <= tol {
                    continue;
                }
                let app = w[p * n + p];
                let aqq = w[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + hypot_certified(1.0, tau))
                } else {
                    -1.0 / (-tau + hypot_certified(1.0, tau))
                };
                let c = 1.0 / hypot_certified(1.0, t);
                let s = t * c;

                w[p * n + p] = app - t * apq;
                w[q * n + q] = aqq + t * apq;
                w[p * n + q] = 0.0;
                w[q * n + p] = 0.0;
                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = w[r * n + p];
                    let arq = w[r * n + q];
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    w[r * n + p] = nrp;
                    w[p * n + r] = nrp;
                    w[r * n + q] = nrq;
                    w[q * n + r] = nrq;
                }
                for r in 0..n {
                    let qp = q_cm[p * n + r];
                    let qq = q_cm[q * n + r];
                    q_cm[p * n + r] = c * qp - s * qq;
                    q_cm[q * n + r] = s * qp + c * qq;
                }
            }
        }
        if off_max <= tol {
            break;
        }
    }

    let mut pairs: Vec<(usize, f64)> = (0..n).map(|i| (i, w[i * n + i])).collect();
    pairs.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut q_sorted = vec![0.0_f64; n * n];
    let mut lam = vec![0.0_f64; n];
    for (dst, &(src, val)) in pairs.iter().enumerate() {
        lam[dst] = val;
        q_sorted[dst * n..(dst + 1) * n].copy_from_slice(&q_cm[src * n..(src + 1) * n]);
    }
    Ok((q_sorted, lam))
}

/// Output of [`sym_matrix_exp_certified`] and [`sym_matrix_sqrt_certified`].
#[derive(Clone, Debug, PartialEq)]
pub struct SymMatrixFnResult {
    /// Certified symmetric `n x n` matrix function value in row-major order.
    pub matrix: Vec<f64>,
    /// Certified eigenvalues of `A` in ascending order.
    pub eigenvalues: Vec<f64>,
    /// Maximum certified eigenvalue error radius `max_i min(weyl[i], kato_temple[i])`.
    pub eig_bound: f64,
    /// Outward operator-norm forward error bound on `||M - f(A)||_2`.
    pub func_bound: f64,
}

fn sym_matrix_fn_impl(
    a: &[f64],
    n: usize,
    is_sqrt: bool,
) -> Result<SymMatrixFnResult, ExactGevError> {
    let nn = square_len(n)?;
    if a.len() != nn {
        return Err(ExactGevError::Shape);
    }
    if !all_finite(a) {
        return Err(ExactGevError::NonFinite);
    }
    if n == 0 {
        return Ok(SymMatrixFnResult {
            matrix: Vec::new(),
            eigenvalues: Vec::new(),
            eig_bound: 0.0,
            func_bound: 0.0,
        });
    }
    if n == 1 {
        let lam = a[0];
        let val = if is_sqrt {
            if lam < 0.0 {
                return Err(ExactGevError::NonPositiveOverlap);
            }
            sqrt_f64(lam)
        } else {
            let e = exp_certified(lam);
            if !e.is_finite() {
                return Err(ExactGevError::NonFinite);
            }
            e
        };
        return Ok(SymMatrixFnResult {
            matrix: vec![val],
            eigenvalues: vec![lam],
            eig_bound: 0.0,
            func_bound: mul_up(unit_roundoff(), val.abs()),
        });
    }

    in_default(|| {
        let mut a_sym = vec![0.0_f64; nn];
        for i in 0..n {
            for j in 0..=i {
                let v = 0.5 * (a[i * n + j] + a[j * n + i]);
                a_sym[i * n + j] = v;
                a_sym[j * n + i] = v;
            }
        }
        let (mut q_cm, mut lam) = jacobi_sym_eig(&a_sym, n)?;
        let eye = identity(n);
        let report =
            ogita_aishima_sygev_refine_colmajor(&a_sym, &eye, &mut q_cm, &mut lam, n, 4, 1.0e-15)?;

        let mut f_vals = vec![0.0_f64; n];
        let mut eig_bound = 0.0_f64;
        let mut max_df = 0.0_f64;
        let mut max_f = 0.0_f64;
        let u = unit_roundoff();

        for i in 0..n {
            let delta = report.weyl_eig_bounds[i].min(report.kato_temple_bounds[i]);
            if delta > eig_bound {
                eig_bound = delta;
            }
            let li = lam[i];
            if is_sqrt {
                if li < 0.0 {
                    return Err(ExactGevError::NonPositiveOverlap);
                }
                let fi = sqrt_f64(li);
                f_vals[i] = fi;
                if fi > max_f {
                    max_f = fi;
                }
                let lo_l = sub_down(li, delta).max(0.0);
                let hi_l = add_up(li, delta);
                let df_hi = next_up(sqrt_f64(hi_l)) - fi;
                let df_lo = fi - next_down(sqrt_f64(lo_l));
                let df = add_up(next_up(df_hi.max(df_lo).max(0.0)), mul_up(2.0 * u, fi));
                if df > max_df {
                    max_df = df;
                }
            } else {
                let fi = exp_certified(li);
                if !fi.is_finite() {
                    return Err(ExactGevError::NonFinite);
                }
                f_vals[i] = fi;
                if fi > max_f {
                    max_f = fi;
                }
                let hi_l = add_up(li, delta);
                let exp_hi = exp_certified(hi_l);
                let df = if exp_hi.is_finite() {
                    add_up(next_up((exp_hi - fi).abs()), mul_up(2.0 * u, fi))
                } else {
                    f64::INFINITY
                };
                if df > max_df {
                    max_df = df;
                }
            }
        }

        // Reconstruct `M = Q diag(f_vals) Q^T` with exact single-rounding weighted dot products.
        let mut q_rows = vec![0.0_f64; nn];
        for i in 0..n {
            for k in 0..n {
                q_rows[i * n + k] = q_cm[k * n + i];
            }
        }
        let mut out = vec![0.0_f64; nn];
        for i in 0..n {
            let ri = &q_rows[i * n..(i + 1) * n];
            for j in 0..=i {
                let rj = &q_rows[j * n..(j + 1) * n];
                let val = exact_weighted_dot(ri, rj, &f_vals);
                if !val.is_finite() {
                    return Err(ExactGevError::NonFinite);
                }
                out[i * n + j] = val;
                out[j * n + i] = val;
            }
        }

        let orth_n = mul_up(n as f64, report.max_b_orth_err);
        let orth_term = mul_up(mul_up(add_up(2.0, orth_n), orth_n), max_f);
        let recon_term = mul_up(mul_up(n as f64, u), max_f);
        let func_bound = add_up(add_up(max_df, orth_term), recon_term);

        Ok(SymMatrixFnResult {
            matrix: out,
            eigenvalues: lam,
            eig_bound,
            func_bound,
        })
    })
}

/// Certified symmetric matrix exponential `exp(A)` built on [`ogita_aishima_sygev_refine_colmajor`],
/// [`exp_certified`], and exact weighted inner-product reconstruction.
pub fn sym_matrix_exp_certified(a: &[f64], n: usize) -> Result<SymMatrixFnResult, ExactGevError> {
    sym_matrix_fn_impl(a, n, false)
}

/// Certified symmetric positive semidefinite matrix square root `A^{1/2}`.
///
/// Returns [`ExactGevError::NonPositiveOverlap`] if any refined eigenvalue of `A` is negative.
pub fn sym_matrix_sqrt_certified(a: &[f64], n: usize) -> Result<SymMatrixFnResult, ExactGevError> {
    sym_matrix_fn_impl(a, n, true)
}

/// Two-pass Compact-WY / CholeskyQR2 `B`-orthonormalization of column-major `x_cm` (`n x m`).
///
/// Forms the exact `m x m` Gram matrix `G = X^T B X`, computes its compensated Cholesky factor
/// `L_G`, and applies the block triangular transform `X <- X L_G^{-T}` in level-3 block form.
/// Falls back to [`sym_gev_b_orthonormalize_colmajor`] if `G` fails Cholesky.
fn compact_wy_b_orthonormalize(
    b: &[f64],
    x_cm: &mut [f64],
    n: usize,
    m: usize,
) -> Result<f64, ExactGevError> {
    if m == 0 {
        return Ok(0.0);
    }
    if m == 1 {
        return sym_gev_b_orthonormalize_colmajor(b, x_cm, n, 1);
    }
    for pass in 0..2 {
        let mut g = vec![0.0_f64; m * m];
        for i in 0..m {
            let xi = &x_cm[i * n..(i + 1) * n];
            for j in 0..=i {
                let xj = &x_cm[j * n..(j + 1) * n];
                let val = accum_bilinear(b, xi, xj, n);
                g[i * m + j] = val;
                g[j * m + i] = val;
            }
        }
        let Ok(chol) = DenseSpdFactor::factor(&g, m, StorageOrder::RowMajor) else {
            return sym_gev_b_orthonormalize_colmajor(b, x_cm, n, m);
        };
        // Solve `L_G * y_row = x_row` for every row `r in 0..n` -> `X_new = X * L_G^{-T}`.
        let mut row = vec![0.0_f64; m];
        for r in 0..n {
            for j in 0..m {
                row[j] = x_cm[j * n + r];
            }
            if chol.forward(&mut row, 1, StorageOrder::ColMajor).is_err() {
                return sym_gev_b_orthonormalize_colmajor(b, x_cm, n, m);
            }
            for j in 0..m {
                x_cm[j * n + r] = row[j];
            }
        }
        if pass == 0 {
            let err = column_gram_err(b, x_cm, n, m);
            if err <= 8.0 * unit_roundoff() {
                return Ok(err);
            }
        }
    }
    Ok(column_gram_err(b, x_cm, n, m))
}

/// Exact `m x m` Rayleigh-Ritz rotation `X <- X * U` inside the current `B`-orthonormal subspace.
fn rayleigh_ritz_rotate_colmajor(
    a: &[f64],
    x_cm: &mut [f64],
    lambda: &mut [f64],
    n: usize,
    m: usize,
) -> Result<(), ExactGevError> {
    if m <= 1 {
        return Ok(());
    }
    let mut s = vec![0.0_f64; m * m];
    for i in 0..m {
        let xi = &x_cm[i * n..(i + 1) * n];
        for j in 0..=i {
            let xj = &x_cm[j * n..(j + 1) * n];
            let val = accum_bilinear(a, xi, xj, n);
            s[i * m + j] = val;
            s[j * m + i] = val;
        }
    }
    let (u_cm, mu) = jacobi_sym_eig(&s, m)?;
    let mut next = vec![0.0_f64; n * m];
    for col in 0..m {
        let u_col = &u_cm[col * m..(col + 1) * m];
        for r in 0..n {
            let mut sum = Sum2::new();
            for t in 0..m {
                sum.add_prod(x_cm[t * n + r], u_col[t]);
            }
            next[col * n + r] = sum.value();
        }
    }
    x_cm.copy_from_slice(&next);
    lambda.copy_from_slice(&mu);
    Ok(())
}

/// Column-major Compact-WY block subset eigenvector refinement for `A X = B X diag(lambda)`.
///
/// Alternates level-3 Compact-WY / CholeskyQR2 `B`-orthonormalization, exact `m x m`
/// Rayleigh-Ritz intra-cluster rotation, and bordered Newton orthogonal-complement updates.
/// Avoids small-denominator intra-cluster oscillation on tightly clustered eigenvalues.
#[allow(clippy::too_many_arguments)]
pub fn sym_gev_subset_refine_compact_wy_colmajor(
    a: &[f64],
    b: &[f64],
    x_cm: &mut [f64],
    lambda: &mut [f64],
    n: usize,
    m: usize,
    max_iters: usize,
    tol: f64,
) -> Result<GevRefineReport, ExactGevError> {
    in_default(|| {
        check_pair(a, b, n)?;
        check_tol(tol)?;
        checked_columns(x_cm, lambda, n, m)?;
        if m == 0 {
            return Ok(empty_report());
        }
        if n == 0 {
            return Err(ExactGevError::NonPositiveOverlap);
        }
        let factor = factor_spd(b, n)?;
        let mut ws = RefineWorkspace::new(n)?;
        let kind = OverlapKind::Dense { b, factor: &factor };
        prepare_scale(&mut ws, kind);

        let mut orth_err = compact_wy_b_orthonormalize(b, x_cm, n, m)?;
        if m > 1 {
            rayleigh_ritz_rotate_colmajor(a, x_cm, lambda, n, m)?;
        }

        let mut iters_used = 0_usize;
        let limit = normalization_tol();
        for iter in 0..max_iters {
            let mut all_conv = true;
            for k in 0..m {
                load_column(&mut ws, x_cm, k, n);
                let (lam_k, _, _) = rayleigh_forms(a, kind, &ws.column, n)?;
                lambda[k] = lam_k;
                let view = measure_column(a, kind, &mut ws, lam_k, n);
                if !converged_metric(view, tol, limit) {
                    all_conv = false;
                }
            }
            if all_conv {
                break;
            }
            iters_used = iter + 1;
            for k in 0..m {
                load_column(&mut ws, x_cm, k, n);
                let _ = refine_column(a, kind, &mut ws, &mut lambda[k], n, 1, tol)?;
                store_column(&ws, x_cm, k, n);
            }
            orth_err = compact_wy_b_orthonormalize(b, x_cm, n, m)?;
            if m > 1 {
                rayleigh_ritz_rotate_colmajor(a, x_cm, lambda, n, m)?;
            }
        }

        finish_report(
            a, kind, x_cm, lambda, n, m, iters_used, orth_err, tol, &mut ws,
        )
    })
}

/// Row-major wrapper around [`sym_gev_subset_refine_compact_wy_colmajor`].
#[allow(clippy::too_many_arguments)]
pub fn sym_gev_subset_refine_compact_wy(
    a: &[f64],
    b: &[f64],
    x: &mut [f64],
    lambda: &mut [f64],
    n: usize,
    m: usize,
    max_iters: usize,
    tol: f64,
) -> Result<GevRefineReport, ExactGevError> {
    let nm = n.checked_mul(m).ok_or(ExactGevError::Shape)?;
    if x.len() != nm || lambda.len() != m {
        return Err(ExactGevError::Shape);
    }
    let mut x_cm = row_major_to_col(x, n, m);
    let report =
        sym_gev_subset_refine_compact_wy_colmajor(a, b, &mut x_cm, lambda, n, m, max_iters, tol)?;
    write_row_major(&x_cm, n, m, x);
    Ok(report)
}

/// Certified Davis-Kahan `sin Theta` subspace bound for an approximate `m`-dimensional cluster.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterSubspaceBound {
    /// Outward upper bound on `||R||_{B^{-1}, F}` where `R = A X - B X diag(lambda)`.
    pub res_frob: f64,
    /// Outward upper bound on `||R||_{B^{-1}, 2}` (`<= res_frob`).
    pub res_spectral: f64,
    /// Outward upper bound on `||X^T B X - I_m||_F`.
    pub orth_defect: f64,
    /// Outward lower bound on the effective external gap `external_gap - max_k weyl_k`.
    pub effective_gap: f64,
    /// Certified Davis-Kahan upper bound on `||sin Theta_B(X, X_*)||_F` (`Inf` if uncertified).
    pub sin_theta_frob: f64,
    /// Certified Davis-Kahan upper bound on `||sin Theta_B(X, X_*)||_2` (`Inf` if uncertified).
    pub sin_theta_spectral: f64,
    /// `1` if `B` is proved SPD, `orth_defect < 1`, and `effective_gap > 0`; `0` otherwise.
    pub certified: u32,
    /// Reserved alignment padding (always `0`).
    pub reserved: u32,
}

/// Computes a certified generalized Davis-Kahan `sin Theta` subspace bound for an `m`-column
/// approximate invariant subspace `x_cm` (`n x m`, column-major) with cluster eigenvalues
/// `lambda[0..m]` separated from the rest of the spectrum by at least `external_gap > 0`.
pub fn sym_gev_cluster_subspace_bound(
    a: &[f64],
    b: &[f64],
    x_cm: &[f64],
    lambda: &[f64],
    n: usize,
    m: usize,
    external_gap: f64,
) -> Result<ClusterSubspaceBound, ExactGevError> {
    in_default(|| {
        check_pair(a, b, n)?;
        checked_columns(x_cm, lambda, n, m)?;
        if !(external_gap.is_finite() && external_gap > 0.0) {
            return Err(ExactGevError::NonFinite);
        }
        if m == 0 {
            return Ok(ClusterSubspaceBound {
                res_frob: 0.0,
                res_spectral: 0.0,
                orth_defect: 0.0,
                effective_gap: external_gap,
                sin_theta_frob: 0.0,
                sin_theta_spectral: 0.0,
                certified: 1,
                reserved: 0,
            });
        }
        let factor = factor_spd(b, n)?;
        let mut ws = RefineWorkspace::new(n)?;
        let kind = OverlapKind::Dense { b, factor: &factor };
        prepare_scale(&mut ws, kind);
        let radii = Radii::new(a, n, b, &factor);

        let mut res_sq_sum = 0.0_f64;
        let mut max_weyl = 0.0_f64;
        for k in 0..m {
            load_column(&mut ws, x_cm, k, n);
            let (_, _, xbx) = rayleigh_forms(a, kind, &ws.column, n)?;
            let _ = measure_column(a, kind, &mut ws, lambda[k], n);
            let weyl_k = radii.radius(&ws.column, lambda[k], [&ws.residual, &ws.lost], xbx);
            if weyl_k > max_weyl {
                max_weyl = weyl_k;
            }
            let rk_up = mul_up(weyl_k, next_up(sqrt_f64(xbx)));
            res_sq_sum = add_up(res_sq_sum, mul_up(rk_up, rk_up));
        }
        let res_frob = if res_sq_sum.is_finite() {
            next_up(sqrt_f64(res_sq_sum))
        } else {
            f64::INFINITY
        };
        let res_spectral = res_frob;

        // Exact outward upper bound on `||X^T B X - I_m||_F`.
        let u = unit_roundoff();
        let mut orth_sq = 0.0_f64;
        for i in 0..m {
            let xi = &x_cm[i * n..(i + 1) * n];
            for j in 0..m {
                let xj = &x_cm[j * n..(j + 1) * n];
                let gij = accum_bilinear(b, xi, xj, n);
                let delta = if i == j { 1.0 } else { 0.0 };
                let diff = add_up((gij - delta).abs(), mul_up(2.0 * u, gij.abs() + delta));
                orth_sq = add_up(orth_sq, mul_up(diff, diff));
            }
        }
        let orth_defect = if orth_sq.is_finite() {
            next_up(sqrt_f64(orth_sq))
        } else {
            f64::INFINITY
        };

        let effective_gap = sub_down(external_gap, max_weyl);
        if res_frob.is_finite() && orth_defect < 1.0 && effective_gap > 0.0 {
            let scale_lo = next_down(sqrt_f64(sub_down(1.0, orth_defect)));
            let denom = next_down(scale_lo * effective_gap);
            if denom > 0.0 && denom.is_finite() {
                let sin_f = div_up(res_frob, denom);
                let sin_2 = div_up(res_spectral, denom);
                return Ok(ClusterSubspaceBound {
                    res_frob,
                    res_spectral,
                    orth_defect,
                    effective_gap,
                    sin_theta_frob: sin_f,
                    sin_theta_spectral: sin_2,
                    certified: 1,
                    reserved: 0,
                });
            }
        }

        Ok(ClusterSubspaceBound {
            res_frob,
            res_spectral,
            orth_defect,
            effective_gap,
            sin_theta_frob: f64::INFINITY,
            sin_theta_spectral: f64::INFINITY,
            certified: 0,
            reserved: 0,
        })
    })
}

/// Certified a posteriori residual and angle perturbation bounds for a GSVD
/// `A X = U diag(c)`, `B X = V diag(s)` with `U^T U = I_k`, `V^T V = I_k`, `c_i^2 + s_i^2 = 1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GsvdCertBound {
    /// Outward upper bound on `||A X - U diag(c)||_F`.
    pub res_a_frob: f64,
    /// Outward upper bound on `||B X - V diag(s)||_F`.
    pub res_b_frob: f64,
    /// Outward upper bound on `||U^T U - I_k||_F`.
    pub orth_u_frob: f64,
    /// Outward upper bound on `||V^T V - I_k||_F`.
    pub orth_v_frob: f64,
    /// Outward upper bound on `max_i |c_i^2 + s_i^2 - 1|`.
    pub max_cs_norm_err: f64,
    /// Certified upper bound on generalized singular angle-pair perturbation (`Inf` if uncertified).
    pub pair_angle_bound: f64,
    /// `1` if `U`, `V` are nearly orthonormal (`< 0.5`) and `X` is certified nonsingular; `0` otherwise.
    pub certified: u32,
    /// Reserved alignment padding (always `0`).
    pub reserved: u32,
}

fn outward_frob_upper(entries: &[f64]) -> f64 {
    let u = unit_roundoff();
    let eta = f64::from_bits(1);
    let mut sum_sq = 0.0_f64;
    for &v in entries {
        if !v.is_finite() {
            return f64::INFINITY;
        }
        let mag = add_up(v.abs(), add_up(mul_up(u, v.abs()), eta));
        sum_sq = add_up(sum_sq, mul_up(mag, mag));
    }
    if sum_sq.is_finite() {
        next_up(sqrt_f64(sum_sq))
    } else {
        f64::INFINITY
    }
}

/// Computes certified a posteriori residual, orthogonality, normalization, and generalized
/// singular angle-pair perturbation bounds for approximate GSVD factors `(u, v, x, c, s)`.
///
/// Matrices are row-major: `a` is `m_a x n`, `b` is `m_b x n`, `u` is `m_a x k`, `v` is `m_b x k`,
/// `x` is `n x k`, and `c`, `s` have length `k`.
#[allow(clippy::too_many_arguments)]
pub fn gsvd_certified_bounds(
    a: &[f64],
    b: &[f64],
    u_mat: &[f64],
    v_mat: &[f64],
    x_mat: &[f64],
    c: &[f64],
    s: &[f64],
    m_a: usize,
    m_b: usize,
    n: usize,
    k: usize,
) -> Result<GsvdCertBound, ExactGevError> {
    if a.len() != m_a.checked_mul(n).ok_or(ExactGevError::Shape)?
        || b.len() != m_b.checked_mul(n).ok_or(ExactGevError::Shape)?
        || u_mat.len() != m_a.checked_mul(k).ok_or(ExactGevError::Shape)?
        || v_mat.len() != m_b.checked_mul(k).ok_or(ExactGevError::Shape)?
        || x_mat.len() != n.checked_mul(k).ok_or(ExactGevError::Shape)?
        || c.len() != k
        || s.len() != k
    {
        return Err(ExactGevError::Shape);
    }
    if !all_finite(a)
        || !all_finite(b)
        || !all_finite(u_mat)
        || !all_finite(v_mat)
        || !all_finite(x_mat)
        || !all_finite(c)
        || !all_finite(s)
    {
        return Err(ExactGevError::NonFinite);
    }
    if k == 0 {
        return Ok(GsvdCertBound {
            res_a_frob: 0.0,
            res_b_frob: 0.0,
            orth_u_frob: 0.0,
            orth_v_frob: 0.0,
            max_cs_norm_err: 0.0,
            pair_angle_bound: 0.0,
            certified: 1,
            reserved: 0,
        });
    }

    in_default(|| {
        // Exact single-rounding residuals `R_A = A X - U diag(c)` and `R_B = B X - V diag(s)`.
        let mut uc = vec![0.0_f64; m_a * k];
        for i in 0..m_a {
            for j in 0..k {
                uc[i * k + j] = u_mat[i * k + j] * c[j];
            }
        }
        let mut r_a = vec![0.0_f64; m_a * k];
        gemm_exact_residual(a, x_mat, &uc, m_a, n, k, &mut r_a).map_err(map_dense)?;
        // Add outward bound for `U_ij * c_j` rounding error into `r_a` Frobenius bound.
        let eps = unit_roundoff();
        let mut uc_err_sq = 0.0_f64;
        for &v in &uc {
            let e = mul_up(eps, v.abs());
            uc_err_sq = add_up(uc_err_sq, mul_up(e, e));
        }
        let res_a_frob = add_up(outward_frob_upper(&r_a), next_up(sqrt_f64(uc_err_sq)));

        let mut vs = vec![0.0_f64; m_b * k];
        for i in 0..m_b {
            for j in 0..k {
                vs[i * k + j] = v_mat[i * k + j] * s[j];
            }
        }
        let mut r_b = vec![0.0_f64; m_b * k];
        gemm_exact_residual(b, x_mat, &vs, m_b, n, k, &mut r_b).map_err(map_dense)?;
        let mut vs_err_sq = 0.0_f64;
        for &v in &vs {
            let e = mul_up(eps, v.abs());
            vs_err_sq = add_up(vs_err_sq, mul_up(e, e));
        }
        let res_b_frob = add_up(outward_frob_upper(&r_b), next_up(sqrt_f64(vs_err_sq)));

        // Exact orthogonality defects `||U^T U - I_k||_F` and `||V^T V - I_k||_F`.
        let eye_k = identity(k);
        let u_t = row_major_to_col(u_mat, m_a, k);
        let mut e_u = vec![0.0_f64; k * k];
        gemm_exact_residual(&u_t, u_mat, &eye_k, k, m_a, k, &mut e_u).map_err(map_dense)?;
        let orth_u_frob = outward_frob_upper(&e_u);

        let v_t = row_major_to_col(v_mat, m_b, k);
        let mut e_v = vec![0.0_f64; k * k];
        gemm_exact_residual(&v_t, v_mat, &eye_k, k, m_b, k, &mut e_v).map_err(map_dense)?;
        let orth_v_frob = outward_frob_upper(&e_v);

        // Exact `c_i^2 + s_i^2 - 1` normalization error via `ReproAcc`.
        let mut max_cs_norm_err = 0.0_f64;
        for i in 0..k {
            let mut acc = ReproAcc::new();
            acc.add_prod(c[i], c[i]);
            acc.add_prod(s[i], s[i]);
            acc.add(-1.0);
            let e = add_up(acc.finalize().abs(), mul_up(2.0 * eps, 1.0));
            if e > max_cs_norm_err {
                max_cs_norm_err = e;
            }
        }

        // Certify `sigma_min(X)` lower bound via `G_X = X^T X` and `inverse_residual_bound`.
        let x_t = row_major_to_col(x_mat, n, k);
        let g_x = gemm_product(&x_t, x_mat, k, n, k)?;
        let mut sigma_min_lo = 0.0_f64;
        if let Ok(gx_fac) = DenseSpdFactor::factor(&g_x, k, StorageOrder::RowMajor)
            && let Ok(z_inv) = gx_fac.inverse()
            && let Ok(inv_b) = inverse_residual_bound(k, &g_x, &z_inv)
        {
            // Account for rounding of `g_x` relative to exact `X^T X`: `<= k * u * ||X||_F^2`.
            let x_frob = outward_frob_upper(x_mat);
            let delta_gx = mul_up(mul_up(k as f64, eps), mul_up(x_frob, x_frob));
            let g_inv_raw = add_up(inv_b.z_inf, inv_b.inv_error);
            let prod = mul_up(delta_gx, g_inv_raw);
            if prod < 0.5 && g_inv_raw.is_finite() && g_inv_raw > 0.0 {
                let g_inv_up = div_up(g_inv_raw, sub_down(1.0, prod));
                let s_inv = next_up(sqrt_f64(g_inv_up));
                if s_inv.is_finite() && s_inv > 0.0 {
                    sigma_min_lo = next_down(1.0 / s_inv);
                }
            }
        }

        if orth_u_frob < 0.5
            && orth_v_frob < 0.5
            && max_cs_norm_err < 0.5
            && sigma_min_lo > 0.0
            && res_a_frob.is_finite()
            && res_b_frob.is_finite()
        {
            let res_stack = next_up(hypot_certified(res_a_frob, res_b_frob));
            let orth_slack = add_up(add_up(orth_u_frob, orth_v_frob), max_cs_norm_err);
            let pair_angle_bound = add_up(div_up(res_stack, sigma_min_lo), orth_slack);
            return Ok(GsvdCertBound {
                res_a_frob,
                res_b_frob,
                orth_u_frob,
                orth_v_frob,
                max_cs_norm_err,
                pair_angle_bound,
                certified: 1,
                reserved: 0,
            });
        }

        Ok(GsvdCertBound {
            res_a_frob,
            res_b_frob,
            orth_u_frob,
            orth_v_frob,
            max_cs_norm_err,
            pair_angle_bound: f64::INFINITY,
            certified: 0,
            reserved: 0,
        })
    })
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::*;
    use crate::unit_roundoff;

    fn pow2(e: i32) -> f64 {
        f64::from_bits(((1023 + e) as u64) << 52)
    }

    fn diagonal(values: &[f64]) -> Vec<f64> {
        let n = values.len();
        let mut mat = vec![0.0; n * n];
        for (i, &value) in values.iter().enumerate() {
            mat[i * n + i] = value;
        }
        mat
    }

    fn eye(n: usize) -> Vec<f64> {
        diagonal(&vec![1.0; n])
    }

    fn ax_minus_b(a: &[f64], x: &[f64], b: &[f64], n: usize) -> f64 {
        let mut worst = 0.0_f64;
        for i in 0..n {
            let mut sum = 0.0_f64;
            for j in 0..n {
                sum += a[i * n + j] * x[j];
            }
            worst = worst.max((sum - b[i]).abs());
        }
        worst
    }

    fn assert_bk(a: &[f64], rhs: &[f64]) {
        let n = rhs.len();
        let mut fac = a.to_vec();
        let mut pivots = Vec::new();
        let mut nz1 = Vec::new();
        let mut nz2 = Vec::new();
        let mut l1s = Vec::new();
        let mut l2s = Vec::new();
        bk_factor(
            &mut fac,
            n,
            &mut pivots,
            &mut nz1,
            &mut nz2,
            &mut l1s,
            &mut l2s,
        )
        .unwrap();
        let mut y = vec![0.0; n];
        bk_solve(&fac, &pivots, rhs, &mut y).unwrap();
        let scale = rhs.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        let err = ax_minus_b(a, &y, rhs, n);
        assert!(err <= 1e-10 * scale, "residual {err}");
    }

    #[test]
    fn bunch_kaufman_solves_indefinite_systems() {
        assert_bk(&[2.0], &[4.0]);
        assert_bk(
            &[4.0, 1.0, 2.0, 1.0, -3.0, 0.5, 2.0, 0.5, 5.0],
            &[1.0, 2.0, 3.0],
        );
        assert_bk(
            &[1.0, 0.0, -1.0, 0.0, 2.0, -1.0, -1.0, -1.0, 0.0],
            &[0.5, -1.0, 0.25],
        );
        assert_bk(
            &[0.0, 2.0, 1.0, 2.0, 0.0, 0.5, 1.0, 0.5, -1.0],
            &[1.0, -2.0, 0.5],
        );
    }

    #[test]
    fn bunch_kaufman_random_diagonal_dominant() {
        let mut seed = 0x1234_5678_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed
        };
        for n in 1..=6 {
            for _trial in 0..12 {
                let mut a = vec![0.0; n * n];
                for i in 0..n {
                    for j in (i + 1)..n {
                        let u = ((next() >> 40) as i64 % 21) - 10;
                        let v = u as f64 / 10.0;
                        a[i * n + j] = v;
                        a[j * n + i] = v;
                    }
                    let diag = if i % 2 == 0 {
                        (n as f64) + 3.0
                    } else {
                        -((n as f64) + 3.0)
                    };
                    a[i * n + i] = diag;
                }
                let rhs: Vec<f64> = (0..n).map(|_| ((next() >> 48) as i64 % 9) as f64).collect();
                assert_bk(&a, &rhs);
            }
        }
        let mut fac = vec![0.0];
        let mut pivots = Vec::new();
        let mut nz1 = Vec::new();
        let mut nz2 = Vec::new();
        let mut l1s = Vec::new();
        let mut l2s = Vec::new();
        bk_factor(
            &mut fac,
            1,
            &mut pivots,
            &mut nz1,
            &mut nz2,
            &mut l1s,
            &mut l2s,
        )
        .unwrap();
        let mut y = vec![0.0];
        assert_eq!(
            bk_solve(&fac, &pivots, &[1.0], &mut y),
            Err(ExactGevError::NotConverged)
        );
    }

    #[test]
    fn bunch_kaufman_extreme_pivot_scales() {
        let tiny = pow2(-664);
        assert_bk(&[0.0, tiny, tiny, 0.0], &[tiny, 0.0]);
        let huge = pow2(664);
        assert_bk(&[0.0, huge, huge, 0.0], &[huge, 0.0]);
        assert_bk(&[pow2(600)], &[pow2(600)]);
        assert_bk(&[pow2(-600)], &[pow2(-600)]);
    }

    #[test]
    fn triple_product_residual_is_single_rounding() {
        let a_bits = 0xba62_3a77_8133_2876;
        let b_bits = 0x4b99_e4d6_1846_d424;
        let c_bits = 0x447b_4862_fb97_d435;
        let a = [0.0];
        let b = [f64::from_bits(b_bits)];
        let x = [f64::from_bits(c_bits)];
        let lambda = [f64::from_bits(a_bits)];
        let mut residual = [0.0];
        sym_gev_exact_residual(&a, &b, &x, &lambda, 1, 1, &mut residual).unwrap();
        assert_eq!(residual[0].to_bits(), 0x4a99_26c8_b67d_725d);
        let naive = -((f64::from_bits(a_bits) * f64::from_bits(b_bits)) * f64::from_bits(c_bits));
        assert_ne!(naive.to_bits(), residual[0].to_bits());
    }

    #[test]
    fn triple_product_matches_fraction_endpoints() {
        let s = f64::from_bits(1);
        let mut residual = [0.0];
        sym_gev_exact_residual(&[0.0], &[s], &[s], &[s], 1, 1, &mut residual).unwrap();
        assert_eq!(residual[0].to_bits(), 0x8000_0000_0000_0000);
        sym_gev_exact_residual(&[0.0], &[s], &[s], &[-s], 1, 1, &mut residual).unwrap();
        assert_eq!(residual[0].to_bits(), 0);
        let m = f64::MAX;
        sym_gev_exact_residual(&[0.0], &[m], &[m], &[m], 1, 1, &mut residual).unwrap();
        assert_eq!(residual[0].to_bits(), 0xfff0_0000_0000_0000);
        let a = ((1_u64 << 27) - 1) as f64;
        let b = ((1_u64 << 27) + 1) as f64;
        let c = pow2(-53);
        sym_gev_exact_residual(&[0.0], &[a], &[c], &[-b], 1, 1, &mut residual).unwrap();
        assert_eq!(residual[0].to_bits(), 0x4000_0000_0000_0000);
        sym_gev_exact_residual(&[0.0], &[1.0], &[1.0], &[-0.0], 1, 1, &mut residual).unwrap();
        assert_eq!(residual[0].to_bits(), 0);
    }

    #[test]
    fn residual_cancellation_and_rayleigh_are_exact() {
        let a = vec![1.0; 9];
        let b = eye(3);
        let x = [pow2(53), 1.0, -pow2(53)];
        let mut residual = [0.0; 3];
        sym_gev_exact_residual_colmajor(&a, &b, &x, &[0.0], 3, 1, &mut residual).unwrap();
        assert_eq!(residual, [1.0, 1.0, 1.0]);

        let b_cancel = diagonal(&[pow2(53), 1.0, -pow2(53)]);
        let (lambda, xax, xbx) =
            sym_gev_exact_rayleigh(&eye(3), &b_cancel, &[1.0, 1.0, 1.0], 3).unwrap();
        assert_eq!(xbx, 1.0);
        assert_eq!(xax, 3.0);
        assert_eq!(lambda, 3.0);

        let mut empty: [f64; 0] = [];
        sym_gev_exact_residual(&[], &[], &[], &[], 0, 0, &mut empty).unwrap();
        assert_eq!(
            sym_gev_exact_rayleigh(&eye(1), &[-1.0], &[1.0], 1),
            Err(ExactGevError::NonPositiveOverlap)
        );
        assert_eq!(
            sym_gev_exact_residual(&[1.0, 0.0], &eye(1), &[1.0], &[0.0], 1, 1, &mut [0.0]),
            Err(ExactGevError::Shape)
        );
        assert_eq!(
            sym_gev_exact_residual(&[f64::NAN], &eye(1), &[1.0], &[0.0], 1, 1, &mut [0.0]),
            Err(ExactGevError::NonFinite)
        );
        assert_eq!(
            sym_gev_exact_rayleigh(&[], &[], &[], usize::MAX),
            Err(ExactGevError::Shape)
        );
    }

    #[test]
    fn rayleigh_quotient_survives_underflow_and_overflow() {
        let (lambda, xax, xbx) =
            sym_gev_exact_rayleigh(&[pow2(-150)], &[1.0], &[pow2(-525)], 1).unwrap();
        assert_eq!(xax.to_bits(), 0);
        assert_eq!(xbx.to_bits(), 0x1_000000);
        assert_eq!(lambda, pow2(-150));

        let (lam_h, xax_h, xbx_h) =
            sym_gev_exact_rayleigh(&[1.0], &[1.0], &[pow2(600)], 1).unwrap();
        assert_eq!(lam_h, 1.0);
        assert!(xax_h.is_infinite() && xbx_h.is_infinite());

        let (lam_t, xax_t, xbx_t) =
            sym_gev_exact_rayleigh(&[1.0], &[1.0], &[pow2(-600)], 1).unwrap();
        assert_eq!(lam_t, 1.0);
        assert_eq!(xax_t, 0.0);
        assert_eq!(xbx_t, 0.0);

        for exp in [-600, -525, -1, 0, 1, 2, 10, 600] {
            let (lam, _, _) = sym_gev_exact_rayleigh(&[8.0], &[1.0], &[pow2(exp)], 1).unwrap();
            assert_eq!(lam, 8.0, "exp {exp}");
        }
        let (lam_n, _, _) = sym_gev_exact_rayleigh(&[-4.0], &[1.0], &[pow2(600)], 1).unwrap();
        assert_eq!(lam_n, -4.0);
    }

    #[test]
    fn b_orthonormalize_and_breakdown() {
        let b = eye(2);
        let mut x = [3.0, 0.0, 0.0, 4.0];
        let err = sym_gev_b_orthonormalize_colmajor(&b, &mut x, 2, 2).unwrap();
        assert!(err < 1e-12, "{err}");
        assert!((x[0] - 1.0).abs() < 1e-12);
        assert!((x[3] - 1.0).abs() < 1e-12);
        let mut dependent = [1.0, 0.0, 2.0, 0.0];
        assert_eq!(
            sym_gev_b_orthonormalize_colmajor(&b, &mut dependent, 2, 2),
            Err(ExactGevError::PivotBreakdown(1))
        );
        assert_eq!(
            sym_gev_b_orthonormalize_colmajor(&b, &mut [], 2, 0).unwrap(),
            0.0
        );
        for scale in [pow2(-600), pow2(600)] {
            let mut wide = [scale, 0.0, 0.0, scale];
            let wide_err = sym_gev_b_orthonormalize_colmajor(&b, &mut wide, 2, 2).unwrap();
            assert!(wide_err < 1e-12, "orth scale {scale:e} err {wide_err:e}");
            assert!((wide[0] - 1.0).abs() < 1e-12, "{wide:?}");
            assert!((wide[3] - 1.0).abs() < 1e-12, "{wide:?}");
            let mut skew = [scale, scale, 0.0, scale];
            let skew_err = sym_gev_b_orthonormalize_colmajor(&b, &mut skew, 2, 2).unwrap();
            assert!(
                skew_err < 1e-12,
                "skew scale {scale:e} err {skew_err:e} x {skew:?}"
            );
        }
    }

    #[test]
    fn subset_refine_recovers_closed_form_eigenpair() {
        let a = [2.0, 0.5, 0.5, 3.0];
        let b = eye(2);
        let mut x = [1.0, 2.4];
        let mut lambda = [0.0];
        let report =
            sym_gev_subset_refine_colmajor(&a, &b, &mut x, &mut lambda, 2, 1, 8, 1e-12).unwrap();
        let lam_hi = (5.0 + sqrt_f64(2.0)) / 2.0;
        assert!(report.converged, "{report:?}");
        assert!((lambda[0] - lam_hi).abs() < 1e-10, "{}", lambda[0]);
        assert!(report.max_rel_residual <= 1e-12);
        let err = (lambda[0] - lam_hi).abs();
        let weyl = report.weyl_eig_bounds[0];
        assert!(err <= weyl * (1.0 + 1e-8) + 16.0 * unit_roundoff() * lam_hi);
        assert!(report.kato_temple_bounds[0] <= weyl * (1.0 + 1e-8) + 1e-18);

        let mut x_row = [1.0, 2.4];
        let mut lambda_row = [0.0];
        let row =
            sym_gev_subset_refine(&a, &b, &mut x_row, &mut lambda_row, 2, 1, 8, 1e-12).unwrap();
        assert!(row.converged);
        assert!((lambda_row[0] - lam_hi).abs() < 1e-10);
    }

    fn scaled_pencil() -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let bdiag = vec![pow2(40), pow2(40), pow2(-6), 1.0];
        let evals = vec![pow2(13), -pow2(11), pow2(12), pow2(7)];
        let adiag: Vec<f64> = evals
            .iter()
            .zip(&bdiag)
            .map(|(lam, bii)| lam * bii)
            .collect();
        (diagonal(&adiag), diagonal(&bdiag), bdiag, evals)
    }

    fn b_normalize(b: &[f64], x: &mut [f64]) {
        let n = x.len();
        let (_, _, xbx) = sym_gev_exact_rayleigh(b, b, x, n).unwrap();
        let scale = 1.0 / sqrt_f64(xbx);
        for value in x.iter_mut() {
            *value *= scale;
        }
    }

    #[test]
    fn scaled_pencil_refinement_and_weyl_bound() {
        let (a, b, bdiag, evals) = scaled_pencil();
        let a_max = evals
            .iter()
            .zip(&bdiag)
            .map(|(lam, bii)| (lam * bii).abs())
            .fold(0.0, f64::max);
        let b_max = bdiag.iter().copied().fold(0.0, f64::max);
        let b_min = bdiag.iter().copied().fold(f64::MAX, f64::min);
        assert!(a_max > 1.0e15 && a_max < 1.0e17);
        assert!(b_max / b_min > 1.0e13 && b_max / b_min < 1.0e15);
        assert!(evals[0].abs() > 1.0e3 && evals[0].abs() < 1.0e5);

        let mut x = vec![0.0; 4];
        x[0] = 1.0 / sqrt_f64(bdiag[0]);
        x[1] = 1.0e-5 / sqrt_f64(bdiag[1]);
        b_normalize(&b, &mut x);
        let mut lambda = [0.0];
        let mut x_cert = x.clone();
        let certified =
            sym_gev_subset_refine_colmajor(&a, &b, &mut x_cert, &mut lambda, 4, 1, 0, 1e-15)
                .unwrap();
        let err = (lambda[0] - evals[0]).abs();
        let weyl = certified.weyl_eig_bounds[0];
        assert!(
            err <= weyl * (1.0 + 1e-8) + 16.0 * unit_roundoff() * evals[0].abs(),
            "err {err:e} weyl {weyl:e}"
        );

        let mut x_ref = x;
        let mut lambda_ref = [1.0];
        let report =
            sym_gev_subset_refine_colmajor(&a, &b, &mut x_ref, &mut lambda_ref, 4, 1, 8, 1e-12)
                .unwrap();
        assert!(report.converged, "{report:?}");
        assert!((lambda_ref[0] - evals[0]).abs() / evals[0] < 1e-12);
        assert!(report.max_rel_residual <= 1e-12);

        let mut x2 = vec![0.0; 8];
        x2[0] = 1.0 / sqrt_f64(bdiag[0]);
        x2[1] = 1.0e-5 / sqrt_f64(bdiag[1]);
        x2[4] = -1.0e-5 / sqrt_f64(bdiag[0]);
        x2[5] = 1.0 / sqrt_f64(bdiag[1]);
        b_normalize(&b, &mut x2[..4]);
        b_normalize(&b, &mut x2[4..8]);
        let mut lams = [0.0, 0.0];
        let pair =
            sym_gev_subset_refine_colmajor(&a, &b, &mut x2, &mut lams, 4, 2, 8, 1e-10).unwrap();
        assert!(pair.converged, "{pair:?}");
        assert!((lams[0] - evals[0]).abs() / evals[0].abs() < 1e-9);
        assert!((lams[1] - evals[1]).abs() / evals[1].abs() < 1e-9);
        for k in 0..2 {
            let error = (lams[k] - evals[k]).abs();
            let bound = pair.weyl_eig_bounds[k];
            assert!(pair.kato_temple_bounds[k] <= bound * (1.0 + 1e-8) + 1e-15);
            assert!(error <= bound * (1.0 + 1e-6) + 16.0 * unit_roundoff() * evals[k].abs());
        }
        let indefinite_b = [1.0, 2.0, 2.0, 1.0];
        assert_eq!(
            sym_gev_subset_refine_colmajor(
                &eye(2),
                &indefinite_b,
                &mut [1.0, 0.0],
                &mut [0.0],
                2,
                1,
                2,
                1e-8,
            ),
            Err(ExactGevError::PivotBreakdown(1))
        );
        assert_eq!(
            sym_gev_subset_refine_colmajor(
                &eye(2),
                &diagonal(&[1.0, -1.0]),
                &mut [1.0, 0.0],
                &mut [0.0],
                2,
                1,
                2,
                1e-8,
            ),
            Err(ExactGevError::NonPositiveOverlap)
        );
    }

    #[test]
    fn tiny_column_subset_refine_recovers_eigenvalue() {
        let mut x = [pow2(-600)];
        let mut lambda = [0.0];
        let report =
            sym_gev_subset_refine_colmajor(&[8.0], &[1.0], &mut x, &mut lambda, 1, 1, 4, 1e-12)
                .unwrap();
        assert!(report.converged, "{report:?}");
        assert_eq!(lambda[0], 8.0);
        assert!((x[0].abs() - 1.0).abs() < 1e-12, "{}", x[0]);
    }

    #[test]
    fn weyl_bound_scales_with_b_norm() {
        let a = diagonal(&[1.0, 2.0]);
        let b = eye(2);
        let mut x = [0.5, 0.5];
        let mut lambda = [0.0];
        let report =
            sym_gev_subset_refine_colmajor(&a, &b, &mut x, &mut lambda, 2, 1, 0, 0.0).unwrap();
        let err = (lambda[0] - 1.0).abs().min((lambda[0] - 2.0).abs());
        assert!(
            report.weyl_eig_bounds[0] + 1e-15 >= err,
            "weyl {} err {} lambda {}",
            report.weyl_eig_bounds[0],
            err,
            lambda[0]
        );
        assert!(report.weyl_eig_bounds[0] >= 0.5);
        assert!(
            report.weyl_eig_bounds[0] < 0.51,
            "{}",
            report.weyl_eig_bounds[0]
        );
    }

    #[test]
    fn weyl_overflowed_residual_is_not_a_tiny_bound() {
        let m = pow2(1023);
        let a = [0.0, m, m, 0.0];
        let b = eye(2);
        let mut x = [pow2(500), 0.0];
        let mut lambda = [0.0];
        let report =
            sym_gev_subset_refine_colmajor(&a, &b, &mut x, &mut lambda, 2, 1, 0, 0.0).unwrap();
        assert_eq!(lambda[0], 0.0);
        let gap = m;
        assert!(
            report.weyl_eig_bounds[0] >= gap,
            "weyl {} gap {}",
            report.weyl_eig_bounds[0],
            gap
        );
        assert!(report.weyl_eig_bounds[0].is_infinite());
        assert!(report.kato_temple_bounds[0].is_infinite());
    }

    #[test]
    fn weyl_sharp_half_gap_stays_above_error() {
        let a = diagonal(&[0.0, 1.0]);
        let mut x = [1.0, 1.0];
        let mut lambda = [0.0];
        let report =
            sym_gev_subset_refine_colmajor(&a, &eye(2), &mut x, &mut lambda, 2, 1, 0, 0.0).unwrap();
        let err = lambda[0].abs().min((lambda[0] - 1.0).abs());
        assert!(
            report.weyl_eig_bounds[0] >= err,
            "weyl {:.16e} err {:.16e} lambda {:.16e}",
            report.weyl_eig_bounds[0],
            err,
            lambda[0]
        );
    }

    #[test]
    fn weyl_ill_conditioned_mixture_stays_above_gap() {
        for k in [20_i32, 27, 45] {
            let c = 1.0 - pow2(-k);
            let schur = pow2(1 - k) - pow2(-2 * k);
            let eig = 1.0 / schur;
            let scale = sqrt_f64(schur);
            let mut x = [1.0 + (-c / scale), 1.0 / scale];
            let mut lambda = [0.0];
            let b = [1.0, c, c, 1.0];
            let a = [0.0, 0.0, 0.0, 1.0];
            let report =
                sym_gev_subset_refine_colmajor(&a, &b, &mut x, &mut lambda, 2, 1, 0, 0.0).unwrap();
            let dist = lambda[0].abs().min((lambda[0] - eig).abs());
            assert!(
                report.weyl_eig_bounds[0] >= dist,
                "k {k} weyl {:.16e} dist {:.16e} rayleigh {:.16e} eig {:.16e}",
                report.weyl_eig_bounds[0],
                dist,
                lambda[0],
                eig
            );
        }
    }

    #[test]
    fn kato_temple_full_spectrum_is_quadratic_and_safe() {
        let a = diagonal(&[0.0, 100.0]);
        let b = eye(2);
        let mut x = [1.0, 1.0e-8, 0.0, 1.0];
        let mut lambda = [0.0, 0.0];
        let report =
            sym_gev_subset_refine_colmajor(&a, &b, &mut x, &mut lambda, 2, 2, 0, 0.0).unwrap();
        let err = lambda[0].abs().min((lambda[0] - 100.0).abs());
        let weyl = report.weyl_eig_bounds[0];
        let kt = report.kato_temple_bounds[0];
        assert!(kt + 1e-18 >= err, "kt {kt:e} err {err:e} weyl {weyl:e}");
        assert!(kt <= weyl * (1.0 + 1e-12) + 1e-30);
        assert!(kt < weyl * 0.1, "kt {kt:e} weyl {weyl:e}");

        let wide = diagonal(&[0.0, 0.0625, 64.0]);
        let mut x3 = [1.0, 0.0625, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0, 0.125];
        let mut lam3 = [0.0, 0.0, 0.0];
        let overlap =
            sym_gev_subset_refine_colmajor(&wide, &eye(3), &mut x3, &mut lam3, 3, 3, 0, 0.0)
                .unwrap();
        let err0 = lam3[0].abs().min((lam3[0] - 0.0625).abs());
        assert!(
            overlap.kato_temple_bounds[0] + 1e-18 >= err0,
            "kt {} err {} weyl {}",
            overlap.kato_temple_bounds[0],
            err0,
            overlap.weyl_eig_bounds[0]
        );
    }

    #[test]
    fn kato_temple_subset_does_not_undercut_error() {
        let a = diagonal(&[0.0, 0.0625, 64.0]);
        let b = eye(3);
        let mut x = [1.0, 0.0625, 0.0, 0.0, 0.0, 1.0];
        let mut lambda = [0.0, 0.0];
        let report =
            sym_gev_subset_refine_colmajor(&a, &b, &mut x, &mut lambda, 3, 2, 0, 0.0).unwrap();
        let err = lambda[0].abs();
        assert!(
            report.kato_temple_bounds[0] + 1e-18 >= err,
            "kt {} err {} weyl {}",
            report.kato_temple_bounds[0],
            err,
            report.weyl_eig_bounds[0]
        );
    }

    #[test]
    fn kato_temple_degenerate_disks_fall_back_to_weyl() {
        let a = diagonal(&[1.0, 1.0]);
        let mut x = [1.0, 1.0e-6, 0.0, 1.0];
        let mut lambda = [0.0, 0.0];
        let report =
            sym_gev_subset_refine_colmajor(&a, &eye(2), &mut x, &mut lambda, 2, 2, 0, 0.0).unwrap();
        let err = (lambda[0] - 1.0).abs();
        assert!(
            report.kato_temple_bounds[0] + 1e-18 >= err,
            "kt {} err {} weyl {}",
            report.kato_temple_bounds[0],
            err,
            report.weyl_eig_bounds[0]
        );
        assert_eq!(report.kato_temple_bounds[0], report.weyl_eig_bounds[0]);
    }

    #[test]
    fn relative_residual_keeps_subnormal_ratio() {
        let tiny = f64::from_bits(1_u64 << 34);
        let mut dr = [0.0];
        let mut dax = [0.0];
        let mut dbx = [0.0];
        let (rel, _) = scaled_pair_residual(
            &[1.0],
            &[tiny],
            &[0.0],
            &[tiny],
            &[0.0],
            0.0,
            &mut dr,
            &mut dax,
            &mut dbx,
        );
        assert!(rel > 0.5, "rel {rel:e}");
    }

    #[test]
    fn relative_residual_keeps_overflowed_ratio() {
        let huge = pow2(1023);
        let mut dr = [0.0];
        let mut dax = [0.0];
        let mut dbx = [0.0];
        let (rel, _) = scaled_pair_residual(
            &[1.0],
            &[huge],
            &[0.0],
            &[huge],
            &[huge],
            huge,
            &mut dr,
            &mut dax,
            &mut dbx,
        );
        assert!(rel > pow2(-1024) && rel < pow2(-1020), "rel {rel:e}");
    }

    #[test]
    fn row_backward_reports_a_residual_that_underflowed() {
        // K X = 2^-972 (1 - 2^-104), so the residual 2^-1076 rounds to zero.
        let k = pow2(-1022) + f64::from_bits(1);
        let x = [((1_u64 << 52) - 1) as f64 * 0.25];
        let error = row_backward(&[k], &x, pow2(-972), 0.0, 0, 1);
        assert!(
            error >= pow2(-105) && error <= pow2(-104),
            "underflowed residual: {error:e}"
        );
        assert_eq!(row_backward(&[k], &[2.0], 2.0 * k, 0.0, 0, 1), 0.0);
        assert_eq!(row_backward(&[0.0], &[1.0], 0.0, 0.0, 0, 1), 0.0);

        // The products are 2^-1080 and 2^-1200, below every binary64 number.
        let a = [pow2(-600), pow2(-600)];
        let x = [pow2(-480), pow2(-600)];
        let error = row_backward(&a, &x, 0.0, 0.0, 0, 2);
        assert!((1.0..1.0 + 1e-15).contains(&error), "{error:e}");
        let x = [x[0], -x[0]];
        assert_eq!(row_backward(&a, &x, 0.0, 0.0, 0, 2), 0.0);

        let mut x = [0.0];
        let (_, error) =
            spd_solve_refine_colmajor(&[3e-181], &[1e-310], &mut x, 1, 1, 0, 1.0).unwrap();
        assert!((4.57e-17..4.59e-17).contains(&error), "{error:e}");
    }

    #[test]
    fn lost_to_underflow_is_zero_only_for_zero() {
        let mut acc = [0_u64; TRIPLE_LIMBS];
        assert_eq!(lost_to_underflow(&acc, 0.0), 0.0);
        let least = f64::from_bits(1);
        add_exact_triple(&mut acc, least, least, least);
        assert_eq!(lost_to_underflow(&acc, 0.0), least);
        let mut acc = [0_u64; TRIPLE_LIMBS];
        add_exact_triple(&mut acc, -pow2(-1000), pow2(-1000), 1.0);
        assert_eq!(lost_to_underflow(&acc, -0.0), -1.0);
        assert_eq!(lost_to_underflow(&acc, 1.0), 0.0);
    }

    #[test]
    fn relative_residual_reports_an_underflow() {
        // B is no even power of two, so A X - lambda B X is not zero, but it is below 2^-1075.
        let (a, b) = ([f64::from_bits(1 << 14)], [3.0 * pow2(-62)]);
        let mut x = [1.0 / sqrt_f64(b[0])];
        let mut lambda = [a[0] / b[0]];
        let report =
            sym_gev_subset_refine_colmajor(&a, &b, &mut x, &mut lambda, 1, 1, 3, 1e-14).unwrap();
        let mut residual = [1.0];
        sym_gev_exact_residual(&a, &b, &x, &lambda, 1, 1, &mut residual).unwrap();
        assert_eq!(residual, [0.0]);
        let rel = report.max_rel_residual;
        assert!(rel > 0.0 && rel < 1e-15, "{rel:e}");
        assert!(report.converged);

        // Every term is exact, so the residual is zero.
        let (b, mut x) = ([pow2(-60)], [pow2(30)]);
        let mut lambda = [a[0] / b[0]];
        let report =
            sym_gev_subset_refine_colmajor(&a, &b, &mut x, &mut lambda, 1, 1, 3, 0.0).unwrap();
        assert_eq!(report.max_rel_residual, 0.0);
        assert!(report.converged);

        // A x underflows to zero and lambda does too.
        let (a, b) = ([f64::from_bits(1)], [pow2(1000)]);
        let (mut x, mut lambda) = ([pow2(-500)], [0.0]);
        let report =
            sym_gev_subset_refine_colmajor(&a, &b, &mut x, &mut lambda, 1, 1, 1, 1e-14).unwrap();
        assert_eq!((lambda[0], report.max_rel_residual), (0.0, 1.0));
    }

    #[test]
    fn component_backward_cancellation_does_not_report_zero() {
        let a = [1e308, -1e308, -1e308, 1e308];
        let x = [1.0, 1.0];
        let rhs = [1e308, 0.0];
        let residual = [1e308, 0.0];
        let be = component_backward(&a, &x, &rhs, &residual, 2);
        assert!(be > 0.1, "be {be:e}");
    }

    #[test]
    fn component_backward_extreme_dynamic_range() {
        let huge = pow2(600);
        let tiny = pow2(-600);
        let a = [huge, -huge];
        let x = [tiny, tiny];
        let residual = [pow2(-20)];
        let be = component_backward(&a, &x, &[0.0], &residual, 1);
        assert!(be > pow2(-22) && be < pow2(-19), "be {be:e}");
    }

    #[test]
    fn ogita_aishima_full_spectrum_converges() {
        let evals = [1.0, 2.0, 5.0];
        let a = diagonal(&evals);
        let b = eye(3);
        let mut x = [1.0, 1.0e-3, 0.0, -1.0e-3, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut lambda = [0.0; 3];
        let report =
            ogita_aishima_sygev_refine_colmajor(&a, &b, &mut x, &mut lambda, 3, 8, 1e-10).unwrap();
        assert!(report.converged, "{report:?}");
        for k in 0..3 {
            assert!((lambda[k] - evals[k]).abs() < 1e-10, "{}", lambda[k]);
            let err = (lambda[k] - evals[k]).abs();
            assert!(err <= report.weyl_eig_bounds[k] + 1e-12);
        }
        let mut x_row = eye(3);
        let mut lambda_row = evals;
        let row =
            ogita_aishima_sygev_refine(&a, &b, &mut x_row, &mut lambda_row, 3, 4, 1e-12).unwrap();
        assert!(row.max_rel_residual <= 1e-12);
        let mut x_bad = eye(3);
        let negative_b = [1.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 1.0];
        assert_eq!(
            ogita_aishima_sygev_refine_colmajor(
                &a,
                &negative_b,
                &mut x_bad,
                &mut [1.0, 1.0, 1.0],
                3,
                2,
                1e-8,
            ),
            Err(ExactGevError::NonPositiveOverlap)
        );
    }

    #[test]
    fn ogita_accepts_tiny_positive_overlap() {
        let a = diagonal(&[1.0, 2.0]);
        let b = eye(2);
        let scale = pow2(-30);
        let mut x = [scale, 0.0, 0.0, scale];
        let mut lambda = [0.0, 0.0];
        let report =
            ogita_aishima_sygev_refine_colmajor(&a, &b, &mut x, &mut lambda, 2, 6, 1e-10).unwrap();
        assert!(report.converged, "{report:?}");
        assert!((lambda[0] - 1.0).abs() < 1e-8, "{}", lambda[0]);
        assert!((lambda[1] - 2.0).abs() < 1e-8, "{}", lambda[1]);
    }

    #[test]
    fn ogita_extreme_column_scales_converge() {
        let a = diagonal(&[1.0, 2.0]);
        let b = eye(2);
        for scale in [pow2(-600), pow2(600)] {
            let mut x = [scale, 0.0, 0.0, scale];
            let mut lambda = [0.0, 0.0];
            let report =
                ogita_aishima_sygev_refine_colmajor(&a, &b, &mut x, &mut lambda, 2, 6, 1e-8)
                    .unwrap();
            assert!(report.converged, "scale {scale:e} {report:?}");
            assert!((lambda[0] - 1.0).abs() < 1e-8, "{}", lambda[0]);
            assert!((lambda[1] - 2.0).abs() < 1e-8, "{}", lambda[1]);
        }
    }

    #[test]
    fn spd_iterative_refinement_dynamic_range() {
        let a = [4.0, 1.0, 1.0, 3.0];
        let rhs = [1.0, 1.0];
        let mut x = [0.0, 0.0];
        let (iters, backward) =
            spd_solve_refine_colmajor(&a, &rhs, &mut x, 2, 1, 4, 1e-14).unwrap();
        assert!(iters <= 4);
        assert!((x[0] - 2.0 / 11.0).abs() < 1e-12, "{}", x[0]);
        assert!((x[1] - 3.0 / 11.0).abs() < 1e-12, "{}", x[1]);
        assert!(backward < 1e-12, "{backward}");

        let mut x_row = [0.0, 0.0];
        let (_, backward_row) = spd_solve_refine(&a, &rhs, &mut x_row, 2, 1, 4, 1e-14).unwrap();
        assert!((x_row[0] - x[0]).abs() < 1e-14);
        assert!(backward_row < 1e-12);

        let wide = diagonal(&[pow2(54), pow2(-20)]);
        let wide_rhs = [pow2(54), pow2(-20)];
        let mut wide_x = [0.0, 0.0];
        let (_, wide_bwd) =
            spd_solve_refine_colmajor(&wide, &wide_rhs, &mut wide_x, 2, 1, 3, 1e-14).unwrap();
        assert!((wide_x[0] - 1.0).abs() < 1e-12, "{}", wide_x[0]);
        assert!((wide_x[1] - 1.0).abs() < 1e-12, "{}", wide_x[1]);
        assert!(wide_bwd < 1e-12, "{wide_bwd}");
        assert_eq!(
            spd_solve_refine_colmajor(
                &diagonal(&[1.0, -4.0]),
                &[1.0, 1.0],
                &mut [0.0, 0.0],
                2,
                1,
                2,
                1e-8,
            ),
            Err(ExactGevError::NonPositiveOverlap)
        );
        assert_eq!(
            spd_solve_refine_colmajor(&[], &[], &mut [], 0, 0, 1, 0.0).unwrap(),
            (0, 0.0)
        );

        // Ill-conditioned SPD (kappa = 1e10) with default tol = 1e-14:
        // Cholesky already has ~u backward error, so forward-step refinement
        // must still run to recover full binary64 forward accuracy.
        let q00 = 0.6_f64;
        let q01 = 0.8_f64;
        let q10 = -0.8_f64;
        let q11 = 0.6_f64;
        let l1 = 1.0_f64;
        let l2 = 1.0e-10_f64;
        let c00 = q00 * q00 * l1 + q01 * q01 * l2;
        let c01 = q00 * q10 * l1 + q01 * q11 * l2;
        let c11 = q10 * q10 * l1 + q11 * q11 * l2;
        let ill = [c00, c01, c01, c11];
        let b_ill = [-1.0e-3_f64, 2.0e-3_f64];
        let mut x_ill = [0.0; 2];
        let (ill_iters, ill_bwd) =
            spd_solve_refine(&ill, &b_ill, &mut x_ill, 2, 1, 4, 1e-14).unwrap();
        assert!(ill_iters >= 1, "expected forward refinement, got iters=0");
        assert!(ill_bwd <= 1e-14, "ill_bwd={ill_bwd}");
        // Exact solution in binary128 for the exact binary64 entries of `ill` and `b_ill`.
        use crate::binary128::Binary128;
        let det = Binary128::from_f64(c00) * Binary128::from_f64(c11)
            - Binary128::from_f64(c01) * Binary128::from_f64(c01);
        let x0_exact = ((Binary128::from_f64(c11) * Binary128::from_f64(b_ill[0])
            - Binary128::from_f64(c01) * Binary128::from_f64(b_ill[1]))
            / det)
            .to_f64();
        let x1_exact = ((Binary128::from_f64(c00) * Binary128::from_f64(b_ill[1])
            - Binary128::from_f64(c01) * Binary128::from_f64(b_ill[0]))
            / det)
            .to_f64();
        let rel_fwd = (x_ill[0] - x0_exact).abs().max((x_ill[1] - x1_exact).abs())
            / x0_exact.abs().max(x1_exact.abs());
        assert!(rel_fwd <= 1e-14, "rel_fwd={rel_fwd}");
    }

    fn to_col_major(mat: &[f64], n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n * n];
        for col in 0..n {
            for row in 0..n {
                out[col * n + row] = mat[row * n + col];
            }
        }
        out
    }

    fn blkdiag_twice(s11: &[f64], nb: usize) -> Vec<f64> {
        let n = nb * 2;
        let mut b = vec![0.0; n * n];
        for i in 0..nb {
            for j in 0..nb {
                let value = s11[i * nb + j];
                b[i * n + j] = value;
                b[(i + nb) * n + (j + nb)] = value;
            }
        }
        b
    }

    fn spd_s11(nb: usize) -> Vec<f64> {
        let mut s11 = vec![0.0; nb * nb];
        for i in 0..nb {
            for j in (i + 1)..nb {
                let value = 0.05 * ((i + 3 * j) as f64);
                s11[i * nb + j] = value;
                s11[j * nb + i] = value;
            }
            s11[i * nb + i] = 10.0 * (nb as f64) + 2.0;
        }
        s11
    }

    fn dirac_like_a(s11: &[f64], nb: usize) -> Vec<f64> {
        let n = nb * 2;
        let mut a = vec![0.0; n * n];
        for i in 0..nb {
            for j in 0..nb {
                let value = s11[i * nb + j];
                a[i * n + j] = value;
                a[(i + nb) * n + (j + nb)] = -0.5 * value;
                if i == j {
                    let couple = 0.15 * ((i + 1) as f64);
                    a[i * n + (j + nb)] = couple;
                    a[(i + nb) * n + j] = couple;
                }
            }
        }
        a
    }

    fn block_factor(s11: &[f64], nb: usize) -> (Vec<f64>, Vec<f64>) {
        let factor = factor_spd(s11, nb).unwrap();
        (to_col_major(&factor.l, nb), factor.d)
    }

    #[test]
    fn sym_gev_subset_refine_block2_matches_dense_dirac_like() {
        for nb in 8..=16 {
            let s11 = spd_s11(nb);
            let (l11, d_scale) = block_factor(&s11, nb);
            let mut l11_nan_upper = l11.clone();
            if nb > 1 {
                l11_nan_upper[nb] = f64::NAN;
            }
            let a = dirac_like_a(&s11, nb);
            let b = blkdiag_twice(&s11, nb);
            let n = nb * 2;
            let m = 3_usize;
            let mut x = vec![0.0; n * m];
            for col in 0..m {
                for row in 0..n {
                    x[col * n + row] = if row == col {
                        1.0
                    } else {
                        0.01 * ((row + col + 1) as f64)
                    };
                }
            }
            let mut x_dense = x.clone();
            let mut x_block = x.clone();
            let mut lam_dense = vec![0.0; m];
            let mut lam_block = vec![0.0; m];
            let dense = sym_gev_subset_refine_colmajor(
                &a,
                &b,
                &mut x_dense,
                &mut lam_dense,
                n,
                m,
                6,
                1e-12,
            )
            .unwrap();
            let block = sym_gev_subset_refine_block2_colmajor(
                &a,
                &s11,
                &l11_nan_upper,
                &d_scale,
                &mut x_block,
                &mut lam_block,
                nb,
                m,
                6,
                1e-12,
            )
            .unwrap();
            assert!(
                dense.max_rel_residual.is_finite() && block.max_rel_residual.is_finite(),
                "nb {nb}"
            );
            for k in 0..m {
                let scale = lam_dense[k].abs().max(1.0);
                let err = (lam_block[k] - lam_dense[k]).abs();
                assert!(
                    err <= 1e-14 * scale,
                    "nb {nb} col {k} lam {err:e} dense {} block {}",
                    lam_dense[k],
                    lam_block[k]
                );
                for row in 0..n {
                    let diff = (x_block[k * n + row] - x_dense[k * n + row]).abs();
                    assert!(diff <= 1e-14, "nb {nb} x[{k},{row}] {diff:e}");
                }
                assert!(
                    err <= block.weyl_eig_bounds[k] * (1.0 + 1e-6) + 1e-14,
                    "nb {nb} weyl {}",
                    block.weyl_eig_bounds[k]
                );
                assert!(
                    block.kato_temple_bounds[k] <= block.weyl_eig_bounds[k] * (1.0 + 1e-8) + 1e-18
                );
                assert!(block.weyl_eig_bounds[k].is_finite());
                assert!(dense.weyl_eig_bounds[k].is_finite());
            }
        }
    }

    #[test]
    fn sym_gev_subset_refine_block2_validation_and_zero_diag() {
        let nb = 2_usize;
        let s11 = spd_s11(nb);
        let (l11, d_scale) = block_factor(&s11, nb);
        let a = dirac_like_a(&s11, nb);
        let mut x = [1.0, 0.0, 0.0, 1.0];
        let mut lambda = [0.0];
        assert_eq!(
            sym_gev_subset_refine_block2_colmajor(
                &a[..8],
                &s11,
                &l11,
                &d_scale,
                &mut x,
                &mut lambda,
                nb,
                1,
                1,
                0.0,
            ),
            Err(ExactGevError::Shape)
        );
        let mut a_nan = a.clone();
        a_nan[0] = f64::NAN;
        assert_eq!(
            sym_gev_subset_refine_block2_colmajor(
                &a_nan,
                &s11,
                &l11,
                &d_scale,
                &mut x,
                &mut lambda,
                nb,
                1,
                1,
                0.0,
            ),
            Err(ExactGevError::NonFinite)
        );
        let mut s_nan = s11.clone();
        s_nan[1] = f64::NAN;
        assert_eq!(
            sym_gev_subset_refine_block2_colmajor(
                &a,
                &s_nan,
                &l11,
                &d_scale,
                &mut x,
                &mut lambda,
                nb,
                1,
                1,
                0.0,
            ),
            Err(ExactGevError::NonFinite)
        );
        let mut l_nan = l11.clone();
        l_nan[1] = f64::NAN;
        assert_eq!(
            sym_gev_subset_refine_block2_colmajor(
                &a,
                &s11,
                &l_nan,
                &d_scale,
                &mut x,
                &mut lambda,
                nb,
                1,
                1,
                0.0,
            ),
            Err(ExactGevError::NonFinite)
        );
        let mut d_bad = d_scale.clone();
        d_bad[1] = 0.0;
        assert_eq!(
            sym_gev_subset_refine_block2_colmajor(
                &a,
                &s11,
                &l11,
                &d_bad,
                &mut x,
                &mut lambda,
                nb,
                1,
                1,
                0.0,
            ),
            Err(ExactGevError::NonPositiveOverlap)
        );
        d_bad[1] = -2.0;
        assert_eq!(
            sym_gev_subset_refine_block2_colmajor(
                &a,
                &s11,
                &l11,
                &d_bad,
                &mut x,
                &mut lambda,
                nb,
                1,
                1,
                0.0,
            ),
            Err(ExactGevError::NonPositiveOverlap)
        );
        let mut l_zero = l11.clone();
        l_zero[0] = 0.0;
        assert_eq!(
            sym_gev_subset_refine_block2_colmajor(
                &a,
                &s11,
                &l_zero,
                &d_scale,
                &mut x,
                &mut lambda,
                nb,
                1,
                1,
                0.0,
            ),
            Err(ExactGevError::PivotBreakdown(0))
        );
        let mut l_neg = l11.clone();
        l_neg[nb + 1] = -1.0;
        assert_eq!(
            sym_gev_subset_refine_block2_colmajor(
                &a,
                &s11,
                &l_neg,
                &d_scale,
                &mut x,
                &mut lambda,
                nb,
                1,
                0,
                0.0,
            ),
            Err(ExactGevError::PivotBreakdown(1))
        );
        assert_eq!(
            sym_gev_subset_refine_block2_colmajor(
                &a,
                &s11,
                &l11,
                &d_scale,
                &mut x,
                &mut lambda,
                nb,
                1,
                1,
                f64::NAN,
            ),
            Err(ExactGevError::NonFinite)
        );
        let empty = sym_gev_subset_refine_block2_colmajor(
            &a,
            &s11,
            &l11,
            &d_scale,
            &mut [],
            &mut [],
            nb,
            0,
            4,
            1e-12,
        )
        .unwrap();
        assert!(empty.converged);
        assert_eq!(empty.iters_used, 0);
        assert!(empty.weyl_eig_bounds.is_empty());
        assert_eq!(
            sym_gev_subset_refine_block2_colmajor(
                &[],
                &[],
                &[],
                &[],
                &mut [],
                &mut [0.0],
                0,
                1,
                1,
                0.0,
            ),
            Err(ExactGevError::Shape)
        );
        assert_eq!(
            sym_gev_subset_refine_block2_colmajor(
                &[],
                &[],
                &[],
                &[],
                &mut [],
                &mut [],
                usize::MAX,
                0,
                0,
                0.0,
            ),
            Err(ExactGevError::Shape)
        );
    }

    #[test]
    fn chord_reuse_and_fallback_on_tight_gap() {
        use core::sync::atomic::Ordering;

        super::CHORD_HITS.store(0, Ordering::Relaxed);
        super::CHORD_FALLBACKS.store(0, Ordering::Relaxed);
        let a = diagonal(&[1.0, 4.0]);
        let b = eye(2);
        let factor = factor_spd(&b, 2).unwrap();
        let mut ws = RefineWorkspace::new(2).unwrap();
        let kind = OverlapKind::Dense {
            b: &b,
            factor: &factor,
        };
        prepare_scale(&mut ws, kind);
        ws.column = vec![1.0, 0.0];
        let mut lam = 1.0;
        let view = measure_column(&a, kind, &mut ws, lam, 2);
        assert!(view.rel <= 1e-8, "{}", view.rel);
        let np = 3_usize;
        ws.jac.fill(0.0);
        for i in 0..np {
            ws.jac[i * np + i] = 1.0;
        }
        ws.pivots.clear();
        for k in 0..np {
            ws.pivots.push(Pivot {
                k,
                two: false,
                partner: k,
            });
        }
        ws.jac_valid = true;
        ws.lam_factored = lam;
        newton_apply(&a, kind, &mut ws, &mut lam, 2, false, view).unwrap();
        assert!(
            super::CHORD_HITS.load(Ordering::Relaxed) >= 1,
            "polish chord was not reused"
        );
        assert!(lam.is_finite());

        let gap_a = diagonal(&[1.0, 1.0 + 1.0e-8]);
        let mut xg = vec![1.0, 1.0e-4, -1.0e-4, 1.0];
        let mut lg = vec![0.0, 0.0];
        let gap =
            sym_gev_subset_refine_colmajor(&gap_a, &b, &mut xg, &mut lg, 2, 2, 6, 1e-14).unwrap();
        let targets = [1.0, 1.0 + 1.0e-8];
        for k in 0..2 {
            let err = (lg[k] - targets[k]).abs();
            assert!(
                err <= gap.weyl_eig_bounds[k] * (1.0 + 1e-6) + 1e-10,
                "gap {k} err {err:e} weyl {}",
                gap.weyl_eig_bounds[k]
            );
            assert!(gap.kato_temple_bounds[k] <= gap.weyl_eig_bounds[k] * (1.0 + 1e-8) + 1e-18);
        }

        super::CHORD_FALLBACKS.store(0, Ordering::Relaxed);
        let mut ws_bad = RefineWorkspace::new(2).unwrap();
        prepare_scale(&mut ws_bad, kind);
        ws_bad.column = vec![1.0, 1.0e-10];
        let (lam_bad, _, _) = rayleigh_forms(&a, kind, &ws_bad.column, 2).unwrap();
        let mut lam_bad = lam_bad;
        let view_bad = measure_column(&a, kind, &mut ws_bad, lam_bad, 2);
        assert!(view_bad.rel <= 1e-8, "{}", view_bad.rel);
        ws_bad.jac.fill(0.0);
        for i in 0..np {
            ws_bad.jac[i * np + i] = 1.0e-18;
        }
        ws_bad.pivots.clear();
        for k in 0..np {
            ws_bad.pivots.push(Pivot {
                k,
                two: false,
                partner: k,
            });
        }
        ws_bad.jac_valid = true;
        ws_bad.lam_factored = lam_bad;
        newton_apply(&a, kind, &mut ws_bad, &mut lam_bad, 2, false, view_bad).unwrap();
        assert!(
            super::CHORD_FALLBACKS.load(Ordering::Relaxed) >= 1,
            "tight step did not fall back to a fresh factor"
        );
        assert!(ws_bad.column.iter().all(|value| value.is_finite()));
        assert!(lam_bad.is_finite());
    }
    #[test]
    fn kato_temple_encloses_non_dyadic_exact_eigenvalue() {
        let a = diagonal(&[1.0, 2.0]);
        let b = diagonal(&[3.0, 1.0]);
        let mut x = eye(2);
        let mut lambda = [0.0; 2];
        let report =
            sym_gev_subset_refine_colmajor(&a, &b, &mut x, &mut lambda, 2, 2, 0, 0.0).unwrap();
        assert_eq!(lambda[0].to_bits(), 0x3fd5_5555_5555_5555);
        assert_eq!(lambda[1], 2.0);
        // The analytic error is exactly (1/3)*2^-54. The dyadic below
        // is its binary64 ceiling (the float 1/3 rounds down).
        let exact_error_up = super::next_up((1.0 / 3.0) * pow2(-54));
        assert!(
            report.kato_temple_bounds[0] >= exact_error_up,
            "KT {:e}, Weyl {:e}, true error upper {:e}",
            report.kato_temple_bounds[0],
            report.weyl_eig_bounds[0],
            exact_error_up,
        );
    }

    #[test]
    fn sym_matrix_exp_and_sqrt_certified_verify_identities_and_bounds() {
        // Rotated 2x2 symmetric matrix with eigenvalues 1.0 and 4.0:
        // Q = [[0.6, -0.8], [0.8, 0.6]], A = Q diag(1, 4) Q^T.
        let a = [
            0.36 + 0.64 * 4.0,
            0.48 * (1.0 - 4.0),
            0.48 * (1.0 - 4.0),
            0.64 + 0.36 * 4.0,
        ];
        let sq = sym_matrix_sqrt_certified(&a, 2).unwrap();
        assert!((sq.eigenvalues[0] - 1.0).abs() <= 1e-14);
        assert!((sq.eigenvalues[1] - 4.0).abs() <= 1e-14);
        // S * S == A
        for i in 0..2 {
            for j in 0..2 {
                let s2 = sq.matrix[i * 2] * sq.matrix[j] + sq.matrix[i * 2 + 1] * sq.matrix[2 + j];
                assert!(
                    (s2 - a[i * 2 + j]).abs() <= 1e-13,
                    "s2={s2} a={}",
                    a[i * 2 + j]
                );
            }
        }
        assert!(sq.func_bound > 0.0 && sq.func_bound < 1e-11);

        // Negative eigenvalue rejected by sym_matrix_sqrt_certified.
        let neg = [-1.0, 0.0, 0.0, 2.0];
        assert_eq!(
            sym_matrix_sqrt_certified(&neg, 2).unwrap_err(),
            ExactGevError::NonPositiveOverlap
        );

        // exp(A) * exp(-A) == I.
        let neg_a: Vec<f64> = a.iter().map(|&v| -v).collect();
        let ea = sym_matrix_exp_certified(&a, 2).unwrap();
        let ena = sym_matrix_exp_certified(&neg_a, 2).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                let prod =
                    ea.matrix[i * 2] * ena.matrix[j] + ea.matrix[i * 2 + 1] * ena.matrix[2 + j];
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((prod - want).abs() <= 1e-12, "prod={prod} want={want}");
            }
        }
    }

    #[test]
    fn compact_wy_subset_refine_and_cluster_subspace_bound_on_tight_cluster() {
        // 3x3 diagonal pencil with a tight 2D cluster [1.0, 1.0 + 1e-9] and external mode 5.0.
        let a = diagonal(&[1.0, 1.0 + 1.0e-9, 5.0]);
        let b = diagonal(&[1.0, 1.0, 1.0]);
        // Perturbed initial 2D cluster basis mixing external mode 2 by 1e-4.
        let mut x_cm = vec![1.0, 0.2, 1.0e-4, -0.2, 1.0, -1.0e-4];
        let mut lam = [1.0, 1.0];

        // Certified Davis-Kahan bound before refinement must enclose the true sin(theta) ~ 1e-4.
        let pre = sym_gev_cluster_subspace_bound(&a, &b, &x_cm, &lam, 3, 2, 3.5).unwrap();
        assert_eq!(pre.certified, 1);
        assert!(pre.sin_theta_frob >= 1.0e-4 && pre.sin_theta_frob < 1.0e-2);

        let report =
            sym_gev_subset_refine_compact_wy_colmajor(&a, &b, &mut x_cm, &mut lam, 3, 2, 6, 1e-14)
                .unwrap();
        assert!(report.converged, "report={report:?}");
        assert!(report.max_b_orth_err <= 1e-14);
        assert!((lam[0] - 1.0).abs() <= 1e-14);
        assert!((lam[1] - (1.0 + 1.0e-9)).abs() <= 1e-14);

        let post = sym_gev_cluster_subspace_bound(&a, &b, &x_cm, &lam, 3, 2, 3.5).unwrap();
        assert_eq!(post.certified, 1);
        assert!(post.sin_theta_frob <= 1e-13, "post={post:?}");
    }

    #[test]
    fn gsvd_certified_bounds_certify_exact_and_perturbed_factors() {
        // Exact 2x2 GSVD: A = diag(0.6, 0.8), B = diag(0.8, 0.6), U = V = X = I_2.
        let a = diagonal(&[0.6, 0.8]);
        let b = diagonal(&[0.8, 0.6]);
        let u = eye(2);
        let v = eye(2);
        let x = eye(2);
        let c = [0.6, 0.8];
        let s = [0.8, 0.6];
        let exact = gsvd_certified_bounds(&a, &b, &u, &v, &x, &c, &s, 2, 2, 2, 2).unwrap();
        assert_eq!(exact.certified, 1);
        assert!(exact.res_a_frob <= 1e-14);
        assert!(exact.res_b_frob <= 1e-14);
        assert!(exact.pair_angle_bound <= 1e-13);

        // Perturb c[0] by 1e-6 -> certified bound must enclose 1e-6!
        let c_bad = [0.6 + 1.0e-6, 0.8];
        let pert = gsvd_certified_bounds(&a, &b, &u, &v, &x, &c_bad, &s, 2, 2, 2, 2).unwrap();
        assert_eq!(pert.certified, 1);
        assert!(pert.pair_angle_bound >= 1.0e-6 && pert.pair_angle_bound < 1.0e-4);
    }
}

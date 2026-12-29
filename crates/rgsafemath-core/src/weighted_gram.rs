// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Certified symmetric weighted Gram matrix `G = J^T W J` with full
//! sqrt-packing error propagation, non-overflowing symmetry mirroring, and
//! optional dyadically balanced one-sided signed correction and exact fallback.
//!
//! Given a row-major matrix `J` of shape `(d, k)` and nonnegative weights
//! `w[0..d]`, computes the symmetric `k x k` matrix `G = J^T diag(w) J`
//! together with certified entrywise absolute error radii `abs_bound[i * k + j]`
//! enclosing the exact real weighted inner product `sum_r w_r J[r, i] J[r, j]`.

use alloc::{vec, vec::Vec};

use crate::eft::fma_f64;
use crate::elem::abs_f64;
use crate::ozaki::{OzakiMode, ozaki2_gemm};
use crate::siam::{ldexp_f64, sqrt_f64};
use crate::wide_sum::exact_weighted_dot;

/// Error returned by [`certified_weighted_gram`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeightedGramError {
    /// Input dimensions or buffer lengths do not match (`j.len() != d * k` or `weights.len() != d`).
    Shape,
    /// A matrix entry or weight is non-finite, or a weight is negative.
    InvalidInput,
    /// Tolerance parameters are negative or non-finite.
    InvalidTolerance,
    /// Intermediate packing or output value overflowed binary64.
    Overflow,
}

impl core::fmt::Display for WeightedGramError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("incompatible weighted Gram dimensions"),
            Self::InvalidInput => {
                f.write_str("weighted Gram requires finite Jacobian and finite nonnegative weights")
            }
            Self::InvalidTolerance => {
                f.write_str("weighted Gram tolerances must be finite and nonnegative")
            }
            Self::Overflow => f.write_str("weighted Gram packing or evaluation overflowed"),
        }
    }
}

impl core::error::Error for WeightedGramError {}

/// Certification strategy for [`certified_weighted_gram`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WeightedGramMode {
    /// Repaired sqrt-packed Ozaki Scheme II Gram with full FMA packing-error
    /// and weight-root residual propagation (no exact fallback).
    SqrtPacked,
    /// Repaired sqrt-packed Ozaki Scheme II Gram with selective
    /// [`exact_weighted_dot`] escalation whenever
    /// `radius > abs_tol + rel_tol * |value|` or `!radius.is_finite()`.
    SqrtPackedWithFallback { rel_tol: f64, abs_tol: f64 },
    /// Dyadically balanced one-sided scaling `w_r = m_r * 2^(2 e_r)` (`m_r in [1, 4)`),
    /// FMA split `m_r * p = h + l`, optional second-order Ozaki pass `A * L`,
    /// optimal triangle selection, and selective [`exact_weighted_dot`] fallback.
    BalancedOneSided {
        second_order: bool,
        rel_tol: f64,
        abs_tol: f64,
    },
    /// Exact single-rounded [`exact_weighted_dot`] for every symmetric entry.
    ExactAll,
}

/// Output of [`certified_weighted_gram`].
#[derive(Clone, Debug)]
pub struct WeightedGramResult {
    /// Symmetric row-major `k x k` weighted Gram matrix `J^T W J`.
    pub matrix: Vec<f64>,
    /// Certified entrywise absolute error upper bounds for `matrix`.
    pub abs_bound: Vec<f64>,
    /// Ozaki-II moduli count used (0 if `ExactAll` or direct exact fallback).
    pub moduli: usize,
    /// Number of unique symmetric pairs `(i <= j)` evaluated via [`exact_weighted_dot`].
    pub exact_fallbacks: usize,
}

/// Outward step for nonnegative bounds, assuming IEEE nearest-even and gradual underflow.
#[inline]
pub fn gram_up(x: f64) -> f64 {
    if x.is_nan() {
        f64::INFINITY
    } else {
        x.next_up()
    }
}

/// Outward product of nonnegative bounds.
#[inline]
pub fn gram_mul(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        0.0
    } else {
        gram_up(a * b)
    }
}

/// Outward sum of nonnegative bounds.
#[inline]
pub fn gram_add(a: f64, b: f64) -> f64 {
    if a == 0.0 {
        b
    } else if b == 0.0 {
        a
    } else {
        gram_up(a + b)
    }
}

/// Outward upper bound on `|a * b - p|` via single-rounded FMA.
///
/// Stepping one ULP upward covers even an unrepresentable subnormal residual tail.
#[inline]
pub fn gram_residual(a: f64, b: f64, p: f64) -> f64 {
    if ((a == 0.0 || b == 0.0) && p == 0.0) || (a == 1.0 && b == p) || (b == 1.0 && a == p) {
        0.0
    } else {
        gram_up(abs_f64(fma_f64(a, b, -p)))
    }
}

/// Streaming overflow-safe outward Euclidean norm accumulator for nonnegative magnitudes.
#[derive(Clone, Copy, Debug, Default)]
pub struct GramNorm {
    scale: f64,
    sum: f64,
}

impl GramNorm {
    /// Accumulate a nonnegative magnitude `x`.
    #[inline]
    pub fn add(&mut self, x: f64) {
        if x == 0.0 || self.scale == f64::INFINITY {
            return;
        }
        if !x.is_finite() {
            self.scale = f64::INFINITY;
            self.sum = 1.0;
            return;
        }
        if x > self.scale {
            let q = if self.scale == 0.0 {
                0.0
            } else {
                gram_up(self.scale / x)
            };
            self.sum = gram_add(1.0, gram_mul(self.sum, gram_mul(q, q)));
            self.scale = x;
        } else {
            let q = gram_up(x / self.scale);
            self.sum = gram_add(self.sum, gram_mul(q, q));
        }
    }

    /// Outward upper bound on the Euclidean norm of all accumulated values.
    #[inline]
    #[must_use]
    pub fn bound(self) -> f64 {
        if self.scale == 0.0 || !self.scale.is_finite() {
            self.scale
        } else {
            gram_mul(self.scale, gram_up(sqrt_f64(self.sum)))
        }
    }
}

#[inline]
fn exact_rad(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::INFINITY;
    }
    let ax = abs_f64(x);
    let prev = abs_f64(ax - ax.next_down());
    let next = if ax == f64::MAX {
        prev
    } else {
        ax.next_up() - ax
    };
    gram_up(prev.max(next) * 0.5)
}

#[inline]
fn diag_exp(w: f64) -> i32 {
    let bits = w.to_bits();
    let e = ((bits >> 52) & 2047) as i32;
    if e != 0 {
        e - 1023
    } else {
        63 - (bits & ((1u64 << 52) - 1)).leading_zeros() as i32 - 1074
    }
}

fn two_pass_norm(xs: &[f64]) -> f64 {
    let m = xs.iter().fold(0.0_f64, |acc, &x| acc.max(abs_f64(x)));
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    let s = xs.iter().fold(0.0_f64, |acc, &x| {
        let r = if x == 0.0 {
            0.0
        } else {
            gram_up(abs_f64(x) / m)
        };
        gram_add(acc, gram_mul(r, r))
    });
    gram_mul(m, gram_up(sqrt_f64(s)))
}

fn extract_columns(j: &[f64], d: usize, k: usize) -> Vec<Vec<f64>> {
    (0..k)
        .map(|col| (0..d).map(|r| j[r * k + col]).collect())
        .collect()
}

fn exact_all_gram(j: &[f64], d: usize, k: usize, weights: &[f64]) -> WeightedGramResult {
    let cols = extract_columns(j, d, k);
    let mut matrix = vec![0.0_f64; k * k];
    let mut abs_bound = vec![0.0_f64; k * k];
    let mut count = 0usize;
    for i in 0..k {
        for col in i..k {
            let mut val = exact_weighted_dot(&cols[i], &cols[col], weights);
            if i == col {
                val = val.max(0.0);
            }
            let rad = exact_rad(val);
            matrix[i * k + col] = val;
            matrix[col * k + i] = val;
            abs_bound[i * k + col] = rad;
            abs_bound[col * k + i] = rad;
            count += 1;
        }
    }
    WeightedGramResult {
        matrix,
        abs_bound,
        moduli: 0,
        exact_fallbacks: count,
    }
}

fn sqrt_packed_gram(
    j: &[f64],
    d: usize,
    k: usize,
    weights: &[f64],
    fallback_tol: Option<(f64, f64)>,
) -> Result<WeightedGramResult, WeightedGramError> {
    let mut a = vec![0.0_f64; k * d];
    let mut b = vec![0.0_f64; d * k];
    let mut pn = vec![GramNorm::default(); k];
    let mut en = vec![GramNorm::default(); k];
    let mut tn = vec![GramNorm::default(); k];

    for r in 0..d {
        let w = weights[r];
        let sw = sqrt_f64(w);
        let dr = gram_residual(sw, sw, w);
        let t = if dr == 0.0 {
            0.0
        } else {
            gram_up(sqrt_f64(dr))
        };
        let b_row = &mut b[r * k..(r + 1) * k];
        let j_row = &j[r * k..(r + 1) * k];
        for col in 0..k {
            let jrc = j_row[col];
            let v = sw * jrc;
            if !v.is_finite() {
                return Err(WeightedGramError::Overflow);
            }
            pn[col].add(abs_f64(v));
            en[col].add(gram_residual(sw, jrc, v));
            tn[col].add(gram_mul(t, abs_f64(jrc)));
            a[col * d + r] = v;
            b_row[col] = v;
        }
    }

    let res = ozaki2_gemm(&a, &b, k, d, k, OzakiMode::Certified);
    let mut matrix = res.value;
    let mut abs_bound = res.abs_bound.unwrap_or_else(|| vec![f64::INFINITY; k * k]);
    let pn: Vec<f64> = pn.into_iter().map(GramNorm::bound).collect();
    let en: Vec<f64> = en.into_iter().map(GramNorm::bound).collect();
    let tn: Vec<f64> = tn.into_iter().map(GramNorm::bound).collect();

    let mut cols: Option<Vec<Vec<f64>>> = None;
    let mut exact_fallbacks = 0usize;

    for i in 0..k {
        for col in i..k {
            let idx = i * k + col;
            let rev = col * k + i;
            let mut val = matrix[idx];
            if !val.is_finite() && fallback_tol.is_none() {
                return Err(WeightedGramError::Overflow);
            }
            let ep = gram_add(gram_mul(pn[i], en[col]), gram_mul(en[i], pn[col]));
            let ee = gram_add(gram_mul(en[i], en[col]), gram_mul(tn[i], tn[col]));
            let mut rad = gram_add(abs_bound[idx], gram_add(ep, ee));

            if let Some((rel_tol, abs_tol)) = fallback_tol {
                let threshold = abs_tol + rel_tol * abs_f64(val);
                if !val.is_finite() || !rad.is_finite() || rad > threshold {
                    let c = cols.get_or_insert_with(|| extract_columns(j, d, k));
                    val = exact_weighted_dot(&c[i], &c[col], weights);
                    rad = exact_rad(val);
                    exact_fallbacks += 1;
                }
            }

            if !val.is_finite() {
                return Err(WeightedGramError::Overflow);
            }
            // Only the diagonal may be projected onto the known nonnegative range.
            if i == col {
                val = val.max(0.0);
            }
            matrix[idx] = val;
            matrix[rev] = val;
            abs_bound[idx] = rad;
            abs_bound[rev] = rad;
        }
    }

    Ok(WeightedGramResult {
        matrix,
        abs_bound,
        moduli: res.moduli,
        exact_fallbacks,
    })
}

fn balanced_one_sided_gram(
    j: &[f64],
    d: usize,
    k: usize,
    weights: &[f64],
    second_order: bool,
    rel_tol: f64,
    abs_tol: f64,
) -> WeightedGramResult {
    let mut a = vec![0.0_f64; k * d];
    let mut b = vec![0.0_f64; d * k];
    let mut lo = vec![0.0_f64; d * k];
    let mut residual = vec![0.0_f64; d * k];
    let mut tail = vec![0.0_f64; d * k];

    for r in 0..d {
        let w = weights[r];
        if w == 0.0 {
            continue;
        }
        let e = diag_exp(w).div_euclid(2);
        let m = ldexp_f64(w, -2 * e);
        if !(1.0..4.0).contains(&m) || ldexp_f64(m, 2 * e) != w {
            return exact_all_gram(j, d, k, weights);
        }
        for i in 0..k {
            let x = j[r * k + i];
            let p = ldexp_f64(x, e);
            if !p.is_finite() || ldexp_f64(p, -e) != x {
                return exact_all_gram(j, d, k, weights);
            }
            let h = m * p;
            if !h.is_finite() {
                return exact_all_gram(j, d, k, weights);
            }
            let l = fma_f64(m, p, -h);
            a[i * d + r] = p;
            b[r * k + i] = h;
            lo[r * k + i] = l;
            // FMA rounds the residual once; upward step covers subnormal underflow tails.
            // A product's lowest nonzero bit is >= 2^-1074 whenever p has exponent >= -970.
            let exact = p == 0.0 || m == 1.0 || diag_exp(abs_f64(p)) >= -970;
            tail[r * k + i] = if exact { 0.0 } else { f64::from_bits(1) };
            residual[r * k + i] = if exact {
                abs_f64(l)
            } else {
                gram_up(abs_f64(l))
            };
        }
    }

    let an: Vec<f64> = a.chunks_exact(d).map(two_pass_norm).collect();
    let norm_col = |z: &[f64], col: usize| {
        let column: Vec<f64> = (0..d).map(|r| z[r * k + col]).collect();
        two_pass_norm(&column)
    };
    let rn: Vec<f64> = (0..k).map(|i| norm_col(&residual, i)).collect();
    let tn: Vec<f64> = (0..k).map(|i| norm_col(&tail, i)).collect();

    let g = ozaki2_gemm(&a, &b, k, d, k, OzakiMode::Certified);
    let Some(gu) = g.abs_bound else {
        return exact_all_gram(j, d, k, weights);
    };
    let h_pass = if second_order {
        Some(ozaki2_gemm(&a, &lo, k, d, k, OzakiMode::Certified))
    } else {
        None
    };

    let mut matrix = vec![0.0_f64; k * k];
    let mut abs_bound = vec![0.0_f64; k * k];
    let mut exact_fallbacks = 0usize;
    let mut cols: Option<Vec<Vec<f64>>> = None;

    for i in 0..k {
        for col in i..k {
            let mut idx = i * k + col;
            let rev = col * k + i;
            if gram_mul(an[col], rn[i]) < gram_mul(an[i], rn[col]) {
                idx = rev;
            }
            let (u, z) = (idx / k, idx % k);
            let mut x = g.value[idx];
            let mut rad = gram_add(gu[idx], gram_mul(an[u], rn[z]));
            if let Some(ref h) = h_pass
                && let Some(ref hb) = h.abs_bound
            {
                let y = x + h.value[idx];
                let rb = gram_add(
                    gram_add(gu[idx], hb[idx]),
                    gram_add(gram_mul(an[u], tn[z]), exact_rad(y)),
                );
                if y.is_finite() && rb < rad {
                    x = y;
                    rad = rb;
                }
            }
            if !x.is_finite() || !rad.is_finite() || rad > abs_tol + rel_tol * abs_f64(x) {
                exact_fallbacks += 1;
                let c = cols.get_or_insert_with(|| extract_columns(j, d, k));
                x = exact_weighted_dot(&c[i], &c[col], weights);
                rad = exact_rad(x);
            }
            if i == col {
                x = x.max(0.0);
            }
            matrix[i * k + col] = x;
            matrix[col * k + i] = x;
            abs_bound[i * k + col] = rad;
            abs_bound[col * k + i] = rad;
        }
    }

    WeightedGramResult {
        matrix,
        abs_bound,
        moduli: g.moduli,
        exact_fallbacks,
    }
}

/// Compute the certified symmetric weighted Gram matrix `G = J^T diag(weights) J`.
///
/// `j_row_major` has shape `(d, k)` in row-major order and `weights` has length `d`
/// with finite nonnegative entries.
pub fn certified_weighted_gram(
    j_row_major: &[f64],
    d: usize,
    k: usize,
    weights: &[f64],
    mode: WeightedGramMode,
) -> Result<WeightedGramResult, WeightedGramError> {
    if j_row_major.len() != d.saturating_mul(k) || weights.len() != d {
        return Err(WeightedGramError::Shape);
    }
    if weights.iter().any(|&w| !w.is_finite() || w < 0.0)
        || j_row_major.iter().any(|&x| !x.is_finite())
    {
        return Err(WeightedGramError::InvalidInput);
    }
    match mode {
        WeightedGramMode::SqrtPackedWithFallback { rel_tol, abs_tol }
        | WeightedGramMode::BalancedOneSided {
            rel_tol, abs_tol, ..
        } => {
            if !rel_tol.is_finite() || rel_tol < 0.0 || !abs_tol.is_finite() || abs_tol < 0.0 {
                return Err(WeightedGramError::InvalidTolerance);
            }
        }
        WeightedGramMode::SqrtPacked | WeightedGramMode::ExactAll => {}
    }

    if k == 0 {
        return Ok(WeightedGramResult {
            matrix: Vec::new(),
            abs_bound: Vec::new(),
            moduli: 0,
            exact_fallbacks: 0,
        });
    }
    if d == 0 {
        return Ok(WeightedGramResult {
            matrix: vec![0.0; k * k],
            abs_bound: vec![0.0; k * k],
            moduli: 0,
            exact_fallbacks: 0,
        });
    }

    match mode {
        WeightedGramMode::SqrtPacked => sqrt_packed_gram(j_row_major, d, k, weights, None),
        WeightedGramMode::SqrtPackedWithFallback { rel_tol, abs_tol } => {
            sqrt_packed_gram(j_row_major, d, k, weights, Some((rel_tol, abs_tol)))
        }
        WeightedGramMode::BalancedOneSided {
            second_order,
            rel_tol,
            abs_tol,
        } => Ok(balanced_one_sided_gram(
            j_row_major,
            d,
            k,
            weights,
            second_order,
            rel_tol,
            abs_tol,
        )),
        WeightedGramMode::ExactAll => Ok(exact_all_gram(j_row_major, d, k, weights)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn witness_bounds_original_weights_not_sqrt_packed_operands() {
        let j = [
            0x3fdc_9f25_c500_5f67_u64,
            0x3fdc_9f25_c500_5f64,
            0x3fdc_9f25_c560_38ef,
            0xbfdc_9f25_c560_38ef,
        ]
        .map(f64::from_bits);
        let w = [0x3ff4_0000_00c8_f660_u64, 0x3ff4_0000_0043_0220].map(f64::from_bits);
        let reference = -8.005_516_005_505_16e-18_f64;

        for mode in [
            WeightedGramMode::SqrtPacked,
            WeightedGramMode::SqrtPackedWithFallback {
                rel_tol: 1e-12,
                abs_tol: 0.0,
            },
            WeightedGramMode::BalancedOneSided {
                second_order: false,
                rel_tol: 1e-12,
                abs_tol: 0.0,
            },
            WeightedGramMode::BalancedOneSided {
                second_order: true,
                rel_tol: 1e-12,
                abs_tol: 0.0,
            },
            WeightedGramMode::ExactAll,
        ] {
            let got = certified_weighted_gram(&j, 2, 2, &w, mode).unwrap();
            let radius = got.abs_bound[1];
            assert!(
                abs_f64(got.matrix[1] - reference) <= radius + 1e-32,
                "mode={mode:?} miss: val={:e}, ref={:e}, rad={:e}",
                got.matrix[1],
                reference,
                radius
            );
            assert_eq!(got.matrix[1], got.matrix[2]);
            assert_eq!(got.abs_bound[1], got.abs_bound[2]);
        }
    }

    #[test]
    fn mirroring_does_not_overflow_near_sqrt_f64_max() {
        let x = f64::from_bits(0x5fe8_0000_0000_0000); // 1.5 * 2^511
        let j = [x, x];
        let w = [1.0];
        let got = certified_weighted_gram(&j, 1, 2, &w, WeightedGramMode::SqrtPacked).unwrap();
        assert!(got.matrix[1].is_finite());
        assert_eq!(got.matrix[1], x * x);
    }

    #[test]
    fn exact_weighted_dot_matches_cancellation_witness() {
        let a = [
            f64::from_bits(0x3fdc_9f25_c500_5f67),
            f64::from_bits(0x3fdc_9f25_c560_38ef),
        ];
        let b = [
            f64::from_bits(0x3fdc_9f25_c500_5f64),
            f64::from_bits(0xbfdc_9f25_c560_38ef),
        ];
        let w = [
            f64::from_bits(0x3ff4_0000_00c8_f660),
            f64::from_bits(0x3ff4_0000_0043_0220),
        ];
        let dot = exact_weighted_dot(&a, &b, &w);
        assert!((dot - (-8.005_516_005_505_16e-18_f64)).abs() < 1e-31);
    }
}

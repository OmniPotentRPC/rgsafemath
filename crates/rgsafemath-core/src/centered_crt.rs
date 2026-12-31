// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Selectable same-bit exact GEMM backends:
//! 1. **Centered residue lifting** (`CenterMode::Zero | Fp32 | Fp64 | Mean | MeanFp32 | MeanFp64`)
//!    over fixed-point integer tiles with proved absolute radius `R` and minimum
//!    coprime modulus prefix `P > 2R` (`z = C + centered_P((z mod P) - (C mod P))`),
//!    plus order- and partition-invariant split-K reduction.
//! 2. **Output-lattice exact binary64 GEMM**. All outputs are integers in units of
//!    `2^E` for `E = min_t (L_A(t) + L_B(t))`. Their residues modulo up to 47
//!    numbers decide how they round. The residues of parts of the inner dimension
//!    add up in any order before that.
//! 3. **Dispatch** between these engines and the limb engines of [`crate::exact`]
//!    by measured cost. Before the dense limb engine come sums with twice the
//!    working precision, which decide the rounding of most outputs.

use crate::cert::decode_f64;
#[cfg(feature = "std")]
use crate::dispatch::{
    ExactGemmArm, arm_features, context_features, expect_of_crt, global_dispatcher_count,
    global_dispatcher_observe, global_dispatcher_select_for,
};
use crate::environment::in_default;
use crate::exact::{
    DenseResidualError, ExactResidualEngine, Expected, FEW, FULL_BASE, Sample, Statistics,
    certified_ns, certified_product, largest, live_operands, plain_ns, plain_product, run_product,
    scan_ns, small_product, wants_live_operands,
};
use crate::scan::{self, Fields};
use crate::shared::{for_rows, threads};
use alloc::{vec, vec::Vec};
use core::sync::atomic::{AtomicBool, Ordering};
use residues::{Moduli, Span};

mod residues;

/// Pairwise-coprime moduli shared with the Q16.112 GPU/CPU Ozaki-II sequence.
/// Product of the first 16 moduli exceeds `2^{124.2}`.
pub const CENTERED_MODULI: [u64; 16] = [
    256, 243, 251, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179,
];

/// Extended pairwise-coprime byte moduli covering every `u128` centered radius
/// (`prod > 2^{138.9} > 2 * u128::MAX`). The first 16 entries match [`CENTERED_MODULI`].
const CENTERED_MODULI_WIDE: [u64; 18] = [
    256, 243, 251, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179, 173, 167,
];

/// Pairwise-coprime odd moduli `< 256` where `2` is invertible (`Z[1/2] -> Z/pZ`).
/// Product of all 46 moduli exceeds `2^{314}` (covering signed envelopes up to
/// 308 bits in `<= 5` radix-`2^64` limbs, or 316 bits with the sparse mod-256
/// low-byte channel).
pub const ODD_LATTICE_MODULI: [u16; 46] = [
    255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191, 181, 179, 173, 167,
    163, 157, 151, 149, 139, 137, 131, 127, 113, 109, 107, 103, 101, 97, 89, 83, 79, 73, 71, 67,
    61, 59, 53, 47, 43, 41, 37,
];

/// Centering strategy for exact integer matrix products under residue lifting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CenterMode {
    /// Zero center (`C = 0`); full Cauchy--Schwarz L2 norm bound.
    Zero,
    /// Native binary32 GEMM rounded to nearest integer with proved `gamma_{2k+2}` radius (`p = 24`).
    Fp32,
    /// Native binary64 GEMM rounded to nearest integer with proved `gamma_{2k+2}` radius (`p = 53`).
    Fp64,
    /// Nearest-integer row/column mean outer-product center (`C` exact, zero extra GEMM).
    Mean,
    /// Integer row/column mean subtraction plus binary32 residual center.
    MeanFp32,
    /// Integer row/column mean subtraction plus binary64 residual center.
    MeanFp64,
}

/// Moduli cost of one centering strategy against the zero-center baseline.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CenteredCrtModeCost {
    pub mode: CenterMode,
    /// Residue passes required by this mode (`0` when `R == 0`).
    pub moduli_used: usize,
    /// Proved absolute radius for this mode.
    pub radius: u128,
}

/// Cheapest centering strategy and the pass-count savings versus [`CenterMode::Zero`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CenteredCrtRecommendation {
    pub mode: CenterMode,
    pub moduli_used: usize,
    /// Pass count of [`CenterMode::Zero`] on the same tile.
    pub baseline_moduli: usize,
    pub costs: [CenteredCrtModeCost; 6],
}

/// Result of an exact centered-CRT integer GEMM.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CenteredCrtGemm {
    /// Exact row-major `m x n` integer product `A * B`.
    pub value: Vec<i128>,
    /// Number of pairwise-coprime residue passes executed (`0` if `R == 0`).
    pub moduli_used: usize,
    /// Proved absolute integer radius `R >= max_{i,j} |(A*B - C)_{i,j}|`.
    pub radius: u128,
}

/// Order- and partition-invariant split-K partial tile state.
#[derive(Clone, Debug)]
pub struct SplitKPartial {
    pub m: usize,
    pub n: usize,
    /// Exact integer center for this inner-dimension slice (`m x n`).
    pub center: Vec<i128>,
    /// Proved absolute integer radius `R_l` for this slice.
    pub radius: u128,
    /// Residues modulo every modulus in [`CENTERED_MODULI`] (`16 x (m * n)`).
    pub residues: Vec<Vec<u64>>,
}

/// Errors returned by centered residue lifting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CenteredCrtError {
    /// The slices do not have the lengths that the dimensions ask for.
    Shape,
    /// An integer needs more than 128 bits, or the moduli do not cover twice the radius.
    RadiusExceedsBasis,
    /// There is no partial product, or their dimensions differ.
    IncompatibleSplitK,
}

impl core::fmt::Display for CenteredCrtError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Shape => "incompatible dimensions for the exact integer product",
            Self::RadiusExceedsBasis => "exact integer product exceeds 128 bits or the moduli",
            Self::IncompatibleSplitK => "no partial products, or their dimensions differ",
        })
    }
}

impl core::error::Error for CenteredCrtError {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct U256 {
    hi: u128,
    lo: u128,
}

fn mul_u128(a: u128, b: u128) -> U256 {
    let a0 = a & 0xffff_ffff_ffff_ffff;
    let a1 = a >> 64;
    let b0 = b & 0xffff_ffff_ffff_ffff;
    let b1 = b >> 64;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 64) + (p01 & 0xffff_ffff_ffff_ffff) + (p10 & 0xffff_ffff_ffff_ffff);
    let lo = (p00 & 0xffff_ffff_ffff_ffff) | ((mid & 0xffff_ffff_ffff_ffff) << 64);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    U256 { hi, lo }
}

fn u256_cmp(a: U256, b: U256) -> core::cmp::Ordering {
    a.hi.cmp(&b.hi).then(a.lo.cmp(&b.lo))
}

fn u256_add(a: U256, b: U256) -> Option<U256> {
    let (lo, c) = a.lo.overflowing_add(b.lo);
    let (hi, c2) = a.hi.overflowing_add(b.hi);
    let (hi, c3) = hi.overflowing_add(u128::from(c));
    if c2 || c3 {
        None
    } else {
        Some(U256 { hi, lo })
    }
}

fn isqrt_floor_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << (128 - n.leading_zeros()).div_ceil(2);
    loop {
        let q = n / x;
        let (sum, ov) = x.overflowing_add(q);
        let y = if ov {
            (sum >> 1) | (1u128 << 127)
        } else {
            sum >> 1
        };
        if y >= x {
            let sq = mul_u128(x, x);
            return if sq.hi != 0 || sq.lo > n { x - 1 } else { x };
        }
        x = y;
    }
}

fn isqrt_ceil_u128(n: u128) -> u128 {
    let f = isqrt_floor_u128(n);
    let sq = mul_u128(f, f);
    if sq.hi == 0 && sq.lo == n { f } else { f + 1 }
}

fn isqrt_ceil_u256(n: U256) -> Option<u128> {
    if n.hi == 0 {
        return Some(isqrt_ceil_u128(n.lo));
    }
    let max_sq = mul_u128(u128::MAX, u128::MAX);
    if u256_cmp(n, max_sq) == core::cmp::Ordering::Greater {
        return None;
    }
    let mut lo = 1u128;
    let mut hi = u128::MAX;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if u256_cmp(mul_u128(mid, mid), n) == core::cmp::Ordering::Less {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}

fn sqr_i128(v: i128) -> U256 {
    let u = v.unsigned_abs();
    mul_u128(u, u)
}

/// `ceil(sqrt(max_i ||A_i||_2^2 * max_j ||B_j||_2^2))` with exact 256-bit products.
fn l2_product_radius_i128(a: &[i128], b: &[i128], m: usize, k: usize, n: usize) -> Option<u128> {
    let max_a2 = max_row_sqr(a, m, k)?;
    let max_b2 = max_col_sqr(b, k, n)?;
    if max_a2.hi == 0 && max_b2.hi == 0 {
        return isqrt_ceil_u256(mul_u128(max_a2.lo, max_b2.lo));
    }
    if !square_ge_product(u128::MAX, max_a2, max_b2)? {
        return None;
    }
    let mut lo = 0u128;
    let mut hi = u128::MAX;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if square_ge_product(mid, max_a2, max_b2)? {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Some(lo)
}

/// [`l2_product_radius_i128`] for narrow entries, or `None` if a sum of squares needs more than
/// 128 bits.
fn l2_product_radius_i64(a: &[i64], b: &[i64], k: usize, n: usize) -> Option<u128> {
    let add = |sum: u128, v: &i64| {
        let v = u128::from(v.unsigned_abs());
        sum.checked_add(v * v)
    };
    let mut row = 0;
    for a in a.chunks_exact(k) {
        row = a.iter().try_fold(0, add)?.max(row);
    }
    let mut columns = vec![0; n];
    for b in b.chunks_exact(n) {
        for (sum, v) in columns.iter_mut().zip(b) {
            *sum = add(*sum, v)?;
        }
    }
    isqrt_ceil_u256(mul_u128(row, columns.into_iter().max()?))
}

fn max_row_sqr(a: &[i128], m: usize, k: usize) -> Option<U256> {
    let mut max_s = U256 { hi: 0, lo: 0 };
    for i in 0..m {
        let mut s = U256 { hi: 0, lo: 0 };
        for t in 0..k {
            s = u256_add(s, sqr_i128(a[i * k + t]))?;
        }
        if u256_cmp(s, max_s) == core::cmp::Ordering::Greater {
            max_s = s;
        }
    }
    Some(max_s)
}

fn max_col_sqr(b: &[i128], k: usize, n: usize) -> Option<U256> {
    let mut max_s = U256 { hi: 0, lo: 0 };
    for j in 0..n {
        let mut s = U256 { hi: 0, lo: 0 };
        for t in 0..k {
            s = u256_add(s, sqr_i128(b[t * n + j]))?;
        }
        if u256_cmp(s, max_s) == core::cmp::Ordering::Greater {
            max_s = s;
        }
    }
    Some(max_s)
}

/// `r*r >= a*b`, or `None` when `a*b` does not fit in 512 bits (it always does)
/// or when `r*r` cannot reach it.
fn square_ge_product(r: u128, a: U256, b: U256) -> Option<bool> {
    if (a.hi | a.lo) == 0 || (b.hi | b.lo) == 0 {
        return Some(true);
    }
    let rr = mul_u128(r, r);
    let prod = mul_u256(a, b);
    if prod.hi2 != 0 || prod.hi1 != 0 {
        return Some(false);
    }
    Some(
        u256_cmp(
            rr,
            U256 {
                hi: prod.lo_hi,
                lo: prod.lo_lo,
            },
        ) != core::cmp::Ordering::Less,
    )
}

struct U512Mul {
    hi2: u128,
    hi1: u128,
    lo_hi: u128,
    lo_lo: u128,
}

fn mul_u256(a: U256, b: U256) -> U512Mul {
    let p00 = mul_u128(a.lo, b.lo);
    let p01 = mul_u128(a.lo, b.hi);
    let p10 = mul_u128(a.hi, b.lo);
    let p11 = mul_u128(a.hi, b.hi);
    let (mid_lo, c0) = p01.lo.overflowing_add(p10.lo);
    let (mid_hi, c1) = p01.hi.overflowing_add(p10.hi);
    let (mid_hi, c2) = mid_hi.overflowing_add(u128::from(c0));
    let mid_carry = u128::from(c1) + u128::from(c2);
    let (lo_hi, c3) = p00.hi.overflowing_add(mid_lo);
    let (hi1, c4) = p11.lo.overflowing_add(mid_hi);
    let (hi1, c5) = hi1.overflowing_add(u128::from(c3));
    let hi2 = p11.hi + mid_carry + u128::from(c4) + u128::from(c5);
    U512Mul {
        hi2,
        hi1,
        lo_hi,
        lo_lo: p00.lo,
    }
}

fn mod_inv_u128(a: u128, m: u128) -> u128 {
    let (mut t, mut nt): (i128, i128) = (0, 1);
    let (mut r, mut nr): (i128, i128) = (m as i128, (a % m) as i128);
    while nr != 0 {
        let q = r / nr;
        (t, nt) = (nt, t - q * nt);
        (r, nr) = (nr, r - q * nr);
    }
    t.rem_euclid(m as i128) as u128
}

fn select_modulus_count(radius: u128) -> Result<(usize, u128), CenteredCrtError> {
    if radius == 0 {
        return Ok((0, 1));
    }
    let need = radius
        .checked_mul(2)
        .ok_or(CenteredCrtError::RadiusExceedsBasis)?;
    let mut prod: u128 = 1;
    for (idx, &m) in CENTERED_MODULI.iter().enumerate() {
        prod = prod
            .checked_mul(u128::from(m))
            .ok_or(CenteredCrtError::RadiusExceedsBasis)?;
        if prod > need {
            return Ok((idx + 1, prod));
        }
    }
    Err(CenteredCrtError::RadiusExceedsBasis)
}

fn select_modulus_count_wide(radius: u128) -> Result<(usize, Option<u128>), CenteredCrtError> {
    if let Ok((s, big_p)) = select_modulus_count(radius) {
        return Ok((s, Some(big_p)));
    }
    let lo = radius << 1;
    let carry = radius >> 127;
    let need: Limbs8 = [lo as u64, (lo >> 64) as u64, carry as u64, 0, 0, 0, 0, 0];
    let mut prod: Limbs8 = [1, 0, 0, 0, 0, 0, 0, 0];
    for (idx, &m) in CENTERED_MODULI_WIDE.iter().enumerate() {
        prod = limbs8_mul_u64(&prod, m);
        if limbs8_cmp(&prod, &need) == core::cmp::Ordering::Greater {
            return Ok((idx + 1, None));
        }
    }
    Err(CenteredCrtError::RadiusExceedsBasis)
}

#[derive(Clone, Copy)]
struct I256 {
    lo: u128,
    hi: u128,
}

fn i256_from_i128(v: i128) -> I256 {
    if v < 0 {
        I256 {
            lo: v as u128,
            hi: u128::MAX,
        }
    } else {
        I256 {
            lo: v as u128,
            hi: 0,
        }
    }
}

fn i256_add(a: I256, b: I256) -> I256 {
    let (lo, c) = a.lo.overflowing_add(b.lo);
    I256 {
        lo,
        hi: a.hi.wrapping_add(b.hi).wrapping_add(u128::from(c)),
    }
}

fn i256_neg(a: I256) -> I256 {
    let (lo, c) = (!a.lo).overflowing_add(1);
    I256 {
        lo,
        hi: (!a.hi).wrapping_add(u128::from(c)),
    }
}

fn i256_mul_i128(a: i128, b: i128) -> I256 {
    let neg = (a < 0) ^ (b < 0);
    let prod = mul_u128(a.unsigned_abs(), b.unsigned_abs());
    let r = I256 {
        lo: prod.lo,
        hi: prod.hi,
    };
    if neg { i256_neg(r) } else { r }
}

fn i256_to_i128(a: I256) -> Option<i128> {
    if (a.hi == 0 && a.lo <= i128::MAX as u128) || (a.hi == u128::MAX && a.lo >= (1u128 << 127)) {
        Some(a.lo as i128)
    } else {
        None
    }
}

fn mul_mod_u128(mut a: u128, mut b: u128, m: u128) -> u128 {
    a %= m;
    b %= m;
    let mut acc = 0u128;
    while b > 0 {
        if (b & 1) == 1 {
            acc = add_mod_u128(acc, a, m);
        }
        a = add_mod_u128(a, a, m);
        b >>= 1;
    }
    acc
}

fn pow2_mod_u128(mut exp: u32, m: u128) -> u128 {
    let mut acc = 1u128;
    let mut base = 2u128 % m;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = mul_mod_u128(acc, base, m);
        }
        base = mul_mod_u128(base, base, m);
        exp >>= 1;
    }
    acc
}

fn u256_rem_u128(hi: u128, lo: u128, m: u128) -> u128 {
    let hi_mod = if hi == 0 {
        0
    } else {
        mul_mod_u128(hi % m, pow2_mod_u128(128, m), m)
    };
    add_mod_u128(hi_mod, lo % m, m)
}

fn i256_rem_euclid(a: I256, m: u128) -> u128 {
    if (a.hi >> 127) == 0 {
        u256_rem_u128(a.hi, a.lo, m)
    } else {
        let mag = i256_neg(a);
        let r = u256_rem_u128(mag.hi, mag.lo, m);
        if r == 0 { 0 } else { m - r }
    }
}

fn compute_center_and_radius(
    a: &[i64],
    b: &[i64],
    m: usize,
    k: usize,
    n: usize,
    mode: CenterMode,
) -> Result<(Vec<I256>, u128), CenteredCrtError> {
    let mut c = vec![I256 { lo: 0, hi: 0 }; m * n];
    if k == 0 || m == 0 || n == 0 {
        return Ok((c, 0));
    }
    if mode == CenterMode::Zero
        && let Some(radius) = l2_product_radius_i64(a, b, k, n)
    {
        return Ok((c, radius));
    }

    let mut a_work: Vec<i128> = a.iter().copied().map(i128::from).collect();
    let mut b_work: Vec<i128> = b.iter().copied().map(i128::from).collect();
    let use_mean = matches!(
        mode,
        CenterMode::Mean | CenterMode::MeanFp32 | CenterMode::MeanFp64
    );
    if use_mean {
        let ki = k as i128;
        let mut ia = vec![0i128; m];
        let mut ib = vec![0i128; n];
        for i in 0..m {
            let sum: i128 = a_work[i * k..(i + 1) * k].iter().copied().sum();
            let mean = (sum * 2 + ki).div_euclid(2 * ki);
            ia[i] = mean;
            for t in 0..k {
                a_work[i * k + t] -= mean;
            }
        }
        for j in 0..n {
            let mut sum = 0i128;
            for t in 0..k {
                sum += b_work[t * n + j];
            }
            let mean = (sum * 2 + ki).div_euclid(2 * ki);
            ib[j] = mean;
            for t in 0..k {
                b_work[t * n + j] -= mean;
            }
        }
        let mut sum_e = vec![0i128; m];
        for i in 0..m {
            sum_e[i] = a_work[i * k..(i + 1) * k].iter().copied().sum();
        }
        let mut sum_f = vec![0i128; n];
        for j in 0..n {
            let mut s = 0i128;
            for t in 0..k {
                s += b_work[t * n + j];
            }
            sum_f[j] = s;
        }
        for i in 0..m {
            for j in 0..n {
                let kia = ki
                    .checked_mul(ia[i])
                    .ok_or(CenteredCrtError::RadiusExceedsBasis)?;
                let t0 = i256_mul_i128(kia, ib[j]);
                let t1 = i256_mul_i128(ia[i], sum_f[j]);
                let t2 = i256_mul_i128(sum_e[i], ib[j]);
                c[i * n + j] = i256_add(t0, i256_add(t1, t2));
            }
        }
    }

    let mut r = l2_product_radius_i128(&a_work, &b_work, m, k, n)
        .ok_or(CenteredCrtError::RadiusExceedsBasis)?;

    let sig_bits = match mode {
        CenterMode::Fp32 | CenterMode::MeanFp32 => Some(24u32),
        CenterMode::Fp64 | CenterMode::MeanFp64 => Some(53u32),
        CenterMode::Zero | CenterMode::Mean => None,
    };
    if let Some(p) = sig_bits
        && r > 0
    {
        let n_ops = (2u128 * (k as u128)) + 2;
        let p_two = 1u128 << p;
        if n_ops < p_two
            && let Some(cr) = float_integer_center(&a_work, &b_work, m, k, n, p == 24)
        {
            for idx in 0..(m * n) {
                c[idx] = i256_add(c[idx], i256_from_i128(cr[idx]));
            }
            let denom = p_two - n_ops;
            let q = r / denom;
            let rem = r % denom;
            let frac_ceil = n_ops
                .checked_mul(rem)
                .ok_or(CenteredCrtError::RadiusExceedsBasis)?
                .div_ceil(denom);
            r = n_ops
                .checked_mul(q)
                .and_then(|v| v.checked_add(frac_ceil))
                .and_then(|v| v.checked_add(1))
                .ok_or(CenteredCrtError::RadiusExceedsBasis)?;
        }
    }

    Ok((c, r))
}

fn float_integer_center(
    a: &[i128],
    b: &[i128],
    m: usize,
    k: usize,
    n: usize,
    fp32: bool,
) -> Option<Vec<i128>> {
    let mut cr = vec![0i128; m * n];
    for i in 0..m {
        for j in 0..n {
            let acc = if fp32 {
                let mut s = 0.0f32;
                for t in 0..k {
                    s += (a[i * k + t] as f32) * (b[t * n + j] as f32);
                }
                f64::from(s)
            } else {
                let mut s = 0.0f64;
                for t in 0..k {
                    s += (a[i * k + t] as f64) * (b[t * n + j] as f64);
                }
                s
            };
            cr[i * n + j] = round_half_even_i128(acc)?;
        }
    }
    Some(cr)
}

fn round_ties_even_finite(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.round_ties_even()
    }
    #[cfg(not(feature = "std"))]
    {
        // `f64::round_ties_even` is a std inherent method on this toolchain.
        // For |x| < 2^52, adding and subtracting 2^52 rounds ties to even.
        const TWO52: f64 = 4_503_599_627_370_496.0;
        let abs_bits = x.to_bits() & !(1_u64 << 63);
        if f64::from_bits(abs_bits) >= TWO52 {
            x
        } else if x >= 0.0 {
            (x + TWO52) - TWO52
        } else {
            (x - TWO52) + TWO52
        }
    }
}

fn round_half_even_i128(x: f64) -> Option<i128> {
    if !x.is_finite() {
        return None;
    }
    let y = round_ties_even_finite(x);
    const LIMIT: f64 = 170141183460469231731687303715884105728.0; // 2^127
    if !(-LIMIT..LIMIT).contains(&y) {
        return None;
    }
    Some(y as i128)
}

const CENTER_MODES: [CenterMode; 6] = [
    CenterMode::Zero,
    CenterMode::Mean,
    CenterMode::Fp32,
    CenterMode::MeanFp32,
    CenterMode::Fp64,
    CenterMode::MeanFp64,
];

fn mode_cost_rank(mode: CenterMode) -> u8 {
    match mode {
        CenterMode::Zero => 0,
        CenterMode::Mean => 1,
        CenterMode::Fp32 => 2,
        CenterMode::MeanFp32 => 3,
        CenterMode::Fp64 => 4,
        CenterMode::MeanFp64 => 5,
    }
}

fn matmul_mod(a: &[i64], b: &[i64], m: usize, k: usize, n: usize, modulus: u64) -> Vec<u64> {
    if modulus <= 256 {
        let [a, b] = [a, b].map(|values| in_default(|| bytes_mod(values, modulus)));
        return residue_gemm_mod_u8(&a, &b, m, k, n, modulus as u32, false)
            .into_iter()
            .map(u64::from)
            .collect();
    }
    residue_gemm_scalar_u64(a, b, m, k, n, modulus)
}

/// Residues modulo at most 256. An entry is expected to take 1.5 ns.
fn bytes_mod(values: &[i64], modulus: u64) -> Vec<u8> {
    const PART: usize = 4096;
    let byte = |v: &i64| v.rem_euclid(modulus as i64) as u8;
    let ns = 1.5 * values.len() as f64;
    if threads(ns) == 1 {
        return values.iter().map(byte).collect();
    }
    let mut out = vec![0; values.len()];
    for_rows(
        &mut out,
        PART,
        ns,
        || (),
        |(), at, out| {
            for (out, v) in out.iter_mut().zip(&values[at * PART..]) {
                *out = byte(v);
            }
        },
    );
    out
}

fn residue_gemm_scalar_u64(
    a: &[i64],
    b: &[i64],
    m: usize,
    k: usize,
    n: usize,
    modulus: u64,
) -> Vec<u64> {
    let mp = modulus as i64;
    let mut a_m = vec![0u64; m * k];
    let mut b_m = vec![0u64; k * n];
    for (dst, &v) in a_m.iter_mut().zip(a.iter()) {
        *dst = v.rem_euclid(mp) as u64;
    }
    for (dst, &v) in b_m.iter_mut().zip(b.iter()) {
        *dst = v.rem_euclid(mp) as u64;
    }
    let mut out = vec![0u64; m * n];
    for i in 0..m {
        let a_row = &a_m[i * k..(i + 1) * k];
        for t in 0..k {
            let av = a_row[t];
            if av == 0 {
                continue;
            }
            let b_row = &b_m[t * n..(t + 1) * n];
            let o_row = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                o_row[j] = (o_row[j] + av * b_row[j]) % modulus;
            }
        }
    }
    out
}

/// Modular residue GEMM on raw `u8` lanes: `(sum_t a[i,t] * b[t,j]) mod modulus`.
///
/// `force_scalar` keeps to one product at a time. Otherwise the vectors of the CPU
/// take part. Both paths are bit-exact.
pub fn residue_gemm_mod_u8(
    a: &[u8],
    b: &[u8],
    m: usize,
    k: usize,
    n: usize,
    modulus: u32,
    force_scalar: bool,
) -> Vec<u32> {
    debug_assert_eq!(a.len(), m.saturating_mul(k));
    debug_assert_eq!(b.len(), k.saturating_mul(n));
    if modulus <= 1 || m == 0 || k == 0 || n == 0 {
        return vec![0; m.saturating_mul(n)];
    }
    let (a, b) = (&a[..m * k], &b[..k * n]);
    // Few products do not pay for vectors, and neither do one or two rows of few columns.
    let products = a.len().saturating_mul(n);
    let few = products < 512 || (m < 3 && m * n < 16);
    // More of them pay for the packing as well.
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if !(force_scalar || few)
        && products >= 2048
        && modulus <= 256
        && let Some(isa) = crate::residue_u8::isa()
    {
        return in_default(|| crate::residue_u8::gemm(isa, a, b, m, k, n, modulus));
    }
    let sums = if force_scalar || few {
        product_of_bytes(a, b, k, n)
    } else {
        in_default(|| residues::product_of_bytes(a, b, [k, n]))
    };
    let modulus = u64::from(modulus);
    sums.into_iter().map(|sum| (sum % modulus) as u32).collect()
}

/// `A B` for matrices of bytes with `k` inner indices, one product at a time.
fn product_of_bytes(a: &[u8], b: &[u8], k: usize, n: usize) -> Vec<u64> {
    let mut out = vec![0; a.len() / k * n];
    for (out, row) in out.chunks_exact_mut(n).zip(a.chunks_exact(k)) {
        for (&x, b) in row.iter().zip(b.chunks_exact(n)) {
            for (out, &y) in out.iter_mut().zip(b) {
                *out += u64::from(x) * u64::from(y);
            }
        }
    }
    out
}

fn reconstruct_centered(
    center: &[I256],
    residues: &[Vec<u64>],
    s: usize,
    big_p: u128,
) -> Result<Vec<i128>, CenteredCrtError> {
    let mn = center.len();
    if s == 0 {
        let mut out = Vec::with_capacity(mn);
        for c in center {
            out.push(i256_to_i128(*c).ok_or(CenteredCrtError::RadiusExceedsBasis)?);
        }
        return Ok(out);
    }
    // A table of the multiples of a weight has up to 256 entries, so as many outputs pay for it.
    let tables = mn >= 256;
    let mut weights = Vec::with_capacity(s);
    for &m in &CENTERED_MODULI[..s] {
        let mu = u128::from(m);
        let mp = big_p / mu;
        let inv = mod_inv_u128(mp % mu, mu);
        let mut table = Vec::new();
        if tables {
            let mut multiple = 0;
            table.extend((0..m).map(|_| {
                let last = multiple;
                multiple = add_mod_u128(multiple, inv * mp, big_p);
                last
            }));
        }
        weights.push((mp, inv, mu, table));
    }

    let half_p = big_p / 2;
    let one = |idx: usize| {
        let mut z_mod_p: u128 = 0;
        for (residues, (mp, inv, mu, table)) in residues.iter().zip(&weights) {
            let residue = residues[idx];
            let term = if tables {
                table[residue as usize]
            } else {
                (u128::from(residue) * inv) % mu * mp
            };
            z_mod_p = add_mod_u128(z_mod_p, term, big_p);
        }
        let c_val = center[idx];
        let c_mod_p = if (c_val.hi, c_val.lo) == (0, 0) {
            0
        } else {
            i256_rem_euclid(c_val, big_p)
        };
        let diff = if z_mod_p >= c_mod_p {
            z_mod_p - c_mod_p
        } else {
            big_p - (c_mod_p - z_mod_p)
        };
        let signed_delta: i128 = if diff <= half_p {
            diff as i128
        } else {
            -((big_p - diff) as i128)
        };
        i256_to_i128(i256_add(c_val, i256_from_i128(signed_delta)))
    };
    // Expected nanoseconds for a modulus of an output.
    let ns = 2.5 * (mn * s) as f64;
    let fits = AtomicBool::new(true);
    let mut out = vec![0; mn];
    for_rows(
        &mut out,
        256,
        ns,
        || (),
        |(), at, out| {
            for (h, out) in out.iter_mut().enumerate() {
                match one(256 * at + h) {
                    Some(value) => *out = value,
                    None => fits.store(false, Ordering::Relaxed),
                }
            }
        },
    );
    if fits.into_inner() {
        Ok(out)
    } else {
        Err(CenteredCrtError::RadiusExceedsBasis)
    }
}

fn reconstruct_centered_wide(
    center: &[I256],
    residues: &[Vec<u64>],
    s: usize,
) -> Result<Vec<i128>, CenteredCrtError> {
    let moduli: Vec<u16> = CENTERED_MODULI_WIDE[..s]
        .iter()
        .map(|&m| m as u16)
        .collect();
    let mut delta_res = vec![0u32; s];
    let mut out = Vec::with_capacity(center.len());
    for (idx, c_val) in center.iter().copied().enumerate() {
        for r in 0..s {
            let p = u32::from(moduli[r]);
            let c_mod_p = i256_rem_euclid(c_val, u128::from(p)) as u32;
            let z_mod_p = (residues[r][idx] as u32) % p;
            delta_res[r] = if z_mod_p >= c_mod_p {
                z_mod_p - c_mod_p
            } else {
                p - (c_mod_p - z_mod_p)
            };
        }
        let limbs = garner_centered(&moduli, &delta_res, 4);
        let delta = I256 {
            lo: u128::from(limbs[0]) | (u128::from(limbs[1]) << 64),
            hi: u128::from(limbs[2]) | (u128::from(limbs[3]) << 64),
        };
        let wide = i256_add(c_val, delta);
        out.push(i256_to_i128(wide).ok_or(CenteredCrtError::RadiusExceedsBasis)?);
    }
    Ok(out)
}

#[inline]
fn add_mod_u128(a: u128, b: u128, m: u128) -> u128 {
    let rem = m - a;
    if b >= rem { b - rem } else { a + b }
}

/// Exact same-bit integer matrix product `A * B` using centered residue lifting.
///
/// Every [`CenterMode`] produces the **exact same integer output**; only the
/// number of residue passes `moduli_used` changes based on the proved radius `R`.
pub fn centered_crt_gemm_i64(
    a: &[i64],
    b: &[i64],
    m: usize,
    k: usize,
    n: usize,
    mode: CenterMode,
) -> Result<CenteredCrtGemm, CenteredCrtError> {
    if a.len() != m.checked_mul(k).ok_or(CenteredCrtError::Shape)?
        || b.len() != k.checked_mul(n).ok_or(CenteredCrtError::Shape)?
    {
        return Err(CenteredCrtError::Shape);
    }
    let (center, radius) = in_default(|| compute_center_and_radius(a, b, m, k, n, mode))?;
    let (s, big_p) = select_modulus_count_wide(radius)?;
    let mut residues = Vec::with_capacity(s);
    for &modulus in &CENTERED_MODULI_WIDE[..s] {
        residues.push(matmul_mod(a, b, m, k, n, modulus));
    }
    let value = in_default(|| match big_p {
        Some(p) => reconstruct_centered(&center, &residues, s, p),
        None => reconstruct_centered_wide(&center, &residues, s),
    })?;
    Ok(CenteredCrtGemm {
        value,
        moduli_used: s,
        radius,
    })
}

/// Report every centering mode's residue-pass count and the cheapest mode.
///
/// Ties keep the cheaper center: zero, then mean (no extra GEMM), then FP32, then FP64.
/// `baseline_moduli` is the zero-center pass count, so callers can read savings such as
/// `15 -> 10`, `15 -> 7`, and `15 -> 2` directly.
pub fn centered_crt_recommended_mode(
    a: &[i64],
    b: &[i64],
    m: usize,
    k: usize,
    n: usize,
) -> Result<CenteredCrtRecommendation, CenteredCrtError> {
    if a.len() != m.checked_mul(k).ok_or(CenteredCrtError::Shape)?
        || b.len() != k.checked_mul(n).ok_or(CenteredCrtError::Shape)?
    {
        return Err(CenteredCrtError::Shape);
    }
    let mut costs = [CenteredCrtModeCost {
        mode: CenterMode::Zero,
        moduli_used: 0,
        radius: 0,
    }; 6];
    for (slot, &mode) in CENTER_MODES.iter().enumerate() {
        let radius = match in_default(|| compute_center_and_radius(a, b, m, k, n, mode)) {
            Ok((_center, radius)) => radius,
            Err(CenteredCrtError::RadiusExceedsBasis) => {
                costs[slot] = CenteredCrtModeCost {
                    mode,
                    moduli_used: usize::MAX,
                    radius: u128::MAX,
                };
                continue;
            }
            Err(err) => return Err(err),
        };
        let used = match select_modulus_count_wide(radius) {
            Ok((used, _)) => used,
            Err(CenteredCrtError::RadiusExceedsBasis) => {
                costs[slot] = CenteredCrtModeCost {
                    mode,
                    moduli_used: usize::MAX,
                    radius,
                };
                continue;
            }
            Err(err) => return Err(err),
        };
        costs[slot] = CenteredCrtModeCost {
            mode,
            moduli_used: used,
            radius,
        };
    }
    let mut best: Option<usize> = None;
    for i in 0..costs.len() {
        if costs[i].moduli_used == usize::MAX {
            continue;
        }
        let replace = match best {
            None => true,
            Some(b) => {
                costs[i].moduli_used < costs[b].moduli_used
                    || (costs[i].moduli_used == costs[b].moduli_used
                        && mode_cost_rank(costs[i].mode) < mode_cost_rank(costs[b].mode))
            }
        };
        if replace {
            best = Some(i);
        }
    }
    let best = best.ok_or(CenteredCrtError::RadiusExceedsBasis)?;
    // usize::MAX means CenterMode::Zero does not fit in CENTERED_MODULI.
    let baseline = costs
        .iter()
        .find(|c| c.mode == CenterMode::Zero)
        .map(|c| c.moduli_used)
        .unwrap_or(costs[best].moduli_used);
    Ok(CenteredCrtRecommendation {
        mode: costs[best].mode,
        moduli_used: costs[best].moduli_used,
        baseline_moduli: baseline,
        costs,
    })
}

/// Build a rank-local split-K partial tile state (exact center, conservative
/// radius, and modular residues across [`CENTERED_MODULI`]).
pub fn centered_crt_split_k_partial(
    a_tile: &[i64],
    b_tile: &[i64],
    m: usize,
    k_tile: usize,
    n: usize,
    mode: CenterMode,
) -> Result<SplitKPartial, CenteredCrtError> {
    if a_tile.len() != m.checked_mul(k_tile).ok_or(CenteredCrtError::Shape)?
        || b_tile.len() != k_tile.checked_mul(n).ok_or(CenteredCrtError::Shape)?
    {
        return Err(CenteredCrtError::Shape);
    }
    let (center_wide, radius) =
        in_default(|| compute_center_and_radius(a_tile, b_tile, m, k_tile, n, mode))?;
    // One partial whose center does not fit in i128 fails closed. The direct
    // GEMM keeps that center in I256 and can still return the product.
    let mut center = Vec::with_capacity(center_wide.len());
    for entry in center_wide {
        center.push(i256_to_i128(entry).ok_or(CenteredCrtError::RadiusExceedsBasis)?);
    }
    let mut residues = Vec::with_capacity(CENTERED_MODULI.len());
    for &modulus in &CENTERED_MODULI {
        residues.push(matmul_mod(a_tile, b_tile, m, k_tile, n, modulus));
    }
    Ok(SplitKPartial {
        m,
        n,
        center,
        radius,
        residues,
    })
}

/// Reduce an arbitrary partition/order of split-K partial tiles and perform a
/// single exact CRT reconstruction.
pub fn merge_split_k_partials(
    partials: &[SplitKPartial],
) -> Result<CenteredCrtGemm, CenteredCrtError> {
    let first = partials
        .first()
        .ok_or(CenteredCrtError::IncompatibleSplitK)?;
    let (m, n) = (first.m, first.n);
    let mn = m * n;
    let mut center = vec![I256 { lo: 0, hi: 0 }; mn];
    let mut total_radius: u128 = 0;
    for p in partials {
        if p.m != m
            || p.n != n
            || p.center.len() != mn
            || p.residues.len() != CENTERED_MODULI.len()
            || p.residues.iter().any(|row| row.len() != mn)
        {
            return Err(CenteredCrtError::IncompatibleSplitK);
        }
        for (c, &pc) in center.iter_mut().zip(&p.center) {
            *c = i256_add(*c, i256_from_i128(pc));
        }
        total_radius = total_radius
            .checked_add(p.radius)
            .ok_or(CenteredCrtError::RadiusExceedsBasis)?;
    }
    let (s, big_p) = select_modulus_count(total_radius)?;
    let mut sum_residues = Vec::with_capacity(s);
    for (r, &modulus) in CENTERED_MODULI[..s].iter().enumerate() {
        let mut acc = vec![0u64; mn];
        for p in partials {
            for (a, &pr) in acc.iter_mut().zip(&p.residues[r]) {
                *a = (*a + pr) % modulus;
            }
        }
        sum_residues.push(acc);
    }
    let value = in_default(|| reconstruct_centered(&center, &sum_residues, s, big_p))?;
    Ok(CenteredCrtGemm {
        value,
        moduli_used: s,
        radius: total_radius,
    })
}

/// Selected execution backend for exact single-rounding binary64 GEMM.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExactGemmBackend {
    /// Support-aware sparse exact outer-product engine.
    SparseBoundedLimbs,
    /// Deferred-carry radix-`2^64` dense bounded-limb engine.
    DenseBoundedLimbs,
    /// Residues modulo many numbers. No plan recommends it, since the time that it takes
    /// depends on the vectors of the CPU.
    OutputLatticeCrt,
}

/// How [`plan_output_lattice_with`] forms the integer magnitude bound `B`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutputLatticeScaling {
    /// One tile exponent and `B = sum_t X_t Y_t 2^{-E}`.
    Tile,
    /// Inner-balanced row/column Cauchy--Schwarz cap (`fast_inner_balanced_cs`).
    RowColBalanced,
}

/// Exact output-lattice plan for finite binary64 `A (m x k) * B (k x n)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OutputLatticePlan {
    /// Contraction-aligned output exponent `E = min_t (L_A(t) + L_B(t))` for [`OutputLatticeScaling::Tile`].
    pub lattice_exp: i32,
    /// Bit length of `2B` for the exact nonnegative integer bound `B`.
    pub bit_width: u32,
    /// Nonzero contraction pairs `W = sum_t a_t b_t`.
    pub active_products: usize,
    /// Limb engine that the live products and the bit width favour.
    pub recommended_backend: ExactGemmBackend,
    pub scaling: OutputLatticeScaling,
    /// Little-endian limbs of the exact bound `B` when [`Self::bound_saturated`] is false.
    pub bound_limbs: [u64; 8],
    /// `B` does not fit in eight radix-`2^64` limbs, so the odd-modulus basis cannot cover it.
    pub bound_saturated: bool,
}

/// Explicit backend for [`exact_gemm_dispatch`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExactGemmSelect {
    /// Bit-exact engine with the lowest expected time for these operands, see
    /// [`output_lattice_exact_gemm`]. For at most 16 outputs, for a single inner index and for few
    /// columns the way is always the same one, and then nothing is asked or timed.
    Auto,
    /// Deferred-carry dense bounded-limb product.
    BoundedLimb,
    /// Packed sparse outer-product product.
    SparsePanel,
    /// Output-lattice CRT modulo odd numbers.
    OutputLatticeCrt,
    /// Output-lattice CRT modulo 256 and odd numbers.
    OutputLatticeLowByte,
}

/// Packed per-channel `uint8` residues for an output-lattice tile.
#[derive(Clone, Debug)]
pub struct OutputLatticePacked {
    pub plan: OutputLatticePlan,
    pub moduli: Vec<u16>,
    /// Channel-major `moduli.len() * m * n` bytes, each entry in `0..p`.
    pub packed: Vec<u8>,
    /// False when `2B` exceeds the modulus basis and the caller must use the limb fallback.
    pub covered: bool,
}

/// Analyze finite binary64 operands with the tile output lattice.
pub fn plan_output_lattice(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
) -> Result<OutputLatticePlan, DenseResidualError> {
    plan_output_lattice_with(a, b, m, k, n, OutputLatticeScaling::Tile)
}

/// Analyze finite binary64 operands `A (m x k)` and `B (k x n)`.
///
/// [`OutputLatticeScaling::Tile`] uses the exact integer
/// `B = sum_t X_t Y_t 2^{-E}`. [`OutputLatticeScaling::RowColBalanced`] uses the
/// inner-balanced row/column Cauchy--Schwarz cap.
pub fn plan_output_lattice_with(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    scaling: OutputLatticeScaling,
) -> Result<OutputLatticePlan, DenseResidualError> {
    if a.len() != m.checked_mul(k).ok_or(DenseResidualError::Shape)?
        || b.len() != k.checked_mul(n).ok_or(DenseResidualError::Shape)?
    {
        return Err(DenseResidualError::Shape);
    }
    in_default(|| match scaling {
        OutputLatticeScaling::Tile => Ok(Tile::of((a, b), [m, k, n])?.0.plan),
        OutputLatticeScaling::RowColBalanced => plan_balanced_lattice(a, b, m, k, n),
    })
}

#[derive(Clone, Copy)]
struct AbsTerm {
    mant: u64,
    exp: i32,
}

fn split_abs(x: f64) -> Option<AbsTerm> {
    let (_, mant, exp) = decode_f64(x);
    if mant == 0 {
        return None;
    }
    let tz = mant.trailing_zeros();
    Some(AbsTerm {
        mant: mant >> tz,
        exp: exp + tz as i32,
    })
}

fn mag_greater(a: &AbsTerm, b: &AbsTerm) -> bool {
    let h1 = a.exp + (64 - a.mant.leading_zeros() as i32) - 1;
    let h2 = b.exp + (64 - b.mant.leading_zeros() as i32) - 1;
    if h1 != h2 {
        return h1 > h2;
    }
    let b1 = 64 - a.mant.leading_zeros();
    let b2 = 64 - b.mant.leading_zeros();
    (a.mant << (53 - b1)) > (b.mant << (53 - b2))
}

fn hi_term(t: &AbsTerm) -> i32 {
    t.exp + (64 - t.mant.leading_zeros() as i32) - 1
}

/// Products of the first `i` numbers of [`ODD_LATTICE_MODULI`].
static ODD_LATTICE_PRODUCTS: [Limbs8; ODD_LATTICE_MODULI.len() + 1] = {
    let mut products = [[0; 8]; ODD_LATTICE_MODULI.len() + 1];
    products[0][0] = 1;
    let mut i = 0;
    while i < ODD_LATTICE_MODULI.len() {
        let modulus = ODD_LATTICE_MODULI[i] as u64;
        // The compiler evaluates this table, so a product beyond 512 bits does not build.
        products[i + 1] = match limbs8_mul_u64_checked(&products[i], modulus) {
            Some(product) => product,
            None => panic!("the product of the odd moduli has more than 512 bits"),
        };
        i += 1;
    }
    products
};

/// How many odd moduli cover `2B`, next to 256 if `low_byte` says so. `None` if `2B` has more than
/// 308 bits, or more than 316 bits with 256.
fn odd_lattice_channel_count(bound: &Limbs8, low_byte: bool) -> Option<usize> {
    let twice = limbs8_shl1(bound)?;
    let bits = limbs8_bit_len(&twice);
    if bits == 0 {
        return Some(0);
    }
    if bits > if low_byte { 316 } else { 308 } {
        return None;
    }
    // `256 P` is above `2B` if `P` is above the whole part of `2B / 256`.
    let least = if low_byte {
        limbs8_div_u32(&twice, 256).0
    } else {
        twice
    };
    let covers = |product: &Limbs8| limbs8_cmp(product, &least).is_gt();
    let count = ODD_LATTICE_PRODUCTS.partition_point(|product| !covers(product));
    (count < ODD_LATTICE_PRODUCTS.len()).then_some(count)
}

/// How many moduli cover sums below `2^bits`, and whether 256 is one of them because that saves
/// another one. `None` if they do not.
#[cfg(feature = "std")]
fn channels_for_bits(bits: u32) -> Option<(usize, bool)> {
    let mut bound = [0; 8];
    if !limbs8_add_u128_shl(&mut bound, 1, bits) {
        return None;
    }
    let with_low_byte = odd_lattice_channel_count(&bound, true)? + 1;
    let odd = odd_lattice_channel_count(&bound, false).filter(|&odd| odd <= with_low_byte);
    Some(odd.map_or((with_low_byte, true), |odd| (odd, false)))
}

/// Bit length of twice the bound, or 4096 for a saturated one.
fn bound_width(bound: &[u64; 8], saturated: bool) -> u32 {
    if saturated {
        4096
    } else if limbs8_bit_len(bound) == 0 {
        0
    } else {
        match limbs8_shl1(bound) {
            Some(twice) => limbs8_bit_len(&twice),
            None => limbs8_bit_len(bound).saturating_add(1),
        }
    }
}

/// A plan with the exponents that the residues need.
struct Tile {
    plan: OutputLatticePlan,
    /// The entries of `A` and those of `B` for each inner index, or nothing where one side has
    /// only zeros.
    spans: Vec<Option<[Span; 2]>>,
}

impl Tile {
    /// For operands that can be empty. The statistics are for any that are not.
    fn of(
        (a, b): (&[f64], &[f64]),
        sizes: [usize; 3],
    ) -> Result<(Self, Option<Statistics>), DenseResidualError> {
        let [_, k, n] = sizes;
        if !a.is_empty() && !b.is_empty() {
            let statistics = Statistics::with((a, b), (k, n), false)?;
            let tile = Self::new((a, b), sizes, &statistics);
            return Ok((tile, Some(statistics)));
        }
        if !a.iter().chain(b).all(|x| x.is_finite()) {
            return Err(DenseResidualError::NonFinite);
        }
        let plan = OutputLatticePlan {
            lattice_exp: 0,
            bit_width: 0,
            active_products: 0,
            recommended_backend: ExactGemmBackend::SparseBoundedLimbs,
            scaling: OutputLatticeScaling::Tile,
            bound_limbs: [0; 8],
            bound_saturated: false,
        };
        let spans = Vec::new();
        Ok((Self { plan, spans }, None))
    }

    /// `statistics` has a set for each inner index.
    fn new((a, b): (&[f64], &[f64]), [m, k, n]: [usize; 3], statistics: &Statistics) -> Self {
        let (of_a, of_b) = statistics.groups();
        let fields = scan::fields(of_a).zip(scan::fields(of_b)).take(k);
        let spans: Vec<_> = fields
            .enumerate()
            .map(|(t, (x, y))| {
                let x = span(x?, a[t..].iter().step_by(k));
                let y = span(y?, b[t * n..][..n].iter());
                Some([x, y])
            })
            .collect();
        let units = spans.iter().flatten().map(|[x, y]| x.bottom + y.bottom);
        let lattice_exp = units.min().unwrap_or(0);

        let mut bound = [0; 8];
        let fits = largest(a, k, false)
            .into_iter()
            .zip(largest(b, n, true))
            .all(|(x, y)| {
                let (Some(x), Some(y)) = (split_abs(x), split_abs(y)) else {
                    return true;
                };
                // No product has a bit below the unit.
                let shift = (x.exp + y.exp - lattice_exp) as u32;
                let product = u128::from(x.mant) * u128::from(y.mant);
                limbs8_add_u128_shl(&mut bound, product, shift)
            });
        if !fits {
            bound = [0; 8];
        }
        let bit_width = bound_width(&bound, !fits);
        let [active_products, entries] = statistics.numbers();
        let expected = Expected::new(
            [m, k, n],
            active_products as f64,
            entries as f64,
            bit_width <= 126,
        );
        let plan = OutputLatticePlan {
            lattice_exp,
            bit_width,
            active_products,
            recommended_backend: if expected.packed <= expected.dense {
                ExactGemmBackend::SparseBoundedLimbs
            } else {
                ExactGemmBackend::DenseBoundedLimbs
            },
            scaling: OutputLatticeScaling::Tile,
            bound_limbs: bound,
            bound_saturated: !fits,
        };
        Self { plan, spans }
    }

    /// `A B` modulo enough numbers to round each output correctly, and how many with eight bits
    /// that takes. `None` if there are not enough of them, and then `out` stays as it is.
    fn product(
        &self,
        (a, b): (&[f64], &[f64]),
        [k, n]: [usize; 2],
        low_byte: bool,
        out: &mut [f64],
    ) -> Option<usize> {
        let moduli = select_output_lattice_moduli(&self.plan, low_byte)?;
        if moduli.is_empty() || out.is_empty() {
            out.fill(0.0);
        } else {
            let suitable = Moduli::covering(&self.plan.bound_limbs, &moduli);
            let exponent = self.plan.lattice_exp;
            residues::product((a, b), [k, n], &suitable, &self.spans, exponent, out);
        }
        Some(moduli.len())
    }

    /// The residues of all outputs for the lattice of `plan`, in the order of
    /// [`OutputLatticePacked::packed`]. Fails if a product is not on that lattice, or if the sums
    /// can be too large for every plan.
    fn residues(
        &self,
        (a, b): (&[f64], &[f64]),
        [m, k, n]: [usize; 3],
        plan: &OutputLatticePlan,
        moduli: &[u16],
    ) -> Result<Vec<u8>, DenseResidualError> {
        if self.plan.active_products == 0 {
            return Ok(vec![0; moduli.len() * m * n]);
        }
        let exponent = plan.lattice_exp;
        // One product at least comes close to the bound of the tile, and the plan has to cover it.
        // So no plan can belong to a tile whose bound has too many bits for its limbs.
        if moduli.is_empty()
            || self.plan.bound_saturated
            || !(FULL_BASE..=self.plan.lattice_exp).contains(&exponent)
        {
            return Err(DenseResidualError::Shape);
        }
        let moduli = Moduli::new(moduli);
        Ok(residues::residues(
            (a, b),
            [k, n],
            &moduli,
            &self.spans,
            exponent,
        ))
    }
}

/// The nonzero entries of a set with these exponent fields.
fn span<'a>(fields: Fields, entries: impl Iterator<Item = &'a f64>) -> Span {
    let bottom = if fields.has_exact_bottom() {
        fields.bottom - 1023
    } else {
        let terms = entries.filter_map(|&x| split_abs(x));
        terms.map(|term| term.exp).min().unwrap_or(0)
    };
    Span {
        bottom,
        top: fields.top.max(1) - 1075,
    }
}

fn plan_balanced_lattice(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
) -> Result<OutputLatticePlan, DenseResidualError> {
    let tile = Tile::of((a, b), [m, k, n])?.0.plan;
    // The limb engines use the tile lattice in both cases, so their choice stays.
    let finish = |lattice_exp: i32, bound: Option<[u64; 8]>| OutputLatticePlan {
        lattice_exp,
        bit_width: bound_width(&bound.unwrap_or_default(), bound.is_none()),
        scaling: OutputLatticeScaling::RowColBalanced,
        bound_limbs: bound.unwrap_or_default(),
        bound_saturated: bound.is_none(),
        ..tile
    };
    if tile.active_products == 0 || tile.bound_saturated {
        return Ok(OutputLatticePlan {
            scaling: OutputLatticeScaling::RowColBalanced,
            ..tile
        });
    }
    let e = tile.lattice_exp;
    let mut d = vec![0i32; k];
    let mut active = vec![false; k];
    for t in 0..k {
        let mut la = i32::MAX;
        let mut lb = i32::MAX;
        let mut mx: Option<AbsTerm> = None;
        let mut my: Option<AbsTerm> = None;
        for i in 0..m {
            if let Some(term) = split_abs(a[i * k + t]) {
                la = la.min(term.exp);
                mx = Some(match mx {
                    Some(cur) if mag_greater(&cur, &term) => cur,
                    _ => term,
                });
            }
        }
        for j in 0..n {
            if let Some(term) = split_abs(b[t * n + j]) {
                lb = lb.min(term.exp);
                my = Some(match my {
                    Some(cur) if mag_greater(&cur, &term) => cur,
                    _ => term,
                });
            }
        }
        if let (Some(mx), Some(my)) = (mx, my) {
            active[t] = true;
            let target = (hi_term(&my) - hi_term(&mx)).div_euclid(2);
            let lo = e.div_euclid(2) - la;
            let hi = lb - (e - e.div_euclid(2));
            d[t] = if lo > hi { 0 } else { target.clamp(lo, hi) };
        }
    }
    let norm = |entries: &[(u64, i32)]| -> Option<u128> {
        if entries.is_empty() {
            return Some(0);
        }
        let el = entries.iter().map(|(_, e)| *e).min()?;
        let mut sum = [0u64; 8];
        for &(mant, exp) in entries {
            let shift = 2 * (exp - el);
            if shift < 0 {
                return None;
            }
            let sq = u128::from(mant) * u128::from(mant);
            if !limbs8_add_u128_shl(&mut sum, sq, shift as u32) {
                return None;
            }
        }
        let wide = sum[4] | sum[5] | sum[6] | sum[7] != 0;
        if wide {
            return None;
        }
        let n256 = U256 {
            lo: u128::from(sum[0]) | (u128::from(sum[1]) << 64),
            hi: u128::from(sum[2]) | (u128::from(sum[3]) << 64),
        };
        isqrt_ceil_u256(n256)
    };
    let mut an = vec![0u128; m];
    let mut el = vec![0i32; m];
    let mut bn = vec![0u128; n];
    let mut er = vec![0i32; n];
    for i in 0..m {
        let mut entries = Vec::new();
        for t in 0..k {
            if active[t]
                && let Some(term) = split_abs(a[i * k + t])
            {
                entries.push((term.mant, term.exp + d[t]));
            }
        }
        an[i] = match norm(&entries) {
            Some(v) => v,
            None => return Ok(finish(e, None)),
        };
        el[i] = entries.iter().map(|(_, e)| *e).min().unwrap_or(0);
    }
    for j in 0..n {
        let mut entries = Vec::new();
        for t in 0..k {
            if active[t]
                && let Some(term) = split_abs(b[t * n + j])
            {
                entries.push((term.mant, term.exp - d[t]));
            }
        }
        bn[j] = match norm(&entries) {
            Some(v) => v,
            None => return Ok(finish(e, None)),
        };
        er[j] = entries.iter().map(|(_, e)| *e).min().unwrap_or(0);
    }
    let mut lattice_exp = i32::MAX;
    for i in 0..m {
        if an[i] == 0 {
            continue;
        }
        for j in 0..n {
            if bn[j] != 0 {
                lattice_exp = lattice_exp.min(el[i] + er[j]);
            }
        }
    }
    if lattice_exp == i32::MAX {
        lattice_exp = 0;
    }
    let mut bound = [0u64; 8];
    let mut saturated = false;
    'cap: for i in 0..m {
        if an[i] == 0 {
            continue;
        }
        for j in 0..n {
            if bn[j] == 0 {
                continue;
            }
            let shift = i64::from(el[i]) + i64::from(er[j]) - i64::from(lattice_exp);
            if shift < 0 || shift > i64::from(u32::MAX) {
                saturated = true;
                break 'cap;
            }
            let mut term = [0u64; 8];
            if !limbs8_add_u256_shl(&mut term, mul_u128(an[i], bn[j]), shift as u32) {
                saturated = true;
                break 'cap;
            }
            if limbs8_cmp(&term, &bound) == core::cmp::Ordering::Greater {
                bound = term;
            }
        }
    }
    Ok(finish(lattice_exp, (!saturated).then_some(bound)))
}

/// Order- and partition-invariant split-K partial residue state for the
/// dyadic-to-odd-ring output-lattice exact binary64 GEMM.
///
/// Each rank computes residues for its inner-dimension slice `t in [t0, t1)`
/// modulo the shared channel list (odd moduli and perhaps `256`).
/// Merging sums residues modulo each channel in any tree/order and rounds
/// **once** after CRT reconstruction.
#[derive(Clone, Debug)]
pub struct OutputLatticeSplitKPartial {
    pub m: usize,
    pub n: usize,
    /// Shared contraction-aligned output lattice exponent `E = min_t (L_A(t) + L_B(t))`.
    pub lattice_exp: i32,
    /// Proved signed bit width `ceil(log2(2*B + 1))`.
    pub bit_width: u32,
    /// Pairwise-coprime moduli selected for this tile (odd moduli `< 256`, optionally ending in `256`).
    pub moduli: Vec<u16>,
    /// Per-channel packed residues (`moduli.len() x (m * n)`), each entry in `0..p`.
    pub residues: Vec<Vec<u8>>,
}

type Limbs8 = [u64; 8];

fn limbs8_cmp(a: &Limbs8, b: &Limbs8) -> core::cmp::Ordering {
    for i in (0..8).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    core::cmp::Ordering::Equal
}

fn limbs8_shl1(a: &Limbs8) -> Option<Limbs8> {
    let mut out = [0u64; 8];
    let mut carry = 0u64;
    for i in 0..8 {
        out[i] = (a[i] << 1) | carry;
        carry = a[i] >> 63;
    }
    if carry == 0 { Some(out) } else { None }
}

fn limbs8_add_u128_shl(acc: &mut Limbs8, val: u128, shift: u32) -> bool {
    if val == 0 {
        return true;
    }
    let start = (shift / 64) as usize;
    let r = shift % 64;
    let v0 = val as u64;
    let v1 = (val >> 64) as u64;
    let mut parts = [0u64; 3];
    if r == 0 {
        parts[0] = v0;
        parts[1] = v1;
    } else {
        parts[0] = v0 << r;
        parts[1] = (v1 << r) | (v0 >> (64 - r));
        parts[2] = v1 >> (64 - r);
    }
    let mut carry = 0u128;
    for (i, part) in parts.into_iter().chain([0; 5]).enumerate() {
        let add = carry + u128::from(part);
        if add == 0 {
            continue;
        }
        let idx = start + i;
        if idx >= 8 {
            return false;
        }
        let sum = u128::from(acc[idx]) + add;
        acc[idx] = sum as u64;
        carry = sum >> 64;
    }
    carry == 0
}

fn limbs8_add_u256_shl(acc: &mut Limbs8, val: U256, shift: u32) -> bool {
    if val.lo == 0 && val.hi == 0 {
        return true;
    }
    if !limbs8_add_u128_shl(acc, val.lo, shift) {
        return false;
    }
    if val.hi == 0 {
        return true;
    }
    let shift_hi = u64::from(shift) + 128;
    if shift_hi > u64::from(u32::MAX) {
        return false;
    }
    limbs8_add_u128_shl(acc, val.hi, shift_hi as u32)
}

const fn limbs8_mul_u64_checked(a: &Limbs8, d: u64) -> Option<Limbs8> {
    let mut out = [0u64; 8];
    let mut carry = 0u128;
    let mut i = 0;
    while i < 8 {
        let v = a[i] as u128 * d as u128 + carry;
        out[i] = v as u64;
        carry = v >> 64;
        i += 1;
    }
    if carry == 0 { Some(out) } else { None }
}

#[inline]
fn limbs8_bit_len(a: &Limbs8) -> u32 {
    for i in (0..8).rev() {
        if a[i] != 0 {
            return (i as u32) * 64 + (64 - a[i].leading_zeros());
        }
    }
    0
}

#[inline]
fn limbs8_mul_u64(a: &Limbs8, d: u64) -> Limbs8 {
    let mut out = [0u64; 8];
    let mut carry = 0u128;
    let du = u128::from(d);
    for i in 0..8 {
        let v = u128::from(a[i]) * du + carry;
        out[i] = v as u64;
        carry = v >> 64;
    }
    out
}

/// The quotient and the rest.
fn limbs8_div_u32(a: &Limbs8, d: u32) -> (Limbs8, u32) {
    let (d, mut quotient, mut rest) = (u64::from(d), [0; 8], 0);
    for (quotient, limb) in quotient.iter_mut().zip(a).rev() {
        for shift in [32, 0] {
            let part = rest << 32 | (limb >> shift) & u64::from(u32::MAX);
            *quotient |= (part / d) << shift;
            rest = part % d;
        }
    }
    (quotient, rest as u32)
}

#[inline]
fn limbs8_add_mul_u64(acc: &mut Limbs8, x: &Limbs8, d: u64, nlimbs: usize) {
    let mut carry = 0u128;
    let du = u128::from(d);
    for i in 0..nlimbs {
        let v = u128::from(x[i]) * du + u128::from(acc[i]) + carry;
        acc[i] = v as u64;
        carry = v >> 64;
    }
}

#[inline]
fn limbs8_sub_in_place(a: &mut Limbs8, b: &Limbs8, nlimbs: usize) {
    let mut borrow = 0u128;
    for i in 0..nlimbs {
        let rhs = u128::from(b[i]) + borrow;
        let lhs = u128::from(a[i]);
        if lhs < rhs {
            a[i] = ((lhs + (1u128 << 64)) - rhs) as u64;
            borrow = 1;
        } else {
            a[i] = (lhs - rhs) as u64;
            borrow = 0;
        }
    }
}

#[inline]
fn pow_mod_u32(mut base: u32, mut exp: u32, p: u32) -> u32 {
    let mut acc = 1u32;
    base %= p;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = (acc * base) % p;
        }
        base = (base * base) % p;
        exp >>= 1;
    }
    acc
}

#[inline]
fn pow2_signed_mod(exp: i32, p: u32) -> u32 {
    if exp >= 0 {
        pow_mod_u32(2, exp as u32, p)
    } else {
        pow_mod_u32(p.div_ceil(2), exp.unsigned_abs(), p)
    }
}

#[inline]
fn mod_inv_u32(a: u32, p: u32) -> u32 {
    let (mut t, mut nt): (i64, i64) = (0, 1);
    let (mut r, mut nr): (i64, i64) = (i64::from(p), i64::from(a % p));
    while nr != 0 {
        let q = r / nr;
        (t, nt) = (nt, t - q * nt);
        (r, nr) = (nr, r - q * nr);
    }
    t.rem_euclid(i64::from(p)) as u32
}

/// The moduli for a plan, with 256 among them or not. `None` if there are not enough of them.
fn select_output_lattice_moduli(plan: &OutputLatticePlan, low_byte: bool) -> Option<Vec<u16>> {
    if plan.bound_saturated {
        return None;
    }
    if plan.active_products == 0 {
        return Some(Vec::new());
    }
    let count = odd_lattice_channel_count(&plan.bound_limbs, low_byte)?;
    let mut moduli = ODD_LATTICE_MODULI[..count].to_vec();
    moduli.extend(low_byte.then_some(256));
    Some(moduli)
}

/// Finite binary64 `A (m x k) * B (k x n)` by the residues of its outputs, which are integers in
/// units of `2^E`. With `use_sparse_low_byte`, 256 is one of the moduli. The last result is the
/// number of moduli of eight bits that the outputs need. A CPU whose vectors suit larger moduli
/// takes fewer of those instead.
///
/// Falls back to the limb engines, with no moduli, if twice an output can have more than 308 bits
/// in this unit, or more than 316 bits with the modulus 256.
pub fn output_lattice_crt_gemm(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    use_sparse_low_byte: bool,
) -> Result<(Vec<f64>, OutputLatticePlan, usize), DenseResidualError> {
    let mut out = vec![0.0; product_shape(a, b, [m, k, n])?];
    let (plan, channels) =
        in_default(|| crt_product_into(a, b, [m, k, n], use_sparse_low_byte, &mut out))?;
    Ok((out, plan, channels))
}

/// Number of outputs, if the operands have the lengths that the sizes ask for.
fn product_shape(a: &[f64], b: &[f64], [m, k, n]: [usize; 3]) -> Result<usize, DenseResidualError> {
    if m.checked_mul(k) != Some(a.len()) || k.checked_mul(n) != Some(b.len()) {
        return Err(DenseResidualError::Shape);
    }
    m.checked_mul(n).ok_or(DenseResidualError::Shape)
}

/// [`output_lattice_crt_gemm`] for operands and outputs of the right lengths.
fn crt_product_into(
    a: &[f64],
    b: &[f64],
    sizes: [usize; 3],
    low_byte: bool,
    out: &mut [f64],
) -> Result<(OutputLatticePlan, usize), DenseResidualError> {
    let [m, k, n] = sizes;
    let (tile, statistics) = Tile::of((a, b), sizes)?;
    let done = tile.product((a, b), [k, n], low_byte, out);
    if done.is_none() {
        let engine = ExactResidualEngine::Auto;
        match statistics {
            Some(statistics) if k > 1 => run_product((a, b), sizes, &statistics, engine, out),
            _ => exact_product_into(a, b, m, k, n, out, engine)?,
        }
    }
    Ok((tile.plan, done.unwrap_or(0)))
}

/// Build a rank-local split-K partial residue state under a globally planned
/// [`OutputLatticePlan`] (shared `lattice_exp` and `bit_width`), enabling
/// rank- and tree-invariant MPI/distributed reduction before single rounding.
///
/// The plan must be that of the whole product. A tile with a product that is not a multiple of
/// `2^E` returns [`DenseResidualError::Shape`], and so does one whose sums can be too large for
/// every plan.
pub fn output_lattice_split_k_partial(
    a_tile: &[f64],
    b_tile: &[f64],
    m: usize,
    k_tile: usize,
    n: usize,
    global_plan: &OutputLatticePlan,
    use_sparse_low_byte: bool,
) -> Result<OutputLatticeSplitKPartial, DenseResidualError> {
    let (operands, sizes) = ((a_tile, b_tile), [m, k_tile, n]);
    let outputs = product_shape(a_tile, b_tile, sizes)?;
    let moduli = select_output_lattice_moduli(global_plan, use_sparse_low_byte);
    let (moduli, packed) = in_default(|| {
        let (tile, _) = Tile::of(operands, sizes)?;
        let moduli = moduli.ok_or(DenseResidualError::Shape)?;
        let packed = tile.residues(operands, sizes, global_plan, &moduli)?;
        Ok((moduli, packed))
    })?;
    let residues = (0..moduli.len()).map(|h| packed[h * outputs..][..outputs].to_vec());
    Ok(OutputLatticeSplitKPartial {
        m,
        n,
        lattice_exp: global_plan.lattice_exp,
        bit_width: global_plan.bit_width,
        residues: residues.collect(),
        moduli,
    })
}

/// Merge split-K partial residue states in any partition/order and round once
/// to nearest-even binary64 after CRT reconstruction.
pub fn merge_output_lattice_partials(
    partials: &[OutputLatticeSplitKPartial],
) -> Result<Vec<f64>, DenseResidualError> {
    let first = partials.first().ok_or(DenseResidualError::Shape)?;
    let (m, n) = (first.m, first.n);
    let outputs = m.checked_mul(n).ok_or(DenseResidualError::Shape)?;
    let fits = |p: &OutputLatticeSplitKPartial| {
        (p.m, p.n, p.lattice_exp) == (m, n, first.lattice_exp)
            && p.moduli == first.moduli
            && p.residues.len() == p.moduli.len()
            && p.residues.iter().all(|residues| residues.len() == outputs)
    };
    if !partials.iter().all(fits) {
        return Err(DenseResidualError::Shape);
    }
    let mut packed = vec![0; first.moduli.len() * outputs];
    for (h, &modulus) in first.moduli.iter().enumerate() {
        let sum = &mut packed[h * outputs..][..outputs];
        for p in partials {
            output_lattice_mod_add_inplace(sum, &p.residues[h], modulus);
        }
    }
    output_lattice_finalize_from_residues(&first.moduli, &packed, m, n, first.lattice_exp)
}

fn garner_centered(moduli: &[u16], residues: &[u32], nlimbs: usize) -> Limbs8 {
    let mut x = [0u64; 8];
    if moduli.is_empty() {
        return x;
    }
    let nl = nlimbs.clamp(1, 8);
    x[0] = u64::from(residues[0] % u32::from(moduli[0]));
    let mut prod = [0u64; 8];
    prod[0] = u64::from(moduli[0]);
    for i in 1..moduli.len() {
        let p = u32::from(moduli[i]);
        let inv = mod_inv_u32(limbs8_div_u32(&prod, p).1, p);
        let diff = (residues[i] % p + p - limbs8_div_u32(&x, p).1) % p;
        limbs8_add_mul_u64(&mut x, &prod, u64::from(diff * inv % p), nl);
        prod = limbs8_mul_u64(&prod, u64::from(p));
    }
    let (half, _) = limbs8_div_u32(&prod, 2);
    if limbs8_cmp(&x, &half) == core::cmp::Ordering::Greater {
        limbs8_sub_in_place(&mut x, &prod, nl);
    }
    x
}

#[allow(clippy::too_many_arguments)]
fn exact_product_into(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f64],
    engine: ExactResidualEngine,
) -> Result<(), DenseResidualError> {
    crate::exact::gemm_exact_product_engine(a, b, m, k, n, out, engine)
}

/// Exact `A*B` written directly into `out`, with an explicit backend.
#[allow(clippy::too_many_arguments)]
pub fn exact_gemm_dispatch_into(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    backend: ExactGemmSelect,
    out: &mut [f64],
) -> Result<(), DenseResidualError> {
    if out.len() != product_shape(a, b, [m, k, n])? {
        return Err(DenseResidualError::Shape);
    }
    in_default(|| match backend {
        ExactGemmSelect::Auto => auto_product_into(a, b, [m, k, n], out),
        ExactGemmSelect::BoundedLimb => {
            exact_product_into(a, b, m, k, n, out, ExactResidualEngine::DeferredDense)
        }
        ExactGemmSelect::SparsePanel => {
            exact_product_into(a, b, m, k, n, out, ExactResidualEngine::SparseOuter)
        }
        ExactGemmSelect::OutputLatticeCrt => {
            crt_product_into(a, b, [m, k, n], false, out).map(|_| ())
        }
        ExactGemmSelect::OutputLatticeLowByte => {
            crt_product_into(a, b, [m, k, n], true, out).map(|_| ())
        }
    })
}

/// Exact column-major `A*B` written directly into `out_cm`, with an explicit backend.
#[allow(clippy::too_many_arguments)]
pub fn exact_gemm_dispatch_colmajor_into(
    a_cm: &[f64],
    b_cm: &[f64],
    m: usize,
    k: usize,
    n: usize,
    backend: ExactGemmSelect,
    out_cm: &mut [f64],
) -> Result<(), DenseResidualError> {
    exact_gemm_dispatch_into(b_cm, a_cm, n, k, m, backend, out_cm)
}

/// Exact `A*B` with an explicit backend. Every finite input rounds once, to nearest even.
pub fn exact_gemm_dispatch(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    backend: ExactGemmSelect,
) -> Result<Vec<f64>, DenseResidualError> {
    let mut out = vec![0.0; product_shape(a, b, [m, k, n])?];
    exact_gemm_dispatch_into(a, b, m, k, n, backend, &mut out)?;
    Ok(out)
}

/// Exact column-major `A*B` with an explicit backend. Every finite input rounds
/// once, to nearest even.
///
/// Exploits the zero-copy transpose identity `(A * B)^T = B^T * A^T` so
/// column-major inputs (`A: m x k`, `B: k x n`) avoid intermediate copies.
pub fn exact_gemm_dispatch_colmajor(
    a_cm: &[f64],
    b_cm: &[f64],
    m: usize,
    k: usize,
    n: usize,
    backend: ExactGemmSelect,
) -> Result<Vec<f64>, DenseResidualError> {
    exact_gemm_dispatch(b_cm, a_cm, n, k, m, backend)
}

/// Pack per-channel output residues so a later modular add can merge split-K tiles.
pub fn output_lattice_pack_residues(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    use_sparse_low_byte: bool,
) -> Result<OutputLatticePacked, DenseResidualError> {
    product_shape(a, b, [m, k, n])?;
    in_default(|| {
        let (tile, _) = Tile::of((a, b), [m, k, n])?;
        let plan = tile.plan;
        let Some(moduli) = select_output_lattice_moduli(&plan, use_sparse_low_byte) else {
            return Ok(OutputLatticePacked {
                plan,
                moduli: Vec::new(),
                packed: Vec::new(),
                covered: false,
            });
        };
        Ok(OutputLatticePacked {
            plan,
            packed: tile.residues((a, b), [m, k, n], &plan, &moduli)?,
            moduli,
            covered: true,
        })
    })
}

/// `acc[i] = (acc[i] + rhs[i]) mod modulus` for packed `uint8` residues.
///
/// Modulus `256` is wrapping byte addition. Any other modulus uses one subtraction,
/// which is exact when both inputs already lie in `0..modulus`.
pub fn output_lattice_mod_add_inplace(acc: &mut [u8], rhs: &[u8], modulus: u16) {
    let n = acc.len().min(rhs.len());
    if modulus == 256 {
        for i in 0..n {
            acc[i] = acc[i].wrapping_add(rhs[i]);
        }
        return;
    }
    for i in 0..n {
        let s = u16::from(acc[i]) + u16::from(rhs[i]);
        acc[i] = if s >= modulus {
            (s - modulus) as u8
        } else {
            s as u8
        };
    }
}

/// Round one output tile from channel-major packed residues.
///
/// The moduli are 256 or odd numbers from 3 to 255, without common factors. Other lists return
/// [`DenseResidualError::Shape`], and so does a unit `2^lattice_exp` that no product of two finite
/// numbers has.
pub fn output_lattice_finalize_from_residues(
    moduli: &[u16],
    packed: &[u8],
    m: usize,
    n: usize,
    lattice_exp: i32,
) -> Result<Vec<f64>, DenseResidualError> {
    let outputs = m.checked_mul(n).ok_or(DenseResidualError::Shape)?;
    if moduli.len().checked_mul(outputs) != Some(packed.len())
        || !(FULL_BASE..=-FULL_BASE).contains(&lattice_exp)
    {
        return Err(DenseResidualError::Shape);
    }
    let moduli = Moduli::checked(moduli).ok_or(DenseResidualError::Shape)?;
    let mut out = vec![0.0; outputs];
    if !packed.is_empty() {
        in_default(|| residues::outputs(&moduli, packed, lattice_exp, &mut out));
    }
    Ok(out)
}

/// Centered integer in `(-P/2, P/2]` from one output's residues, as two's-complement limbs.
///
/// `lattice_exp` scales odd channels by `2^{-E}` before Garner. The number after the limbs says
/// how many of them hold the integer with its sign. The moduli and `lattice_exp` have to be such
/// as [`output_lattice_finalize_from_residues`] takes.
pub fn output_lattice_integer_from_residues(
    moduli: &[u16],
    residues: &[u8],
    lattice_exp: i32,
) -> Result<([u64; 8], usize), DenseResidualError> {
    if residues.len() != moduli.len()
        || !(FULL_BASE..=-FULL_BASE).contains(&lattice_exp)
        || Moduli::checked(moduli).is_none()
    {
        return Err(DenseResidualError::Shape);
    }
    if moduli.is_empty() {
        return Ok(([0; 8], 1));
    }
    let mut prod = [1u64, 0, 0, 0, 0, 0, 0, 0];
    for &p in moduli {
        prod = limbs8_mul_u64_checked(&prod, u64::from(p)).ok_or(DenseResidualError::Shape)?;
    }
    let nlimbs = (limbs8_bit_len(&prod) as usize + 1)
        .div_ceil(64)
        .clamp(1, 8);
    let mut scaled = vec![0u32; moduli.len()];
    for (h, &p) in moduli.iter().enumerate() {
        let pu = u32::from(p);
        let shift = if p == 256 {
            1
        } else {
            pow2_signed_mod(-lattice_exp, pu)
        };
        let v = u32::from(residues[h]) % pu;
        scaled[h] = v * shift % pu;
    }
    Ok((garner_centered(moduli, &scaled, nlimbs), nlimbs))
}

/// Compute exact single-rounding binary64 `A * B`.
///
/// With `std`, the arm is chosen by the process-wide Bayesian dispatcher and
/// the elapsed time is reported back. Without `std`, the arm is
/// [`OutputLatticePlan::recommended_backend`]. Every arm rounds once, to
/// nearest even, so the bits match [`exact_gemm_dispatch`].
///
/// On a CPU with a fused multiply-add, `ExactGemmArm::BoundedLimb` first computes all outputs
/// with twice the working precision. The limbs then add up those that this did not decide.
pub fn output_lattice_exact_gemm(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(Vec<f64>, OutputLatticePlan), DenseResidualError> {
    let mut out = vec![0.0; product_shape(a, b, [m, k, n])?];
    let plan = in_default(|| planned_product_into(a, b, [m, k, n], &mut out))?;
    Ok((out, plan))
}

/// [`output_lattice_exact_gemm`] for operands and outputs of the right lengths.
fn planned_product_into(
    a: &[f64],
    b: &[f64],
    sizes: [usize; 3],
    out: &mut [f64],
) -> Result<OutputLatticePlan, DenseResidualError> {
    let started = Clock::start();
    let (tile, statistics) = Tile::of((a, b), sizes)?;
    let plan = tile.plan;
    if let Some(statistics) = statistics.filter(|statistics| !statistics.is_zero()) {
        let [m, k, n] = sizes;
        if k == 1 {
            exact_product_into(a, b, m, k, n, out, ExactResidualEngine::Auto)?;
        } else {
            fastest_product((a, b), sizes, &statistics, Some(tile), started, out)?;
        }
    }
    Ok(plan)
}

/// The time that a product takes, on a target with a clock.
#[derive(Clone, Copy)]
struct Clock {
    #[cfg(feature = "std")]
    start: Option<std::time::Instant>,
}

impl Clock {
    fn start() -> Self {
        Self {
            // `wasm32-unknown-unknown` has no monotonic clock, and `Instant::now` panics there.
            // Emscripten does have one.
            #[cfg(feature = "std")]
            start: (!cfg!(all(target_arch = "wasm32", target_os = "unknown")))
                .then(std::time::Instant::now),
        }
    }

    #[cfg(feature = "std")]
    fn elapsed_ns(self) -> u128 {
        self.start.map_or(0, |start| start.elapsed().as_nanos())
    }
}

/// Expected nanoseconds for a choice of the dispatcher and for what it learns from that.
const DISPATCH_NS: f64 = 500.0;

/// `A B` for [`ExactGemmSelect::Auto`]. One pass over the operands serves the dispatcher and the
/// engine.
fn auto_product_into(
    a: &[f64],
    b: &[f64],
    sizes: [usize; 3],
    out: &mut [f64],
) -> Result<(), DenseResidualError> {
    let [m, k, n] = sizes;
    if m.checked_mul(k) != Some(a.len())
        || k.checked_mul(n) != Some(b.len())
        || m.checked_mul(n) != Some(out.len())
    {
        return Err(DenseResidualError::Shape);
    }
    if small_product((a, b), sizes, out) {
        return Ok(());
    }
    if !out.is_empty()
        && wants_live_operands(sizes, false)
        && let Some((a, b, k)) = live_operands(a, b, sizes)?
    {
        return auto_product_into(&a, &b, [m, k, n], out);
    }
    if k <= 1 || out.len() <= FEW {
        return certified_or_engine((a, b), sizes, out);
    }
    let sample = Sample::new((a, b), sizes);
    let (products, clear) = (sample.numbers[0], is_clear(sizes, sample));
    let maybe_plain = sample.may_suit_plain_sums(sizes, None);
    let certified = || certified_ns(sizes, sample.numbers, None);
    if clear && !maybe_plain {
        let run = || certified_or_engine((a, b), sizes, out);
        return without_choice(sizes, products, certified, run);
    }
    let started = Clock::start();
    let statistics = Statistics::new((a, b), (k, n))?;
    if statistics.is_zero() {
        out.fill(0.0);
        return Ok(());
    }
    if maybe_plain && statistics.suits_plain_sums(sizes, None) {
        let run = || {
            plain_product((a, b), sizes, out);
            Ok(())
        };
        return without_choice(sizes, products, || plain_ns(sizes), run);
    }
    if clear {
        let run = || certified_or_engine((a, b), sizes, out);
        return without_choice(sizes, products, certified, run);
    }
    fastest_product((a, b), sizes, &statistics, None, started, out)
}

/// `A B` with certificates, or with the engine that the statistics favour where that fails.
fn certified_or_engine(
    (a, b): (&[f64], &[f64]),
    sizes: [usize; 3],
    out: &mut [f64],
) -> Result<(), DenseResidualError> {
    if certified_product(a, b, sizes, out)? {
        return Ok(());
    }
    let [m, k, n] = sizes;
    exact_product_into(a, b, m, k, n, out, ExactResidualEngine::Auto)
}

/// Whether a sample of the entries is enough to choose certificates. They are then expected to take
/// less time than all other arms on the narrowest lattice, or less than a choice between them.
fn is_clear(sizes: [usize; 3], sample: Sample) -> bool {
    if sample.is_dense(sizes) {
        return true;
    }
    let [products, entries] = sample.numbers;
    let certified = certified_ns(sizes, sample.numbers, None);
    let engine = Expected::new(sizes, products, entries, true).least();
    // One vector of moduli is the least that a CRT arm needs.
    let other = engine.min(residues::expected_ns(sizes, 1));
    // Without a nonzero product in the sample, the statistics may find that all are zero.
    products > 0.0 && certified < other.max(scan_ns(sizes) + DISPATCH_NS)
}

/// Computes a product with `run`, and without a choice of the dispatcher. That counts for the arm
/// that begins with certificates. From some of these products the dispatcher learns how long they
/// take, compared to `expected_ns`.
fn without_choice(
    [m, k, n]: [usize; 3],
    products: f64,
    expected_ns: impl FnOnce() -> f64,
    run: impl FnOnce() -> Result<(), DenseResidualError>,
) -> Result<(), DenseResidualError> {
    #[cfg(feature = "std")]
    if global_dispatcher_count(ExactGemmArm::BoundedLimb) {
        let started = Clock::start();
        run()?;
        let elapsed_ns = started.elapsed_ns();
        let phi = context_features(m, k, n, products as usize, 0, 0);
        let phis = arm_features(phi, expected_ns());
        let arm = ExactGemmArm::BoundedLimb;
        global_dispatcher_observe(arm, phis[arm.index()], elapsed_ns);
        return Ok(());
    }
    #[cfg(not(feature = "std"))]
    let _ = (m, k, n, products, expected_ns);
    run()
}

/// `A B` for more than one inner index and at least one nonzero product.
///
/// The dispatcher chooses the arm that is likely to be the fastest one, and learns how long it took
/// since `started`. `tile` is the plan of the product, if there is one already.
#[cfg(feature = "std")]
fn fastest_product(
    (a, b): (&[f64], &[f64]),
    sizes: [usize; 3],
    statistics: &Statistics,
    tile: Option<Tile>,
    started: Clock,
    out: &mut [f64],
) -> Result<(), DenseResidualError> {
    let [m, k, n] = sizes;
    let numbers = statistics.numbers().map(|count| count as f64);
    let bits = statistics.lattice().1 as u32;
    let (channels, low_byte) = channels_for_bits(bits).unwrap_or_default();
    // The time of every arm includes that of the statistics.
    let certified = scan_ns(sizes) + certified_ns(sizes, numbers, None);
    let phi = context_features(m, k, n, numbers[0] as usize, bits, channels);
    let mut phis = arm_features(phi, certified);
    if channels > 0 {
        expect_of_crt(&mut phis, residues::expected_ns(sizes, channels));
    }
    let arm = global_dispatcher_select_for(phis, channels > 0, || low_byte);
    let engine = match arm {
        ExactGemmArm::BoundedLimb => {
            let done = certified_product(a, b, sizes, out)?;
            (!done).then_some(ExactResidualEngine::DeferredDense)
        }
        ExactGemmArm::SparsePanel => Some(ExactResidualEngine::SparseOuter),
        ExactGemmArm::OutputLatticeCrt | ExactGemmArm::OutputLatticeLowByte => {
            let tile = tile.unwrap_or_else(|| Tile::new((a, b), sizes, statistics));
            let done = tile.product((a, b), [k, n], low_byte, out);
            done.is_none().then_some(ExactResidualEngine::Auto)
        }
    };
    if let Some(engine) = engine {
        run_product((a, b), sizes, statistics, engine, out);
    }
    global_dispatcher_observe(arm, phis[arm.index()], started.elapsed_ns());
    Ok(())
}

/// `A B` for more than one inner index and at least one nonzero product, with the engine that the
/// statistics favour.
#[cfg(not(feature = "std"))]
fn fastest_product(
    (a, b): (&[f64], &[f64]),
    sizes: [usize; 3],
    statistics: &Statistics,
    _: Option<Tile>,
    _: Clock,
    out: &mut [f64],
) -> Result<(), DenseResidualError> {
    run_product((a, b), sizes, statistics, ExactResidualEngine::Auto, out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cert::exact_dot_f64;
    use crate::exact::gemm_exact_residual;
    use crate::siam::ldexp_f64;

    fn i128_oracle(a: &[i64], b: &[i64], m: usize, k: usize, n: usize) -> Vec<i128> {
        let mut out = vec![0i128; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0i128;
                for t in 0..k {
                    s += i128::from(a[i * k + t]) * i128::from(b[t * n + j]);
                }
                out[i * n + j] = s;
            }
        }
        out
    }

    #[test]
    fn centered_crt_modes_match_exact_oracle_and_reduce_moduli() {
        let (m, k, n) = (7, 256, 5);
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next_i64 = |lo: i64, hi: i64| -> i64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let span = (hi - lo) as u64;
            lo + (state % span) as i64
        };

        // 1. Biased tile: Mean center saves passes with ZERO extra GEMM!
        let a_biased: Vec<i64> = (0..m * k)
            .map(|_| (1i64 << 42) + next_i64(-1024, 1024))
            .collect();
        let b_biased: Vec<i64> = (0..k * n)
            .map(|_| -(1i64 << 41) + next_i64(-1024, 1024))
            .collect();
        let ref_biased = i128_oracle(&a_biased, &b_biased, m, k, n);

        let r_zero =
            centered_crt_gemm_i64(&a_biased, &b_biased, m, k, n, CenterMode::Zero).unwrap();
        let r_mean =
            centered_crt_gemm_i64(&a_biased, &b_biased, m, k, n, CenterMode::Mean).unwrap();
        let r_fp64 =
            centered_crt_gemm_i64(&a_biased, &b_biased, m, k, n, CenterMode::Fp64).unwrap();
        let r_both =
            centered_crt_gemm_i64(&a_biased, &b_biased, m, k, n, CenterMode::MeanFp64).unwrap();

        assert_eq!(r_zero.value, ref_biased);
        assert_eq!(r_mean.value, ref_biased);
        assert_eq!(r_fp64.value, ref_biased);
        assert_eq!(r_both.value, ref_biased);
        assert!(
            r_mean.moduli_used < r_zero.moduli_used,
            "mean centering should cut moduli on biased tile: mean={} vs zero={}",
            r_mean.moduli_used,
            r_zero.moduli_used
        );
        assert!(r_both.moduli_used <= r_mean.moduli_used);

        // 2. Signed dense tile: FP64 center cuts moduli over Zero center
        let a_signed: Vec<i64> = (0..m * k)
            .map(|_| next_i64(-(1i64 << 45), 1i64 << 45))
            .collect();
        let b_signed: Vec<i64> = (0..k * n)
            .map(|_| next_i64(-(1i64 << 45), 1i64 << 45))
            .collect();
        let ref_signed = i128_oracle(&a_signed, &b_signed, m, k, n);
        let s_zero =
            centered_crt_gemm_i64(&a_signed, &b_signed, m, k, n, CenterMode::Zero).unwrap();
        let s_fp64 =
            centered_crt_gemm_i64(&a_signed, &b_signed, m, k, n, CenterMode::Fp64).unwrap();
        assert_eq!(s_zero.value, ref_signed);
        assert_eq!(s_fp64.value, ref_signed);
        assert!(
            s_fp64.moduli_used < s_zero.moduli_used,
            "FP64 centering should cut moduli on signed tile: fp64={} vs zero={}",
            s_fp64.moduli_used,
            s_zero.moduli_used
        );
    }

    #[test]
    fn split_k_partition_invariance() {
        let (m, k, n) = (5, 96, 4);
        let mut state: u64 = 0xfedc_ba98_7654_3210;
        let mut next = || -> i64 {
            state = state
                .wrapping_mul(2862933555777941757)
                .wrapping_add(3037000493);
            (1i64 << 38) + ((state >> 48) as i64) - 32768
        };
        let a: Vec<i64> = (0..m * k).map(|_| next()).collect();
        let b: Vec<i64> = (0..k * n).map(|_| -next()).collect();
        let ref_val = i128_oracle(&a, &b, m, k, n);

        // Partition k into 3 unequal chunks and merge in both forward and reversed order.
        let splits: &[&[usize]] = &[&[0, 29, 61, 96], &[0, 12, 24, 48, 72, 96]];
        for bounds in splits {
            let mut partials = Vec::new();
            for w in bounds.windows(2) {
                let (lo, hi) = (w[0], w[1]);
                let kt = hi - lo;
                let mut at = Vec::with_capacity(m * kt);
                for i in 0..m {
                    at.extend_from_slice(&a[i * k + lo..i * k + hi]);
                }
                let bt = b[lo * n..hi * n].to_vec();
                partials.push(
                    centered_crt_split_k_partial(&at, &bt, m, kt, n, CenterMode::MeanFp64).unwrap(),
                );
            }
            let fwd = merge_split_k_partials(&partials).unwrap();
            partials.reverse();
            let rev = merge_split_k_partials(&partials).unwrap();
            assert_eq!(fwd.value, ref_val);
            assert_eq!(rev.value, ref_val);
        }
    }

    #[test]
    fn a_tile_plan_follows_from_the_entries() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        };
        let shapes = [(1, 1, 1), (3, 5, 2), (7, 4, 9), (2, 17, 3)];
        // Exponent fields from the first number on. The last range includes the largest numbers.
        let ranges = [(1023, 1), (980, 90), (0, 60), (0, 0x7ff)];
        for ((m, k, n), (field, fields)) in shapes
            .into_iter()
            .flat_map(|shape| ranges.map(|range| (shape, range)))
        {
            for _ in 0..50 {
                let mut entry = || {
                    let sign = next(2) << 63;
                    let fraction = match next(3) {
                        0 => 0,
                        1 => 1 << next(52),
                        _ => next(1 << 52),
                    };
                    let bits = sign | (field + next(fields)) << 52 | fraction;
                    if next(3) == 0 {
                        0.0
                    } else {
                        f64::from_bits(bits)
                    }
                };
                let a: Vec<f64> = (0..m * k).map(|_| entry()).collect();
                let b: Vec<f64> = (0..k * n).map(|_| entry()).collect();
                let plan = plan_output_lattice(&a, &b, m, k, n).unwrap();

                let largest = |terms: &[AbsTerm]| {
                    let larger = |x, y| if mag_greater(&x, &y) { x } else { y };
                    terms.iter().copied().reduce(larger).unwrap()
                };
                let lowest = |terms: &[AbsTerm]| terms.iter().map(|x| x.exp).min().unwrap();
                let pairs: Vec<_> = (0..k)
                    .map(|t| {
                        let column = (0..m).filter_map(|i| split_abs(a[i * k + t]));
                        let row = (0..n).filter_map(|j| split_abs(b[t * n + j]));
                        (column.collect::<Vec<_>>(), row.collect::<Vec<_>>())
                    })
                    .filter(|(column, row)| !column.is_empty() && !row.is_empty())
                    .collect();
                let products: usize = pairs.iter().map(|(x, y)| x.len() * y.len()).sum();
                assert_eq!(plan.active_products, products);
                let unit = pairs.iter().map(|(x, y)| lowest(x) + lowest(y)).min();
                assert_eq!(plan.lattice_exp, unit.unwrap_or(0));
                let mut bound = [0; 8];
                let fits = pairs.iter().all(|(x, y)| {
                    let (x, y) = (largest(x), largest(y));
                    let shift = (x.exp + y.exp - plan.lattice_exp) as u32;
                    let product = u128::from(x.mant) * u128::from(y.mant);
                    limbs8_add_u128_shl(&mut bound, product, shift)
                });
                assert_eq!(plan.bound_saturated, !fits);
                assert_eq!(plan.bound_limbs, if fits { bound } else { [0; 8] });
                for low_byte in [false, true] {
                    let limit = if low_byte { 316 } else { 308 };
                    let covered = fits && plan.bit_width <= limit;
                    let moduli = select_output_lattice_moduli(&plan, low_byte);
                    assert_eq!(moduli.is_some(), covered);
                    // The fewest moduli with a product above twice the bound.
                    let Some(moduli) = moduli.filter(|moduli| !moduli.is_empty()) else {
                        continue;
                    };
                    let one = [1, 0, 0, 0, 0, 0, 0, 0];
                    let covers = |moduli: &[u16]| {
                        let product = moduli
                            .iter()
                            .fold(one, |product, &p| limbs8_mul_u64(&product, u64::from(p)));
                        limbs8_cmp(&product, &limbs8_shl1(&bound).unwrap()).is_gt()
                    };
                    assert!(covers(&moduli));
                    let (odd, even) = moduli.split_at(moduli.len() - usize::from(low_byte));
                    if let Some((_, fewer)) = odd.split_last() {
                        assert!(!covers(&[fewer, even].concat()));
                    }
                }
            }
        }
        for bad in [f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let plan = |a: &[f64], b: &[f64]| plan_output_lattice(a, b, 2, 2, 1);
            let refused = Err(DenseResidualError::NonFinite);
            assert_eq!(plan(&[1.0, 0.0, bad, 2.0], &[0.0, 1.0]), refused);
            assert_eq!(plan(&[1.0, 0.0, 3.0, 0.0], &[1.0, bad]), refused);
        }
    }

    #[test]
    fn output_lattice_exact_gemm_matches_exact_dot_and_invariance() {
        let (m, k, n) = (6, 12, 5);
        let mut a = vec![0.0; m * k];
        let mut b = vec![0.0; k * n];
        for i in 0..m {
            for t in 0..k {
                if (i + t) % 3 == 0 {
                    a[i * k + t] = ((i as f64) - 2.5) * 2.0f64.powi((t as i32) * 3 - 20);
                }
            }
        }
        for t in 0..k {
            for j in 0..n {
                if (t + j) % 2 == 0 {
                    b[t * n + j] = ((j as f64) + 1.25) * 2.0f64.powi(10 - (t as i32) * 2);
                }
            }
        }
        let (out, plan) = output_lattice_exact_gemm(&a, &b, m, k, n).unwrap();
        for i in 0..m {
            for j in 0..n {
                let row = &a[i * k..(i + 1) * k];
                let col: Vec<f64> = (0..k).map(|t| b[t * n + j]).collect();
                assert_eq!(out[i * n + j].to_bits(), exact_dot_f64(row, &col).to_bits());
            }
        }

        // Exact reciprocal power-of-two column/row scaling leaves lattice_exp, bit_width, and outputs invariant!
        let mut a2 = a.clone();
        let mut b2 = b.clone();
        for t in 0..k {
            let d = if t % 2 == 0 { 17 } else { -13 };
            let sa = 2.0f64.powi(d);
            let sb = 2.0f64.powi(-d);
            for i in 0..m {
                a2[i * k + t] *= sa;
            }
            for j in 0..n {
                b2[t * n + j] *= sb;
            }
        }
        let (out2, plan2) = output_lattice_exact_gemm(&a2, &b2, m, k, n).unwrap();
        assert_eq!(plan.lattice_exp, plan2.lattice_exp);
        assert_eq!(plan.bit_width, plan2.bit_width);
        for (x, y) in out.iter().zip(out2.iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn odd_lattice_moduli_are_pairwise_coprime_and_odd() {
        fn gcd(mut a: u32, mut b: u32) -> u32 {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        }
        for (i, &p) in ODD_LATTICE_MODULI.iter().enumerate() {
            assert_eq!(p % 2, 1, "modulus {p} must be odd");
            assert_eq!(gcd(u32::from(p), 256), 1);
            for &q in &ODD_LATTICE_MODULI[i + 1..] {
                assert_eq!(gcd(u32::from(p), u32::from(q)), 1, "gcd({p}, {q}) != 1");
            }
        }
    }

    #[test]
    fn output_lattice_crt_and_sparse_low_byte_match_exact_oracle() {
        let (m, k, n) = (8, 24, 6);
        let mut state: u64 = 0x243f_6a88_85a3_08d3;
        let mut next_f64 = |exp_lo: i32, exp_hi: i32| -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let sign = if (state >> 63) != 0 { -1.0 } else { 1.0 };
            let frac = 1.0 + (((state >> 11) & ((1u64 << 52) - 1)) as f64) / ((1u64 << 52) as f64);
            let span = (exp_hi - exp_lo + 1) as u64;
            let exp = exp_lo + ((state >> 3) % span) as i32;
            sign * ldexp_f64(frac, exp)
        };
        let mut a = vec![0.0; m * k];
        let mut b = vec![0.0; k * n];
        for i in 0..m {
            for t in 0..k {
                // Deliberately create low-exponent column t == 3 so sparse mod-256 activates selectively.
                a[i * k + t] = if t == 3 {
                    next_f64(-18, -12)
                } else {
                    next_f64(-4, 6)
                };
            }
        }
        for t in 0..k {
            for j in 0..n {
                b[t * n + j] = if t == 3 {
                    next_f64(-14, -8)
                } else {
                    next_f64(-4, 6)
                };
            }
        }

        let (out_odd, plan_odd, p_odd) = output_lattice_crt_gemm(&a, &b, m, k, n, false).unwrap();
        let (out_low, plan_low, p_low) = output_lattice_crt_gemm(&a, &b, m, k, n, true).unwrap();
        assert!(p_odd > 0 && p_low > 0);
        assert_eq!(plan_odd.lattice_exp, plan_low.lattice_exp);

        for i in 0..m {
            for j in 0..n {
                let row = &a[i * k..(i + 1) * k];
                let col: Vec<f64> = (0..k).map(|t| b[t * n + j]).collect();
                let want = exact_dot_f64(row, &col).to_bits();
                assert_eq!(out_odd[i * n + j].to_bits(), want);
                assert_eq!(out_low[i * n + j].to_bits(), want);
            }
        }

        // Split-K invariance across 1, 2, 3, and 4 ranks in forward and reversed merge order.
        for ranks in 1..=4usize {
            let mut partials = Vec::new();
            for r in 0..ranks {
                let lo = r * k / ranks;
                let hi = (r + 1) * k / ranks;
                let kt = hi - lo;
                let mut at = Vec::with_capacity(m * kt);
                for i in 0..m {
                    at.extend_from_slice(&a[i * k + lo..i * k + hi]);
                }
                let bt = b[lo * n..hi * n].to_vec();
                partials.push(
                    output_lattice_split_k_partial(&at, &bt, m, kt, n, &plan_low, true).unwrap(),
                );
            }
            let fwd = merge_output_lattice_partials(&partials).unwrap();
            partials.reverse();
            let rev = merge_output_lattice_partials(&partials).unwrap();
            for idx in 0..m * n {
                assert_eq!(fwd[idx].to_bits(), out_odd[idx].to_bits());
                assert_eq!(rev[idx].to_bits(), out_odd[idx].to_bits());
            }
        }

        // Wide-exponent range escape (> 308 bits) falls back cleanly to exact residual.
        let wide_a = [ldexp_f64(1.0, 500), ldexp_f64(1.0, -500)];
        let wide_b = [ldexp_f64(1.0, 500), ldexp_f64(1.0, -500)];
        let (wide_out, wide_plan, wide_p) =
            output_lattice_crt_gemm(&wide_a, &wide_b, 1, 2, 1, false).unwrap();
        assert_eq!(wide_p, 0);
        assert!(wide_plan.bit_width > 308);
        assert_eq!(
            wide_out[0].to_bits(),
            exact_dot_f64(&wide_a, &wide_b).to_bits()
        );
    }

    #[test]
    fn mean_center_survives_full_range_i64_without_wrapping() {
        let a = [i64::MIN, i64::MAX, i64::MAX];
        let b = [1i64, 1, 1];
        let want = i128::from(i64::MIN) + i128::from(i64::MAX) + i128::from(i64::MAX);
        let got = centered_crt_gemm_i64(&a, &b, 1, 3, 1, CenterMode::Mean).unwrap();
        assert_eq!(got.value, vec![want]);
        let fp = centered_crt_gemm_i64(&a, &b, 1, 3, 1, CenterMode::Fp32).unwrap();
        assert_eq!(fp.value, vec![want]);
    }

    #[test]
    fn i64_radius_matches_the_widened_radius() {
        let wide = [i64::MIN, i64::MAX, 0, -3, 5, 9, -11, 13];
        let small: Vec<i64> = (0..64).map(|i| i * 3 - 20).collect();
        for (x, m, k, n) in [(&wide[..], 1, 8, 1), (&wide, 2, 4, 2), (&small, 4, 16, 4)] {
            let i128s: Vec<i128> = x.iter().map(|&v| v.into()).collect();
            let expect = l2_product_radius_i128(&i128s, &i128s, m, k, n);
            assert_eq!(l2_product_radius_i64(x, x, k, n), expect);
        }
        let largest = [i64::MIN; 8];
        assert_eq!(l2_product_radius_i64(&largest, &largest, 8, 1), None);
    }

    #[test]
    fn threaded_residue_matches_the_i128_oracle() {
        let (m, k, n) = (64usize, 512, 128);
        let a: Vec<i64> = (0..m * k).map(|i| (i * 17 % 200) as i64 - 100).collect();
        let b: Vec<i64> = (0..k * n).map(|i| (i * 13 % 180) as i64 - 40).collect();
        let got = centered_crt_gemm_i64(&a, &b, m, k, n, CenterMode::Zero).unwrap();
        assert_eq!(got.value, i128_oracle(&a, &b, m, k, n));
    }

    #[test]
    fn wide_centered_crt_handles_62bit_products_beyond_16_moduli() {
        let a: [i64; 9] = [
            -3_754_821_643_920_803_825,
            -4_446_015_481_064_611_926,
            -1_909_467_977_852_459_947,
            2_094_736_108_684_145_216,
            -62_913_072_533_750_184,
            3_255_112_408_098_834_393,
            -4_100_000_000_000_000_000,
            4_200_000_000_000_000_000,
            -3_900_000_000_000_000_000,
        ];
        let b: [i64; 9] = [
            4_300_000_000_000_000_000,
            -4_200_000_000_000_000_000,
            3_100_000_000_000_000_000,
            -4_400_000_000_000_000_000,
            4_100_000_000_000_000_000,
            -2_900_000_000_000_000_000,
            4_000_000_000_000_000_000,
            -3_800_000_000_000_000_000,
            3_700_000_000_000_000_000,
        ];
        let mut expected = vec![0i128; 9];
        for i in 0..3 {
            for j in 0..3 {
                let mut sum = 0i128;
                for t in 0..3 {
                    sum += i128::from(a[i * 3 + t]) * i128::from(b[t * 3 + j]);
                }
                expected[i * 3 + j] = sum;
            }
        }
        for mode in CENTER_MODES {
            let got = centered_crt_gemm_i64(&a, &b, 3, 3, 3, mode).unwrap();
            assert_eq!(got.value, expected, "mode={mode:?}");
        }
        let zero = centered_crt_gemm_i64(&a, &b, 3, 3, 3, CenterMode::Zero).unwrap();
        assert!(zero.moduli_used > CENTERED_MODULI.len());
    }

    #[test]
    fn simd_residue_gemm_matches_scalar_on_ragged_shapes() {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 56) as u8
        };
        for (m, k, n) in [
            (1usize, 1, 1),
            (1, 511, 1),
            (1, 512, 1),
            (2, 1, 7),
            (2, 512, 1),
            (1, 2047, 1),
            (1, 2048, 1),
            (1, 17, 47),
            (1, 9000, 19),
            (4, 16, 31),
            (4, 16, 32),
            (8, 8, 12),
            (3, 5, 7),
            (8, 7, 17),
            (15, 64, 31),
            (4, 128, 16),
            (4, 4096, 16),
            (32, 5000, 20),
            (5, 13, 32),
            (6, 4097, 48),
            (3, 33000, 49),
            (170, 130, 199),
            (7, 3, 33),
            (9, 64, 64),
        ] {
            let a: Vec<u8> = (0..m * k).map(|_| next()).collect();
            let b: Vec<u8> = (0..k * n).map(|_| next()).collect();
            for &modulus in &[251u32, 256, 179, 255, 2, 3] {
                let scalar = residue_gemm_mod_u8(&a, &b, m, k, n, modulus, true);
                let auto = residue_gemm_mod_u8(&a, &b, m, k, n, modulus, false);
                assert_eq!(scalar, auto, "m={m} k={k} n={n} p={modulus}");
                #[cfg(all(feature = "std", target_arch = "x86_64"))]
                if std::is_x86_feature_detected!("avx2") {
                    use crate::residue_u8::{Isa, gemm};
                    let avx2 = gemm(Isa::Avx2, &a, &b, m, k, n, modulus);
                    assert_eq!(scalar, avx2, "avx2 m={m} k={k} n={n} p={modulus}");
                }
            }
        }
    }

    fn synth_tile(m: usize, k: usize, n: usize, density: f64) -> (Vec<f64>, Vec<f64>) {
        let mut state = 0x5a17u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state
        };
        let mut a = vec![0.0; m * k];
        let mut b = vec![0.0; k * n];
        if density == 0.0 {
            for i in 0..m {
                for t in 0..=i.min(k - 1) {
                    if (i + t) % 3 == 0 {
                        a[i * k + t] =
                            ((next() % 17) as f64 - 8.0) * ldexp_f64(1.0, ((t % 9) as i32) - 4);
                    }
                }
            }
            for t in 0..k {
                for j in t.min(n - 1)..n {
                    if (t + j) % 2 == 0 {
                        b[t * n + j] =
                            ((next() % 13) as f64 - 6.0) * ldexp_f64(1.0, 3 - ((t % 7) as i32));
                    }
                }
            }
            return (a, b);
        }
        for v in a.iter_mut().chain(b.iter_mut()) {
            let bits = next();
            if density < 1.0 && ((bits >> 17) % 1000) as f64 > density * 1000.0 {
                continue;
            }
            let mag = ((bits % 21) as i32) - 10;
            let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
            *v = sign * ldexp_f64(((bits >> 3) % 100) as f64 / 9.0 + 0.5, mag);
        }
        (a, b)
    }

    #[test]
    fn auto_backend_follows_measured_crossover() {
        let (a, b) = synth_tile(96, 768, 96, 1.0);
        let dense = plan_output_lattice(&a, &b, 96, 768, 96).unwrap();
        assert!(
            dense.bit_width <= 254,
            "dense bit_width {}",
            dense.bit_width
        );
        assert_eq!(
            dense.recommended_backend,
            ExactGemmBackend::DenseBoundedLimbs,
            "dense bit_width {} active {}",
            dense.bit_width,
            dense.active_products
        );

        let (a, b) = synth_tile(96, 768, 96, 0.5);
        let half = plan_output_lattice(&a, &b, 96, 768, 96).unwrap();
        // Independent density 0.5 on A and B leaves about a quarter of the products live, so
        // the packed panel wins.
        assert_eq!(
            half.recommended_backend,
            ExactGemmBackend::SparseBoundedLimbs,
            "half bit_width {} active {}",
            half.bit_width,
            half.active_products
        );

        let (a, b) = synth_tile(96, 96, 96, 0.0);
        let sparse = plan_output_lattice(&a, &b, 96, 96, 96).unwrap();
        assert_eq!(
            sparse.recommended_backend,
            ExactGemmBackend::SparseBoundedLimbs,
            "sparse bit_width {} active {}",
            sparse.bit_width,
            sparse.active_products
        );

        // The width alone does not favour the packed panel (2^130 * 2^130 and 2^140 * 2^140).
        for ((m, k, n), e) in [((8usize, 4, 8), 130), ((32, 256, 32), 140)] {
            let mut a = vec![1.0; m * k];
            let mut b = vec![1.0; k * n];
            a[0] = ldexp_f64(1.0, e);
            b[0] = ldexp_f64(1.0, e);
            let wide = plan_output_lattice(&a, &b, m, k, n).unwrap();
            assert!(
                wide.bit_width > 254 && wide.bit_width <= 308,
                "wide bit_width {}",
                wide.bit_width
            );
            assert_eq!(
                wide.recommended_backend,
                ExactGemmBackend::DenseBoundedLimbs
            );
            let limbs = exact_gemm_dispatch(&a, &b, m, k, n, ExactGemmSelect::BoundedLimb).unwrap();
            let auto = exact_gemm_dispatch(&a, &b, m, k, n, ExactGemmSelect::Auto).unwrap();
            let mut residual = vec![0.0; m * n];
            let minus_a: Vec<f64> = a.iter().map(|x| -x).collect();
            let c = vec![0.0; m * n];
            gemm_exact_residual(&minus_a, &b, &c, m, k, n, &mut residual).unwrap();
            for ((want, auto), residual) in limbs.iter().zip(&auto).zip(&residual) {
                assert_eq!(auto.to_bits(), want.to_bits());
                assert_eq!(residual.to_bits(), want.to_bits());
            }
        }
    }

    #[test]
    fn exact_gemm_selectors_are_bit_identical() {
        let (m, k, n) = (3usize, 5, 4);
        let mut state = 0x00d1u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state
        };
        let mut a = vec![0.0; m * k];
        let mut b = vec![0.0; k * n];
        for (i, v) in a.iter_mut().chain(b.iter_mut()).enumerate() {
            let bits = next();
            if i % 4 == 0 {
                continue;
            }
            let mag = ((bits % 15) as i32) - 7;
            let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
            *v = sign * ldexp_f64(((bits >> 3) % 50) as f64 / 5.0 + 0.25, mag);
        }
        let reference = exact_gemm_dispatch(&a, &b, m, k, n, ExactGemmSelect::BoundedLimb).unwrap();
        for select in [
            ExactGemmSelect::Auto,
            ExactGemmSelect::SparsePanel,
            ExactGemmSelect::OutputLatticeCrt,
            ExactGemmSelect::OutputLatticeLowByte,
        ] {
            let got = exact_gemm_dispatch(&a, &b, m, k, n, select).unwrap();
            for (i, (got, want)) in got.iter().zip(&reference).enumerate() {
                assert_eq!(got.to_bits(), want.to_bits(), "{select:?} entry {i}");
            }
        }
    }

    #[test]
    fn exact_gemm_dispatch_colmajor_is_bit_identical_to_rowmajor() {
        let (m, k, n) = (5usize, 7usize, 4usize);
        let mut a_rm = vec![0.0; m * k];
        let mut b_rm = vec![0.0; k * n];
        for i in 0..m {
            for t in 0..k {
                a_rm[i * k + t] = ((i * 5 + t * 3 + 1) as f64) * ldexp_f64(1.0, -4);
            }
        }
        for t in 0..k {
            for j in 0..n {
                b_rm[t * n + j] = (((t + j) as f64) - 4.5) * ldexp_f64(1.0, -3);
            }
        }
        let mut a_cm = vec![0.0; m * k];
        let mut b_cm = vec![0.0; k * n];
        for i in 0..m {
            for t in 0..k {
                a_cm[t * m + i] = a_rm[i * k + t];
            }
        }
        for t in 0..k {
            for j in 0..n {
                b_cm[j * k + t] = b_rm[t * n + j];
            }
        }
        for select in [
            ExactGemmSelect::Auto,
            ExactGemmSelect::BoundedLimb,
            ExactGemmSelect::OutputLatticeCrt,
            ExactGemmSelect::OutputLatticeLowByte,
            ExactGemmSelect::SparsePanel,
        ] {
            let rm = exact_gemm_dispatch(&a_rm, &b_rm, m, k, n, select).unwrap();
            let cm = exact_gemm_dispatch_colmajor(&a_cm, &b_cm, m, k, n, select).unwrap();
            for i in 0..m {
                for j in 0..n {
                    assert_eq!(
                        cm[j * m + i].to_bits(),
                        rm[i * n + j].to_bits(),
                        "{select:?} colmajor mismatch at ({i},{j})"
                    );
                }
            }
        }
    }
}

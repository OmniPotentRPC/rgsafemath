// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Kahan `Mindless.pdf` & SIAM SISC/SIMAX Numerical Safety Primitives (`no_std`).
//!
//! Implements peer-reviewed, cancellation-free numerical kernels addressing
//! failure modes identified in Kahan's *How Futile are Mindless Assessments of
//! Roundoff in Floating-Point Computation?* and SIAM SISC/SIMAX literature:
//!
//! - **Blue (ACM TOMS 1978, DOI: 10.1145/355769.355771) / Kahan Sec.1**: [`blue_norm2`] -
//!   overflow/underflow-free exact power-of-two scaled Euclidean norm across the
//!   entire IEEE-754 range (including `1e308` and subnormals `1e-320`).
//! - **Kahan Sec.12**: [`angle_rad`], [`acute_angle_rad`] - singularity-free
//!   `2 * atan2(|| ||y|| x - ||x|| y ||, || ||y|| x + ||x|| y ||)` with full
//!   53-bit precision down to `1e-16` rad (where `acos(dot)` loses half its bits).
//! - **Knyazev & Argentati (SIAM SISC 2002, DOI: 10.1137/S1064827500377332)**:
//!   [`subspace_angles_rad`] - sine/cosine hybrid principal angles between
//!   orthonormal subspaces `Q_A`, `Q_B`.
//! - **Machler (2012) & Kahan Sec.6/Sec.8**: [`log1mexp`], [`log_sinh_positive`],
//!   [`asinc_certified`], [`asinc_deriv_certified`] - cancellation-free
//!   `ln(1 - exp(-a))`, `ln(sinh(x))`, and `arccos(x) / sqrt((1-x)(1+x))` + analytic derivative.
//! - **Chan, Golub & LeVeque (The American Statistician 1983, DOI:
//!   10.1080/00031305.1983.10483115) / Higham *ASNA* Sec.1.9**: [`WelfordState`],
//!   [`welford_stats`], [`chan_merge`] - guaranteed non-negative single-pass
//!   and parallel variance decomposition.
//! - **Higham, Pranesh & Zounon (SIAM SISC 2019, DOI: 10.1137/18M1229511)**:
//!   [`ruiz_equilibrate`] - two-sided diagonal equilibration `D_r A D_c`.
//! - **Rump, Ogita & Oishi (SIAM SISC 2008/2009) & Blanchard, Higham & Mary
//!   (SIAM SISC 2020, DOI: 10.1137/19M1257780)**: [`fast_acc_sum`],
//!   [`exact_sum_sign`], [`fab_sum`].
//! - **Kahan (2004) / Higham *ASNA* Sec.1.8**: [`solve_quadratic_real`] -
//!   EFT-compensated discriminant + Citardauq roots.
//! - **Kahan (2000)**: [`kahan_triangle_area`] - needle-like triangle Heron area
//!   with overflow/underflow scaling.
//! - **Graillat, Langlois & Louvet (Japan J. Indust. Appl. Math. 2009, DOI:
//!   10.1007/BF03186531)**: [`comp_horner`] - EFT-compensated Horner polynomial
//!   evaluation (~106-bit effective intermediate precision).
//! - **Baudin & Smith (2012, arXiv:1210.4539)**: [`robust_complex_div`] -
//!   overflow/underflow-safe complex division.
//! - **Anderson (ACM TOMS 2017, Algorithm 978, DOI: 10.1145/3061665)**:
//!   [`safe_givens`] - safe-scaled Givens rotation (`DLARTG`).
//! - **Bjorck & Paige (SIAM SIMAX 1992, DOI: 10.1137/0613015) / Giraud, Gratton &
//!   Langou (2005)**: [`mgs2_reorthogonalize`] - two-pass DGKS reorthogonalized MGS with
//!   `O(u)` orthogonality even for `kappa(A) ~ 1e12`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(all(feature = "std", target_arch = "x86_64"))]
use crate::eft::isa_flags;
use crate::eft::{
    Sum2, compensated, dot2, finish_dot, finish_sum, fma_dispatch, reduce_lanes4, reduce_lanes8,
    reduce_lanes16, two_prod, two_prod_fma, two_sum,
};
#[cfg(all(feature = "std", target_arch = "x86_64"))]
use crate::eft::{reduce_m256_sum2, reduce_m512_sum2};
use crate::elem::{
    LN2_HI, LN2_LO, atan_certified, copysign_f64, exp_fine_dd, exp_inline, expm1_dd, ln_dd,
    ln1p_dd, log1mexp_dd_lanes,
};
use crate::environment::in_default;
use crate::lanes::{Kernel, Lanes, TableLanes, map_slice};
use crate::power::pow_certified;
use crate::repro::ReproAcc;
use crate::shared::for_parts;

const PI: f64 = core::f64::consts::PI;
const FRAC_PI_2: f64 = core::f64::consts::FRAC_PI_2;
const FRAC_PI_4: f64 = core::f64::consts::FRAC_PI_4;
const FRAC_1_SQRT_2: f64 = core::f64::consts::FRAC_1_SQRT_2;

#[cfg(any(test, not(feature = "std")))]
fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let bl = 128 - n.leading_zeros();
    let mut x = 1u128 << bl.div_ceil(2);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            break;
        }
        x = y;
    }
    while x > n / x {
        x -= 1;
    }
    while x < u128::MAX && (x + 1) <= n / (x + 1) {
        x += 1;
    }
    x
}

#[cfg(any(test, not(feature = "std")))]
fn sqrt_f64_software(x: f64) -> f64 {
    // `x.sqrt()` is a std method, so only `feature = "std"` calls it.
    // Without std, a NaN is quieted and keeps its sign and payload.
    // A negative input, including -inf, returns `-f64::NAN`.
    // A runtime negative `f64.sqrt` and `f64x2.sqrt` on emscripten 5.0.3
    // return `fff8000000000000` on both rustc 1.89.0 and rustc 1.101.0.
    // A constant-folded `(-1.0).sqrt()` can materialize `7ff8000000000000`.
    // The no_std arm stays on the negative quiet NaN.
    if x.is_nan() || x < 0.0 {
        #[cfg(feature = "std")]
        {
            return x.sqrt();
        }
        #[cfg(not(feature = "std"))]
        {
            if x.is_nan() {
                return f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000);
            }
            return -f64::NAN;
        }
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let bits = x.to_bits();
    let exp_field = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1 << 52) - 1);
    if exp_field == 0 {
        let top = 63 - frac.leading_zeros() as i32;
        let sh = 52 - top;
        let sig = frac << sh;
        sqrt_significand(sig, -1074 - sh)
    } else {
        let sig = frac | (1 << 52);
        sqrt_significand(sig, exp_field - 1023 - 52)
    }
}

#[cfg(any(test, not(feature = "std")))]
fn sqrt_significand(mut sig: u64, mut e: i32) -> f64 {
    if e & 1 != 0 {
        sig <<= 1;
        e -= 1;
    }
    let ext = (sig as u128) << 64;
    let root = isqrt_u128(ext);
    let rem = ext - root * root;
    let bitlen = (128 - root.leading_zeros()) as i32;
    let shift = bitlen - 54;
    let (sig54, sticky) = if shift > 0 {
        let low = root & ((1u128 << shift) - 1);
        ((root >> shift) as u64, low != 0 || rem != 0)
    } else if shift < 0 {
        ((root as u64) << (-shift as u32), rem != 0)
    } else {
        (root as u64, rem != 0)
    };
    let round_bit = (sig54 & 1) != 0;
    let mut sig53 = sig54 >> 1;
    if round_bit && (sticky || (sig53 & 1) == 1) {
        sig53 += 1;
    }
    let mut unbiased = e / 2 + shift + 21;
    if sig53 >= (1 << 53) {
        sig53 >>= 1;
        unbiased += 1;
    }
    pack_sig(sig53, unbiased)
}

#[cfg(any(test, not(feature = "std")))]
fn pack_sig(sig53: u64, unbiased: i32) -> f64 {
    if unbiased > 1023 {
        return f64::INFINITY;
    }
    if unbiased >= -1022 {
        let frac = sig53 & ((1 << 52) - 1);
        let bits = (((unbiased + 1023) as u64) << 52) | frac;
        return f64::from_bits(bits);
    }
    let rshift = (-1022 - unbiased) as u32;
    if rshift >= 64 {
        return 0.0;
    }
    if rshift == 0 {
        return f64::from_bits(sig53 & ((1 << 52) - 1));
    }
    let mut main = sig53 >> rshift;
    let rem = sig53 & ((1u64 << rshift) - 1);
    let half = 1u64 << (rshift - 1);
    if rem > half || (rem == half && (main & 1) == 1) {
        main += 1;
    }
    if main >= (1 << 52) {
        return f64::from_bits(0x0010_0000_0000_0000);
    }
    f64::from_bits(main)
}

/// `no_std` IEEE-754 `sqrt(x)` for `x >= 0`.
#[inline]
pub(crate) fn sqrt_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        sqrt_f64_software(x)
    }
}

/// Exact power-of-two scaling `x * 2^exp`.
///
/// Exponents outside [-1022, 1023] are reduced by multiplying by `2^1023` or
/// `2^{-969}` (53 extra bits) so the final multiply is the only rounding.
#[inline]
pub fn ldexp_f64(x: f64, mut exp: i32) -> f64 {
    if exp == 0 || x == 0.0 || !x.is_finite() {
        return x;
    }
    let mut y = x;
    if exp > 1023 {
        y *= f64::from_bits(0x7fe0_0000_0000_0000);
        exp -= 1023;
        if exp > 1023 {
            y *= f64::from_bits(0x7fe0_0000_0000_0000);
            exp -= 1023;
            if exp > 1023 {
                exp = 1023;
            }
        }
    } else if exp < -1022 {
        let down = f64::from_bits(0x0360_0000_0000_0000);
        y *= down;
        exp += 1022 - 53;
        if exp < -1022 {
            y *= down;
            exp += 1022 - 53;
            if exp < -1022 {
                exp = -1022;
            }
        }
    }
    let scale = f64::from_bits(((exp + 1023) as u64) << 52);
    y * scale
}

/// Unbiased binary exponent `e` of finite nonzero `x` such that `|x| in [0.5, 1) * 2^e`.
#[inline]
pub(crate) fn frexp_exp(x: f64) -> i32 {
    let bits = x.abs().to_bits();
    let exp_raw = ((bits >> 52) & 0x7ff) as i32;
    if exp_raw == 0 {
        // Subnormal: normalize by 2^54 first
        let norm = x.abs() * f64::from_bits(0x4350_0000_0000_0000);
        let e2 = ((norm.to_bits() >> 52) & 0x7ff) as i32;
        (e2 - 1022) - 54
    } else {
        exp_raw - 1022
    }
}

/// Body of [`atan2_certified`]. `FUSED` says that a fused operation is an instruction. Elsewhere
/// it is a function call, and the expansion has more of them than the path that divides twice.
#[inline(always)]
fn atan2_inline<const FUSED: bool>(y: f64, x: f64) -> f64 {
    if FUSED {
        // The expansion refuses axes and operands that are not finite.
        if let Some(angle) = crate::elem::atan2_expanded(y, x) {
            return angle;
        }
    } else if x != 0.0 && x.is_finite() && y.is_finite() {
        return crate::elem::atan2_careful(y, x);
    }
    atan2_general(y, x)
}

#[cold]
#[inline(never)]
fn atan2_general(y: f64, x: f64) -> f64 {
    if y.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if y.is_infinite() {
        if x.is_infinite() {
            return if x > 0.0 {
                copysign_f64(FRAC_PI_4, y)
            } else {
                copysign_f64(3.0 * FRAC_PI_4, y)
            };
        }
        return copysign_f64(FRAC_PI_2, y);
    }
    if x.is_infinite() {
        return if x > 0.0 {
            copysign_f64(0.0, y)
        } else {
            copysign_f64(PI, y)
        };
    }
    if x != 0.0 {
        crate::elem::atan2_careful(y, x)
    } else if y > 0.0 {
        FRAC_PI_2
    } else if y < 0.0 {
        -FRAC_PI_2
    } else if x.is_sign_negative() {
        copysign_f64(PI, y)
    } else {
        y
    }
}

fma_dispatch! {
    /// Four-quadrant arctangent. The reduction retains the division
    /// residual and adds the split quadrant offset before rounding.
    pub fn atan2_certified(y: f64, x: f64) -> f64 {
        fused => atan2_inline::<true>(y, x),
        other => atan2_inline::<false>(y, x),
    }
}

/// `no_std` `asin(x)` for `|x| <= 1` via `atan(x / sqrt((1-x)*(1+x)))`,
/// avoiding `(1 - x*x)` cancellation near `|x| = 1`.
#[inline]
pub fn asin_certified(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    atan_certified(x / sqrt_f64((1.0 - x) * (1.0 + x)))
}

/// `no_std` `acos(x)` for `|x| <= 1` computed via `2 * atan(sqrt(1-x) / sqrt(1+x))`,
/// preserving precision near `x = +/-1` and avoiding `1 - x*x` cancellation.
#[inline]
pub fn acos_certified(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    2.0 * atan_certified(sqrt_f64(1.0 - x) / sqrt_f64(1.0 + x))
}

// ============================================================================
// 1. Blue (1978) / Kahan Sec.1: Overflow/Underflow-Free L2 Norm
// ============================================================================

/// Safe unscaled-squaring band `[2^-420, 2^480]` for IEEE-754 binary64:
/// - `maxv <= 2^480` guarantees `n * maxv^2 <= 2^60 * 2^960 = 2^1020 < f64::MAX`,
///   so squaring and accumulation cannot overflow.
/// - `maxv >= 2^-420` guarantees `maxv^2 >= 2^-840`, so every term within the
///   106-bit `Sum2` window (`>= 2^-950`) and its FMA error (`>= 2^-1003`) stays
///   strictly above `f64::MIN_POSITIVE = 2^-1022` (zero subnormal rounding loss).
pub(crate) const NORM_SAFE_MIN: f64 = f64::from_bits(((-420 + 1023) as u64) << 52);
pub(crate) const NORM_SAFE_MAX: f64 = f64::from_bits(((480 + 1023) as u64) << 52);
/// Tail entries proved together before the next speculative chunk.
/// The inner loop stays a straight product-and-magnitude pass.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
const NORM_PROOF_CHUNK: usize = 2048;
/// Aligned entries that stay on Knuth's two-sum before that proved tail.
/// A shorter prefix still returns to two-sum when a later chunk fails.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub(crate) const NORM_TWOSUM_PREFIX: usize = 256;

/// Squares of a 1..7 element tail, computed in vector lanes.
///
/// The caller folds `hs[k]` and `rs[k]` with `two_sum` in index order.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn tail_products_sq512(ptr: *const f64, start: usize, n: usize) -> ([f64; 8], [f64; 8]) {
    use core::arch::x86_64::{
        _mm512_fmsub_pd, _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_storeu_pd,
    };
    let rem = n - start;
    let mask = (1u8 << rem) - 1;
    let v = _mm512_maskz_loadu_pd(mask, ptr.add(start));
    let h = _mm512_mul_pd(v, v);
    let r = _mm512_fmsub_pd(v, v, h);
    let mut hs = [0.0_f64; 8];
    let mut rs = [0.0_f64; 8];
    _mm512_storeu_pd(hs.as_mut_ptr(), h);
    _mm512_storeu_pd(rs.as_mut_ptr(), r);
    (hs, rs)
}

/// Squares of a 1..7 element tail on AVX2, two masked groups of four.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn tail_products_sq256(ptr: *const f64, start: usize, n: usize) -> ([f64; 8], [f64; 8]) {
    use core::arch::x86_64::{
        _mm256_fmsub_pd, _mm256_loadu_si256, _mm256_maskload_pd, _mm256_mul_pd, _mm256_storeu_pd,
    };
    let rem = n - start;
    let mut hs = [0.0_f64; 8];
    let mut rs = [0.0_f64; 8];
    let first = rem.min(4);
    if first > 0 {
        let mut bits = [0_i64; 4];
        for slot in &mut bits[..first] {
            *slot = -1;
        }
        let mask = _mm256_loadu_si256(bits.as_ptr().cast());
        let v = _mm256_maskload_pd(ptr.add(start), mask);
        let h = _mm256_mul_pd(v, v);
        let r = _mm256_fmsub_pd(v, v, h);
        _mm256_storeu_pd(hs.as_mut_ptr(), h);
        _mm256_storeu_pd(rs.as_mut_ptr(), r);
    }
    if rem > 4 {
        let second = rem - 4;
        let mut bits = [0_i64; 4];
        for slot in &mut bits[..second] {
            *slot = -1;
        }
        let mask = _mm256_loadu_si256(bits.as_ptr().cast());
        let v = _mm256_maskload_pd(ptr.add(start + 4), mask);
        let h = _mm256_mul_pd(v, v);
        let r = _mm256_fmsub_pd(v, v, h);
        _mm256_storeu_pd(hs.as_mut_ptr().add(4), h);
        _mm256_storeu_pd(rs.as_mut_ptr().add(4), r);
    }
    (hs, rs)
}

/// `2 * mag^2` is finite and does not exceed `min_p`.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn doubled_square_fits(min_p: f64, mag: f64) -> bool {
    let mut bound = mag * mag;
    bound += bound;
    bound.is_finite() && min_p >= bound
}

/// Largest nonnegative magnitude whose doubled square does not exceed `min_p`.
/// A non-finite or non-positive `min_p` yields zero, so any positive magnitude
/// fails the dominance proof.
/// The root is adjusted by a few units in the last place, which is enough
/// because a correctly rounded square root already sits on that threshold.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn dominant_limit(min_p: f64) -> f64 {
    if !(min_p.is_finite() && min_p > 0.0) {
        return 0.0;
    }
    let half = min_p * 0.5;
    if !half.is_finite() {
        return f64::from_bits(0x7fef_ffff_ffff_ffff);
    }
    let mut limit = sqrt_f64(half);
    if !(limit.is_finite() && limit >= 0.0) {
        return 0.0;
    }
    let mut steps = 0;
    while !doubled_square_fits(min_p, limit) && steps < 8 {
        let bits = limit.to_bits();
        if bits == 0 {
            return 0.0;
        }
        limit = f64::from_bits(bits - 1);
        steps += 1;
    }
    if !doubled_square_fits(min_p, limit) {
        return 0.0;
    }
    // Keep the greatest magnitude that still satisfies the proof.
    steps = 0;
    while steps < 4 {
        let bits = limit.to_bits();
        if bits >= 0x7fef_ffff_ffff_ffff {
            break;
        }
        let next = f64::from_bits(bits + 1);
        if !doubled_square_fits(min_p, next) {
            break;
        }
        limit = next;
        steps += 1;
    }
    limit
}

/// Same 16-lane topology as [`blue_norm2_avx512_twosum`].
///
/// The first `prefix` aligned entries use Knuth's two-sum.
/// The default prefix is 256.
/// The tail uses a proved product step when every tail entry is finite
/// and every lane sum already dominates twice the largest tail square.
/// That step matches the two-sum pair, so the certified bits stay.
/// The product step shares its pass with the magnitude maximum.
/// An exact zero stays on that step, because its square and its residual are zero.
/// A dominated nonzero value below `2^-420` stays on that step as well.
/// A chunk that passes the proof keeps its product pair.
/// A chunk that fails stops that product step.
/// The rest of the tail is then added once with Knuth's two-sum.
/// A non-finite accumulator or maximum returns `None`.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn blue_norm2_avx512_dominating<const ON: bool, const TWO: bool>(
    x: &[f64],
    ahead: usize,
    hint: u32,
    twosum_prefix: usize,
) -> Option<(f64, Sum2)> {
    use core::arch::x86_64::{
        __m512d, __m512i, _mm512_add_pd, _mm512_and_si512, _mm512_castpd_si512,
        _mm512_cmpgt_epu64_mask, _mm512_fmsub_pd, _mm512_loadu_pd, _mm512_max_epu64, _mm512_mul_pd,
        _mm512_set1_epi64, _mm512_storeu_pd, _mm512_storeu_si512, _mm512_sub_pd,
    };

    #[inline(always)]
    unsafe fn sq_sum(p: &mut __m512d, c: &mut __m512d, a: __m512d) {
        unsafe {
            let h = _mm512_mul_pd(a, a);
            let r = _mm512_fmsub_pd(a, a, h);
            let t = _mm512_add_pd(*p, h);
            let z = _mm512_sub_pd(t, *p);
            let q = _mm512_add_pd(_mm512_sub_pd(*p, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
            *c = _mm512_add_pd(*c, _mm512_add_pd(q, r));
            *p = t;
        }
    }

    #[inline(always)]
    unsafe fn hmax_u64(v: __m512i) -> u64 {
        let mut a = [0_u64; 8];
        unsafe { _mm512_storeu_si512(a.as_mut_ptr().cast(), v) };
        let mut m = a[0];
        for &w in &a[1..] {
            if w > m {
                m = w;
            }
        }
        m
    }

    let n = x.len();
    debug_assert!(n >= 16);
    let ptr = x.as_ptr();
    let abs_mask = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);
    let a0 = unsafe { _mm512_loadu_pd(ptr) };
    let a1 = unsafe { _mm512_loadu_pd(ptr.add(8)) };
    let mut bits = _mm512_max_epu64(
        _mm512_and_si512(_mm512_castpd_si512(a0), abs_mask),
        _mm512_and_si512(_mm512_castpd_si512(a1), abs_mask),
    );
    // `two_sum(0, h)` is `(h, 0)`, so the product residual is the whole error.
    let mut p0 = _mm512_mul_pd(a0, a0);
    let mut c0 = _mm512_fmsub_pd(a0, a0, p0);
    let mut p1 = _mm512_mul_pd(a1, a1);
    let mut c1 = _mm512_fmsub_pd(a1, a1, p1);

    let aligned = n - (n % 16);
    // The prefix stays on Knuth's two-sum. The tail is proved on its own.
    let prefix = crate::eft::aligned_prefix(aligned, twosum_prefix);
    let mut i = 16usize;
    while i + 16 <= prefix {
        unsafe {
            crate::eft::serial_prefetch::<ON>(ptr, i, ahead, n, hint);
            crate::eft::serial_prefetch::<ON>(ptr, i + 8, ahead, n, hint);
        }
        let a0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
        let a1 = unsafe { _mm512_loadu_pd(ptr.add(i + 8)) };
        bits = _mm512_max_epu64(bits, _mm512_and_si512(_mm512_castpd_si512(a0), abs_mask));
        bits = _mm512_max_epu64(bits, _mm512_and_si512(_mm512_castpd_si512(a1), abs_mask));
        unsafe {
            sq_sum(&mut p0, &mut c0, a0);
            sq_sum(&mut p1, &mut c1, a1);
        }
        i += 16;
    }
    if i + 16 <= aligned {
        let save_p0 = p0;
        let save_p1 = p1;
        let mut lane = [0.0_f64; 16];
        unsafe {
            _mm512_storeu_pd(lane.as_mut_ptr(), save_p0);
            _mm512_storeu_pd(lane.as_mut_ptr().add(8), save_p1);
        }
        let mut min_p = lane[0];
        for &v in &lane[1..] {
            if v < min_p {
                min_p = v;
            }
        }
        // A tail magnitude above `limit` already fails the dominance proof.
        let limit = dominant_limit(min_p);
        let (sp0, sc0, sp1, sc1, mx, stopped) = unsafe {
            let mut mx0 = _mm512_set1_epi64(0);
            let mut mx1 = mx0;
            let mut sp0 = p0;
            let mut sc0 = c0;
            let mut sp1 = p1;
            let mut sc1 = c1;
            let mut j = i;
            let mut stopped = false;
            let limit_bits = _mm512_set1_epi64(limit.to_bits() as i64);
            let mut kept_j = i;
            let mut kp0 = p0;
            let mut kc0 = c0;
            let mut kp1 = p1;
            let mut kc1 = c1;
            while j + 16 <= aligned {
                // One chunk, then the proof. The inner loop has no exit test,
                // so a proved tail keeps the fused product step.
                let end = aligned.min(j + NORM_PROOF_CHUNK);
                // Two 16-element steps per turn load four vectors ahead of the
                // lane sums. Each lane still adds its own squares in order.
                // `TWO` is false for the one-step tail, which falls through
                // to the 16-element loop below.
                while TWO && j + 32 <= end {
                    crate::eft::serial_prefetch::<ON>(ptr, j, ahead, n, hint);
                    crate::eft::serial_prefetch::<ON>(ptr, j + 8, ahead, n, hint);
                    crate::eft::serial_prefetch::<ON>(ptr, j + 16, ahead, n, hint);
                    crate::eft::serial_prefetch::<ON>(ptr, j + 24, ahead, n, hint);
                    let a0 = _mm512_loadu_pd(ptr.add(j));
                    let a1 = _mm512_loadu_pd(ptr.add(j + 8));
                    let a2 = _mm512_loadu_pd(ptr.add(j + 16));
                    let a3 = _mm512_loadu_pd(ptr.add(j + 24));
                    let b0 = _mm512_and_si512(_mm512_castpd_si512(a0), abs_mask);
                    let b1 = _mm512_and_si512(_mm512_castpd_si512(a1), abs_mask);
                    let b2 = _mm512_and_si512(_mm512_castpd_si512(a2), abs_mask);
                    let b3 = _mm512_and_si512(_mm512_castpd_si512(a3), abs_mask);
                    mx0 = _mm512_max_epu64(mx0, _mm512_max_epu64(b0, b2));
                    mx1 = _mm512_max_epu64(mx1, _mm512_max_epu64(b1, b3));
                    let h0 = _mm512_mul_pd(a0, a0);
                    let h1 = _mm512_mul_pd(a1, a1);
                    let h2 = _mm512_mul_pd(a2, a2);
                    let h3 = _mm512_mul_pd(a3, a3);
                    let t0 = _mm512_add_pd(sp0, h0);
                    sc0 = _mm512_add_pd(sc0, _mm512_fmsub_pd(a0, a0, _mm512_sub_pd(t0, sp0)));
                    sp0 = t0;
                    let t1 = _mm512_add_pd(sp1, h1);
                    sc1 = _mm512_add_pd(sc1, _mm512_fmsub_pd(a1, a1, _mm512_sub_pd(t1, sp1)));
                    sp1 = t1;
                    let u0 = _mm512_add_pd(sp0, h2);
                    sc0 = _mm512_add_pd(sc0, _mm512_fmsub_pd(a2, a2, _mm512_sub_pd(u0, sp0)));
                    sp0 = u0;
                    let u1 = _mm512_add_pd(sp1, h3);
                    sc1 = _mm512_add_pd(sc1, _mm512_fmsub_pd(a3, a3, _mm512_sub_pd(u1, sp1)));
                    sp1 = u1;
                    j += 32;
                }
                while j + 16 <= end {
                    crate::eft::serial_prefetch::<ON>(ptr, j, ahead, n, hint);
                    crate::eft::serial_prefetch::<ON>(ptr, j + 8, ahead, n, hint);
                    let a0 = _mm512_loadu_pd(ptr.add(j));
                    let a1 = _mm512_loadu_pd(ptr.add(j + 8));
                    let b0 = _mm512_and_si512(_mm512_castpd_si512(a0), abs_mask);
                    let b1 = _mm512_and_si512(_mm512_castpd_si512(a1), abs_mask);
                    mx0 = _mm512_max_epu64(mx0, b0);
                    mx1 = _mm512_max_epu64(mx1, b1);
                    let h0 = _mm512_mul_pd(a0, a0);
                    let t0 = _mm512_add_pd(sp0, h0);
                    sc0 = _mm512_add_pd(sc0, _mm512_fmsub_pd(a0, a0, _mm512_sub_pd(t0, sp0)));
                    sp0 = t0;
                    let h1 = _mm512_mul_pd(a1, a1);
                    let t1 = _mm512_add_pd(sp1, h1);
                    sc1 = _mm512_add_pd(sc1, _mm512_fmsub_pd(a1, a1, _mm512_sub_pd(t1, sp1)));
                    sp1 = t1;
                    j += 16;
                }
                // A zero square is an exact zero residual, so it stays on this step.
                // A tiny nonzero square stays when the prefix lane sum dominates it.
                // There is no separate per-entry floor.
                let high = _mm512_cmpgt_epu64_mask(mx0, limit_bits)
                    | _mm512_cmpgt_epu64_mask(mx1, limit_bits);
                if high != 0 {
                    stopped = true;
                    break;
                }
                kept_j = j;
                kp0 = sp0;
                kc0 = sc0;
                kp1 = sp1;
                kc1 = sc1;
            }
            let mx = hmax_u64(_mm512_max_epu64(mx0, mx1));
            if stopped {
                sp0 = kp0;
                sc0 = kc0;
                sp1 = kp1;
                sc1 = kc1;
                j = kept_j;
            }
            (sp0, sc0, sp1, sc1, mx, if stopped { Some(j) } else { None })
        };
        bits = _mm512_max_epu64(bits, _mm512_set1_epi64(mx as i64));
        let maxa = f64::from_bits(mx);
        let mut bound = maxa * maxa;
        bound += bound;
        let proved =
            stopped.is_none() && mx < 0x7ff0_0000_0000_0000 && bound.is_finite() && min_p >= bound;
        if proved {
            p0 = sp0;
            c0 = sc0;
            p1 = sp1;
            c1 = sc1;
            i = aligned;
        } else if let Some(kept) = stopped {
            // The kept chunks match the two-sum pair.
            p0 = sp0;
            c0 = sc0;
            p1 = sp1;
            c1 = sc1;
            i = kept;
            while i + 16 <= aligned {
                let a0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
                let a1 = unsafe { _mm512_loadu_pd(ptr.add(i + 8)) };
                bits = _mm512_max_epu64(bits, _mm512_and_si512(_mm512_castpd_si512(a0), abs_mask));
                bits = _mm512_max_epu64(bits, _mm512_and_si512(_mm512_castpd_si512(a1), abs_mask));
                unsafe {
                    sq_sum(&mut p0, &mut c0, a0);
                    sq_sum(&mut p1, &mut c1, a1);
                }
                i += 16;
            }
        } else {
            while i + 16 <= aligned {
                let a0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
                let a1 = unsafe { _mm512_loadu_pd(ptr.add(i + 8)) };
                unsafe {
                    sq_sum(&mut p0, &mut c0, a0);
                    sq_sum(&mut p1, &mut c1, a1);
                }
                i += 16;
            }
        }
    }
    if i + 8 <= n {
        let a0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
        bits = _mm512_max_epu64(bits, _mm512_and_si512(_mm512_castpd_si512(a0), abs_mask));
        unsafe { sq_sum(&mut p0, &mut c0, a0) };
        i += 8;
    }

    let t = _mm512_add_pd(p0, p1);
    let z = _mm512_sub_pd(t, p0);
    let e = _mm512_add_pd(_mm512_sub_pd(p0, _mm512_sub_pd(t, z)), _mm512_sub_pd(p1, z));
    p0 = t;
    c0 = _mm512_add_pd(c0, _mm512_add_pd(e, c1));
    let acc0 = unsafe { reduce_m512_sum2(p0, c0) };
    if !acc0.raw_sum().is_finite() || !acc0.raw_comp().is_finite() {
        return None;
    }

    let mut mb = [0_u64; 8];
    unsafe { _mm512_storeu_si512(mb.as_mut_ptr().cast(), bits) };
    let mut hi = mb[0];
    for &b in &mb[1..] {
        if b > hi {
            hi = b;
        }
    }
    // A non-finite entry wins the integer maximum. Its two-sum maximum can
    // differ, so the caller repeats the original loop.
    if hi >= 0x7ff0_0000_0000_0000 {
        return None;
    }
    let mut maxv = f64::from_bits(hi);
    let mut sum = acc0.raw_sum();
    let mut comp = acc0.raw_comp();
    if i < n {
        let rem = n - i;
        let (hs, rs) = unsafe { tail_products_sq512(ptr, i, n) };
        for k in 0..rem {
            let v = unsafe { *ptr.add(i + k) };
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let (s, q) = two_sum(sum, hs[k]);
            sum = s;
            comp += q + rs[k];
        }
    }
    Some((maxv, Sum2::from_parts(sum, comp)))
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn blue_norm2_pass_avx512(x: &[f64]) -> (f64, Sum2) {
    unsafe { blue_norm2_pass_avx512_tuned::<true>(x, NORM_TWOSUM_PREFIX) }
}

/// AVX-512 norm pass with a chosen two-sum prefix and tail.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn blue_norm2_pass_avx512_tuned<const TWO: bool>(
    x: &[f64],
    twosum_prefix: usize,
) -> (f64, Sum2) {
    if x.len() >= 16
        && let Some(got) =
            unsafe { blue_norm2_avx512_dominating::<false, TWO>(x, 0, 0, twosum_prefix) }
    {
        return got;
    }
    unsafe { blue_norm2_avx512_twosum(x) }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn blue_norm2_avx512_twosum(x: &[f64]) -> (f64, Sum2) {
    use core::arch::x86_64::{
        __m512d, _mm512_add_pd, _mm512_and_si512, _mm512_castpd_si512, _mm512_castsi512_pd,
        _mm512_fmsub_pd, _mm512_loadu_pd, _mm512_max_pd, _mm512_mul_pd, _mm512_set1_epi64,
        _mm512_setzero_pd, _mm512_storeu_pd, _mm512_sub_pd,
    };

    #[inline(always)]
    unsafe fn sq_step(p: &mut __m512d, c: &mut __m512d, a: __m512d) {
        unsafe {
            let h = _mm512_mul_pd(a, a);
            let r = _mm512_fmsub_pd(a, a, h);
            let t = _mm512_add_pd(*p, h);
            let z = _mm512_sub_pd(t, *p);
            let q = _mm512_add_pd(_mm512_sub_pd(*p, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
            *c = _mm512_add_pd(*c, _mm512_add_pd(q, r));
            *p = t;
        }
    }

    let n = x.len();
    let ptr = x.as_ptr();
    let abs_mask = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);
    let mut p0 = _mm512_setzero_pd();
    let mut c0 = _mm512_setzero_pd();
    let mut m0 = _mm512_setzero_pd();

    let mut i = 0usize;
    if n >= 16 {
        let mut p1 = _mm512_setzero_pd();
        let mut c1 = _mm512_setzero_pd();
        let mut m1 = _mm512_setzero_pd();
        while i + 16 <= n {
            let a0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
            let a1 = unsafe { _mm512_loadu_pd(ptr.add(i + 8)) };
            let abs0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a0), abs_mask));
            let abs1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a1), abs_mask));
            m0 = _mm512_max_pd(m0, abs0);
            m1 = _mm512_max_pd(m1, abs1);
            unsafe {
                sq_step(&mut p0, &mut c0, a0);
                sq_step(&mut p1, &mut c1, a1);
            }
            i += 16;
        }
        if i + 8 <= n {
            let a0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
            let abs0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a0), abs_mask));
            m0 = _mm512_max_pd(m0, abs0);
            unsafe { sq_step(&mut p0, &mut c0, a0) };
            i += 8;
        }
        m0 = _mm512_max_pd(m0, m1);
        let t = _mm512_add_pd(p0, p1);
        let z = _mm512_sub_pd(t, p0);
        let e = _mm512_add_pd(_mm512_sub_pd(p0, _mm512_sub_pd(t, z)), _mm512_sub_pd(p1, z));
        p0 = t;
        c0 = _mm512_add_pd(c0, _mm512_add_pd(e, c1));
    } else {
        let a0 = unsafe { _mm512_loadu_pd(ptr) };
        let abs0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a0), abs_mask));
        m0 = _mm512_max_pd(m0, abs0);
        unsafe { sq_step(&mut p0, &mut c0, a0) };
        i = 8;
    }

    let mut ma = [0.0_f64; 8];
    unsafe {
        _mm512_storeu_pd(ma.as_mut_ptr(), m0);
    }

    let mut maxv = ma[0];
    for &mv in &ma[1..] {
        if mv > maxv {
            maxv = mv;
        }
    }
    let acc0 = unsafe { reduce_m512_sum2(p0, c0) };
    let mut sum = acc0.raw_sum();
    let mut comp = acc0.raw_comp();
    if i < n {
        let rem = n - i;
        let (hs, rs) = unsafe { tail_products_sq512(ptr, i, n) };
        for k in 0..rem {
            let v = unsafe { *ptr.add(i + k) };
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let (s, q) = two_sum(sum, hs[k]);
            sum = s;
            comp += q + rs[k];
        }
    }
    (maxv, Sum2::from_parts(sum, comp))
}

/// AVX2 form of the same 16-lane squares.
///
/// A vector whose square fits every lane sum uses a fast two-sum.
/// A larger square uses Knuth's two-sum.
/// A non-finite accumulator or maximum returns `None`.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn blue_norm2_avx2_dominating<const ON: bool>(
    x: &[f64],
    ahead: usize,
    hint: u32,
) -> Option<(f64, Sum2)> {
    use core::arch::x86_64::{
        __m256d, _CMP_GT_OQ, _mm256_add_pd, _mm256_andnot_pd, _mm256_cmp_pd, _mm256_fmsub_pd,
        _mm256_loadu_pd, _mm256_max_pd, _mm256_movemask_pd, _mm256_mul_pd, _mm256_set1_pd,
        _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };

    #[inline(always)]
    unsafe fn sq_dom(p: &mut __m256d, c: &mut __m256d, a: __m256d) {
        unsafe {
            let h = _mm256_mul_pd(a, a);
            let r = _mm256_fmsub_pd(a, a, h);
            let t = _mm256_add_pd(*p, h);
            let e = if _mm256_movemask_pd(_mm256_cmp_pd(h, *p, _CMP_GT_OQ)) == 0 {
                _mm256_sub_pd(h, _mm256_sub_pd(t, *p))
            } else {
                let z = _mm256_sub_pd(t, *p);
                _mm256_add_pd(_mm256_sub_pd(*p, _mm256_sub_pd(t, z)), _mm256_sub_pd(h, z))
            };
            *c = _mm256_add_pd(*c, _mm256_add_pd(e, r));
            *p = t;
        }
    }

    #[inline(always)]
    unsafe fn merge_vec(p0: &mut __m256d, c0: &mut __m256d, p1: __m256d, c1: __m256d) {
        unsafe {
            let t = _mm256_add_pd(*p0, p1);
            let z = _mm256_sub_pd(t, *p0);
            let e = _mm256_add_pd(
                _mm256_sub_pd(*p0, _mm256_sub_pd(t, z)),
                _mm256_sub_pd(p1, z),
            );
            *c0 = _mm256_add_pd(*c0, _mm256_add_pd(e, c1));
            *p0 = t;
        }
    }

    let n = x.len();
    debug_assert!(n >= 16);
    let ptr = x.as_ptr();
    let sign = _mm256_set1_pd(-0.0);
    let mut m0 = _mm256_setzero_pd();
    let mut m1 = _mm256_setzero_pd();
    let mut m2 = _mm256_setzero_pd();
    let mut m3 = _mm256_setzero_pd();

    let a0 = unsafe { _mm256_loadu_pd(ptr) };
    let a1 = unsafe { _mm256_loadu_pd(ptr.add(4)) };
    let a2 = unsafe { _mm256_loadu_pd(ptr.add(8)) };
    let a3 = unsafe { _mm256_loadu_pd(ptr.add(12)) };
    m0 = _mm256_max_pd(m0, _mm256_andnot_pd(sign, a0));
    m1 = _mm256_max_pd(m1, _mm256_andnot_pd(sign, a1));
    m2 = _mm256_max_pd(m2, _mm256_andnot_pd(sign, a2));
    m3 = _mm256_max_pd(m3, _mm256_andnot_pd(sign, a3));
    let mut p0 = _mm256_mul_pd(a0, a0);
    let mut c0 = _mm256_fmsub_pd(a0, a0, p0);
    let mut p1 = _mm256_mul_pd(a1, a1);
    let mut c1 = _mm256_fmsub_pd(a1, a1, p1);
    let mut p2 = _mm256_mul_pd(a2, a2);
    let mut c2 = _mm256_fmsub_pd(a2, a2, p2);
    let mut p3 = _mm256_mul_pd(a3, a3);
    let mut c3 = _mm256_fmsub_pd(a3, a3, p3);

    let mut i = 16usize;
    while i + 16 <= n {
        unsafe {
            crate::eft::serial_prefetch::<ON>(ptr, i, ahead, n, hint);
            crate::eft::serial_prefetch::<ON>(ptr, i + 8, ahead, n, hint);
        }
        let a0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
        let a1 = unsafe { _mm256_loadu_pd(ptr.add(i + 4)) };
        let a2 = unsafe { _mm256_loadu_pd(ptr.add(i + 8)) };
        let a3 = unsafe { _mm256_loadu_pd(ptr.add(i + 12)) };
        m0 = _mm256_max_pd(m0, _mm256_andnot_pd(sign, a0));
        m1 = _mm256_max_pd(m1, _mm256_andnot_pd(sign, a1));
        m2 = _mm256_max_pd(m2, _mm256_andnot_pd(sign, a2));
        m3 = _mm256_max_pd(m3, _mm256_andnot_pd(sign, a3));
        unsafe {
            sq_dom(&mut p0, &mut c0, a0);
            sq_dom(&mut p1, &mut c1, a1);
            sq_dom(&mut p2, &mut c2, a2);
            sq_dom(&mut p3, &mut c3, a3);
        }
        i += 16;
    }
    if i + 8 <= n {
        let a0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
        let a1 = unsafe { _mm256_loadu_pd(ptr.add(i + 4)) };
        m0 = _mm256_max_pd(m0, _mm256_andnot_pd(sign, a0));
        m1 = _mm256_max_pd(m1, _mm256_andnot_pd(sign, a1));
        unsafe {
            sq_dom(&mut p0, &mut c0, a0);
            sq_dom(&mut p1, &mut c1, a1);
        }
        i += 8;
    }
    m0 = _mm256_max_pd(m0, m2);
    m1 = _mm256_max_pd(m1, m3);
    unsafe {
        merge_vec(&mut p0, &mut c0, p2, c2);
        merge_vec(&mut p1, &mut c1, p3, c3);
        merge_vec(&mut p0, &mut c0, p1, c1);
    }
    let acc0 = unsafe { reduce_m256_sum2(p0, c0) };
    if !acc0.raw_sum().is_finite() || !acc0.raw_comp().is_finite() {
        return None;
    }
    let m_fin = _mm256_max_pd(m0, m1);
    let mut ma = [0.0_f64; 4];
    unsafe { _mm256_storeu_pd(ma.as_mut_ptr(), m_fin) };
    let mut maxv = ma[0];
    for &mv in &ma[1..] {
        if mv > maxv {
            maxv = mv;
        }
    }
    if !maxv.is_finite() {
        return None;
    }
    let mut sum = acc0.raw_sum();
    let mut comp = acc0.raw_comp();
    if i < n {
        let rem = n - i;
        let (hs, rs) = unsafe { tail_products_sq256(ptr, i, n) };
        for k in 0..rem {
            let v = unsafe { *ptr.add(i + k) };
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let (s, q) = two_sum(sum, hs[k]);
            sum = s;
            comp += q + rs[k];
        }
    }
    Some((maxv, Sum2::from_parts(sum, comp)))
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn blue_norm2_pass_avx2_fma(x: &[f64]) -> (f64, Sum2) {
    if x.len() >= 16
        && let Some(got) = unsafe { blue_norm2_avx2_dominating::<false>(x, 0, 0) }
    {
        return got;
    }
    unsafe { blue_norm2_avx2_twosum(x) }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn blue_norm2_avx2_twosum(x: &[f64]) -> (f64, Sum2) {
    use core::arch::x86_64::{
        __m256d, _mm256_add_pd, _mm256_andnot_pd, _mm256_fmsub_pd, _mm256_loadu_pd, _mm256_max_pd,
        _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };

    #[inline(always)]
    unsafe fn sq_step(p: &mut __m256d, c: &mut __m256d, a: __m256d) {
        unsafe {
            let h = _mm256_mul_pd(a, a);
            let r = _mm256_fmsub_pd(a, a, h);
            let t = _mm256_add_pd(*p, h);
            let z = _mm256_sub_pd(t, *p);
            let q = _mm256_add_pd(_mm256_sub_pd(*p, _mm256_sub_pd(t, z)), _mm256_sub_pd(h, z));
            *c = _mm256_add_pd(*c, _mm256_add_pd(q, r));
            *p = t;
        }
    }

    #[inline(always)]
    unsafe fn merge_vec(p0: &mut __m256d, c0: &mut __m256d, p1: __m256d, c1: __m256d) {
        unsafe {
            let t = _mm256_add_pd(*p0, p1);
            let z = _mm256_sub_pd(t, *p0);
            let e = _mm256_add_pd(
                _mm256_sub_pd(*p0, _mm256_sub_pd(t, z)),
                _mm256_sub_pd(p1, z),
            );
            *c0 = _mm256_add_pd(*c0, _mm256_add_pd(e, c1));
            *p0 = t;
        }
    }

    let n = x.len();
    let ptr = x.as_ptr();
    let sign_mask = _mm256_set1_pd(-0.0);
    let mut p0 = _mm256_setzero_pd();
    let mut c0 = _mm256_setzero_pd();
    let mut p1 = _mm256_setzero_pd();
    let mut c1 = _mm256_setzero_pd();
    let mut m0 = _mm256_setzero_pd();
    let mut m1 = _mm256_setzero_pd();

    let mut i = 0usize;
    if n >= 16 {
        let mut p2 = _mm256_setzero_pd();
        let mut c2 = _mm256_setzero_pd();
        let mut p3 = _mm256_setzero_pd();
        let mut c3 = _mm256_setzero_pd();
        let mut m2 = _mm256_setzero_pd();
        let mut m3 = _mm256_setzero_pd();
        while i + 16 <= n {
            let a0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
            let a1 = unsafe { _mm256_loadu_pd(ptr.add(i + 4)) };
            let a2 = unsafe { _mm256_loadu_pd(ptr.add(i + 8)) };
            let a3 = unsafe { _mm256_loadu_pd(ptr.add(i + 12)) };
            m0 = _mm256_max_pd(m0, _mm256_andnot_pd(sign_mask, a0));
            m1 = _mm256_max_pd(m1, _mm256_andnot_pd(sign_mask, a1));
            m2 = _mm256_max_pd(m2, _mm256_andnot_pd(sign_mask, a2));
            m3 = _mm256_max_pd(m3, _mm256_andnot_pd(sign_mask, a3));
            unsafe {
                sq_step(&mut p0, &mut c0, a0);
                sq_step(&mut p1, &mut c1, a1);
                sq_step(&mut p2, &mut c2, a2);
                sq_step(&mut p3, &mut c3, a3);
            }
            i += 16;
        }
        if i + 8 <= n {
            let a0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
            let a1 = unsafe { _mm256_loadu_pd(ptr.add(i + 4)) };
            m0 = _mm256_max_pd(m0, _mm256_andnot_pd(sign_mask, a0));
            m1 = _mm256_max_pd(m1, _mm256_andnot_pd(sign_mask, a1));
            unsafe {
                sq_step(&mut p0, &mut c0, a0);
                sq_step(&mut p1, &mut c1, a1);
            }
            i += 8;
        }
        m0 = _mm256_max_pd(m0, m2);
        m1 = _mm256_max_pd(m1, m3);
        unsafe {
            merge_vec(&mut p0, &mut c0, p2, c2);
            merge_vec(&mut p1, &mut c1, p3, c3);
        }
    } else {
        let a0 = unsafe { _mm256_loadu_pd(ptr) };
        let a1 = unsafe { _mm256_loadu_pd(ptr.add(4)) };
        m0 = _mm256_max_pd(m0, _mm256_andnot_pd(sign_mask, a0));
        m1 = _mm256_max_pd(m1, _mm256_andnot_pd(sign_mask, a1));
        unsafe {
            sq_step(&mut p0, &mut c0, a0);
            sq_step(&mut p1, &mut c1, a1);
        }
        i = 8;
    }

    let m_fin = _mm256_max_pd(m0, m1);
    unsafe { merge_vec(&mut p0, &mut c0, p1, c1) };

    let mut ma = [0.0_f64; 4];
    unsafe {
        _mm256_storeu_pd(ma.as_mut_ptr(), m_fin);
    }

    let mut maxv = ma[0];
    for &mv in &ma[1..] {
        if mv > maxv {
            maxv = mv;
        }
    }
    let acc0 = unsafe { reduce_m256_sum2(p0, c0) };
    let mut sum = acc0.raw_sum();
    let mut comp = acc0.raw_comp();
    if i < n {
        let rem = n - i;
        let (hs, rs) = unsafe { tail_products_sq256(ptr, i, n) };
        for k in 0..rem {
            let v = unsafe { *ptr.add(i + k) };
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let (s, q) = two_sum(sum, hs[k]);
            sum = s;
            comp += q + rs[k];
        }
    }
    (maxv, Sum2::from_parts(sum, comp))
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn blue_norm2_pass_neon(x: &[f64]) -> (f64, Sum2) {
    use core::arch::aarch64::{
        float64x2_t, vabsq_f64, vaddq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64, vmaxq_f64, vmulq_f64,
        vnegq_f64, vst1q_f64, vsubq_f64,
    };

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn sq_step(p: &mut float64x2_t, c: &mut float64x2_t, a: float64x2_t) {
        let h = vmulq_f64(a, a);
        let r = vfmaq_f64(vnegq_f64(h), a, a);
        let t = vaddq_f64(*p, h);
        let z = vsubq_f64(t, *p);
        let q = vaddq_f64(vsubq_f64(*p, vsubq_f64(t, z)), vsubq_f64(h, z));
        *c = vaddq_f64(*c, vaddq_f64(q, r));
        *p = t;
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn merge_vec(
        p0: &mut float64x2_t,
        c0: &mut float64x2_t,
        p1: float64x2_t,
        c1: float64x2_t,
    ) {
        let t = vaddq_f64(*p0, p1);
        let z = vsubq_f64(t, *p0);
        let e = vaddq_f64(vsubq_f64(*p0, vsubq_f64(t, z)), vsubq_f64(p1, z));
        *c0 = vaddq_f64(*c0, vaddq_f64(e, c1));
        *p0 = t;
    }

    let n = x.len();
    let ptr = x.as_ptr();
    let mut p = [vdupq_n_f64(0.0); 4];
    let mut c = [vdupq_n_f64(0.0); 4];
    let mut m = [vdupq_n_f64(0.0); 4];
    let mut i = 0usize;

    if n >= 16 {
        let mut p_hi = [vdupq_n_f64(0.0); 4];
        let mut c_hi = [vdupq_n_f64(0.0); 4];
        let mut m_hi = [vdupq_n_f64(0.0); 4];
        while i + 16 <= n {
            for k in 0..4 {
                let a_lo = unsafe { vld1q_f64(ptr.add(i + 2 * k)) };
                let a_hi = unsafe { vld1q_f64(ptr.add(i + 8 + 2 * k)) };
                m[k] = vmaxq_f64(m[k], vabsq_f64(a_lo));
                m_hi[k] = vmaxq_f64(m_hi[k], vabsq_f64(a_hi));
                unsafe {
                    sq_step(&mut p[k], &mut c[k], a_lo);
                    sq_step(&mut p_hi[k], &mut c_hi[k], a_hi);
                }
            }
            i += 16;
        }
        if i + 8 <= n {
            for k in 0..4 {
                let a_lo = unsafe { vld1q_f64(ptr.add(i + 2 * k)) };
                m[k] = vmaxq_f64(m[k], vabsq_f64(a_lo));
                unsafe { sq_step(&mut p[k], &mut c[k], a_lo) };
            }
            i += 8;
        }
        for k in 0..4 {
            m[k] = vmaxq_f64(m[k], m_hi[k]);
            unsafe { merge_vec(&mut p[k], &mut c[k], p_hi[k], c_hi[k]) };
        }
    } else {
        for k in 0..4 {
            let a_lo = unsafe { vld1q_f64(ptr.add(2 * k)) };
            m[k] = vmaxq_f64(m[k], vabsq_f64(a_lo));
            unsafe { sq_step(&mut p[k], &mut c[k], a_lo) };
        }
        i = 8;
    }

    m[0] = vmaxq_f64(vmaxq_f64(m[0], m[2]), vmaxq_f64(m[1], m[3]));
    let (p2, c2, p3, c3) = (p[2], c[2], p[3], c[3]);
    unsafe {
        merge_vec(&mut p[0], &mut c[0], p2, c2);
        merge_vec(&mut p[1], &mut c[1], p3, c3);
        let (p1, c1) = (p[1], c[1]);
        merge_vec(&mut p[0], &mut c[0], p1, c1);
    }
    let mut ma = [0.0_f64; 2];
    let mut pa = [0.0_f64; 2];
    let mut ca = [0.0_f64; 2];
    unsafe {
        vst1q_f64(ma.as_mut_ptr(), m[0]);
        vst1q_f64(pa.as_mut_ptr(), p[0]);
        vst1q_f64(ca.as_mut_ptr(), c[0]);
    }
    let mut maxv = if ma[1] > ma[0] { ma[1] } else { ma[0] };
    let mut acc = Sum2::from_parts(pa[0], ca[0]);
    acc.join(Sum2::from_parts(pa[1], ca[1]));
    while i < n {
        let v = unsafe { *ptr.add(i) };
        let av = v.abs();
        if av > maxv {
            maxv = av;
        }
        acc.step_prod(v, v);
        i += 1;
    }
    (maxv, acc)
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn blue_norm2_pass_fma(x: &[f64]) -> (f64, Sum2) {
    let n = x.len();
    if n < 8 {
        let mut maxv = 0.0_f64;
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for &v in x {
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let h = v * v;
            let r = v.mul_add(v, -h);
            let (s, q) = two_sum(sum, h);
            sum = s;
            comp += q + r;
        }
        return (maxv, Sum2::from_parts(sum, comp));
    }
    if n < 16 {
        let mut p = [0.0_f64; 8];
        let mut c = [0.0_f64; 8];
        let mut maxv = 0.0_f64;
        for k in 0..8 {
            let v = x[k];
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let h = v * v;
            let r = v.mul_add(v, -h);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        let acc0 = reduce_lanes8(p, c);
        let mut sum = acc0.raw_sum();
        let mut comp = acc0.raw_comp();
        for &v in &x[8..] {
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let h = v * v;
            let r = v.mul_add(v, -h);
            let (s, q) = two_sum(sum, h);
            sum = s;
            comp += q + r;
        }
        return (maxv, Sum2::from_parts(sum, comp));
    }
    let mut p = [0.0_f64; 16];
    let mut c = [0.0_f64; 16];
    let mut maxv = 0.0_f64;
    let mut i = 0usize;
    while i + 16 <= n {
        for k in 0..16 {
            let v = x[i + k];
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let h = v * v;
            let r = v.mul_add(v, -h);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 16;
    }
    if i + 8 <= n {
        for k in 0..8 {
            let v = x[i + k];
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let h = v * v;
            let r = v.mul_add(v, -h);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 8;
    }
    let acc0 = reduce_lanes16(p, c);
    let mut sum = acc0.raw_sum();
    let mut comp = acc0.raw_comp();
    while i < n {
        let v = x[i];
        let av = v.abs();
        if av > maxv {
            maxv = av;
        }
        let h = v * v;
        let r = v.mul_add(v, -h);
        let (s, q) = two_sum(sum, h);
        sum = s;
        comp += q + r;
        i += 1;
    }
    (maxv, Sum2::from_parts(sum, comp))
}

#[inline]
pub(crate) fn blue_norm2_pass_scalar(x: &[f64]) -> (f64, Sum2) {
    let n = x.len();
    if n < 8 {
        let mut maxv = 0.0_f64;
        let mut acc = Sum2::new();
        for &v in x {
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            acc.step_prod(v, v);
        }
        return (maxv, acc);
    }
    if n < 16 {
        let mut p = [0.0_f64; 8];
        let mut c = [0.0_f64; 8];
        let mut maxv = 0.0_f64;
        for k in 0..8 {
            let v = x[k];
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let (h, r) = two_prod_fma(v, v);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        let mut acc = reduce_lanes8(p, c);
        for &v in &x[8..] {
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            acc.step_prod(v, v);
        }
        return (maxv, acc);
    }
    let mut p = [0.0_f64; 16];
    let mut c = [0.0_f64; 16];
    let mut maxv = 0.0_f64;
    let mut i = 0usize;
    while i + 16 <= n {
        for k in 0..16 {
            let v = x[i + k];
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let (h, r) = two_prod_fma(v, v);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 16;
    }
    if i + 8 <= n {
        for k in 0..8 {
            let v = x[i + k];
            let av = v.abs();
            if av > maxv {
                maxv = av;
            }
            let (h, r) = two_prod_fma(v, v);
            let (t, q) = two_sum(p[k], h);
            p[k] = t;
            c[k] += q + r;
        }
        i += 8;
    }
    let mut acc = reduce_lanes16(p, c);
    while i < n {
        let v = x[i];
        let av = v.abs();
        if av > maxv {
            maxv = av;
        }
        acc.step_prod(v, v);
        i += 1;
    }
    (maxv, acc)
}

/// Same partial sums as [`blue_norm2_pass_scalar`], with each independent pair
/// of compensated additions done by `f64x2`. The product error stays
/// [`two_prod_fma`], and the running maximum is the scalar comparison.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) fn blue_norm2_pass_simd128(x: &[f64]) -> (f64, Sum2) {
    use core::arch::wasm32::{
        f64x2_add, f64x2_extract_lane, f64x2_replace_lane, f64x2_splat, f64x2_sub,
    };

    fn bump(maxv: &mut f64, v: f64) {
        let av = v.abs();
        if av > *maxv {
            *maxv = av;
        }
    }

    fn accum_pair(p: &mut [f64], c: &mut [f64], k: usize, v0: f64, v1: f64) {
        let (h0, r0) = two_prod_fma(v0, v0);
        let (h1, r1) = two_prod_fma(v1, v1);
        let pa = f64x2_replace_lane::<1>(f64x2_splat(p[k]), p[k + 1]);
        let ha = f64x2_replace_lane::<1>(f64x2_splat(h0), h1);
        let s = f64x2_add(pa, ha);
        let bb = f64x2_sub(s, pa);
        let err = f64x2_add(f64x2_sub(pa, f64x2_sub(s, bb)), f64x2_sub(ha, bb));
        p[k] = f64x2_extract_lane::<0>(s);
        p[k + 1] = f64x2_extract_lane::<1>(s);
        c[k] += f64x2_extract_lane::<0>(err) + r0;
        c[k + 1] += f64x2_extract_lane::<1>(err) + r1;
    }

    let n = x.len();
    if n < 8 {
        return blue_norm2_pass_scalar(x);
    }
    if n < 16 {
        let mut p = [0.0_f64; 8];
        let mut c = [0.0_f64; 8];
        let mut maxv = 0.0_f64;
        let mut k = 0;
        while k < 8 {
            let v0 = x[k];
            let v1 = x[k + 1];
            bump(&mut maxv, v0);
            bump(&mut maxv, v1);
            accum_pair(&mut p, &mut c, k, v0, v1);
            k += 2;
        }
        let mut acc = reduce_lanes8(p, c);
        for &v in &x[8..] {
            bump(&mut maxv, v);
            acc.add_prod(v, v);
        }
        return (maxv, acc);
    }
    let mut p = [0.0_f64; 16];
    let mut c = [0.0_f64; 16];
    let mut maxv = 0.0_f64;
    let mut i = 0usize;
    while i + 16 <= n {
        let mut k = 0;
        while k < 16 {
            let v0 = x[i + k];
            let v1 = x[i + k + 1];
            bump(&mut maxv, v0);
            bump(&mut maxv, v1);
            accum_pair(&mut p, &mut c, k, v0, v1);
            k += 2;
        }
        i += 16;
    }
    if i + 8 <= n {
        let mut k = 0;
        while k < 8 {
            let v0 = x[i + k];
            let v1 = x[i + k + 1];
            bump(&mut maxv, v0);
            bump(&mut maxv, v1);
            accum_pair(&mut p, &mut c, k, v0, v1);
            k += 2;
        }
        i += 8;
    }
    let mut acc = reduce_lanes16(p, c);
    while i < n {
        let v = x[i];
        bump(&mut maxv, v);
        acc.add_prod(v, v);
        i += 1;
    }
    (maxv, acc)
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn blue_norm2_scaled_sum_fma(x: &[f64], exp_max: i32) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &v in x {
        let s = ldexp_f64(v, -exp_max);
        let h = s * s;
        let r = s.mul_add(s, -h);
        let (t, q) = two_sum(sum, h);
        sum = t;
        comp += q + r;
    }
    sum + comp
}

#[cold]
fn blue_norm2_scaled(x: &[f64]) -> f64 {
    let mut maxv = 0.0_f64;
    let mut has_inf = false;
    for &v in x {
        if v.is_nan() {
            return f64::NAN;
        }
        if v.is_infinite() {
            has_inf = true;
        }
        let a = v.abs();
        if a > maxv {
            maxv = a;
        }
    }
    if has_inf {
        return f64::INFINITY;
    }
    if maxv == 0.0 {
        return 0.0;
    }
    let exp_max = frexp_exp(maxv);
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    let sq_sum = if std::is_x86_feature_detected!("fma") {
        // Safety: runtime check confirmed hardware FMA.
        unsafe { blue_norm2_scaled_sum_fma(x, exp_max) }
    } else {
        let mut acc = Sum2::new();
        for &v in x {
            let s = ldexp_f64(v, -exp_max);
            acc.step_prod(s, s);
        }
        acc.value()
    };
    #[cfg(not(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma"))))]
    let sq_sum = {
        let mut acc = Sum2::new();
        for &v in x {
            let s = ldexp_f64(v, -exp_max);
            acc.step_prod(s, s);
        }
        acc.value()
    };
    ldexp_f64(sqrt_f64(sq_sum.max(0.0)), exp_max)
}

/// Overflow- and underflow-free Euclidean 2-norm `||x||_2` (Blue 1978 / Kahan Sec.1).
///
/// Runs a single-pass SIMD (AVX-512F / AVX2+FMA / scalar FMA) compensated
/// `Sum2` reduction whenever all entries lie inside the overflow/subnormal-safe
/// band `[2^-420, 2^480]`, and falls back seamlessly to exact power-of-two
/// `ldexp_f64` Blue scaling for extreme magnitudes (`1e308`, subnormals `1e-320`)
/// and non-finite inputs.
#[must_use]
pub fn blue_norm2(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    let (maxv, acc) = {
        let isa = isa_flags();
        if x.len() >= 8 && isa.avx512f {
            // Safety: the cached check confirmed AVX-512F.
            unsafe { blue_norm2_pass_avx512(x) }
        } else if x.len() >= 8 && isa.avx2 && isa.fma {
            // Safety: the cached check confirmed AVX2 + FMA.
            unsafe { blue_norm2_pass_avx2_fma(x) }
        } else {
            #[cfg(not(target_feature = "fma"))]
            if isa.fma {
                // Safety: the cached check confirmed FMA.
                unsafe { blue_norm2_pass_fma(x) }
            } else {
                blue_norm2_pass_scalar(x)
            }
            #[cfg(target_feature = "fma")]
            {
                blue_norm2_pass_scalar(x)
            }
        }
    };
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let (maxv, acc) = if x.len() >= 8 {
        unsafe { blue_norm2_pass_neon(x) }
    } else {
        blue_norm2_pass_scalar(x)
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let (maxv, acc) = if x.len() >= 8 && crate::wasm_select::on(crate::wasm_select::BLUE) {
        if crate::wasm_select::BLUE_NORM2_VECTOR {
            // Safety: this module is compiled with simd128.
            unsafe { crate::simd_wasm::blue_norm2_pass_simd128(x) }
        } else {
            blue_norm2_pass_simd128(x)
        }
    } else {
        blue_norm2_pass_scalar(x)
    };
    #[cfg(not(any(
        all(feature = "std", target_arch = "x86_64"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    let (maxv, acc) = blue_norm2_pass_scalar(x);

    if acc.raw_sum().is_finite() && acc.raw_comp().is_finite() {
        if (NORM_SAFE_MIN..=NORM_SAFE_MAX).contains(&maxv) {
            return sqrt_f64(acc.value().max(0.0));
        }
        if maxv == 0.0 && acc.raw_sum() == 0.0 && acc.raw_comp() == 0.0 {
            return 0.0;
        }
    }
    blue_norm2_scaled(x)
}

/// The calling thread's norm with a software prefetch `ahead` elements on,
/// a chosen two-sum prefix, and a chosen AVX-512 tail.
/// The AVX-512 and AVX2 passes prefetch, and the other passes stay as they are.
/// The result keeps the bits of [`blue_norm2`].
pub(crate) fn blue_norm2_tuned(
    x: &[f64],
    ahead: usize,
    hint: u32,
    twosum_prefix: usize,
    two_step: bool,
) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        let isa = isa_flags();
        if x.len() >= 16 && isa.avx512f {
            // Safety: the cached check confirmed AVX-512F.
            let got = unsafe {
                match (ahead != 0, two_step) {
                    (true, true) => {
                        blue_norm2_avx512_dominating::<true, true>(x, ahead, hint, twosum_prefix)
                    }
                    (true, false) => {
                        blue_norm2_avx512_dominating::<true, false>(x, ahead, hint, twosum_prefix)
                    }
                    (false, true) => {
                        blue_norm2_avx512_dominating::<false, true>(x, 0, hint, twosum_prefix)
                    }
                    (false, false) => {
                        blue_norm2_avx512_dominating::<false, false>(x, 0, hint, twosum_prefix)
                    }
                }
            };
            if let Some((maxv, acc)) = got {
                return norm_finish(x, maxv, acc);
            }
            // Safety: the cached check confirmed AVX-512F.
            let (maxv, acc) = unsafe { blue_norm2_avx512_twosum(x) };
            return norm_finish(x, maxv, acc);
        } else if x.len() >= 16 && ahead != 0 && isa.avx2 && isa.fma {
            // Safety: the cached check confirmed AVX2 + FMA.
            if let Some((maxv, acc)) = unsafe { blue_norm2_avx2_dominating::<true>(x, ahead, hint) }
            {
                return norm_finish(x, maxv, acc);
            }
        }
    }
    let _ = (ahead, hint, twosum_prefix, two_step);
    blue_norm2(x)
}

/// Compensated sum of squares and the largest magnitude of one block.
///
/// `knuth` selects the scalar 16-lane two-sum.
/// Otherwise the block uses the pass that [`blue_norm2`] selects.
pub(crate) fn norm_block(
    x: &[f64],
    knuth: bool,
    twosum_prefix: usize,
    two_step: bool,
) -> (f64, Sum2) {
    if knuth {
        return blue_norm2_pass_scalar(x);
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        let isa = isa_flags();
        if x.len() >= 8 && isa.avx512f {
            // Safety: the cached check confirmed AVX-512F.
            return unsafe {
                if two_step {
                    blue_norm2_pass_avx512_tuned::<true>(x, twosum_prefix)
                } else {
                    blue_norm2_pass_avx512_tuned::<false>(x, twosum_prefix)
                }
            };
        }
        if x.len() >= 8 && isa.avx2 && isa.fma {
            // Safety: the cached check confirmed AVX2 + FMA.
            return unsafe { blue_norm2_pass_avx2_fma(x) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if x.len() >= 8 {
            // Safety: NEON is enabled for this target.
            return unsafe { blue_norm2_pass_neon(x) };
        }
    }
    let _ = (twosum_prefix, two_step);
    blue_norm2_pass_scalar(x)
}

/// Finish a norm from its largest magnitude and its compensated sum.
pub(crate) fn norm_finish(x: &[f64], maxv: f64, acc: Sum2) -> f64 {
    match finish_fast(maxv, acc) {
        Some(v) => v,
        None => blue_norm2_scaled(x),
    }
}

/// Square root of an in-band compensated sum. `None` sends that row through the scaled kernel.
pub(crate) fn finish_fast(maxv: f64, acc: Sum2) -> Option<f64> {
    if acc.raw_sum().is_finite() && acc.raw_comp().is_finite() {
        if (NORM_SAFE_MIN..=NORM_SAFE_MAX).contains(&maxv) {
            return Some(sqrt_f64(acc.value().max(0.0)));
        }
        if maxv == 0.0 && acc.raw_sum() == 0.0 && acc.raw_comp() == 0.0 {
            return Some(0.0);
        }
    }
    None
}

/// Batched Euclidean 2-norms for each row of a contiguous row-major `rows x cols`
/// matrix, bit-identical to calling [`blue_norm2`] on every row.
pub fn blue_norm2_rows(data: &[f64], rows: usize, cols: usize, out: &mut [f64]) {
    assert_eq!(
        data.len(),
        rows * cols,
        "blue_norm2_rows: data.len() != rows * cols"
    );
    assert_eq!(out.len(), rows, "blue_norm2_rows: out.len() != rows");
    if rows == 0 {
        return;
    }
    if cols == 0 {
        out.fill(0.0);
        return;
    }
    // Fewer than eight rows stay on the per-row kernel. The packed path was
    // slower there and faster once a register holds eight rows.
    if crate::short_rows::pack_norm_rows(data, rows, cols, out) {
        return;
    }
    // Expected nanoseconds for a row and for an entry.
    let ns = 5.0 * rows as f64 + 0.15 * data.len() as f64;
    for_parts(out, 1, ns, |at, out| {
        for (r, dst) in (at..).zip(out) {
            *dst = blue_norm2(&data[r * cols..][..cols]);
        }
    });
}

/// One pass of `||x||_2`, `||y||_2`, and `dot2(x, y)`.
///
/// The squares and the product share each load.
/// Each result keeps the bits of [`blue_norm2`] or [`dot2`].
/// An empty pair is `(0, 0, 0)`.
///
/// # Panics
/// If the slices differ in length.
#[must_use]
pub fn fused_norm_dot(x: &[f64], y: &[f64]) -> (f64, f64, f64) {
    assert_eq!(x.len(), y.len(), "fused_norm_dot: slice lengths differ");
    let parts = fused_parts(x, y);
    (
        finish_fast(parts.max_x, parts.sum_x).unwrap_or_else(|| blue_norm2(x)),
        finish_fast(parts.max_y, parts.sum_y).unwrap_or_else(|| blue_norm2(y)),
        finish_dot(parts.dot.raw_sum(), parts.dot.raw_comp(), x, y),
    )
}

/// [`fused_norm_dot`] over one chunk for each thread, merged in pairs.
///
/// Each chunk uses the same vector kernel as the serial pass.
/// The merge is a different sum than one serial pass, so the bits can change.
/// One thread, and a pair shorter than 4096, uses [`fused_norm_dot`] and keeps its bits.
/// Without feature `par` this is [`fused_norm_dot`].
///
/// # Panics
/// If the slices differ in length.
#[must_use]
pub fn fused_norm_dot_parallel(x: &[f64], y: &[f64]) -> (f64, f64, f64) {
    assert_eq!(
        x.len(),
        y.len(),
        "fused_norm_dot_parallel: slice lengths differ"
    );
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    {
        let threads = rayon::current_num_threads().max(1);
        // One thread, or a short pair, stays on the serial vector kernel.
        // A worker launch costs more than the arithmetic, and the serial
        // kernel keeps the bits of the three separate calls.
        if threads > 1 && x.len() >= 4096 {
            let chunk = (x.len() / threads).max(256);
            let mut parts = alloc::vec![FusedParts::zero(); x.len().div_ceil(chunk)];
            // Expected nanoseconds for a pair of entries.
            let ns = 0.7 * x.len() as f64;
            for_parts(&mut parts, 1, ns, |at, parts| {
                for (i, part) in (at..).zip(parts) {
                    let chunk = i * chunk..((i + 1) * chunk).min(x.len());
                    *part = fused_parts(&x[chunk.clone()], &y[chunk]);
                }
            });
            let parts = FusedParts::merge(&parts);
            return (
                finish_fast(parts.max_x, parts.sum_x).unwrap_or_else(|| blue_norm2(x)),
                finish_fast(parts.max_y, parts.sum_y).unwrap_or_else(|| blue_norm2(y)),
                finish_dot(parts.dot.raw_sum(), parts.dot.raw_comp(), x, y),
            );
        }
    }
    fused_norm_dot(x, y)
}

#[derive(Clone, Copy)]
struct FusedParts {
    max_x: f64,
    sum_x: Sum2,
    max_y: f64,
    sum_y: Sum2,
    dot: Sum2,
}

impl FusedParts {
    fn zero() -> Self {
        Self {
            max_x: 0.0,
            sum_x: Sum2::new(),
            max_y: 0.0,
            sum_y: Sum2::new(),
            dot: Sum2::new(),
        }
    }

    /// The parts merged in pairs, and those pairs again, until one is left.
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    fn merge(parts: &[Self]) -> Self {
        let (mut a, b) = match *parts {
            [one] => (Self::zero(), one),
            _ => {
                let (a, b) = parts.split_at(parts.len() / 2);
                (Self::merge(a), Self::merge(b))
            }
        };
        a.sum_x.join(b.sum_x);
        a.sum_y.join(b.sum_y);
        a.dot.join(b.dot);
        if b.max_x > a.max_x {
            a.max_x = b.max_x;
        }
        if b.max_y > a.max_y {
            a.max_y = b.max_y;
        }
        a
    }
}

fn fused_parts(x: &[f64], y: &[f64]) -> FusedParts {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if x.len() >= 8 && isa_flags().avx512f {
        // Safety: the cached check confirmed AVX-512F.
        return unsafe { fused_parts_avx512(x, y) };
    }
    fused_parts_scalar(x, y)
}

fn bump(maxv: &mut f64, v: f64) {
    let a = v.abs();
    if a > *maxv {
        *maxv = a;
    }
}

fn reduce_width(lanes: usize, p: [f64; 16], c: [f64; 16]) -> Sum2 {
    if lanes == 16 {
        reduce_lanes16(p, c)
    } else {
        let mut p8 = [0.0; 8];
        let mut c8 = [0.0; 8];
        p8.copy_from_slice(&p[..8]);
        c8.copy_from_slice(&c[..8]);
        reduce_lanes8(p8, c8)
    }
}

fn prod_lane(p: &mut f64, c: &mut f64, a: f64, b: f64) {
    let (h, r) = two_prod_fma(a, b);
    let (t, q) = two_sum(*p, h);
    *p = t;
    *c += q + r;
}

fn fused_parts_scalar(x: &[f64], y: &[f64]) -> FusedParts {
    let n = x.len();
    if n < 8 {
        let mut out = FusedParts::zero();
        for i in 0..n {
            bump(&mut out.max_x, x[i]);
            bump(&mut out.max_y, y[i]);
            out.sum_x.step_prod(x[i], x[i]);
            out.sum_y.step_prod(y[i], y[i]);
            out.dot.step_prod(x[i], y[i]);
        }
        return out;
    }
    let lanes = if n < 16 { 8 } else { 16 };
    let mut px = [0.0; 16];
    let mut cx = [0.0; 16];
    let mut py = [0.0; 16];
    let mut cy = [0.0; 16];
    let mut pd = [0.0; 16];
    let mut cd = [0.0; 16];
    let mut out = FusedParts::zero();
    let mut i = 0usize;
    while i + lanes <= n {
        for k in 0..lanes {
            bump(&mut out.max_x, x[i + k]);
            bump(&mut out.max_y, y[i + k]);
            prod_lane(&mut px[k], &mut cx[k], x[i + k], x[i + k]);
            prod_lane(&mut py[k], &mut cy[k], y[i + k], y[i + k]);
            prod_lane(&mut pd[k], &mut cd[k], x[i + k], y[i + k]);
        }
        i += lanes;
    }
    if lanes == 16 && i + 8 <= n {
        for k in 0..8 {
            bump(&mut out.max_x, x[i + k]);
            bump(&mut out.max_y, y[i + k]);
            prod_lane(&mut px[k], &mut cx[k], x[i + k], x[i + k]);
            prod_lane(&mut py[k], &mut cy[k], y[i + k], y[i + k]);
            prod_lane(&mut pd[k], &mut cd[k], x[i + k], y[i + k]);
        }
        i += 8;
    }
    out.sum_x = reduce_width(lanes, px, cx);
    out.sum_y = reduce_width(lanes, py, cy);
    out.dot = reduce_width(lanes, pd, cd);
    while i < n {
        bump(&mut out.max_x, x[i]);
        bump(&mut out.max_y, y[i]);
        out.sum_x.step_prod(x[i], x[i]);
        out.sum_y.step_prod(y[i], y[i]);
        out.dot.step_prod(x[i], y[i]);
        i += 1;
    }
    out
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn fused_parts_avx512(x: &[f64], y: &[f64]) -> FusedParts {
    use core::arch::x86_64::{
        __m512d, _mm512_add_pd, _mm512_and_si512, _mm512_castpd_si512, _mm512_castsi512_pd,
        _mm512_fmsub_pd, _mm512_loadu_pd, _mm512_max_pd, _mm512_mul_pd, _mm512_set1_epi64,
        _mm512_setzero_pd, _mm512_storeu_pd, _mm512_sub_pd,
    };

    #[target_feature(enable = "avx512f")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn step(p: &mut __m512d, c: &mut __m512d, a: __m512d, b: __m512d) {
        let h = _mm512_mul_pd(a, b);
        let r = _mm512_fmsub_pd(a, b, h);
        let t = _mm512_add_pd(*p, h);
        let z = _mm512_sub_pd(t, *p);
        let q = _mm512_add_pd(_mm512_sub_pd(*p, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
        *c = _mm512_add_pd(*c, _mm512_add_pd(q, r));
        *p = t;
    }

    #[target_feature(enable = "avx512f")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn merge(p0: &mut __m512d, c0: &mut __m512d, p1: __m512d, c1: __m512d) {
        let t = _mm512_add_pd(*p0, p1);
        let z = _mm512_sub_pd(t, *p0);
        let e = _mm512_add_pd(
            _mm512_sub_pd(*p0, _mm512_sub_pd(t, z)),
            _mm512_sub_pd(p1, z),
        );
        *c0 = _mm512_add_pd(*c0, _mm512_add_pd(e, c1));
        *p0 = t;
    }

    #[target_feature(enable = "avx512f")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn horiz_max(m: __m512d) -> f64 {
        let mut ma = [0.0_f64; 8];
        _mm512_storeu_pd(ma.as_mut_ptr(), m);
        let mut maxv = ma[0];
        for &mv in &ma[1..] {
            if mv > maxv {
                maxv = mv;
            }
        }
        maxv
    }

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let abs_mask = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);
    let mut xp0 = _mm512_setzero_pd();
    let mut xc0 = _mm512_setzero_pd();
    let mut yp0 = _mm512_setzero_pd();
    let mut yc0 = _mm512_setzero_pd();
    let mut dp0 = _mm512_setzero_pd();
    let mut dc0 = _mm512_setzero_pd();
    let mut mx = _mm512_setzero_pd();
    let mut my = _mm512_setzero_pd();
    let mut i = 0usize;
    if n >= 16 {
        let mut xp1 = _mm512_setzero_pd();
        let mut xc1 = _mm512_setzero_pd();
        let mut yp1 = _mm512_setzero_pd();
        let mut yc1 = _mm512_setzero_pd();
        let mut dp1 = _mm512_setzero_pd();
        let mut dc1 = _mm512_setzero_pd();
        let mut mx1 = _mm512_setzero_pd();
        let mut my1 = _mm512_setzero_pd();
        while i + 16 <= n {
            let a0 = _mm512_loadu_pd(px.add(i));
            let b0 = _mm512_loadu_pd(py.add(i));
            let a1 = _mm512_loadu_pd(px.add(i + 8));
            let b1 = _mm512_loadu_pd(py.add(i + 8));
            let ax0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a0), abs_mask));
            let ax1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a1), abs_mask));
            let ay0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(b0), abs_mask));
            let ay1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(b1), abs_mask));
            mx = _mm512_max_pd(mx, ax0);
            mx1 = _mm512_max_pd(mx1, ax1);
            my = _mm512_max_pd(my, ay0);
            my1 = _mm512_max_pd(my1, ay1);
            step(&mut xp0, &mut xc0, a0, a0);
            step(&mut xp1, &mut xc1, a1, a1);
            step(&mut yp0, &mut yc0, b0, b0);
            step(&mut yp1, &mut yc1, b1, b1);
            step(&mut dp0, &mut dc0, a0, b0);
            step(&mut dp1, &mut dc1, a1, b1);
            i += 16;
        }
        if i + 8 <= n {
            let a0 = _mm512_loadu_pd(px.add(i));
            let b0 = _mm512_loadu_pd(py.add(i));
            let ax0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a0), abs_mask));
            let ay0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(b0), abs_mask));
            mx = _mm512_max_pd(mx, ax0);
            my = _mm512_max_pd(my, ay0);
            step(&mut xp0, &mut xc0, a0, a0);
            step(&mut yp0, &mut yc0, b0, b0);
            step(&mut dp0, &mut dc0, a0, b0);
            i += 8;
        }
        mx = _mm512_max_pd(mx, mx1);
        my = _mm512_max_pd(my, my1);
        merge(&mut xp0, &mut xc0, xp1, xc1);
        merge(&mut yp0, &mut yc0, yp1, yc1);
        merge(&mut dp0, &mut dc0, dp1, dc1);
    } else {
        let a0 = _mm512_loadu_pd(px);
        let b0 = _mm512_loadu_pd(py);
        let ax0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a0), abs_mask));
        let ay0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(b0), abs_mask));
        mx = _mm512_max_pd(mx, ax0);
        my = _mm512_max_pd(my, ay0);
        step(&mut xp0, &mut xc0, a0, a0);
        step(&mut yp0, &mut yc0, b0, b0);
        step(&mut dp0, &mut dc0, a0, b0);
        i = 8;
    }
    let mut max_x = horiz_max(mx);
    let mut max_y = horiz_max(my);
    let acc_x = reduce_m512_sum2(xp0, xc0);
    let acc_y = reduce_m512_sum2(yp0, yc0);
    let acc_d = reduce_m512_sum2(dp0, dc0);
    let mut sx = acc_x.raw_sum();
    let mut cx = acc_x.raw_comp();
    let mut sy = acc_y.raw_sum();
    let mut cy = acc_y.raw_comp();
    let mut sd = acc_d.raw_sum();
    let mut cd = acc_d.raw_comp();
    if i < n {
        let rem = n - i;
        let (hx, rx) = tail_products_sq512(px, i, n);
        let (hy, ry) = tail_products_sq512(py, i, n);
        for k in 0..rem {
            let a = *px.add(i + k);
            let b = *py.add(i + k);
            bump(&mut max_x, a);
            bump(&mut max_y, b);
            let (tx, qx) = two_sum(sx, hx[k]);
            sx = tx;
            cx += qx + rx[k];
            let (ty, qy) = two_sum(sy, hy[k]);
            sy = ty;
            cy += qy + ry[k];
            let h = a * b;
            let r = a.mul_add(b, -h);
            let (td, qd) = two_sum(sd, h);
            sd = td;
            cd += qd + r;
        }
    }
    FusedParts {
        max_x,
        sum_x: Sum2::from_parts(sx, cx),
        max_y,
        sum_y: Sum2::from_parts(sy, cy),
        dot: Sum2::from_parts(sd, cd),
    }
}

// ============================================================================
// 2. Kahan Sec.12: Singularity-Free Vector Angles (2 * atan2)
// ============================================================================

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn chord_pass_safe_avx512(
    x: &[f64],
    y: &[f64],
    inv_nx: f64,
    inv_ny: f64,
) -> (f64, Sum2, f64, Sum2) {
    use core::arch::x86_64::{
        __m512d, _mm512_add_pd, _mm512_and_si512, _mm512_castpd_si512, _mm512_castsi512_pd,
        _mm512_fmsub_pd, _mm512_loadu_pd, _mm512_max_pd, _mm512_mul_pd, _mm512_set1_epi64,
        _mm512_set1_pd, _mm512_setzero_pd, _mm512_storeu_pd, _mm512_sub_pd,
    };

    #[inline(always)]
    unsafe fn sq_step(p: &mut __m512d, c: &mut __m512d, a: __m512d) {
        unsafe {
            let h = _mm512_mul_pd(a, a);
            let r = _mm512_fmsub_pd(a, a, h);
            let t = _mm512_add_pd(*p, h);
            let z = _mm512_sub_pd(t, *p);
            let q = _mm512_add_pd(_mm512_sub_pd(*p, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
            *c = _mm512_add_pd(*c, _mm512_add_pd(q, r));
            *p = t;
        }
    }

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let abs_mask = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);
    let sx = _mm512_set1_pd(inv_nx);
    let sy = _mm512_set1_pd(inv_ny);
    let mut pd = _mm512_setzero_pd();
    let mut cd = _mm512_setzero_pd();
    let mut ps = _mm512_setzero_pd();
    let mut cs = _mm512_setzero_pd();
    let mut md = _mm512_setzero_pd();
    let mut ms = _mm512_setzero_pd();

    let mut i = 0usize;
    while i + 8 <= n {
        let ui = _mm512_mul_pd(unsafe { _mm512_loadu_pd(px.add(i)) }, sx);
        let vi = _mm512_mul_pd(unsafe { _mm512_loadu_pd(py.add(i)) }, sy);
        let d = _mm512_sub_pd(ui, vi);
        let s = _mm512_add_pd(ui, vi);
        let abs_d = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(d), abs_mask));
        let abs_s = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(s), abs_mask));
        md = _mm512_max_pd(md, abs_d);
        ms = _mm512_max_pd(ms, abs_s);
        unsafe {
            sq_step(&mut pd, &mut cd, d);
            sq_step(&mut ps, &mut cs, s);
        }
        i += 8;
    }

    let mut mda = [0.0_f64; 8];
    let mut msa = [0.0_f64; 8];
    let mut pda = [0.0_f64; 8];
    let mut cda = [0.0_f64; 8];
    let mut psa = [0.0_f64; 8];
    let mut csa = [0.0_f64; 8];
    unsafe {
        _mm512_storeu_pd(mda.as_mut_ptr(), md);
        _mm512_storeu_pd(msa.as_mut_ptr(), ms);
        _mm512_storeu_pd(pda.as_mut_ptr(), pd);
        _mm512_storeu_pd(cda.as_mut_ptr(), cd);
        _mm512_storeu_pd(psa.as_mut_ptr(), ps);
        _mm512_storeu_pd(csa.as_mut_ptr(), cs);
    }

    if i + 4 <= n {
        for k in 0..4 {
            let ui = unsafe { *px.add(i + k) } * inv_nx;
            let vi = unsafe { *py.add(i + k) } * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > mda[k] {
                mda[k] = ad;
            }
            if as_ > msa[k] {
                msa[k] = as_;
            }
            let hd = d * d;
            let rd = d.mul_add(d, -hd);
            let (td, qd) = two_sum(pda[k], hd);
            pda[k] = td;
            cda[k] += qd + rd;
            let hs = s * s;
            let rs = s.mul_add(s, -hs);
            let (ts, qs) = two_sum(psa[k], hs);
            psa[k] = ts;
            csa[k] += qs + rs;
        }
        i += 4;
    }

    let mut max_d = mda[0];
    let mut max_s = msa[0];
    for lane in 1..8 {
        if mda[lane] > max_d {
            max_d = mda[lane];
        }
        if msa[lane] > max_s {
            max_s = msa[lane];
        }
    }
    let d0 = reduce_lanes8(pda, cda);
    let s0 = reduce_lanes8(psa, csa);
    let mut sd = d0.raw_sum();
    let mut c_d = d0.raw_comp();
    let mut ss = s0.raw_sum();
    let mut c_s = s0.raw_comp();
    while i < n {
        let ui = unsafe { *px.add(i) } * inv_nx;
        let vi = unsafe { *py.add(i) } * inv_ny;
        let d = ui - vi;
        let s = ui + vi;
        let ad = d.abs();
        let as_ = s.abs();
        if ad > max_d {
            max_d = ad;
        }
        if as_ > max_s {
            max_s = as_;
        }
        let hd = d * d;
        let rd = d.mul_add(d, -hd);
        let (td, qd) = two_sum(sd, hd);
        sd = td;
        c_d += qd + rd;
        let hs = s * s;
        let rs = s.mul_add(s, -hs);
        let (ts, qs) = two_sum(ss, hs);
        ss = ts;
        c_s += qs + rs;
        i += 1;
    }
    (
        max_d,
        Sum2::from_parts(sd, c_d),
        max_s,
        Sum2::from_parts(ss, c_s),
    )
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn chord_pass_safe_avx2_fma(
    x: &[f64],
    y: &[f64],
    inv_nx: f64,
    inv_ny: f64,
) -> (f64, Sum2, f64, Sum2) {
    use core::arch::x86_64::{
        __m256d, _mm256_add_pd, _mm256_andnot_pd, _mm256_fmsub_pd, _mm256_loadu_pd, _mm256_max_pd,
        _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };

    #[inline(always)]
    unsafe fn sq_step(p: &mut __m256d, c: &mut __m256d, a: __m256d) {
        unsafe {
            let h = _mm256_mul_pd(a, a);
            let r = _mm256_fmsub_pd(a, a, h);
            let t = _mm256_add_pd(*p, h);
            let z = _mm256_sub_pd(t, *p);
            let q = _mm256_add_pd(_mm256_sub_pd(*p, _mm256_sub_pd(t, z)), _mm256_sub_pd(h, z));
            *c = _mm256_add_pd(*c, _mm256_add_pd(q, r));
            *p = t;
        }
    }

    #[inline(always)]
    unsafe fn merge_vec(p0: &mut __m256d, c0: &mut __m256d, p1: __m256d, c1: __m256d) {
        unsafe {
            let t = _mm256_add_pd(*p0, p1);
            let z = _mm256_sub_pd(t, *p0);
            let e = _mm256_add_pd(
                _mm256_sub_pd(*p0, _mm256_sub_pd(t, z)),
                _mm256_sub_pd(p1, z),
            );
            *c0 = _mm256_add_pd(*c0, _mm256_add_pd(e, c1));
            *p0 = t;
        }
    }

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let sign_mask = _mm256_set1_pd(-0.0);
    let sx = _mm256_set1_pd(inv_nx);
    let sy = _mm256_set1_pd(inv_ny);
    let mut pd0 = _mm256_setzero_pd();
    let mut cd0 = _mm256_setzero_pd();
    let mut ps0 = _mm256_setzero_pd();
    let mut cs0 = _mm256_setzero_pd();
    let mut md0 = _mm256_setzero_pd();
    let mut ms0 = _mm256_setzero_pd();

    let mut i = 0usize;
    if n >= 8 {
        let mut pd1 = _mm256_setzero_pd();
        let mut cd1 = _mm256_setzero_pd();
        let mut ps1 = _mm256_setzero_pd();
        let mut cs1 = _mm256_setzero_pd();
        let mut md1 = _mm256_setzero_pd();
        let mut ms1 = _mm256_setzero_pd();
        while i + 8 <= n {
            let ui0 = _mm256_mul_pd(unsafe { _mm256_loadu_pd(px.add(i)) }, sx);
            let vi0 = _mm256_mul_pd(unsafe { _mm256_loadu_pd(py.add(i)) }, sy);
            let ui1 = _mm256_mul_pd(unsafe { _mm256_loadu_pd(px.add(i + 4)) }, sx);
            let vi1 = _mm256_mul_pd(unsafe { _mm256_loadu_pd(py.add(i + 4)) }, sy);
            let d0 = _mm256_sub_pd(ui0, vi0);
            let s0 = _mm256_add_pd(ui0, vi0);
            let d1 = _mm256_sub_pd(ui1, vi1);
            let s1 = _mm256_add_pd(ui1, vi1);
            md0 = _mm256_max_pd(md0, _mm256_andnot_pd(sign_mask, d0));
            ms0 = _mm256_max_pd(ms0, _mm256_andnot_pd(sign_mask, s0));
            md1 = _mm256_max_pd(md1, _mm256_andnot_pd(sign_mask, d1));
            ms1 = _mm256_max_pd(ms1, _mm256_andnot_pd(sign_mask, s1));
            unsafe {
                sq_step(&mut pd0, &mut cd0, d0);
                sq_step(&mut ps0, &mut cs0, s0);
                sq_step(&mut pd1, &mut cd1, d1);
                sq_step(&mut ps1, &mut cs1, s1);
            }
            i += 8;
        }
        if i + 4 <= n {
            let ui0 = _mm256_mul_pd(unsafe { _mm256_loadu_pd(px.add(i)) }, sx);
            let vi0 = _mm256_mul_pd(unsafe { _mm256_loadu_pd(py.add(i)) }, sy);
            let d0 = _mm256_sub_pd(ui0, vi0);
            let s0 = _mm256_add_pd(ui0, vi0);
            md0 = _mm256_max_pd(md0, _mm256_andnot_pd(sign_mask, d0));
            ms0 = _mm256_max_pd(ms0, _mm256_andnot_pd(sign_mask, s0));
            unsafe {
                sq_step(&mut pd0, &mut cd0, d0);
                sq_step(&mut ps0, &mut cs0, s0);
            }
            i += 4;
        }
        md0 = _mm256_max_pd(md0, md1);
        ms0 = _mm256_max_pd(ms0, ms1);
        unsafe {
            merge_vec(&mut pd0, &mut cd0, pd1, cd1);
            merge_vec(&mut ps0, &mut cs0, ps1, cs1);
        }
    } else {
        let ui0 = _mm256_mul_pd(unsafe { _mm256_loadu_pd(px) }, sx);
        let vi0 = _mm256_mul_pd(unsafe { _mm256_loadu_pd(py) }, sy);
        let d0 = _mm256_sub_pd(ui0, vi0);
        let s0 = _mm256_add_pd(ui0, vi0);
        md0 = _mm256_max_pd(md0, _mm256_andnot_pd(sign_mask, d0));
        ms0 = _mm256_max_pd(ms0, _mm256_andnot_pd(sign_mask, s0));
        unsafe {
            sq_step(&mut pd0, &mut cd0, d0);
            sq_step(&mut ps0, &mut cs0, s0);
        }
        i = 4;
    }

    let mut mda = [0.0_f64; 4];
    let mut msa = [0.0_f64; 4];
    let mut pda = [0.0_f64; 4];
    let mut cda = [0.0_f64; 4];
    let mut psa = [0.0_f64; 4];
    let mut csa = [0.0_f64; 4];
    unsafe {
        _mm256_storeu_pd(mda.as_mut_ptr(), md0);
        _mm256_storeu_pd(msa.as_mut_ptr(), ms0);
        _mm256_storeu_pd(pda.as_mut_ptr(), pd0);
        _mm256_storeu_pd(cda.as_mut_ptr(), cd0);
        _mm256_storeu_pd(psa.as_mut_ptr(), ps0);
        _mm256_storeu_pd(csa.as_mut_ptr(), cs0);
    }

    let mut max_d = mda[0];
    let mut max_s = msa[0];
    for lane in 1..4 {
        if mda[lane] > max_d {
            max_d = mda[lane];
        }
        if msa[lane] > max_s {
            max_s = msa[lane];
        }
    }
    let d0 = reduce_lanes4(pda, cda);
    let s0 = reduce_lanes4(psa, csa);
    let mut sd = d0.raw_sum();
    let mut c_d = d0.raw_comp();
    let mut ss = s0.raw_sum();
    let mut c_s = s0.raw_comp();
    while i < n {
        let ui = unsafe { *px.add(i) } * inv_nx;
        let vi = unsafe { *py.add(i) } * inv_ny;
        let d = ui - vi;
        let s = ui + vi;
        let ad = d.abs();
        let as_ = s.abs();
        if ad > max_d {
            max_d = ad;
        }
        if as_ > max_s {
            max_s = as_;
        }
        let hd = d * d;
        let rd = d.mul_add(d, -hd);
        let (td, qd) = two_sum(sd, hd);
        sd = td;
        c_d += qd + rd;
        let hs = s * s;
        let rs = s.mul_add(s, -hs);
        let (ts, qs) = two_sum(ss, hs);
        ss = ts;
        c_s += qs + rs;
        i += 1;
    }
    (
        max_d,
        Sum2::from_parts(sd, c_d),
        max_s,
        Sum2::from_parts(ss, c_s),
    )
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn chord_pass_safe_neon(
    x: &[f64],
    y: &[f64],
    inv_nx: f64,
    inv_ny: f64,
) -> (f64, Sum2, f64, Sum2) {
    use core::arch::aarch64::{
        float64x2_t, vabsq_f64, vaddq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64, vmaxq_f64, vmulq_f64,
        vnegq_f64, vst1q_f64, vsubq_f64,
    };

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn sq_step(p: &mut float64x2_t, c: &mut float64x2_t, a: float64x2_t) {
        let h = vmulq_f64(a, a);
        let r = vfmaq_f64(vnegq_f64(h), a, a);
        let t = vaddq_f64(*p, h);
        let z = vsubq_f64(t, *p);
        let q = vaddq_f64(vsubq_f64(*p, vsubq_f64(t, z)), vsubq_f64(h, z));
        *c = vaddq_f64(*c, vaddq_f64(q, r));
        *p = t;
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn merge_vec(
        p0: &mut float64x2_t,
        c0: &mut float64x2_t,
        p1: float64x2_t,
        c1: float64x2_t,
    ) {
        let t = vaddq_f64(*p0, p1);
        let z = vsubq_f64(t, *p0);
        let e = vaddq_f64(vsubq_f64(*p0, vsubq_f64(t, z)), vsubq_f64(p1, z));
        *c0 = vaddq_f64(*c0, vaddq_f64(e, c1));
        *p0 = t;
    }

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let sx = vdupq_n_f64(inv_nx);
    let sy = vdupq_n_f64(inv_ny);
    let mut pd = [vdupq_n_f64(0.0); 2];
    let mut cd = [vdupq_n_f64(0.0); 2];
    let mut ps = [vdupq_n_f64(0.0); 2];
    let mut cs = [vdupq_n_f64(0.0); 2];
    let mut md = [vdupq_n_f64(0.0); 2];
    let mut ms = [vdupq_n_f64(0.0); 2];
    let mut i = 0usize;

    if n >= 8 {
        let mut pd_hi = [vdupq_n_f64(0.0); 2];
        let mut cd_hi = [vdupq_n_f64(0.0); 2];
        let mut ps_hi = [vdupq_n_f64(0.0); 2];
        let mut cs_hi = [vdupq_n_f64(0.0); 2];
        let mut md_hi = [vdupq_n_f64(0.0); 2];
        let mut ms_hi = [vdupq_n_f64(0.0); 2];
        while i + 8 <= n {
            for k in 0..2 {
                let ui0 = vmulq_f64(unsafe { vld1q_f64(px.add(i + 2 * k)) }, sx);
                let vi0 = vmulq_f64(unsafe { vld1q_f64(py.add(i + 2 * k)) }, sy);
                let ui1 = vmulq_f64(unsafe { vld1q_f64(px.add(i + 4 + 2 * k)) }, sx);
                let vi1 = vmulq_f64(unsafe { vld1q_f64(py.add(i + 4 + 2 * k)) }, sy);
                let d0 = vsubq_f64(ui0, vi0);
                let s0 = vaddq_f64(ui0, vi0);
                let d1 = vsubq_f64(ui1, vi1);
                let s1 = vaddq_f64(ui1, vi1);
                md[k] = vmaxq_f64(md[k], vabsq_f64(d0));
                ms[k] = vmaxq_f64(ms[k], vabsq_f64(s0));
                md_hi[k] = vmaxq_f64(md_hi[k], vabsq_f64(d1));
                ms_hi[k] = vmaxq_f64(ms_hi[k], vabsq_f64(s1));
                unsafe {
                    sq_step(&mut pd[k], &mut cd[k], d0);
                    sq_step(&mut ps[k], &mut cs[k], s0);
                    sq_step(&mut pd_hi[k], &mut cd_hi[k], d1);
                    sq_step(&mut ps_hi[k], &mut cs_hi[k], s1);
                }
            }
            i += 8;
        }
        if i + 4 <= n {
            for k in 0..2 {
                let ui0 = vmulq_f64(unsafe { vld1q_f64(px.add(i + 2 * k)) }, sx);
                let vi0 = vmulq_f64(unsafe { vld1q_f64(py.add(i + 2 * k)) }, sy);
                let d0 = vsubq_f64(ui0, vi0);
                let s0 = vaddq_f64(ui0, vi0);
                md[k] = vmaxq_f64(md[k], vabsq_f64(d0));
                ms[k] = vmaxq_f64(ms[k], vabsq_f64(s0));
                unsafe {
                    sq_step(&mut pd[k], &mut cd[k], d0);
                    sq_step(&mut ps[k], &mut cs[k], s0);
                }
            }
            i += 4;
        }
        for k in 0..2 {
            md[k] = vmaxq_f64(md[k], md_hi[k]);
            ms[k] = vmaxq_f64(ms[k], ms_hi[k]);
            unsafe {
                merge_vec(&mut pd[k], &mut cd[k], pd_hi[k], cd_hi[k]);
                merge_vec(&mut ps[k], &mut cs[k], ps_hi[k], cs_hi[k]);
            }
        }
    } else {
        for k in 0..2 {
            let ui0 = vmulq_f64(unsafe { vld1q_f64(px.add(2 * k)) }, sx);
            let vi0 = vmulq_f64(unsafe { vld1q_f64(py.add(2 * k)) }, sy);
            let d0 = vsubq_f64(ui0, vi0);
            let s0 = vaddq_f64(ui0, vi0);
            md[k] = vmaxq_f64(md[k], vabsq_f64(d0));
            ms[k] = vmaxq_f64(ms[k], vabsq_f64(s0));
            unsafe {
                sq_step(&mut pd[k], &mut cd[k], d0);
                sq_step(&mut ps[k], &mut cs[k], s0);
            }
        }
        i = 4;
    }

    md[0] = vmaxq_f64(md[0], md[1]);
    ms[0] = vmaxq_f64(ms[0], ms[1]);
    let (pd1, cd1, ps1, cs1) = (pd[1], cd[1], ps[1], cs[1]);
    unsafe {
        merge_vec(&mut pd[0], &mut cd[0], pd1, cd1);
        merge_vec(&mut ps[0], &mut cs[0], ps1, cs1);
    }
    let mut mda = [0.0_f64; 2];
    let mut msa = [0.0_f64; 2];
    let mut pda = [0.0_f64; 2];
    let mut cda = [0.0_f64; 2];
    let mut psa = [0.0_f64; 2];
    let mut csa = [0.0_f64; 2];
    unsafe {
        vst1q_f64(mda.as_mut_ptr(), md[0]);
        vst1q_f64(msa.as_mut_ptr(), ms[0]);
        vst1q_f64(pda.as_mut_ptr(), pd[0]);
        vst1q_f64(cda.as_mut_ptr(), cd[0]);
        vst1q_f64(psa.as_mut_ptr(), ps[0]);
        vst1q_f64(csa.as_mut_ptr(), cs[0]);
    }
    let mut max_d = if mda[1] > mda[0] { mda[1] } else { mda[0] };
    let mut max_s = if msa[1] > msa[0] { msa[1] } else { msa[0] };
    let mut diff_sq = Sum2::from_parts(pda[0], cda[0]);
    diff_sq.join(Sum2::from_parts(pda[1], cda[1]));
    let mut sum_sq = Sum2::from_parts(psa[0], csa[0]);
    sum_sq.join(Sum2::from_parts(psa[1], csa[1]));
    while i < n {
        let ui = unsafe { *px.add(i) } * inv_nx;
        let vi = unsafe { *py.add(i) } * inv_ny;
        let d = ui - vi;
        let s = ui + vi;
        let ad = d.abs();
        let as_ = s.abs();
        if ad > max_d {
            max_d = ad;
        }
        if as_ > max_s {
            max_s = as_;
        }
        diff_sq.step_prod(d, d);
        sum_sq.step_prod(s, s);
        i += 1;
    }
    (max_d, diff_sq, max_s, sum_sq)
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn chord_pass_safe_fma(
    x: &[f64],
    y: &[f64],
    inv_nx: f64,
    inv_ny: f64,
) -> (f64, Sum2, f64, Sum2) {
    let n = x.len();
    if n < 4 {
        let mut max_d = 0.0_f64;
        let mut max_s = 0.0_f64;
        let mut sd = 0.0_f64;
        let mut cd = 0.0_f64;
        let mut ss = 0.0_f64;
        let mut cs = 0.0_f64;
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            let ui = xi * inv_nx;
            let vi = yi * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            let hd = d * d;
            let rd = d.mul_add(d, -hd);
            let (td, qd) = two_sum(sd, hd);
            sd = td;
            cd += qd + rd;
            let hs = s * s;
            let rs = s.mul_add(s, -hs);
            let (ts, qs) = two_sum(ss, hs);
            ss = ts;
            cs += qs + rs;
        }
        return (
            max_d,
            Sum2::from_parts(sd, cd),
            max_s,
            Sum2::from_parts(ss, cs),
        );
    }
    if n < 8 {
        let mut max_d = 0.0_f64;
        let mut max_s = 0.0_f64;
        let mut pd = [0.0_f64; 4];
        let mut cd = [0.0_f64; 4];
        let mut ps = [0.0_f64; 4];
        let mut cs = [0.0_f64; 4];
        for k in 0..4 {
            let ui = x[k] * inv_nx;
            let vi = y[k] * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            let hd = d * d;
            let rd = d.mul_add(d, -hd);
            let (td, qd) = two_sum(pd[k], hd);
            pd[k] = td;
            cd[k] += qd + rd;
            let hs = s * s;
            let rs = s.mul_add(s, -hs);
            let (ts, qs) = two_sum(ps[k], hs);
            ps[k] = ts;
            cs[k] += qs + rs;
        }
        let d0 = reduce_lanes4(pd, cd);
        let s0 = reduce_lanes4(ps, cs);
        let mut sd = d0.raw_sum();
        let mut c_d = d0.raw_comp();
        let mut ss = s0.raw_sum();
        let mut c_s = s0.raw_comp();
        for i in 4..n {
            let ui = x[i] * inv_nx;
            let vi = y[i] * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            let hd = d * d;
            let rd = d.mul_add(d, -hd);
            let (td, qd) = two_sum(sd, hd);
            sd = td;
            c_d += qd + rd;
            let hs = s * s;
            let rs = s.mul_add(s, -hs);
            let (ts, qs) = two_sum(ss, hs);
            ss = ts;
            c_s += qs + rs;
        }
        return (
            max_d,
            Sum2::from_parts(sd, c_d),
            max_s,
            Sum2::from_parts(ss, c_s),
        );
    }
    let mut max_d = 0.0_f64;
    let mut max_s = 0.0_f64;
    let mut pd = [0.0_f64; 8];
    let mut cd = [0.0_f64; 8];
    let mut ps = [0.0_f64; 8];
    let mut cs = [0.0_f64; 8];
    let mut i = 0usize;
    while i + 8 <= n {
        for k in 0..8 {
            let ui = x[i + k] * inv_nx;
            let vi = y[i + k] * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            let hd = d * d;
            let rd = d.mul_add(d, -hd);
            let (td, qd) = two_sum(pd[k], hd);
            pd[k] = td;
            cd[k] += qd + rd;
            let hs = s * s;
            let rs = s.mul_add(s, -hs);
            let (ts, qs) = two_sum(ps[k], hs);
            ps[k] = ts;
            cs[k] += qs + rs;
        }
        i += 8;
    }
    if i + 4 <= n {
        for k in 0..4 {
            let ui = x[i + k] * inv_nx;
            let vi = y[i + k] * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            let hd = d * d;
            let rd = d.mul_add(d, -hd);
            let (td, qd) = two_sum(pd[k], hd);
            pd[k] = td;
            cd[k] += qd + rd;
            let hs = s * s;
            let rs = s.mul_add(s, -hs);
            let (ts, qs) = two_sum(ps[k], hs);
            ps[k] = ts;
            cs[k] += qs + rs;
        }
        i += 4;
    }
    let d0 = reduce_lanes8(pd, cd);
    let s0 = reduce_lanes8(ps, cs);
    let mut sd = d0.raw_sum();
    let mut c_d = d0.raw_comp();
    let mut ss = s0.raw_sum();
    let mut c_s = s0.raw_comp();
    while i < n {
        let ui = x[i] * inv_nx;
        let vi = y[i] * inv_ny;
        let d = ui - vi;
        let s = ui + vi;
        let ad = d.abs();
        let as_ = s.abs();
        if ad > max_d {
            max_d = ad;
        }
        if as_ > max_s {
            max_s = as_;
        }
        let hd = d * d;
        let rd = d.mul_add(d, -hd);
        let (td, qd) = two_sum(sd, hd);
        sd = td;
        c_d += qd + rd;
        let hs = s * s;
        let rs = s.mul_add(s, -hs);
        let (ts, qs) = two_sum(ss, hs);
        ss = ts;
        c_s += qs + rs;
        i += 1;
    }
    (
        max_d,
        Sum2::from_parts(sd, c_d),
        max_s,
        Sum2::from_parts(ss, c_s),
    )
}

#[inline]
fn chord_pass_safe_scalar(
    x: &[f64],
    y: &[f64],
    inv_nx: f64,
    inv_ny: f64,
) -> (f64, Sum2, f64, Sum2) {
    let n = x.len();
    if n < 4 {
        let mut max_d = 0.0_f64;
        let mut max_s = 0.0_f64;
        let mut diff_sq = Sum2::new();
        let mut sum_sq = Sum2::new();
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            let ui = xi * inv_nx;
            let vi = yi * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            diff_sq.step_prod(d, d);
            sum_sq.step_prod(s, s);
        }
        return (max_d, diff_sq, max_s, sum_sq);
    }
    if n < 8 {
        let mut max_d = 0.0_f64;
        let mut max_s = 0.0_f64;
        let mut pd = [0.0_f64; 4];
        let mut cd = [0.0_f64; 4];
        let mut ps = [0.0_f64; 4];
        let mut cs = [0.0_f64; 4];
        for k in 0..4 {
            let ui = x[k] * inv_nx;
            let vi = y[k] * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            let (hd, rd) = two_prod_fma(d, d);
            let (td, qd) = two_sum(pd[k], hd);
            pd[k] = td;
            cd[k] += qd + rd;
            let (hs, rs) = two_prod_fma(s, s);
            let (ts, qs) = two_sum(ps[k], hs);
            ps[k] = ts;
            cs[k] += qs + rs;
        }
        let mut diff_sq = reduce_lanes4(pd, cd);
        let mut sum_sq = reduce_lanes4(ps, cs);
        for i in 4..n {
            let ui = x[i] * inv_nx;
            let vi = y[i] * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            diff_sq.step_prod(d, d);
            sum_sq.step_prod(s, s);
        }
        return (max_d, diff_sq, max_s, sum_sq);
    }
    let mut max_d = 0.0_f64;
    let mut max_s = 0.0_f64;
    let mut pd = [0.0_f64; 8];
    let mut cd = [0.0_f64; 8];
    let mut ps = [0.0_f64; 8];
    let mut cs = [0.0_f64; 8];
    let mut i = 0usize;
    while i + 8 <= n {
        for k in 0..8 {
            let ui = x[i + k] * inv_nx;
            let vi = y[i + k] * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            let (hd, rd) = two_prod_fma(d, d);
            let (td, qd) = two_sum(pd[k], hd);
            pd[k] = td;
            cd[k] += qd + rd;
            let (hs, rs) = two_prod_fma(s, s);
            let (ts, qs) = two_sum(ps[k], hs);
            ps[k] = ts;
            cs[k] += qs + rs;
        }
        i += 8;
    }
    if i + 4 <= n {
        for k in 0..4 {
            let ui = x[i + k] * inv_nx;
            let vi = y[i + k] * inv_ny;
            let d = ui - vi;
            let s = ui + vi;
            let ad = d.abs();
            let as_ = s.abs();
            if ad > max_d {
                max_d = ad;
            }
            if as_ > max_s {
                max_s = as_;
            }
            let (hd, rd) = two_prod_fma(d, d);
            let (td, qd) = two_sum(pd[k], hd);
            pd[k] = td;
            cd[k] += qd + rd;
            let (hs, rs) = two_prod_fma(s, s);
            let (ts, qs) = two_sum(ps[k], hs);
            ps[k] = ts;
            cs[k] += qs + rs;
        }
        i += 4;
    }
    let mut diff_sq = reduce_lanes8(pd, cd);
    let mut sum_sq = reduce_lanes8(ps, cs);
    while i < n {
        let ui = x[i] * inv_nx;
        let vi = y[i] * inv_ny;
        let d = ui - vi;
        let s = ui + vi;
        let ad = d.abs();
        let as_ = s.abs();
        if ad > max_d {
            max_d = ad;
        }
        if as_ > max_s {
            max_s = as_;
        }
        diff_sq.step_prod(d, d);
        sum_sq.step_prod(s, s);
        i += 1;
    }
    (max_d, diff_sq, max_s, sum_sq)
}

/// Zero-allocation Blue-scaled rescan for underflowing chord norms (`||u +/- v||_2 < 2^-420`),
/// preventing angles within `~1.5e-154` of `0` or `pi` from flushing to `0.0`.
#[cold]
fn chord_norm_rescan_safe(
    x: &[f64],
    y: &[f64],
    inv_nx: f64,
    inv_ny: f64,
    max_c: f64,
    is_sum: bool,
) -> f64 {
    let exp_c = frexp_exp(max_c);
    let mut acc = Sum2::new();
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let ui = xi * inv_nx;
        let vi = yi * inv_ny;
        let c = if is_sum { ui + vi } else { ui - vi };
        let cs = ldexp_f64(c, -exp_c);
        acc.step_prod(cs, cs);
    }
    ldexp_f64(sqrt_f64(acc.value().max(0.0)), exp_c)
}

#[cold]
fn chord_norms_extreme(x: &[f64], y: &[f64], nx: f64, ny: f64) -> (f64, f64) {
    let ex = frexp_exp(nx);
    let ey = frexp_exp(ny);
    let ux_scale = 1.0 / ldexp_f64(nx, -ex);
    let uy_scale = 1.0 / ldexp_f64(ny, -ey);

    let mut max_d = 0.0_f64;
    let mut max_s = 0.0_f64;
    let mut diff_sq = Sum2::new();
    let mut sum_sq = Sum2::new();
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let ui = ldexp_f64(xi, -ex) * ux_scale;
        let vi = ldexp_f64(yi, -ey) * uy_scale;
        let d = ui - vi;
        let s = ui + vi;
        let ad = d.abs();
        let as_ = s.abs();
        if ad > max_d {
            max_d = ad;
        }
        if as_ > max_s {
            max_s = as_;
        }
        diff_sq.step_prod(d, d);
        sum_sq.step_prod(s, s);
    }
    let nd = if max_d == 0.0 {
        0.0
    } else if max_d >= NORM_SAFE_MIN {
        sqrt_f64(diff_sq.value().max(0.0))
    } else {
        let exp_d = frexp_exp(max_d);
        let mut acc = Sum2::new();
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            let ui = ldexp_f64(xi, -ex) * ux_scale;
            let vi = ldexp_f64(yi, -ey) * uy_scale;
            let cs = ldexp_f64(ui - vi, -exp_d);
            acc.step_prod(cs, cs);
        }
        ldexp_f64(sqrt_f64(acc.value().max(0.0)), exp_d)
    };
    let ns = if max_s == 0.0 {
        0.0
    } else if max_s >= NORM_SAFE_MIN {
        sqrt_f64(sum_sq.value().max(0.0))
    } else {
        let exp_s = frexp_exp(max_s);
        let mut acc = Sum2::new();
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            let ui = ldexp_f64(xi, -ex) * ux_scale;
            let vi = ldexp_f64(yi, -ey) * uy_scale;
            let cs = ldexp_f64(ui + vi, -exp_s);
            acc.step_prod(cs, cs);
        }
        ldexp_f64(sqrt_f64(acc.value().max(0.0)), exp_s)
    };
    (nd, ns)
}

#[inline]
fn chord_from_norms(x: &[f64], y: &[f64], nx: f64, ny: f64) -> Option<(f64, f64)> {
    if !(nx > 0.0 && nx.is_finite() && ny > 0.0 && ny.is_finite()) {
        return None;
    }
    if !(NORM_SAFE_MIN..=NORM_SAFE_MAX).contains(&nx)
        || !(NORM_SAFE_MIN..=NORM_SAFE_MAX).contains(&ny)
    {
        return Some(chord_norms_extreme(x, y, nx, ny));
    }
    let inv_nx = 1.0 / nx;
    let inv_ny = 1.0 / ny;

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    let (max_d, diff_sq, max_s, sum_sq) =
        if x.len() >= 8 && std::is_x86_feature_detected!("avx512f") {
            // Safety: runtime check confirmed AVX-512F.
            unsafe { chord_pass_safe_avx512(x, y, inv_nx, inv_ny) }
        } else if x.len() >= 4
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            // Safety: runtime check confirmed AVX2 + FMA.
            unsafe { chord_pass_safe_avx2_fma(x, y, inv_nx, inv_ny) }
        } else {
            #[cfg(not(target_feature = "fma"))]
            if std::is_x86_feature_detected!("fma") {
                // Safety: runtime check confirmed FMA.
                unsafe { chord_pass_safe_fma(x, y, inv_nx, inv_ny) }
            } else {
                chord_pass_safe_scalar(x, y, inv_nx, inv_ny)
            }
            #[cfg(target_feature = "fma")]
            {
                chord_pass_safe_scalar(x, y, inv_nx, inv_ny)
            }
        };
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let (max_d, diff_sq, max_s, sum_sq) = if x.len() >= 4 {
        unsafe { chord_pass_safe_neon(x, y, inv_nx, inv_ny) }
    } else {
        chord_pass_safe_scalar(x, y, inv_nx, inv_ny)
    };
    #[cfg(not(any(
        all(feature = "std", target_arch = "x86_64"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    let (max_d, diff_sq, max_s, sum_sq) = chord_pass_safe_scalar(x, y, inv_nx, inv_ny);

    let nd = if max_d == 0.0 {
        0.0
    } else if max_d >= NORM_SAFE_MIN {
        sqrt_f64(diff_sq.value().max(0.0))
    } else {
        chord_norm_rescan_safe(x, y, inv_nx, inv_ny, max_d, false)
    };
    let ns = if max_s == 0.0 {
        0.0
    } else if max_s >= NORM_SAFE_MIN {
        sqrt_f64(sum_sq.value().max(0.0))
    } else {
        chord_norm_rescan_safe(x, y, inv_nx, inv_ny, max_s, true)
    };
    Some((nd, ns))
}

/// Kahan `Mindless.pdf` Sec.12 singularity-free angle in `[0, pi]` between vectors `x` and `y`:
///
/// `theta = 2 * atan2(|| u - v ||_2, || u + v ||_2)` where `u = x / ||x||_2`, `v = y / ||y||_2`.
///
/// Unlike `acos(dot(x, y) / (||x|| ||y||))` (which loses half its significant bits
/// near `0` and `pi`, collapsing `1e-8 rad` to `0.0`), this preserves full 53-bit
/// precision down to `~1e-308 rad` (with zero-allocation Blue rescaling whenever a
/// chord norm underflows `2^-420`) and never overflows or underflows for extreme norms.
/// Returns `NaN` if `x.len() != y.len()`, either vector is zero, or any element is `NaN`.
#[must_use]
pub fn angle_rad(x: &[f64], y: &[f64]) -> f64 {
    angle_rad_with_norms(x, y).0
}

/// Body of [`angle3`]. The norms, the chords and the arctangent share one
/// frame, with the operations of the general path in the same order.
#[inline(always)]
fn angle3_inline<const FUSED: bool>(
    x: &[f64; 3],
    y: &[f64; 3],
    acute: bool,
) -> Option<(f64, f64, f64)> {
    let norm = |v: &[f64; 3]| {
        let (maxv, acc) = blue_norm2_pass_scalar(v);
        finish_fast(maxv, acc).filter(|n| (NORM_SAFE_MIN..=NORM_SAFE_MAX).contains(n))
    };
    let (nx, ny) = (norm(x)?, norm(y)?);
    let (max_d, diff_sq, max_s, sum_sq) = chord_pass_safe_scalar(x, y, 1.0 / nx, 1.0 / ny);
    if max_d < NORM_SAFE_MIN || max_s < NORM_SAFE_MIN {
        return None;
    }
    let nd = sqrt_f64(diff_sq.value().max(0.0));
    let ns = sqrt_f64(sum_sq.value().max(0.0));
    let (num, den) = if acute && nd > ns { (ns, nd) } else { (nd, ns) };
    Some((2.0 * atan2_inline::<FUSED>(num, den), nx, ny))
}

fma_dispatch! {
    /// Angle of two space vectors with both norms. `None` leaves a zero, a
    /// non-finite value, an extreme norm and a vanishing chord to the general path.
    pub fn angle3(x: &[f64; 3], y: &[f64; 3], acute: bool) -> Option<(f64, f64, f64)> {
        fused => angle3_inline::<true>(x, y, acute),
        other => angle3_inline::<false>(x, y, acute),
    }
}

/// [`angle3`] for slices of length 3.
#[inline(always)]
fn angle3_slices(x: &[f64], y: &[f64], acute: bool) -> Option<(f64, f64, f64)> {
    match (x.try_into(), y.try_into()) {
        (Ok(x), Ok(y)) => angle3(x, y, acute),
        _ => None,
    }
}

/// Angle in radians together with both input Euclidean norms.
///
/// The angle matches [`angle_rad`]. Each norm matches [`blue_norm2`] on that
/// input. A length mismatch yields three NaNs.
#[must_use]
pub fn angle_rad_with_norms(x: &[f64], y: &[f64]) -> (f64, f64, f64) {
    if x.len() != y.len() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if let Some(result) = angle3_slices(x, y, false) {
        return result;
    }
    let nx = blue_norm2(x);
    let ny = blue_norm2(y);
    if x.is_empty() {
        return (f64::NAN, nx, ny);
    }
    let angle = match chord_from_norms(x, y, nx, ny) {
        Some((nd, ns)) => 2.0 * atan2_certified(nd, ns),
        None => f64::NAN,
    };
    (angle, nx, ny)
}

/// Unsigned acute axis angle in `[0, pi/2]` between unsigned directions `x` and `y`
/// (e.g., Dimer / Lanczos minimum-mode convergence checks).
///
/// Computes `min(angle_rad(x, y), angle_rad(x, -y))` without losing precision near `0`,
/// including tiny angles below `1.5e-154` rad.
#[must_use]
pub fn acute_angle_rad(x: &[f64], y: &[f64]) -> f64 {
    acute_angle_rad_with_norms(x, y).0
}

/// Acute angle in radians together with both input Euclidean norms.
///
/// The angle matches [`acute_angle_rad`]. Each norm matches [`blue_norm2`]
/// on that input. A length mismatch yields three NaNs.
#[must_use]
pub fn acute_angle_rad_with_norms(x: &[f64], y: &[f64]) -> (f64, f64, f64) {
    if x.len() != y.len() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if let Some(result) = angle3_slices(x, y, true) {
        return result;
    }
    let nx = blue_norm2(x);
    let ny = blue_norm2(y);
    if x.is_empty() {
        return (f64::NAN, nx, ny);
    }
    let angle = match chord_from_norms(x, y, nx, ny) {
        Some((nd, ns)) => {
            // The smaller chord is the acute angle between unsigned directions.
            let (num, den) = if nd <= ns { (nd, ns) } else { (ns, nd) };
            2.0 * atan2_certified(num, den)
        }
        None => f64::NAN,
    };
    (angle, nx, ny)
}

// ============================================================================
// 3. Knyazev & Argentati (SIAM SISC 2002): Principal Subspace Angles
// ============================================================================

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn axpy_comp_col_fma(sum: &mut [f64], comp: &mut [f64], a_col: &[f64], scale: f64) {
    for ((s, c), &ai) in sum.iter_mut().zip(comp.iter_mut()).zip(a_col.iter()) {
        let p = ai * scale;
        let ep = ai.mul_add(scale, -p);
        let (t, es) = two_sum(*s, p);
        *s = t;
        *c += es + ep;
    }
}

#[inline]
fn axpy_comp_col(sum: &mut [f64], comp: &mut [f64], a_col: &[f64], scale: f64) {
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    if std::is_x86_feature_detected!("fma") {
        // Safety: runtime check confirmed hardware FMA.
        unsafe { axpy_comp_col_fma(sum, comp, a_col, scale) };
        return;
    }
    for ((s, c), &ai) in sum.iter_mut().zip(comp.iter_mut()).zip(a_col.iter()) {
        let (p, ep) = two_prod_fma(ai, scale);
        let (t, es) = two_sum(*s, p);
        *s = t;
        *c += es + ep;
    }
}

/// One-sided Hestenes Jacobi SVD singular values of a column-major `m x k` matrix.
///
/// Operates directly on the columns of `cols` without forming the Gram matrix
/// `A^T A`, preserving full 53-bit precision for tiny singular values even when
/// another singular value is `O(1)`. Returns singular values sorted descending.
fn one_sided_jacobi_svals_desc(mut cols: Vec<f64>, m: usize, k: usize) -> Vec<f64> {
    if k == 0 {
        return Vec::new();
    }
    if k == 1 {
        return vec![blue_norm2(&cols)];
    }
    let max_sweeps = 64;
    for _ in 0..max_sweeps {
        let mut converged = true;
        for p in 0..k {
            for q in (p + 1)..k {
                let np = blue_norm2(&cols[p * m..(p + 1) * m]);
                let nq = blue_norm2(&cols[q * m..(q + 1) * m]);
                if np == 0.0 || nq == 0.0 {
                    continue;
                }
                let scale = np.max(nq);
                let (app, aqq, apq, thresh) = if (NORM_SAFE_MIN..=NORM_SAFE_MAX).contains(&scale) {
                    let cp = &cols[p * m..(p + 1) * m];
                    let cq = &cols[q * m..(q + 1) * m];
                    (dot2(cp, cp), dot2(cq, cq), dot2(cp, cq), 1e-15 * np * nq)
                } else {
                    let exp = frexp_exp(scale);
                    let mut sp = Sum2::new();
                    let mut sq = Sum2::new();
                    let mut spq = Sum2::new();
                    for r in 0..m {
                        let vp = ldexp_f64(cols[p * m + r], -exp);
                        let vq = ldexp_f64(cols[q * m + r], -exp);
                        sp.step_prod(vp, vp);
                        sq.step_prod(vq, vq);
                        spq.step_prod(vp, vq);
                    }
                    let np_s = ldexp_f64(np, -exp);
                    let nq_s = ldexp_f64(nq, -exp);
                    (sp.value(), sq.value(), spq.value(), 1e-15 * np_s * nq_s)
                };
                if apq.abs() <= thresh {
                    continue;
                }
                converged = false;
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau.abs() > 1e150 {
                    0.5 / tau
                } else if tau >= 0.0 {
                    1.0 / (tau + sqrt_f64(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + sqrt_f64(1.0 + tau * tau))
                };
                let c = 1.0 / sqrt_f64(1.0 + t * t);
                let s = t * c;
                let (left, right) = cols.split_at_mut(q * m);
                let cp = &mut left[p * m..(p + 1) * m];
                let cq = &mut right[..m];
                for (vp, vq) in cp.iter_mut().zip(cq.iter_mut()) {
                    let op = *vp;
                    let oq = *vq;
                    *vp = c * op - s * oq;
                    *vq = s * op + c * oq;
                }
            }
        }
        if converged {
            break;
        }
    }
    let mut svals: Vec<f64> = (0..k)
        .map(|j| blue_norm2(&cols[j * m..(j + 1) * m]))
        .collect();
    svals.sort_by(|x, y| y.total_cmp(x));
    svals
}

/// Principal angles in `[0, pi/2]` (ascending order) between two orthonormal
/// column-major bases `q_a` (`m x pa`) and `q_b` (`m x pb`) using the
/// Knyazev--Argentati sine/cosine hybrid (SIAM SISC 2002, DOI: `10.1137/S1064827500377332`).
///
/// Uses direct one-sided Jacobi SVD on `M = Q_A^T Q_B` (`cos(theta)`) and on the
/// orthogonal residual `R = Q_B - Q_A M` (`sin(theta)`), without squaring into
/// normal-equation Gram matrices, so tiny angles down to `1e-16 rad` keep full
/// precision even alongside `O(1)` principal angles.
#[must_use]
pub fn subspace_angles_rad(q_a: &[f64], q_b: &[f64], m: usize, pa: usize, pb: usize) -> Vec<f64> {
    if m == 0 || pa == 0 || pb == 0 || q_a.len() != m * pa || q_b.len() != m * pb {
        return Vec::new();
    }
    // Ensure pa >= pb by swapping references if needed
    let (a, b, ka, kb) = if pa >= pb {
        (q_a, q_b, pa, pb)
    } else {
        (q_b, q_a, pb, pa)
    };
    // 1. M = Q_A^T Q_B (ka x kb, column-major: M(i, j) at j * ka + i) via SIMD dot2
    let mut mat_m = vec![0.0_f64; ka * kb];
    for j in 0..kb {
        let bj = &b[j * m..(j + 1) * m];
        for i in 0..ka {
            mat_m[j * ka + i] = dot2(&a[i * m..(i + 1) * m], bj);
        }
    }
    // 2. Orthogonal residual R = Q_B - Q_A M (m x kb, column-major) via unit-stride compensated AXPY
    let mut res = vec![0.0_f64; m * kb];
    let mut comp = vec![0.0_f64; m];
    for j in 0..kb {
        let rcol = &mut res[j * m..(j + 1) * m];
        rcol.copy_from_slice(&b[j * m..(j + 1) * m]);
        comp.fill(0.0);
        for i in 0..ka {
            let scale = -mat_m[j * ka + i];
            axpy_comp_col(rcol, &mut comp, &a[i * m..(i + 1) * m], scale);
        }
        for (dst, &c) in rcol.iter_mut().zip(comp.iter()) {
            *dst += c;
        }
    }
    // 3. Direct singular values of M (descending cos) and R (ascending sin)
    let cos_vals = one_sided_jacobi_svals_desc(mat_m, ka, kb);
    let mut sin_vals = one_sided_jacobi_svals_desc(res, m, kb);
    sin_vals.reverse();

    let mut angles = Vec::with_capacity(kb);
    for idx in 0..kb {
        let cv = cos_vals[idx].clamp(0.0, 1.0);
        let sv = sin_vals[idx].clamp(0.0, 1.0);
        let theta = if cv >= FRAC_1_SQRT_2 {
            // Small angle (<= pi/4): use sin(theta) directly for full precision
            asin_certified(sv)
        } else {
            // Large angle (> pi/4): use cos(theta) directly
            acos_certified(cv)
        };
        angles.push(theta);
    }
    angles.sort_by(|x, y| x.total_cmp(y));
    angles
}

// ============================================================================
// 4. Machler (2012) & Kahan Sec.6/Sec.8: log1mexp, log_sinh_positive, asinc
// ============================================================================

/// `ln(1 - exp(-a))` as an unevaluated sum, for finite `a > 0`.
#[inline(always)]
fn log1mexp_dd(a: f64) -> (f64, f64) {
    // ln(1 - q) rounds to -q once q = exp(-a) < 2^-64.
    if a > 45.0 {
        return (-exp_inline(-a), 0.0);
    }
    if a <= LN2_HI {
        let (m, m_lo) = expm1_dd(-a);
        let (hi, lo) = ln_dd(-m);
        return (hi, lo + m_lo / m);
    }
    let (q, q_lo) = exp_fine_dd(-a);
    ln1p_dd(-q, -q_lo)
}

/// Body of [`log1mexp`].
#[inline(always)]
fn log1mexp_inline(a: f64) -> f64 {
    if a.is_nan() || a < 0.0 {
        return f64::NAN;
    }
    if a == 0.0 {
        return f64::NEG_INFINITY;
    }
    if a.is_infinite() {
        return 0.0;
    }
    let (hi, lo) = log1mexp_dd(a);
    hi + lo
}

fma_dispatch! {
    /// Cancellation-free `ln(1 - exp(-a))` for `a > 0` (Machler 2012).
    ///
    /// Switches at `a = ln(2)` between `ln(-expm1(-a))` and `ln1p(-exp(-a))`, both in
    /// double-double. The largest error found is `0.502 ULP`.
    pub fn log1mexp(a: f64) -> f64 => log1mexp_inline;
}

struct Log1mExp;

impl Kernel<1> for Log1mExp {
    #[inline(always)]
    fn covers<L: Lanes>(a: L) -> bool {
        a.sub_bits(45.0_f64.to_bits() + 1)
            .and_not(a.sub_bits(LOG1MEXP_FIRST.to_bits()))
            .all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes + TableLanes>(a: L) -> [L; 1] {
        let (hi, lo) = log1mexp_dd_lanes(a);
        [hi + lo]
    }
    #[inline(always)]
    fn scalar(a: f64) -> [f64; 1] {
        [log1mexp(a)]
    }
    #[inline(always)]
    fn repairs_uncovered_lanes() -> bool {
        true
    }
    #[inline(always)]
    fn lane_in_domain(x: f64) -> bool {
        Self::covers(x)
    }
}

/// `2^-1000`. From here on `1 - exp(-a)` is a normal number.
const LOG1MEXP_FIRST: f64 = f64::from_bits(0x0170_0000_0000_0000);

/// `out[i] = log1mexp(a[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them, and on several threads with the
/// `par` feature. An element outside `[2^-1000, 45]` runs the scalar kernel.
///
/// # Panics
/// If the slices differ in length.
pub fn log1mexp_slice(a: &[f64], out: &mut [f64]) {
    crate::shared::for_pairs(a, out, 3.0, |a, out| map_slice::<Log1mExp, 1>(a, [out]));
}

/// Body of [`log_sinh_positive`].
#[inline(always)]
fn log_sinh_positive_inline(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    // exp(-2x) < 2^-66 above 23.
    let (l, l_lo) = if x > 23.0 {
        (0.0, 0.0)
    } else {
        log1mexp_dd(2.0 * x)
    };
    let (s, s_lo) = two_sum(x, -LN2_HI);
    let (t, t_lo) = two_sum(s, l);
    t + (t_lo + (s_lo + (l_lo - LN2_LO)))
}

fma_dispatch! {
    /// Cancellation- and overflow-free `ln(sinh(x))` for `x > 0`.
    ///
    /// Sums `x + ln(1 - exp(-2x)) - ln(2)` in double-double, so `sinh(x)` never
    /// overflows. The result crosses zero at `asinh(1) = 0.8814`, where only its
    /// absolute error is small. The largest error found outside `[0.85, 0.92)` is
    /// `0.501 ULP`.
    pub fn log_sinh_positive(x: f64) -> f64 => log_sinh_positive_inline;
}

/// Cancellation-free `asinc(x) = arccos(x) / sqrt((1 - x)(1 + x))` on `(-1, 1]`.
///
/// Eliminates both `(1 - x*x)` cancellation near `x = -1` and the `0/0`
/// removable singularity at `x = 1` (using a degree-9 Horner expansion for `x >= 0.97`).
#[inline]
#[must_use]
pub fn asinc_certified(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if x == -1.0 {
        return f64::INFINITY;
    }
    if x >= 0.97 {
        let y = x - 1.0;
        // Horner form of Taylor expansion around x = 1 (max truncation error < 2e-17 on [0.97, 1])
        1.0 + y
            * (-1.0 / 3.0
                + y * (2.0 / 15.0
                    + y * (-2.0 / 35.0
                        + y * (8.0 / 315.0
                            + y * (-8.0 / 693.0
                                + y * (16.0 / 3003.0
                                    + y * (-16.0 / 6435.0
                                        + y * (128.0 / 109395.0 - y * (128.0 / 230945.0)))))))))
    } else {
        acos_certified(x) / sqrt_f64((1.0 - x) * (1.0 + x))
    }
}

/// Exact analytic derivative `d/dx [arccos(x) / sqrt(1 - x^2)]` on `(-1, 1]`.
///
/// Replaces noisy finite-difference approximations (`h = 1e-6`) with the exact
/// closed form `(x * asinc(x) - 1) / ((1 - x)(1 + x))` for `x < 0.97` and the
/// exact differentiated degree-9 Taylor series for `x >= 0.97` (`-1/3` at `x = 1`).
#[inline]
#[must_use]
pub fn asinc_deriv_certified(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x >= 0.97 {
        let y = x - 1.0;
        -1.0 / 3.0
            + y * (4.0 / 15.0
                + y * (-6.0 / 35.0
                    + y * (32.0 / 315.0
                        + y * (-40.0 / 693.0
                            + y * (96.0 / 3003.0
                                + y * (-112.0 / 6435.0
                                    + y * (1024.0 / 109395.0 - y * (1152.0 / 230945.0))))))))
    } else {
        let a = asinc_certified(x);
        (x * a - 1.0) / ((1.0 - x) * (1.0 + x))
    }
}

// ============================================================================
// 5. Chan, Golub & LeVeque (1983): Single-Pass & Parallel Variance
// ============================================================================

/// Numerically stable Welford / Chan--Golub--LeVeque sufficient statistics `(count, mean, m2)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WelfordState {
    pub count: u64,
    pub mean: f64,
    /// Sum of squared deviations `sum_i (x_i - mean)^2 >= 0`.
    pub m2: f64,
}

/// `x`, or zero if `x` is negative. A NaN stays NaN, which `x.max(0.0)` would turn into zero.
#[inline]
fn clamp_negative(x: f64) -> f64 {
    if x < 0.0 { 0.0 } else { x }
}

impl WelfordState {
    /// Empty accumulator.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Push one observation using Welford's cancellation-free recurrence.
    #[inline]
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    /// Population variance `m2 / n` (`>= 0`, `0.0` when `n == 0`, `NaN` for a NaN observation).
    #[inline]
    #[must_use]
    pub fn variance_pop(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            clamp_negative(self.m2 / (self.count as f64))
        }
    }

    /// Unbiased sample variance `m2 / (n - 1)` (`>= 0`, `NaN` when `n < 2`).
    #[inline]
    #[must_use]
    pub fn variance_sample(&self) -> f64 {
        if self.count < 2 {
            f64::NAN
        } else {
            clamp_negative(self.m2 / ((self.count - 1) as f64))
        }
    }
}

impl Default for WelfordState {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute rank-invariant, cancellation-free `(count, mean, m2)` over `xs`.
///
/// Uses an exact [`ReproAcc`] shifted double-double mean anchored at `min(xs)` and exact
/// centered squared deviations on finite inputs, falling back to [`WelfordState::push`] when
/// inputs overflow the superaccumulator or include infinities.
#[must_use]
pub fn welford_stats(xs: &[f64]) -> WelfordState {
    let fallback = || {
        let mut st = WelfordState::new();
        for &x in xs {
            st.push(x);
        }
        st
    };

    if xs.is_empty() {
        return WelfordState::new();
    }
    let mut x0 = f64::INFINITY;
    for &x in xs {
        if x.is_nan() {
            return WelfordState {
                count: xs.len() as u64,
                mean: f64::NAN,
                m2: f64::NAN,
            };
        }
        if !x.is_finite() {
            return fallback();
        }
        if x < x0 {
            x0 = x;
        }
    }
    if xs.len() == 1 {
        return WelfordState {
            count: 1,
            mean: xs[0],
            m2: 0.0,
        };
    }

    let nd = xs.len() as f64;
    let mut num = ReproAcc::new();
    for &x in xs {
        let (d_hi, d_lo) = two_sum(x, -x0);
        if !d_hi.is_finite() {
            return fallback();
        }
        num.add(d_hi);
        num.add(d_lo);
    }
    let shift0 = num.finalize() / nd;
    if !shift0.is_finite() {
        return fallback();
    }
    let mean0 = two_sum(x0, shift0);
    if !mean0.0.is_finite() || !mean0.1.is_finite() {
        return fallback();
    }

    let mut rem = ReproAcc::new();
    for &x in xs {
        let d = crate::special::dd_add((x, 0.0), (-mean0.0, -mean0.1));
        if !d.0.is_finite() {
            return fallback();
        }
        rem.add(d.0);
        rem.add(d.1);
    }
    let corr = rem.finalize() / nd;
    let mean_dd = if corr.is_finite() {
        crate::special::dd_add(mean0, (corr, 0.0))
    } else {
        mean0
    };

    let mut m2_acc = ReproAcc::new();
    for &x in xs {
        let d = crate::special::dd_add((x, 0.0), (-mean_dd.0, -mean_dd.1));
        let sq = crate::special::dd_mul(d, d);
        if !sq.0.is_finite() {
            return fallback();
        }
        m2_acc.add(sq.0);
        m2_acc.add(sq.1);
    }
    let m2 = m2_acc.finalize();
    if !m2.is_finite() {
        return fallback();
    }
    WelfordState {
        count: xs.len() as u64,
        mean: mean_dd.0 + mean_dd.1,
        m2: clamp_negative(m2),
    }
}

/// Chan--Golub--LeVeque (1983) parallel variance merger for two disjoint blocks `a` and `b`.
///
/// Guaranteed non-negative `m2` and avoids `sum_sq / n - mean^2` catastrophic cancellation!
#[inline]
#[must_use]
pub fn chan_merge(a: WelfordState, b: WelfordState) -> WelfordState {
    if a.count == 0 {
        return b;
    }
    if b.count == 0 {
        return a;
    }
    let na = a.count as f64;
    let nb = b.count as f64;
    let n = na + nb;
    let delta = b.mean - a.mean;
    let mean = a.mean + delta * (nb / n);
    let m2 = a.m2 + b.m2 + delta * delta * (na * nb / n);
    WelfordState {
        count: a.count + b.count,
        mean,
        m2: clamp_negative(m2),
    }
}

/// Weighted online sufficient statistics via West (1979) and Chan--Golub--LeVeque parallel merge.
///
/// Tracks `count`, total weight `w_sum = sum_i w_i`, sum of squared weights
/// `w_sum2 = sum_i w_i^2`, weighted mean, and weighted squared deviation
/// `m2 = sum_i w_i (x_i - mean)^2 >= 0` without `sum_sq - sum^2 / n` cancellation.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightedWelfordState {
    pub count: u64,
    pub w_sum: f64,
    pub w_sum2: f64,
    pub mean: f64,
    pub m2: f64,
}

impl WeightedWelfordState {
    /// Empty weighted accumulator.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            w_sum: 0.0,
            w_sum2: 0.0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Push one weighted observation `(x, w)` using West's (1979) cancellation-free recurrence.
    ///
    /// A zero weight with a finite `x` is ignored. A negative or non-finite weight or a NaN
    /// observation poisons the accumulator to NaN.
    #[inline]
    pub fn push(&mut self, x: f64, w: f64) {
        if w.is_nan() || w < 0.0 || !w.is_finite() || x.is_nan() {
            self.w_sum = f64::NAN;
            self.w_sum2 = f64::NAN;
            self.mean = f64::NAN;
            self.m2 = f64::NAN;
            return;
        }
        if w == 0.0 {
            return;
        }
        self.count += 1;
        if self.w_sum == 0.0 {
            self.w_sum = w;
            self.w_sum2 = w * w;
            self.mean = x;
            self.m2 = 0.0;
            return;
        }
        let w_new = self.w_sum + w;
        self.w_sum2 += w * w;
        let delta = x - self.mean;
        let r = w / w_new;
        let step = delta * r;
        self.mean += step;
        self.m2 = clamp_negative(self.m2 + self.w_sum * delta * step);
        self.w_sum = w_new;
    }

    /// Weighted population variance `m2 / w_sum` (`0.0` when `w_sum == 0.0`).
    #[inline]
    #[must_use]
    pub fn variance_pop(&self) -> f64 {
        if self.w_sum == 0.0 {
            0.0
        } else {
            clamp_negative(self.m2 / self.w_sum)
        }
    }

    /// Reliability-weighted unbiased variance `m2 / (w_sum - w_sum2 / w_sum)` (`NaN` when
    /// `count < 2` or the effective denominator is non-positive).
    ///
    /// For equal positive weights this equals `m2 / (n - 1)`, matching [`WelfordState::variance_sample`].
    #[inline]
    #[must_use]
    pub fn variance_reliability(&self) -> f64 {
        if self.count < 2 || self.w_sum.is_nan() || self.w_sum <= 0.0 {
            return f64::NAN;
        }
        let denom = self.w_sum - self.w_sum2 / self.w_sum;
        if denom.is_nan() || denom <= 0.0 {
            f64::NAN
        } else {
            clamp_negative(self.m2 / denom)
        }
    }

    /// Kish effective sample size `w_sum^2 / w_sum2` (`0.0` when `w_sum2 == 0.0`).
    #[inline]
    #[must_use]
    pub fn effective_sample_size(&self) -> f64 {
        if self.w_sum2 == 0.0 {
            0.0
        } else if !self.w_sum.is_finite() || !self.w_sum2.is_finite() {
            f64::NAN
        } else {
            (self.w_sum / self.w_sum2) * self.w_sum
        }
    }

    /// Standard error of the weighted mean `sqrt(variance_reliability / effective_sample_size)`.
    #[inline]
    #[must_use]
    pub fn standard_error(&self) -> f64 {
        let n_eff = self.effective_sample_size();
        let var = self.variance_reliability();
        if n_eff.is_nan() || n_eff <= 0.0 || var.is_nan() {
            f64::NAN
        } else {
            sqrt_f64(var / n_eff)
        }
    }
}

impl Default for WeightedWelfordState {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute rank-invariant, cancellation-free weighted sufficient statistics over `(xs, ws)`.
///
/// Uses an exact [`ReproAcc`] shifted double-double weighted mean and exact centered weighted
/// squared deviations on finite inputs, falling back to [`WeightedWelfordState::push`] when
/// inputs poison or overflow the superaccumulator window.
///
/// # Panics
/// Panics if `xs.len() != ws.len()`.
#[must_use]
pub fn weighted_welford_stats(xs: &[f64], ws: &[f64]) -> WeightedWelfordState {
    assert_eq!(
        xs.len(),
        ws.len(),
        "weighted_welford_stats: slice lengths differ"
    );
    let fallback = || {
        let mut st = WeightedWelfordState::new();
        for (&x, &w) in xs.iter().zip(ws.iter()) {
            st.push(x, w);
        }
        st
    };

    let mut count = 0_u64;
    let mut w_acc = ReproAcc::new();
    let mut w2_acc = ReproAcc::new();
    let mut anchor: Option<f64> = None;
    for (&x, &w) in xs.iter().zip(ws.iter()) {
        if w.is_nan() || w < 0.0 || !w.is_finite() || x.is_nan() {
            return WeightedWelfordState {
                count,
                w_sum: f64::NAN,
                w_sum2: f64::NAN,
                mean: f64::NAN,
                m2: f64::NAN,
            };
        }
        if w == 0.0 {
            continue;
        }
        if !x.is_finite() {
            return fallback();
        }
        if anchor.is_none() {
            anchor = Some(x);
        }
        count += 1;
        w_acc.add(w);
        w2_acc.add_prod(w, w);
    }
    let Some(x0) = anchor else {
        return WeightedWelfordState::new();
    };
    let w_sum = w_acc.finalize();
    let w_sum2 = w2_acc.finalize();
    if !w_sum.is_finite() || w_sum <= 0.0 || !w_sum2.is_finite() {
        return fallback();
    }

    // Pass 1: shifted double-double weighted mean `x0 + sum(w_i * (x_i - x0)) / w_sum`.
    let mut num = ReproAcc::new();
    for (&x, &w) in xs.iter().zip(ws.iter()) {
        if w == 0.0 {
            continue;
        }
        let (d_hi, d_lo) = two_sum(x, -x0);
        if !d_hi.is_finite() {
            return fallback();
        }
        num.add_prod(w, d_hi);
        num.add_prod(w, d_lo);
    }
    let shift0 = num.finalize() / w_sum;
    if !shift0.is_finite() {
        return fallback();
    }
    let mean0 = two_sum(x0, shift0);
    if !mean0.0.is_finite() || !mean0.1.is_finite() {
        return fallback();
    }

    // One compensated refinement pass so `mean_dd` is accurate to ~106 bits regardless of offset.
    let mut rem = ReproAcc::new();
    for (&x, &w) in xs.iter().zip(ws.iter()) {
        if w == 0.0 {
            continue;
        }
        let d = crate::special::dd_add((x, 0.0), (-mean0.0, -mean0.1));
        if !d.0.is_finite() {
            return fallback();
        }
        rem.add_prod(w, d.0);
        rem.add_prod(w, d.1);
    }
    let corr = rem.finalize() / w_sum;
    let mean_dd = if corr.is_finite() {
        crate::special::dd_add(mean0, (corr, 0.0))
    } else {
        mean0
    };

    // Pass 2: exact weighted sum of squared deviations `sum(w_i * (x_i - mean_dd)^2)`.
    let mut m2_acc = ReproAcc::new();
    for (&x, &w) in xs.iter().zip(ws.iter()) {
        if w == 0.0 {
            continue;
        }
        let d = crate::special::dd_add((x, 0.0), (-mean_dd.0, -mean_dd.1));
        let sq = crate::special::dd_mul(d, d);
        if !sq.0.is_finite() {
            return fallback();
        }
        m2_acc.add_prod(w, sq.0);
        m2_acc.add_prod(w, sq.1);
    }
    let m2 = m2_acc.finalize();
    if !m2.is_finite() {
        return fallback();
    }
    WeightedWelfordState {
        count,
        w_sum,
        w_sum2,
        mean: mean_dd.0 + mean_dd.1,
        m2: clamp_negative(m2),
    }
}

/// Chan--Golub--LeVeque parallel merge for two disjoint [`WeightedWelfordState`] blocks.
#[inline]
#[must_use]
pub fn weighted_chan_merge(
    a: WeightedWelfordState,
    b: WeightedWelfordState,
) -> WeightedWelfordState {
    if a.count == 0 && a.w_sum == 0.0 {
        return b;
    }
    if b.count == 0 && b.w_sum == 0.0 {
        return a;
    }
    let w_new = a.w_sum + b.w_sum;
    let delta = b.mean - a.mean;
    let frac_b = b.w_sum / w_new;
    let mean = a.mean + delta * frac_b;
    let m2 = a.m2 + b.m2 + delta * delta * (a.w_sum * frac_b);
    WeightedWelfordState {
        count: a.count + b.count,
        w_sum: w_new,
        w_sum2: a.w_sum2 + b.w_sum2,
        mean,
        m2: clamp_negative(m2),
    }
}

/// Summary of one Flyvbjerg--Petersen blocking transformation level (J. Chem. Phys. 91, 461, 1989).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockingLevel {
    pub block_size: usize,
    pub n_blocks: usize,
    pub mean: f64,
    pub variance: f64,
    pub se: f64,
    pub se_uncertainty: f64,
}

/// Compute all Flyvbjerg--Petersen blocking levels over `xs` using cancellation-free Welford
/// variance at every level (never `sum_sq - sum^2 / n`).
#[must_use]
pub fn flyvbjerg_petersen_blocking(xs: &[f64]) -> Vec<BlockingLevel> {
    if xs.len() < 2 {
        return Vec::new();
    }
    let mut levels = Vec::new();
    let mut cur: Vec<f64> = xs.to_vec();
    let mut block_size = 1usize;
    while cur.len() >= 2 {
        let st = welford_stats(&cur);
        let n = cur.len();
        let var = st.variance_sample();
        let se = sqrt_f64(var / (n as f64));
        let se_uncertainty = se / sqrt_f64(2.0 * ((n - 1) as f64));
        levels.push(BlockingLevel {
            block_size,
            n_blocks: n,
            mean: st.mean,
            variance: var,
            se,
            se_uncertainty,
        });
        let pairs = n / 2;
        if pairs < 2 {
            break;
        }
        let mut next = Vec::with_capacity(pairs);
        for i in 0..pairs {
            let a = cur[2 * i];
            let b = cur[2 * i + 1];
            let s = a + b;
            next.push(if s.is_finite() {
                0.5 * s
            } else {
                0.5 * a + 0.5 * b
            });
        }
        cur = next;
        block_size = block_size.saturating_mul(2);
    }
    levels
}

/// Exact binary exponent `e` such that `x * 2^{-e} in [1.0, 2.0)` for finite `x > 0.0`.
#[inline]
fn positive_binary_exp(x: f64) -> i32 {
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased > 0 {
        biased - 1023
    } else {
        let mant = bits & ((1_u64 << 52) - 1);
        (63 - mant.leading_zeros() as i32) - 1074
    }
}

/// Compute all weighted Flyvbjerg--Petersen blocking levels over `(xs, ws)` using the ratio-estimator
/// variance `scatter / W^2 * n / (n - 1)` where `scatter = sum_i (w_i * (x_i - mean))^2`,
/// with exact power-of-two weight/deviation scaling and double-double shifted mean so neither
/// large offsets (`1e9 + delta`) nor extreme scales (`1e-300 .. 1e300`) suffer cancellation,
/// overflow, or underflow.
///
/// # Panics
/// Panics if `xs.len() != ws.len()`.
#[must_use]
pub fn flyvbjerg_petersen_weighted_blocking(xs: &[f64], ws: &[f64]) -> Vec<BlockingLevel> {
    assert_eq!(
        xs.len(),
        ws.len(),
        "flyvbjerg_petersen_weighted_blocking: slice lengths differ"
    );
    if xs.len() < 2 {
        return Vec::new();
    }
    let mut max_w = 0.0_f64;
    let mut valid = true;
    for (&x, &w) in xs.iter().zip(ws.iter()) {
        if !x.is_finite() || !w.is_finite() || w <= 0.0 {
            valid = false;
            break;
        }
        if w > max_w {
            max_w = w;
        }
    }
    if !valid || max_w <= 0.0 || !max_w.is_finite() {
        return vec![BlockingLevel {
            block_size: 1,
            n_blocks: xs.len(),
            mean: f64::NAN,
            variance: f64::NAN,
            se: f64::NAN,
            se_uncertainty: f64::NAN,
        }];
    }

    // Exact power-of-two normalization of weights: ratio-estimator statistics and weighted pair
    // merges are homogeneous of degree 0 in `ws`, so shifting exponents by `-w_exp` preserves
    // every mantissa bit while keeping `total` bounded in `[1.0, 2*n]`.
    let w_exp = positive_binary_exp(max_w);
    let mut cur_x: Vec<f64> = xs.to_vec();
    let mut cur_w: Vec<f64> = ws.iter().map(|&w| ldexp_f64(w, -w_exp)).collect();
    let mut levels = Vec::new();
    let mut block_size = 1usize;

    while cur_x.len() >= 2 {
        let n = cur_x.len();
        let mut w_acc = ReproAcc::new();
        for &w in &cur_w {
            w_acc.add(w);
        }
        let total = w_acc.finalize();
        if !total.is_finite() || total <= 0.0 {
            levels.push(BlockingLevel {
                block_size,
                n_blocks: n,
                mean: f64::NAN,
                variance: f64::NAN,
                se: f64::NAN,
                se_uncertainty: f64::NAN,
            });
            break;
        }

        // Exact shifted double-double weighted mean (cancellation-free on offset series).
        let x0 = cur_x[0];
        let mut num_acc = ReproAcc::new();
        let mut shift_finite = true;
        for (&x, &w) in cur_x.iter().zip(cur_w.iter()) {
            let (d_hi, d_lo) = two_sum(x, -x0);
            if !d_hi.is_finite() {
                shift_finite = false;
                break;
            }
            num_acc.add_prod(w, d_hi);
            num_acc.add_prod(w, d_lo);
        }
        let mean_dd = if shift_finite {
            let shift0 = num_acc.finalize() / total;
            if shift0.is_finite() {
                let m0 = two_sum(x0, shift0);
                if m0.0.is_finite() && m0.1.is_finite() {
                    let mut rem = ReproAcc::new();
                    let mut rem_ok = true;
                    for (&x, &w) in cur_x.iter().zip(cur_w.iter()) {
                        let d = crate::special::dd_add((x, 0.0), (-m0.0, -m0.1));
                        if !d.0.is_finite() {
                            rem_ok = false;
                            break;
                        }
                        rem.add_prod(w, d.0);
                        rem.add_prod(w, d.1);
                    }
                    let corr = if rem_ok { rem.finalize() / total } else { 0.0 };
                    if corr.is_finite() {
                        crate::special::dd_add(m0, (corr, 0.0))
                    } else {
                        m0
                    }
                } else {
                    (x0 + shift0, 0.0)
                }
            } else {
                let mut direct = ReproAcc::new();
                for (&x, &w) in cur_x.iter().zip(cur_w.iter()) {
                    direct.add_prod(w, x);
                }
                (direct.finalize() / total, 0.0)
            }
        } else {
            let mut direct = ReproAcc::new();
            for (&x, &w) in cur_x.iter().zip(cur_w.iter()) {
                direct.add_prod(w, x);
            }
            (direct.finalize() / total, 0.0)
        };
        let mean = mean_dd.0 + mean_dd.1;

        // Exact scaled ratio-estimator scatter `sum_i (w_i * (x_i - mean_dd))^2`.
        let mut max_wd = 0.0_f64;
        for (&x, &w) in cur_x.iter().zip(cur_w.iter()) {
            let d = crate::special::dd_add((x, 0.0), (-mean_dd.0, -mean_dd.1));
            let wd = if d.0.is_finite() {
                (w * d.0).abs()
            } else {
                (w * (0.5 * x - 0.5 * mean)).abs() * 2.0
            };
            if wd > max_wd {
                max_wd = wd;
            }
        }
        let nd = n as f64;
        let (variance, se, se_uncertainty) = if max_wd == 0.0 {
            (0.0, 0.0, 0.0)
        } else if !max_wd.is_finite() {
            (f64::NAN, f64::NAN, f64::NAN)
        } else {
            let wd_exp = positive_binary_exp(max_wd);
            let mut scatter_acc = ReproAcc::new();
            for (&x, &w) in cur_x.iter().zip(cur_w.iter()) {
                let d = crate::special::dd_add((x, 0.0), (-mean_dd.0, -mean_dd.1));
                let wd = crate::special::dd_mul((w, 0.0), d);
                let wds = (ldexp_f64(wd.0, -wd_exp), ldexp_f64(wd.1, -wd_exp));
                let sq = crate::special::dd_mul(wds, wds);
                scatter_acc.add(sq.0);
                scatter_acc.add(sq.1);
            }
            let scatter_scaled = clamp_negative(scatter_acc.finalize());
            let ratio_scale = nd / (nd - 1.0);
            let se_scaled = sqrt_f64(scatter_scaled * ratio_scale) / total;
            let se_val = ldexp_f64(se_scaled, wd_exp);
            let var_scaled = (scatter_scaled / (total * total)) * (nd * ratio_scale);
            let var_val = ldexp_f64(var_scaled, wd_exp.saturating_mul(2));
            let se_unc = se_val / sqrt_f64(2.0 * (nd - 1.0));
            (var_val, se_val, se_unc)
        };

        levels.push(BlockingLevel {
            block_size,
            n_blocks: n,
            mean,
            variance,
            se,
            se_uncertainty,
        });

        let pairs = n / 2;
        if pairs < 2 {
            break;
        }
        let mut next_x = Vec::with_capacity(pairs);
        let mut next_w = Vec::with_capacity(pairs);
        for i in 0..pairs {
            let w0 = cur_w[2 * i];
            let w1 = cur_w[2 * i + 1];
            let x0 = cur_x[2 * i];
            let x1 = cur_x[2 * i + 1];
            let pair_w = w0 + w1;
            let merged_x = if x0 == x1 {
                x0
            } else {
                let mut acc = ReproAcc::new();
                acc.add_prod(w0, x0);
                acc.add_prod(w1, x1);
                let num = acc.finalize();
                if num.is_finite() && pair_w.is_finite() {
                    num / pair_w
                } else {
                    (w0 / pair_w) * x0 + (w1 / pair_w) * x1
                }
            };
            next_x.push(merged_x);
            next_w.push(pair_w);
        }
        cur_x = next_x;
        cur_w = next_w;
        block_size = block_size.saturating_mul(2);
    }
    levels
}

/// Detect the White (1997) MSER-1 equilibration burn-in index `d in 0..=min(max_discard, n - 2)`
/// minimizing `M2(xs[d..n]) / (n - d)^2` in `O(n)` time via a cancellation-free reverse Welford
/// scan (never `sum_sq - sum^2 / k`).
///
/// On exact ties, prefers the smaller burn-in index `d`.
#[must_use]
pub fn mser_equilibration(xs: &[f64], max_discard: usize) -> EquilibrationResult {
    let n = xs.len();
    if n < 2 {
        return EquilibrationResult {
            burn_in: 0,
            n_eff: n,
            mean: if n == 1 { xs[0] } else { f64::NAN },
            variance: f64::NAN,
            se: f64::NAN,
        };
    }
    let max_d = max_discard.min(n - 2);
    let mut st = WelfordState::new();
    let mut best_mser = f64::INFINITY;
    let mut best = EquilibrationResult {
        burn_in: 0,
        n_eff: n,
        mean: f64::NAN,
        variance: f64::NAN,
        se: f64::NAN,
    };
    for d in (0..n).rev() {
        st.push(xs[d]);
        if d <= max_d && st.count >= 2 {
            let k = st.count as f64;
            let mser = st.m2 / (k * k);
            if mser.is_nan() {
                return EquilibrationResult {
                    burn_in: 0,
                    n_eff: n,
                    mean: f64::NAN,
                    variance: f64::NAN,
                    se: f64::NAN,
                };
            }
            // Reverse scan: `<=` prefers smaller burn-in on exact ties.
            if mser <= best_mser {
                best_mser = mser;
                let var = st.variance_sample();
                let se = sqrt_f64(var / k);
                best = EquilibrationResult {
                    burn_in: d,
                    n_eff: n - d,
                    mean: st.mean,
                    variance: var,
                    se,
                };
            }
        }
    }
    best
}

/// Select the certified Flyvbjerg--Petersen plateau error bar from `xs`.
///
/// Chooses the first blocking level with `n_blocks >= 4` whose next level's standard error no
/// longer exceeds `se + se_uncertainty`, falling back to the maximum-SE level among levels with
/// `n_blocks >= 4` (or the last available level for short series).
#[must_use]
pub fn flyvbjerg_petersen_certified_se(xs: &[f64]) -> BlockingLevel {
    let levels = flyvbjerg_petersen_blocking(xs);
    if levels.is_empty() {
        return BlockingLevel {
            block_size: 1,
            n_blocks: xs.len(),
            mean: if xs.is_empty() { f64::NAN } else { xs[0] },
            variance: f64::NAN,
            se: f64::NAN,
            se_uncertainty: f64::NAN,
        };
    }
    let usable_end = levels
        .iter()
        .rposition(|lv| lv.n_blocks >= 4)
        .map_or(levels.len(), |idx| idx + 1);
    let usable = &levels[..usable_end];
    for w in usable.windows(2) {
        if w[0].se.is_finite() && w[1].se.is_finite() && w[1].se <= w[0].se + w[0].se_uncertainty {
            return w[0];
        }
    }
    let mut best = usable[0];
    for &lv in &usable[1..] {
        if lv.se > best.se {
            best = lv;
        }
    }
    best
}

/// Certified suffix-scatter equilibration summary returned by [`suffix_scatter_equilibration`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EquilibrationResult {
    pub burn_in: usize,
    pub n_eff: usize,
    pub mean: f64,
    pub variance: f64,
    pub se: f64,
}

/// Detect the burn-in index `t` minimizing the suffix standard error of `xs[t..]` in `O(n)` time
/// using a reverse Welford scan (zero `sum_sq - sum^2 / n` cancellation).
///
/// Always retains at least `max(2, xs.len() / 4)` tail samples when `xs.len() >= 2`.
#[must_use]
pub fn suffix_scatter_equilibration(xs: &[f64]) -> EquilibrationResult {
    let n = xs.len();
    if n < 2 {
        return EquilibrationResult {
            burn_in: 0,
            n_eff: n,
            mean: if n == 1 { xs[0] } else { f64::NAN },
            variance: f64::NAN,
            se: f64::NAN,
        };
    }
    let min_tail = (n / 4).max(2).min(n);
    let max_burn = n - min_tail;
    let mut st = WelfordState::new();
    let mut best = EquilibrationResult {
        burn_in: 0,
        n_eff: n,
        mean: f64::NAN,
        variance: f64::NAN,
        se: f64::INFINITY,
    };
    for t in (0..n).rev() {
        st.push(xs[t]);
        if t <= max_burn && st.count >= 2 {
            let var = st.variance_sample();
            let se = sqrt_f64(var / (st.count as f64));
            if se.is_nan() {
                return EquilibrationResult {
                    burn_in: 0,
                    n_eff: n,
                    mean: f64::NAN,
                    variance: f64::NAN,
                    se: f64::NAN,
                };
            }
            // Reverse scan: `<=` prefers smaller burn-in on exact ties.
            if se <= best.se {
                best = EquilibrationResult {
                    burn_in: t,
                    n_eff: n - t,
                    mean: st.mean,
                    variance: var,
                    se,
                };
            }
        }
    }
    best
}

/// Rank-invariant, cancellation-free `L1` distance `sum_i |x_i - y_i|` using exact `two_sum`
/// differences and [`ReproAcc`].
///
/// # Panics
/// Panics if `x.len() != y.len()`.
#[must_use]
pub fn l1_distance_certified(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(
        x.len(),
        y.len(),
        "l1_distance_certified: slice lengths differ"
    );
    in_default(|| {
        let mut acc = ReproAcc::new();
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            if xi.is_nan() || yi.is_nan() {
                return f64::NAN;
            }
            if !xi.is_finite() || !yi.is_finite() {
                acc.add((xi - yi).abs());
                continue;
            }
            let (d, e) = two_sum(xi, -yi);
            if d.is_finite() {
                if d > 0.0 || (d == 0.0 && e >= 0.0) {
                    acc.add(d);
                    acc.add(e);
                } else {
                    acc.add(-d);
                    acc.add(-e);
                }
            } else {
                // `xi - yi` overflowed binary64: halve both terms exactly and accumulate twice.
                let (hd, he) = two_sum(0.5 * xi, -0.5 * yi);
                let (ad, ae) = if hd > 0.0 || (hd == 0.0 && he >= 0.0) {
                    (hd, he)
                } else {
                    (-hd, -he)
                };
                acc.add(ad);
                acc.add(ae);
                acc.add(ad);
                acc.add(ae);
            }
        }
        acc.finalize()
    })
}

/// Overflow/underflow-free, rank-invariant `L_p` norm `(sum_i |x_i|^p)^(1/p)` for any `p > 0`.
///
/// Uses exact max-scaling (with power-of-two subnormal pre-scaling), [`pow_certified`], and
/// [`ReproAcc`] so results are independent of summation order and thread count across the full
/// binary64 exponent range. Returns `NaN` for `p <= 0` or NaN inputs, `max |x_i|` for `p = +inf`,
/// exact `repro_sum(|x_i|)` for `p = 1`, and [`blue_norm2`] for `p = 2`.
#[must_use]
pub fn lp_norm_certified(x: &[f64], p: f64) -> f64 {
    if p.is_nan() || p <= 0.0 {
        return f64::NAN;
    }
    in_default(|| {
        let mut max_abs = 0.0_f64;
        let mut has_inf = false;
        for &v in x {
            if v.is_nan() {
                return f64::NAN;
            }
            let av = v.abs();
            if av.is_infinite() {
                has_inf = true;
            } else if av > max_abs {
                max_abs = av;
            }
        }
        if has_inf {
            return f64::INFINITY;
        }
        if max_abs == 0.0 {
            return 0.0;
        }
        if p.is_infinite() {
            return max_abs;
        }
        if p == 1.0 {
            let mut acc = ReproAcc::new();
            for &v in x {
                acc.add(v.abs());
            }
            return acc.finalize();
        }
        if p == 2.0 {
            return blue_norm2(x);
        }
        // Pre-scale subnormals by an exact power of two so `v_s / max_s` never underflows.
        let shift = if max_abs < f64::MIN_POSITIVE { 128 } else { 0 };
        let max_s = ldexp_f64(max_abs, shift);
        let mut acc = ReproAcc::new();
        for &v in x {
            let av = ldexp_f64(v.abs(), shift);
            if av != 0.0 {
                let ratio = av / max_s;
                acc.add(pow_certified(ratio, p));
            }
        }
        let sum = acc.finalize();
        let root = pow_certified(sum, 1.0 / p);
        ldexp_f64(max_s * root, -shift)
    })
}

/// Overflow/underflow-free, rank-invariant `L_p` distance `(sum_i |x_i - y_i|^p)^(1/p)` for `p > 0`.
///
/// # Panics
/// Panics if `x.len() != y.len()`.
#[must_use]
pub fn lp_distance_certified(x: &[f64], y: &[f64], p: f64) -> f64 {
    assert_eq!(
        x.len(),
        y.len(),
        "lp_distance_certified: slice lengths differ"
    );
    if p.is_nan() || p <= 0.0 {
        return f64::NAN;
    }
    if x.is_empty() {
        return 0.0;
    }
    if p == 1.0 {
        return l1_distance_certified(x, y);
    }
    in_default(|| {
        let mut max_d = 0.0_f64;
        let mut has_inf = false;
        let mut overflow_diff = false;
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            if xi.is_nan() || yi.is_nan() {
                return f64::NAN;
            }
            if !xi.is_finite() || !yi.is_finite() {
                if (xi - yi).is_nan() {
                    return f64::NAN;
                }
                has_inf = true;
            } else {
                let d = (xi - yi).abs();
                if !d.is_finite() {
                    overflow_diff = true;
                } else if d > max_d {
                    max_d = d;
                }
            }
        }
        if has_inf {
            return f64::INFINITY;
        }
        let shift = if overflow_diff { -2 } else { 0 };
        if overflow_diff {
            max_d = 0.0;
            for (&xi, &yi) in x.iter().zip(y.iter()) {
                let d = (ldexp_f64(xi, shift) - ldexp_f64(yi, shift)).abs();
                if d > max_d {
                    max_d = d;
                }
            }
        }
        if max_d == 0.0 {
            return 0.0;
        }
        if p.is_infinite() {
            return ldexp_f64(max_d, -shift);
        }
        let d_shift = if !overflow_diff && max_d < f64::MIN_POSITIVE {
            128
        } else {
            0
        };
        let total_shift = shift + d_shift;
        let max_ds = ldexp_f64(max_d, d_shift);
        let mut acc = ReproAcc::new();
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            let (d, e) = two_sum(ldexp_f64(xi, shift), -ldexp_f64(yi, shift));
            let ad = if d > 0.0 || (d == 0.0 && e >= 0.0) {
                ldexp_f64(d, d_shift) + ldexp_f64(e, d_shift)
            } else {
                -(ldexp_f64(d, d_shift) + ldexp_f64(e, d_shift))
            };
            if ad != 0.0 {
                let ratio = ad / max_ds;
                if p == 2.0 {
                    acc.add_prod(ratio, ratio);
                } else {
                    acc.add(pow_certified(ratio, p));
                }
            }
        }
        let sum = acc.finalize();
        let root = if p == 2.0 {
            sqrt_f64(sum)
        } else {
            pow_certified(sum, 1.0 / p)
        };
        ldexp_f64(max_ds * root, -total_shift)
    })
}

// ============================================================================
// 6. Higham, Pranesh & Zounon (SIAM SISC 2019): Two-Sided Ruiz Equilibration
// ============================================================================

/// Two-sided Ruiz `l_inf` diagonal equilibration (SIAM SISC 2019, `10.1137/18M1229511`),
/// returning `(dr, dc, iters)` where `iters` is the exact number of scaling passes applied
/// before `max_dev <= tol` or `max_iters` is reached.
///
/// A matrix with a NaN or an infinity has no such scaling. `a`, `dr` and `dc` are then all NaN,
/// and `iters` is 0.
#[must_use]
pub fn ruiz_equilibrate_with_iters(
    a: &mut [f64],
    m: usize,
    n: usize,
    max_iters: usize,
    tol: f64,
) -> (Vec<f64>, Vec<f64>, usize) {
    assert_eq!(a.len(), m * n, "ruiz_equilibrate: slice length mismatch");
    // Fewer entries, and shorter rows, do not repay a call for each walk.
    if n >= 16 && a.len() >= 24 {
        equilibrate::<true>(a, m, n, max_iters, tol)
    } else {
        equilibrate::<false>(a, m, n, max_iters, tol)
    }
}

/// [`ruiz_equilibrate_with_iters`], with the walks of [`ruiz_wide`] if `WIDE`.
/// It stays in the frame of its caller, because a matrix that is not finite returns at once.
#[inline(always)]
fn equilibrate<const WIDE: bool>(
    a: &mut [f64],
    m: usize,
    n: usize,
    max_iters: usize,
    tol: f64,
) -> (Vec<f64>, Vec<f64>, usize) {
    let mut dr = vec![1.0_f64; m];
    let mut dc = vec![1.0_f64; n];
    if m == 0 || n == 0 {
        return (dr, dc, 0);
    }
    if !a.iter().all(|v| v.is_finite()) {
        a.fill(f64::NAN);
        dr.fill(f64::NAN);
        dc.fill(f64::NAN);
        return (dr, dc, 0);
    }
    let mut r_inf = vec![0.0_f64; m];
    let mut c_inf = vec![0.0_f64; n];
    let mut iters = 0usize;

    for _ in 0..max_iters {
        r_inf.fill(0.0);
        c_inf.fill(0.0);
        if WIDE {
            ruiz_wide(RuizStep::Maxima, a, &mut r_inf, &mut c_inf);
        } else {
            for i in 0..m {
                let row = &a[i * n..(i + 1) * n];
                let mut rmax = 0.0_f64;
                for (j, &v) in row.iter().enumerate() {
                    let av = v.abs();
                    if av > rmax {
                        rmax = av;
                    }
                    if av > c_inf[j] {
                        c_inf[j] = av;
                    }
                }
                r_inf[i] = rmax;
            }
        }
        let mut max_dev = 0.0_f64;
        for &r in &r_inf {
            if r > 0.0 {
                let d = (1.0 - r).abs();
                if d > max_dev {
                    max_dev = d;
                }
            }
        }
        for &c in &c_inf {
            if c > 0.0 {
                let d = (1.0 - c).abs();
                if d > max_dev {
                    max_dev = d;
                }
            }
        }
        if max_dev <= tol {
            break;
        }
        iters += 1;
        for i in 0..m {
            let sr = if r_inf[i] > 0.0 {
                1.0 / sqrt_f64(r_inf[i])
            } else {
                1.0
            };
            dr[i] *= sr;
            r_inf[i] = sr;
        }
        for j in 0..n {
            let sc = if c_inf[j] > 0.0 {
                1.0 / sqrt_f64(c_inf[j])
            } else {
                1.0
            };
            dc[j] *= sc;
            c_inf[j] = sc;
        }
        if WIDE {
            ruiz_wide(RuizStep::Scale, a, &mut r_inf, &mut c_inf);
        } else {
            for i in 0..m {
                let sr = r_inf[i];
                let row = &mut a[i * n..(i + 1) * n];
                for (j, val) in row.iter_mut().enumerate() {
                    if *val != 0.0 {
                        // Multiply sequentially so tiny row+col norms cannot
                        // overflow `sr * c_inf[j]` to +inf (turning 0 into NaN).
                        *val = (*val * sr) * c_inf[j];
                    }
                }
            }
        }
    }
    (dr, dc, iters)
}

/// One of the two walks over the matrix in an equilibration step.
#[derive(Clone, Copy, PartialEq)]
enum RuizStep {
    /// Store the largest magnitudes of the rows, and raise `cols` to those of the columns.
    /// A NaN counts as nothing.
    Maxima,
    /// Multiply each entry by its row factor and then by its column factor.
    Scale,
}

/// Run `step` on `a`, a nonempty matrix with a row for each of `rows`, without a branch on each
/// entry and on the widest vectors of the CPU.
fn ruiz_wide(step: RuizStep, a: &mut [f64], rows: &mut [f64], cols: &mut [f64]) {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        #[target_feature(enable = "avx512f")]
        fn wide(step: RuizStep, a: &mut [f64], rows: &mut [f64], cols: &mut [f64]) {
            ruiz_walk(step, a, rows, cols);
        }
        #[target_feature(enable = "avx2")]
        fn half(step: RuizStep, a: &mut [f64], rows: &mut [f64], cols: &mut [f64]) {
            ruiz_walk(step, a, rows, cols);
        }
        if std::is_x86_feature_detected!("avx512f") {
            // Safety: the CPU has AVX-512F.
            return unsafe { wide(step, a, rows, cols) };
        }
        if std::is_x86_feature_detected!("avx2") {
            // Safety: the CPU has AVX2.
            return unsafe { half(step, a, rows, cols) };
        }
    }
    ruiz_walk(step, a, rows, cols);
}

/// Eight columns at a time, and the rest one by one.
#[inline(always)]
fn ruiz_walk(step: RuizStep, a: &mut [f64], rows: &mut [f64], cols: &mut [f64]) {
    const WIDE: usize = 8;
    let n = cols.len();
    let (cols, last) = cols.as_chunks_mut::<WIDE>();
    for (row, factor) in a.chunks_exact_mut(n).zip(rows) {
        let (row, tail) = row.as_chunks_mut::<WIDE>();
        match step {
            RuizStep::Maxima => {
                let mut top = [0.0_f64; WIDE];
                for (row, cols) in row.iter().zip(cols.iter_mut()) {
                    for lane in 0..WIDE {
                        let v = row[lane].abs();
                        top[lane] = if v > top[lane] { v } else { top[lane] };
                        cols[lane] = if v > cols[lane] { v } else { cols[lane] };
                    }
                }
                let larger = |high: f64, v: f64| if v > high { v } else { high };
                *factor = top.into_iter().fold(0.0, larger);
                for (v, col) in tail.iter().zip(last.iter_mut()) {
                    *factor = larger(*factor, v.abs());
                    *col = larger(*col, v.abs());
                }
            }
            RuizStep::Scale => {
                // A zero stays, because a factor can be infinite. One product after the other,
                // because the product of the two factors can overflow.
                let scaled = |v: f64, col: f64| if v != 0.0 { (v * *factor) * col } else { v };
                for (row, cols) in row.iter_mut().zip(cols.iter()) {
                    for lane in 0..WIDE {
                        row[lane] = scaled(row[lane], cols[lane]);
                    }
                }
                for (v, &col) in tail.iter_mut().zip(last.iter()) {
                    *v = scaled(*v, col);
                }
            }
        }
    }
}

/// Two-sided Ruiz `l_inf` diagonal equilibration (SIAM SISC 2019, `10.1137/18M1229511`)
/// on a **column-major** `m x n` matrix `a_cm` in place, returning `(dr, dc, iters)`.
///
/// Exploits the zero-copy transpose duality `(D_r A D_c)^T = D_c A^T D_r` so
/// column-major callers (Eigen, LAPACK, Fortran) walk `a_cm` in unit-stride
/// contiguous order without allocating or copying into a row-major temporary.
#[must_use]
pub fn ruiz_equilibrate_with_iters_colmajor(
    a_cm: &mut [f64],
    m: usize,
    n: usize,
    max_iters: usize,
    tol: f64,
) -> (Vec<f64>, Vec<f64>, usize) {
    assert_eq!(
        a_cm.len(),
        m * n,
        "ruiz_equilibrate_colmajor: slice length mismatch"
    );
    let (dc, dr, iters) = ruiz_equilibrate_with_iters(a_cm, n, m, max_iters, tol);
    (dr, dc, iters)
}

/// Two-sided Ruiz `l_inf` diagonal equilibration (SIAM SISC 2019, `10.1137/18M1229511`)
/// on a **column-major** `m x n` matrix `a_cm` in place to `A_eq = diag(dr) * A * diag(dc)`.
///
/// Returns `(dr, dc)` with zero intermediate matrix copies. A matrix with a NaN or an infinity
/// gives NaN in `a_cm`, `dr` and `dc`.
#[must_use]
pub fn ruiz_equilibrate_colmajor(
    a_cm: &mut [f64],
    m: usize,
    n: usize,
    max_iters: usize,
    tol: f64,
) -> (Vec<f64>, Vec<f64>) {
    let (dr, dc, _) = ruiz_equilibrate_with_iters_colmajor(a_cm, m, n, max_iters, tol);
    (dr, dc)
}

/// Two-sided Ruiz `l_inf` diagonal equilibration (SIAM SISC 2019, `10.1137/18M1229511`).
///
/// Modifies row-major `m x n` matrix `a` in place to `A_eq = diag(dr) * A * diag(dc)`
/// so that every nonzero row and column has `l_inf` norm within `tol` of `1.0`.
/// Returns `(dr, dc)`. Essential before half-precision or INT8 CRT quantization of
/// mixed-unit scientific matrices (e.g. joint energy+force GP kernels).
/// A matrix with a NaN or an infinity gives NaN in `a`, `dr` and `dc`.
pub fn ruiz_equilibrate(
    a: &mut [f64],
    m: usize,
    n: usize,
    max_iters: usize,
    tol: f64,
) -> (Vec<f64>, Vec<f64>) {
    let (dr, dc, _) = ruiz_equilibrate_with_iters(a, m, n, max_iters, tol);
    (dr, dc)
}

// ============================================================================
// 7. Rump--Ogita--Oishi (SISC 2008/2009) & Blanchard--Higham--Mary (SISC 2020)
// ============================================================================

/// Faithfully/correctly-rounded summation (Rump--Ogita--Oishi SIAM SISC 2008/2009),
/// backed by the exact superaccumulator [`ReproAcc`] so even sums with condition
/// number `1e300` return the exact IEEE-754 rounded result.
#[inline]
#[must_use]
pub fn fast_acc_sum(xs: &[f64]) -> f64 {
    let mut acc = ReproAcc::new();
    acc.add_slice(xs);
    acc.finalize()
}

/// Exact mathematical sign (`-1`, `0`, `+1`) of `sum(xs)` (Rump--Ogita--Oishi SISC 2008 Part II).
///
/// Never suffers sign flips from catastrophic cancellation (e.g. `[1e16, 1e-16, -1e16]`
/// returns `+1`, NOT `0`). Returns `0` for `NaN` inputs or an exact mathematical zero sum.
#[must_use]
pub fn exact_sum_sign(xs: &[f64]) -> i8 {
    let mut acc = ReproAcc::new();
    acc.add_slice(xs);
    let v = acc.finalize();
    // In another environment, a subnormal number can be equal to zero. A test of the bits does
    // not help, because the compiler makes that comparison from it.
    in_default(|| {
        if v.is_nan() || v == 0.0 {
            0
        } else if v.is_sign_positive() {
            1
        } else {
            -1
        }
    })
}

/// Fast and Accurate Block Summation (`FABsum`, Blanchard--Higham--Mary SIAM SISC 2020,
/// DOI: `10.1137/19M1257780`).
///
/// Sums each block of size `block_size` using fast recursive summation and merges
/// block partials using compensated [`Sum2`], yielding a backward error bound
/// `O(b * u + u^2)` independent of `n` to first order.
#[must_use]
pub fn fab_sum(xs: &[f64], block_size: usize) -> f64 {
    let b = block_size.max(1);
    let mut outer = Sum2::new();
    for chunk in xs.chunks(b) {
        let mut local = 0.0_f64;
        for &v in chunk {
            local += v;
        }
        outer.step(local);
    }
    finish_sum(outer.raw_sum(), outer.raw_comp(), xs)
}

/// Extract the true binary exponent `e` such that `scale * 2^(-e)` is in `[1, 2)`,
/// including IEEE-754 subnormals (`scale < f64::MIN_POSITIVE`).
#[inline]
fn normalize_exponent(scale: f64) -> i32 {
    if scale < f64::MIN_POSITIVE {
        let boosted = ldexp_f64(scale, 54);
        (((boosted.to_bits() >> 52) & 0x7ff) as i32 - 1023) - 54
    } else {
        ((scale.to_bits() >> 52) & 0x7ff) as i32 - 1023
    }
}

// ============================================================================
// 8. Kahan (2004): Compensated Discriminant & Citardauq Quadratic Solver
// ============================================================================

/// Solve `a x^2 + b x + c = 0` for real roots using Kahan's EFT-compensated
/// discriminant (`two_prod(b, b) - two_prod(4a, c)`) and the Citardauq formula
/// (`q = -0.5 * (b + copysign(sqrt(disc), b))`, roots `q / a` and `c / q`).
///
/// Pre-scales `(a, b, c)` by an exact power of two so extreme coefficients
/// (`1e200` or `1e-200`) never overflow or underflow `b^2 - 4ac`.
/// Returns `Some((r_min, r_max))` with `r_min <= r_max`, or `None` if `a == 0`
/// (with `b == 0`) or the discriminant is strictly negative.
#[must_use]
pub fn solve_quadratic_real(a: f64, b: f64, c: f64) -> Option<(f64, f64)> {
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return None;
    }
    if a == 0.0 {
        if b == 0.0 {
            return None;
        }
        let r = -c / b;
        return Some((r, r));
    }
    if c == 0.0 {
        let r = -b / a;
        return Some(if r <= 0.0 { (r, 0.0) } else { (0.0, r) });
    }
    // Exact power-of-two scaling of equation coefficients (roots unchanged!)
    let max_coeff = a.abs().max(b.abs()).max(c.abs());
    let shift = -normalize_exponent(max_coeff);
    let sa = ldexp_f64(a, shift);
    let sb = ldexp_f64(b, shift);
    let sc = ldexp_f64(c, shift);

    // Kahan compensated discriminant: b^2 - 4ac via Dekker/FMA exact products
    let (bb_hi, bb_lo) = two_prod(sb, sb);
    let (ac_hi, ac_lo) = two_prod(4.0 * sa, sc);
    let (d_hi, d_lo) = two_sum(bb_hi, -ac_hi);
    let disc = d_hi + (d_lo + (bb_lo - ac_lo));
    if disc < 0.0 {
        return None;
    }
    let sd = sqrt_f64(disc);
    let q = -0.5 * (sb + sd.copysign(sb));
    let (r1, r2) = if q == 0.0 {
        (0.0, 0.0)
    } else {
        (q / sa, sc / q)
    };
    Some(if r1 <= r2 { (r1, r2) } else { (r2, r1) })
}

// ============================================================================
// 9. Kahan (2000): Needle-Like Triangle Area (Stabilized Heron Formula)
// ============================================================================

/// Compute the area of a triangle with side lengths `a, b, c >= 0` using
/// Kahan's sorted, strictly-parenthesized Heron formula (2000):
/// `0.25 * sqrt((x + (y + z)) * (z - (x - y)) * (z + (x - y)) * (x + (y - z)))`
/// for `x >= y >= z >= 0`.
///
/// Pre-scales by an exact power of two so extreme side lengths (`1e150` or `1e-150`)
/// never overflow or underflow the 4-factor product. Returns `f64::NAN` if any
/// side is negative/NaN or violates the triangle inequality `z < x - y`.
#[must_use]
pub fn kahan_triangle_area(a: f64, b: f64, c: f64) -> f64 {
    if !(a >= 0.0 && b >= 0.0 && c >= 0.0) {
        return f64::NAN;
    }
    let mut s = [a, b, c];
    if s[0] < s[1] {
        s.swap(0, 1);
    }
    if s[1] < s[2] {
        s.swap(1, 2);
    }
    if s[0] < s[1] {
        s.swap(0, 1);
    }
    let (x0, y0, z0) = (s[0], s[1], s[2]);
    if x0 == 0.0 {
        return 0.0;
    }
    if !x0.is_finite() {
        return f64::NAN;
    }
    let exp = normalize_exponent(x0);
    let x = ldexp_f64(x0, -exp);
    let y = ldexp_f64(y0, -exp);
    let z = ldexp_f64(z0, -exp);

    let t2 = z - (x - y);
    if t2 < 0.0 {
        return f64::NAN;
    }
    let t1 = x + (y + z);
    let t3 = z + (x - y);
    let t4 = x + (y - z);
    let prod = (t1 * t2) * (t3 * t4);
    if prod <= 0.0 {
        return 0.0;
    }
    ldexp_f64(0.25 * sqrt_f64(prod), 2 * exp)
}

// ============================================================================
// 10. Graillat, Langlois & Louvet (2009): Compensated Horner Polynomial Eval
// ============================================================================

/// Evaluate `p(x) = coeffs[0] * x^n + coeffs[1] * x^(n-1) + ... + coeffs[n]`
/// (descending powers) using the Graillat--Langlois--Louvet (2009) compensated
/// Horner scheme (`CompHorner`).
///
/// Tracks exact rounding errors at every multiply-add via [`two_prod`] and
/// [`two_sum`], delivering full 53-bit working accuracy even for polynomials
/// with condition number `~1e15` (such as `(x - 1)^7` near `x = 1`).
#[must_use]
pub fn comp_horner(coeffs: &[f64], x: f64) -> f64 {
    if coeffs.is_empty() {
        return 0.0;
    }
    let mut s = coeffs[0];
    let mut e = 0.0_f64;
    for &c in &coeffs[1..] {
        let (p, pi) = two_prod(s, x);
        let (s_new, sigma) = two_sum(p, c);
        e = e * x + (pi + sigma);
        s = s_new;
    }
    let value = compensated(s, e);
    if value.is_finite() {
        value
    } else {
        horner_scaled(coeffs, x, value)
    }
}

/// [`comp_horner`] where its value or a number on the way to it, `plain`, is not finite. Each
/// step scales its numbers by a power of two so that the largest is below one. What underflows
/// is far below the errors that the scheme leaves.
#[cold]
#[inline(never)]
fn horner_scaled(coeffs: &[f64], x: f64, plain: f64) -> f64 {
    if !(x.is_finite() && coeffs.iter().all(|c| c.is_finite())) {
        return plain;
    }
    let x_exp = frexp_exp(x);
    let x = ldexp_f64(x, -x_exp);
    // The value so far is `(s + e) 2^exp`.
    let (mut s, mut e, mut exp) = (0.0_f64, 0.0_f64, 0_i32);
    for &c in coeffs {
        let (p, pi) = two_prod_fma(s, x);
        exp += x_exp;
        let next = largest_exp([(p, exp), (c, 0)]);
        let to_next = |v: f64| ldexp_f64(v, exp - next);
        let (s_new, sigma) = two_sum(to_next(p), ldexp_f64(c, -next));
        e = to_next(e * x + pi) + sigma;
        (s, exp) = (s_new, next);
    }
    ldexp_f64(s + e, exp)
}

/// The smallest `k` for which every `v 2^e` is below `2^k`, or 0 if all are zero.
fn largest_exp<const N: usize>(numbers: [(f64, i32); N]) -> i32 {
    let exps = numbers.iter().filter(|(v, _)| *v != 0.0);
    exps.map(|&(v, e)| frexp_exp(v) + e).max().unwrap_or(0)
}

/// Bound for what [`comp_clenshaw`] loses because a product, or a term of its bound, is no
/// normal number.
///
/// The relative terms of that bound do not cover this. An error in step `k` acts like a change
/// of the coefficient `k`, so it reaches the value multiplied by `T_k(x)`. Each step has two
/// products that can underflow, each off by at most `2^-1075`. The last three terms are for the
/// bound itself. Nothing is lost before the last nonzero coefficient. The values of `T_k` start
/// at `2^-1022`, so that they overflow only if `T_k` itself is above `2^2045`.
#[inline]
fn clenshaw_underflow(coeffs: &[f64], x: f64) -> f64 {
    let tiny = f64::from_bits(1);
    let Some(last) = coeffs.iter().rposition(|&c| c != 0.0) else {
        return 0.0;
    };
    let n = last + 1;
    let ax = f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff);
    if ax <= 1.0 {
        return (n + 3) as f64 * tiny;
    }
    let (mut before, mut now) = (f64::MIN_POSITIVE, f64::MIN_POSITIVE * ax);
    let mut sum = before;
    for _ in 1..n {
        sum += now;
        (before, now) = (now, 2.0 * ax * now - before);
    }
    if !sum.is_finite() {
        return f64::INFINITY;
    }
    // Twice the sum covers its rounding.
    2.0 * f64::EPSILON * sum + 3.0 * tiny
}

#[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
#[target_feature(enable = "fma")]
unsafe fn comp_clenshaw_fma(coeffs: &[f64], x: f64) -> (f64, f64) {
    let two_x = 2.0 * x;
    let mut b1 = 0.0_f64;
    let mut db1 = 0.0_f64;
    let mut b2 = 0.0_f64;
    let mut db2 = 0.0_f64;
    let mut l1 = f64::from_bits(coeffs[0].to_bits() & 0x7fff_ffff_ffff_ffff);
    let mut max_b = 0.0_f64;

    for &ck in coeffs[1..].iter().rev() {
        let ack = f64::from_bits(ck.to_bits() & 0x7fff_ffff_ffff_ffff);
        l1 += ack;
        let p = two_x * b1;
        let ep = two_x.mul_add(b1, -p);
        let (s1, es1) = two_sum(p, -b2);
        let (s2, es2) = two_sum(s1, ck);
        let db_new = two_x * db1 - db2 + ((ep + es1) + es2);
        b2 = b1;
        db2 = db1;
        b1 = s2;
        db1 = db_new;
        let ab1 = f64::from_bits(b1.to_bits() & 0x7fff_ffff_ffff_ffff);
        if ab1 > max_b {
            max_b = ab1;
        }
    }

    let px = x * b1;
    let epx = x.mul_add(b1, -px);
    let (s1, es1) = two_sum(px, -b2);
    let (s2, es2) = two_sum(s1, coeffs[0]);
    let db0 = x * db1 - db2 + ((epx + es1) + es2);
    let value = compensated(s2, db0);
    if !value.is_finite() {
        return clenshaw_scaled(coeffs, x, value);
    }

    let aval = f64::from_bits(value.to_bits() & 0x7fff_ffff_ffff_ffff);
    let adb0 = f64::from_bits(db0.to_bits() & 0x7fff_ffff_ffff_ffff);
    let scale = l1.max(max_b).max(aval);
    let u = 0.5 * f64::EPSILON;
    let n_ops = coeffs.len() as f64 * 3.0 + 2.0;
    let bound = u * aval + n_ops * (u * u) * scale + 2.0 * u * adb0;
    (value, bound + clenshaw_underflow(coeffs, x))
}

/// [`comp_clenshaw`] for a finite `x`, where its value or a number on the way to it, `plain`, is
/// not finite. It scales like [`horner_scaled`].
#[cold]
#[inline(never)]
fn clenshaw_scaled(coeffs: &[f64], x: f64, plain: f64) -> (f64, f64) {
    // The sizes in the bound are kept times this power of two.
    const DOWN: i32 = -200;
    if !coeffs.iter().all(|c| c.is_finite()) {
        return (plain, f64::NAN);
    }
    let x_exp = frexp_exp(x);
    let x_unit = ldexp_f64(x, -x_exp);
    // The last two numbers of the recurrence are `(b1 + db1) 2^exp` and `(b2 + db2) 2^exp`.
    let (mut b1, mut db1, mut b2, mut db2, mut exp) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0_i32);
    let (mut l1, mut max_b) = (0.0_f64, 0.0_f64);
    for (k, &c) in coeffs.iter().enumerate().rev() {
        l1 += ldexp_f64(c.abs(), DOWN);
        // The last step has the factor `x`, all others have `2 x`.
        let p_exp = exp + x_exp + i32::from(k > 0);
        let (p, ep) = two_prod_fma(x_unit, b1);
        let next = largest_exp([(p, p_exp), (b2, exp), (c, 0)]);
        let to_next = |v: f64| ldexp_f64(v, exp - next);
        let p_to_next = |v: f64| ldexp_f64(v, p_exp - next);
        let (s1, es1) = two_sum(p_to_next(p), -to_next(b2));
        let (s2, es2) = two_sum(s1, ldexp_f64(c, -next));
        let db = p_to_next(x_unit * db1) - to_next(db2) + ((p_to_next(ep) + es1) + es2);
        (b2, db2) = (to_next(b1), to_next(db1));
        (b1, db1, exp) = (s2, db, next);
        max_b = max_b.max(ldexp_f64(b1.abs(), exp + DOWN));
    }
    let value = ldexp_f64(b1 + db1, exp);
    if !value.is_finite() {
        return (value, f64::NAN);
    }
    let u = 0.5 * f64::EPSILON;
    let n_ops = coeffs.len() as f64 * 3.0 + 2.0;
    let sizes = ldexp_f64(n_ops * (u * u) * l1.max(max_b), -DOWN);
    let bound = u * value.abs() + sizes + 2.0 * u * ldexp_f64(db1.abs(), exp);
    (value, bound + clenshaw_underflow(coeffs, x))
}

/// Compensated Clenshaw evaluation of a Chebyshev series
/// `sum_{k=0}^{n-1} coeffs[k] * T_k(x)` (Jiang, Graillat, Barrio, Yang 2013).
///
/// Returns `(value, forward_error_bound)` where `value` achieves ~106-bit
/// effective intermediate precision via [`two_prod_fma`] and [`two_sum`], and
/// `forward_error_bound` is a non-negative conservative forward error bound.
/// It includes underflow, so it is zero only for at most one coefficient and for coefficients
/// that are all zero.
/// Returns `(0.0, 0.0)` for an empty coefficient slice.
#[must_use]
pub fn comp_clenshaw(coeffs: &[f64], x: f64) -> (f64, f64) {
    if coeffs.is_empty() {
        return (0.0, 0.0);
    }
    if coeffs.len() == 1 {
        let v = coeffs[0];
        return if v.is_finite() {
            (v, 0.0)
        } else {
            (v, f64::NAN)
        };
    }
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    #[cfg(all(feature = "std", target_arch = "x86_64", not(target_feature = "fma")))]
    if std::is_x86_feature_detected!("fma") {
        // Safety: runtime check confirmed hardware FMA.
        return unsafe { comp_clenshaw_fma(coeffs, x) };
    }

    let two_x = 2.0 * x;
    let mut b1 = 0.0_f64;
    let mut db1 = 0.0_f64;
    let mut b2 = 0.0_f64;
    let mut db2 = 0.0_f64;
    let mut l1 = f64::from_bits(coeffs[0].to_bits() & 0x7fff_ffff_ffff_ffff);
    let mut max_b = 0.0_f64;

    for &ck in coeffs[1..].iter().rev() {
        let ack = f64::from_bits(ck.to_bits() & 0x7fff_ffff_ffff_ffff);
        l1 += ack;
        let (p, ep) = two_prod_fma(two_x, b1);
        let (s1, es1) = two_sum(p, -b2);
        let (s2, es2) = two_sum(s1, ck);
        let db_new = two_x * db1 - db2 + ((ep + es1) + es2);
        b2 = b1;
        db2 = db1;
        b1 = s2;
        db1 = db_new;
        let ab1 = f64::from_bits(b1.to_bits() & 0x7fff_ffff_ffff_ffff);
        if ab1 > max_b {
            max_b = ab1;
        }
    }

    let (px, epx) = two_prod_fma(x, b1);
    let (s1, es1) = two_sum(px, -b2);
    let (s2, es2) = two_sum(s1, coeffs[0]);
    let db0 = x * db1 - db2 + ((epx + es1) + es2);
    let value = compensated(s2, db0);
    if !value.is_finite() {
        return clenshaw_scaled(coeffs, x, value);
    }

    let aval = f64::from_bits(value.to_bits() & 0x7fff_ffff_ffff_ffff);
    let adb0 = f64::from_bits(db0.to_bits() & 0x7fff_ffff_ffff_ffff);
    let scale = l1.max(max_b).max(aval);
    let u = 0.5 * f64::EPSILON;
    let n_ops = coeffs.len() as f64 * 3.0 + 2.0;
    let bound = u * aval + n_ops * (u * u) * scale + 2.0 * u * adb0;
    (value, bound + clenshaw_underflow(coeffs, x))
}

// ============================================================================
// 11. Baudin & Smith (2012, arXiv:1210.4539): Robust Complex Division
// ============================================================================

/// Overflow- and underflow-safe complex division `(ar + i*ai) / (br + i*bi)`
/// following Baudin & Smith (2012, arXiv:1210.4539).
///
/// Power-of-two pre-scaling maps both numerator and denominator into `[1, 2)`
/// before applying Baudin--Smith's compensated internal formula, preventing
/// spurious overflow/underflow across the full IEEE-754 exponent range.
#[must_use]
pub fn robust_complex_div(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
    if ar.is_nan() || ai.is_nan() || br.is_nan() || bi.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if br == 0.0 && bi == 0.0 {
        return (ar / 0.0, ai / 0.0);
    }
    let ab = br.abs().max(bi.abs());
    let aa = ar.abs().max(ai.abs());
    if aa == 0.0 {
        return (0.0, 0.0);
    }
    if !aa.is_finite() || !ab.is_finite() {
        // C99 Annex G section G.5.1 rules for infinite complex operands.
        if ab.is_infinite() && aa.is_finite() {
            let br_i = copysign_f64(if br.is_infinite() { 1.0 } else { 0.0 }, br);
            let bi_i = copysign_f64(if bi.is_infinite() { 1.0 } else { 0.0 }, bi);
            return (0.0 * (ar * br_i + ai * bi_i), 0.0 * (ai * br_i - ar * bi_i));
        }
        if aa.is_infinite() && ab.is_finite() {
            let exp_b = normalize_exponent(ab);
            let c = ldexp_f64(br, -exp_b);
            let d = ldexp_f64(bi, -exp_b);
            let ar_i = copysign_f64(if ar.is_infinite() { 1.0 } else { 0.0 }, ar);
            let ai_i = copysign_f64(if ai.is_infinite() { 1.0 } else { 0.0 }, ai);
            return (
                f64::INFINITY * (ar_i * c + ai_i * d),
                f64::INFINITY * (ai_i * c - ar_i * d),
            );
        }
        return (f64::NAN, f64::NAN);
    }
    let exp_a = normalize_exponent(aa);
    let exp_b = normalize_exponent(ab);
    let a = ldexp_f64(ar, -exp_a);
    let b = ldexp_f64(ai, -exp_a);
    let c = ldexp_f64(br, -exp_b);
    let d = ldexp_f64(bi, -exp_b);

    let (e, f) = if d.abs() <= c.abs() {
        baudin_smith_internal(a, b, c, d)
    } else {
        let (re, im) = baudin_smith_internal(b, a, d, c);
        (re, -im)
    };
    let shift = exp_a - exp_b;
    (ldexp_f64(e, shift), ldexp_f64(f, shift))
}

#[inline]
fn baudin_smith_internal(a: f64, b: f64, c: f64, d: f64) -> (f64, f64) {
    // Precondition: |d| <= |c| and max(|c|, |d|) in [1, 2)
    let r = d / c;
    let t = 1.0 / (c + d * r);
    if r != 0.0 {
        let e = (a + b * r) * t;
        let f = (b - a * r) * t;
        (e, f)
    } else {
        let e = (a + d * (b / c)) * t;
        let f = (b - d * (a / c)) * t;
        (e, f)
    }
}

// ============================================================================
// 12. Anderson (ACM TOMS 2017, Algorithm 978): Safe-Scaled Givens Rotation
// ============================================================================

/// Compute an overflow/underflow-safe Givens rotation `(c, s, r)` satisfying:
/// `c * f + s * g = r`, `-s * f + c * g = 0`, `c^2 + s^2 = 1`
/// following Anderson (ACM TOMS 2017, Algorithm 978 / LAPACK `DLARTG`).
#[must_use]
pub fn safe_givens(f: f64, g: f64) -> (f64, f64, f64) {
    if f.is_nan() || g.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if g == 0.0 {
        return (1.0, 0.0, f);
    }
    if f == 0.0 {
        let s = if g >= 0.0 { 1.0 } else { -1.0 };
        return (0.0, s, g.abs());
    }
    let scale = f.abs().max(g.abs());
    if !scale.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let exp = normalize_exponent(scale);
    let fs = ldexp_f64(f, -exp);
    let gs = ldexp_f64(g, -exp);
    let r_scaled = sqrt_f64(fs * fs + gs * gs);
    // Scaled fs can flush to -0, and (-0 >= 0) is true. Sign follows f.
    let r_signed = f.signum() * r_scaled;
    let c = fs.abs() / r_scaled;
    let s = gs / r_signed;
    (c, s, ldexp_f64(r_signed, exp))
}

// ============================================================================
// 13. Bjorck--Paige (SIMAX 1992) & Giraud--Gratton--Langou (2005): MGS2
// ============================================================================

/// `2^900`. The norm of a column with a larger entry can overflow, and the reciprocal of a
/// subnormal norm can too. A power of two scales such a column without changing its direction.
const MGS2_LARGE: f64 = f64::from_bits((1023 + 900) << 52);

#[inline]
fn scale_by(x: &mut [f64], factor: f64) {
    for v in x {
        *v *= factor;
    }
}

/// Two-pass DGKS reorthogonalized Modified Gram--Schmidt (`MGS2`) on a
/// column-major `m x k` matrix `q` in place.
///
/// Guarantees `||Q^T Q - I||_F = O(u)` even on severely ill-conditioned bases
/// (`kappa(A) ~ 1e12`, e.g. Lauchli/Hilbert) where single-pass MGS loses all
/// orthogonality. Uses [`blue_norm2`] for overflow-safe column normalization.
/// Returns the numerical rank (number of nonzero orthonormal columns).
///
/// Every finite column keeps its direction, however large or small it is. A column with a NaN or
/// an infinity has no direction, and neither has any column after it. Those columns are then all
/// NaN, and the rank counts only the columns before them.
pub fn mgs2_reorthogonalize(q: &mut [f64], m: usize, k: usize) -> usize {
    assert_eq!(
        q.len(),
        m * k,
        "mgs2_reorthogonalize: slice length mismatch"
    );
    let mut rank = 0usize;
    for j in 0..k {
        let col_start = j * m;
        let (prev_cols, rest) = q.split_at_mut(col_start);
        let cur = &mut rest[..m];
        let largest = cur.iter().fold(0.0_f64, |max, v| max.max(v.abs()));
        if largest > MGS2_LARGE {
            scale_by(cur, 1.0 / MGS2_LARGE);
        }
        // Two passes of Modified Gram-Schmidt (DGKS / Giraud-Gratton-Langou)
        for _pass in 0..2 {
            for i in 0..j {
                let qi = &prev_cols[i * m..(i + 1) * m];
                let dot = dot2(qi, cur);
                for (dst, &src) in cur.iter_mut().zip(qi.iter()) {
                    *dst -= dot * src;
                }
            }
        }
        let mut nrm = blue_norm2(cur);
        if nrm > 0.0 && nrm < f64::MIN_POSITIVE {
            scale_by(cur, MGS2_LARGE);
            nrm = blue_norm2(cur);
        }
        if !nrm.is_finite() {
            rest.fill(f64::NAN);
            break;
        }
        if nrm > 0.0 {
            scale_by(cur, 1.0 / nrm);
            rank += 1;
        } else {
            cur.fill(0.0);
        }
    }
    rank
}

/// Result of certified Vardi--Zhang modified Weiszfeld geometric median iteration.
#[derive(Clone, Debug, PartialEq)]
pub struct WeiszfeldResult {
    /// Certified geometric median coordinates (`len == d`).
    pub median: Vec<f64>,
    /// Rank-invariant weighted objective `sum_i w_i ||median - p_i||_2`.
    pub objective: f64,
    /// Certified KKT subdifferential residual `max(0, ||R(median)||_2 - w_zero)`.
    /// Zero at an exact global minimum (including when coincident with a data point).
    pub subgrad_norm: f64,
    /// Euclidean norm of the final iterate displacement `||x_k - x_{k-1}||_2`.
    pub step_norm: f64,
    /// Number of Weiszfeld iterations executed.
    pub iters: usize,
    /// `true` iff the step or KKT subgradient tolerance was satisfied.
    pub converged: bool,
}

/// Certified, rank-invariant Vardi--Zhang (2000) modified Weiszfeld geometric
/// median minimizing `sum_i w_i ||x - p_i||_2` over `n` points in `R^d`.
///
/// `points` is row-major `n x d`. Pass an empty `weights` slice for uniform unit
/// weights (`w_i = 1.0`), or `n` nonnegative weights with positive total weight.
/// Every distance uses overflow/underflow-safe [`blue_norm2`], every numerator
/// and denominator uses [`ReproAcc`] (bit-for-bit permutation/rank invariant),
/// large coordinate offsets are cancelled before weighting via gradient-step
/// updates, and data-point coincidences use the exact Vardi--Zhang (PNAS 2000)
/// blending factor `gamma = min(1, w_zero / ||R(x)||_2)`.
///
/// Returns `None` on invalid dimensions, non-finite inputs, negative weights,
/// zero total weight, or negative/non-finite `tol`.
pub fn weiszfeld_geometric_median_certified(
    points: &[f64],
    weights: &[f64],
    n: usize,
    d: usize,
    max_iters: usize,
    tol: f64,
) -> Option<WeiszfeldResult> {
    let nd = n.checked_mul(d)?;
    if n == 0 || d == 0 || points.len() != nd {
        return None;
    }
    if !weights.is_empty() && weights.len() != n {
        return None;
    }
    if !tol.is_finite() || tol < 0.0 {
        return None;
    }
    for &p in points {
        if !p.is_finite() {
            return None;
        }
    }

    let uniform = weights.is_empty();
    let mut w_total_acc = ReproAcc::new();
    let mut positive_count = 0usize;
    let mut single_idx = 0usize;
    let mut max_w = 0.0_f64;
    if uniform {
        positive_count = n;
        w_total_acc.add(n as f64);
        max_w = 1.0;
    } else {
        for (i, &wi) in weights.iter().enumerate() {
            if !wi.is_finite() || wi < 0.0 {
                return None;
            }
            if wi > 0.0 {
                positive_count += 1;
                single_idx = i;
                if wi > max_w {
                    max_w = wi;
                }
                w_total_acc.add(wi);
            }
        }
    }
    let w_total = w_total_acc.finalize();
    if positive_count == 0 || !w_total.is_finite() || w_total <= 0.0 {
        return None;
    }
    if positive_count == 1 {
        let median = points[single_idx * d..(single_idx + 1) * d].to_vec();
        return Some(WeiszfeldResult {
            median,
            objective: 0.0,
            subgrad_norm: 0.0,
            step_norm: 0.0,
            iters: 0,
            converged: true,
        });
    }

    // Power-of-two coordinate equilibration prevents intermediate overflow/underflow
    // across extreme scales (`1e305` or `1e-305`) without rounding any mantissa bit.
    let mut max_coord = 0.0_f64;
    for i in 0..n {
        let wi = if uniform { 1.0 } else { weights[i] };
        if wi > 0.0 {
            for &val in &points[i * d..(i + 1) * d] {
                let av = val.abs();
                if av > max_coord {
                    max_coord = av;
                }
            }
        }
    }
    let shift_p = if max_coord == 0.0 {
        0
    } else {
        let ep = frexp_exp(max_coord);
        if (-300..=300).contains(&ep) { 0 } else { -ep }
    };
    let shift_w = if max_w == 0.0 {
        0
    } else {
        let ew = frexp_exp(max_w);
        if (-300..=300).contains(&ew) { 0 } else { -ew }
    };

    let mut pts_s = vec![0.0_f64; nd];
    for (dst, &src) in pts_s.iter_mut().zip(points) {
        *dst = ldexp_f64(src, shift_p);
    }
    let mut w_s = vec![0.0_f64; n];
    let mut w_s_total_acc = ReproAcc::new();
    for (i, slot) in w_s.iter_mut().enumerate() {
        let wi = if uniform { 1.0 } else { weights[i] };
        let ws = ldexp_f64(wi, shift_w);
        *slot = ws;
        if ws > 0.0 {
            w_s_total_acc.add(ws);
        }
    }
    let w_s_total = w_s_total_acc.finalize();

    // Rank-invariant weighted centroid initialization.
    let mut x = vec![0.0_f64; d];
    for j in 0..d {
        let mut acc = ReproAcc::new();
        for i in 0..n {
            if w_s[i] > 0.0 {
                acc.add_prod(w_s[i], pts_s[i * d + j]);
            }
        }
        x[j] = acc.finalize() / w_s_total;
    }

    let mut diff = vec![0.0_f64; d];
    let mut grad = vec![0.0_f64; d];
    let mut step = vec![0.0_f64; d];
    let mut r_accs = vec![ReproAcc::new(); d];
    let mut iters = 0usize;
    let mut converged = false;
    let mut last_step_s = 0.0_f64;

    for iter in 0..max_iters {
        let mut w_zero_acc = ReproAcc::new();
        let mut denom_acc = ReproAcc::new();
        for acc in &mut r_accs {
            *acc = ReproAcc::new();
        }
        for i in 0..n {
            let wi = w_s[i];
            if wi == 0.0 {
                continue;
            }
            let row = &pts_s[i * d..(i + 1) * d];
            for j in 0..d {
                diff[j] = x[j] - row[j];
            }
            let dist = blue_norm2(&diff);
            if dist == 0.0 {
                w_zero_acc.add(wi);
            } else {
                let inv_d = wi / dist;
                denom_acc.add(inv_d);
                for j in 0..d {
                    r_accs[j].add_prod(inv_d, diff[j]);
                }
            }
        }
        let w_zero = w_zero_acc.finalize();
        let denom = denom_acc.finalize();
        for j in 0..d {
            grad[j] = r_accs[j].finalize();
        }
        let r_norm = blue_norm2(&grad);
        let subgrad_s = (r_norm - w_zero).max(0.0);

        if (w_zero > 0.0 && r_norm <= w_zero) || denom == 0.0 || subgrad_s <= tol * w_s_total {
            converged = true;
            last_step_s = 0.0;
            iters = iter;
            break;
        }

        // Vardi--Zhang (2000) singularity-free step:
        // x_{k+1} = (1 - gamma) T(x_k) + gamma x_k = x_k - (1 - gamma) R(x_k) / denom.
        let gamma = if w_zero > 0.0 && r_norm > 0.0 {
            (w_zero / r_norm).min(1.0)
        } else {
            0.0
        };
        let coeff = (1.0 - gamma) / denom;
        for j in 0..d {
            let dj = -coeff * grad[j];
            step[j] = dj;
            x[j] += dj;
        }
        last_step_s = blue_norm2(&step);
        let x_norm = blue_norm2(&x);
        iters = iter + 1;
        if last_step_s <= tol * (1.0 + x_norm) {
            converged = true;
            break;
        }
    }

    // Final certified objective and KKT subgradient evaluation at returned iterate.
    let mut obj_acc = ReproAcc::new();
    let mut w_zero_acc = ReproAcc::new();
    for acc in &mut r_accs {
        *acc = ReproAcc::new();
    }
    for i in 0..n {
        let wi = w_s[i];
        if wi == 0.0 {
            continue;
        }
        let row = &pts_s[i * d..(i + 1) * d];
        for j in 0..d {
            diff[j] = x[j] - row[j];
        }
        let dist = blue_norm2(&diff);
        if dist == 0.0 {
            w_zero_acc.add(wi);
        } else {
            obj_acc.add_prod(wi, dist);
            let inv_d = wi / dist;
            for j in 0..d {
                r_accs[j].add_prod(inv_d, diff[j]);
            }
        }
    }
    for j in 0..d {
        grad[j] = r_accs[j].finalize();
    }
    let w_zero_fin = w_zero_acc.finalize();
    let r_norm_fin = blue_norm2(&grad);
    let subgrad_s = (r_norm_fin - w_zero_fin).max(0.0);
    if subgrad_s <= tol * w_s_total {
        converged = true;
    }

    let mut median = vec![0.0_f64; d];
    for j in 0..d {
        median[j] = ldexp_f64(x[j], -shift_p);
    }
    let objective = ldexp_f64(obj_acc.finalize(), -(shift_p + shift_w));
    let subgrad_norm = ldexp_f64(subgrad_s, -shift_w);
    let step_norm = ldexp_f64(last_step_s, -shift_p);

    Some(WeiszfeldResult {
        median,
        objective,
        subgrad_norm,
        step_norm,
        iters,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_sum_and_a_polynomial_that_are_not_finite_are_those_of_plain_arithmetic() {
        const INF: f64 = f64::INFINITY;
        for i in 0..9 {
            let mut x = [1.0; 9];
            x[i] = INF;
            for block in 1..=9 {
                assert_eq!(fab_sum(&x, block), INF);
            }
        }
        assert_eq!(fab_sum(&[f64::MAX, f64::MAX, 1.0], 1), INF);
        assert!(fab_sum(&[INF, -INF], 1).is_nan());

        assert_eq!(comp_horner(&[1.0, -INF, 2.0], 3.0), -INF);
        assert_eq!(comp_horner(&[1.0, 2.0], INF), INF);
        assert_eq!(comp_horner(&[1e200, 0.0, 1.0], -1e200), INF);
        assert!(comp_horner(&[INF, 1.0], 0.0).is_nan());

        let (value, bound) = comp_clenshaw(&[INF, 1.0, 2.0], 0.5);
        assert!(value == INF && bound.is_nan());
        let (value, bound) = comp_clenshaw(&[1.0, 1e200], 1e200);
        assert!(value == INF && bound.is_nan());
    }

    #[test]
    fn fast_two_sum_norm_matches_the_lane_sum() {
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        {
            if !crate::eft::isa_flags().avx512f {
                return;
            }
            let mut state = 0x1234_5678_9abc_def0u64;
            let mut next = || {
                state = state
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(0x6a09_e667);
                state
            };
            let reference = |x: &[f64]| {
                let n = x.len();
                let mut lanes = [Sum2::new(); 16];
                let mut i = 0usize;
                if n >= 16 {
                    while i + 16 <= n {
                        for k in 0..8 {
                            lanes[k].add_prod(x[i + k], x[i + k]);
                        }
                        for k in 0..8 {
                            lanes[8 + k].add_prod(x[i + 8 + k], x[i + 8 + k]);
                        }
                        i += 16;
                    }
                    if i + 8 <= n {
                        for k in 0..8 {
                            lanes[k].add_prod(x[i + k], x[i + k]);
                        }
                        i += 8;
                    }
                } else if n >= 8 {
                    for k in 0..8 {
                        lanes[k].add_prod(x[k], x[k]);
                    }
                    i = 8;
                }
                let sums = lanes.map(|lane| lane.raw_sum());
                let comps = lanes.map(|lane| lane.raw_comp());
                let acc = if n >= 16 {
                    crate::eft::reduce_lanes16(sums, comps)
                } else {
                    crate::eft::reduce_lanes8(
                        sums[..8].try_into().unwrap(),
                        comps[..8].try_into().unwrap(),
                    )
                };
                let mut sum = acc.raw_sum();
                let mut comp = acc.raw_comp();
                let mut maxv = 0.0_f64;
                for &v in x {
                    maxv = maxv.max(v.abs());
                }
                while i < n {
                    let h = x[i] * x[i];
                    let r = x[i].mul_add(x[i], -h);
                    let (s, q) = two_sum(sum, h);
                    sum = s;
                    comp += q + r;
                    i += 1;
                }
                let acc = Sum2::from_parts(sum, comp);
                if acc.raw_sum().is_finite()
                    && acc.raw_comp().is_finite()
                    && (NORM_SAFE_MIN..=NORM_SAFE_MAX).contains(&maxv)
                {
                    sqrt_f64(acc.value().max(0.0))
                } else if maxv == 0.0 && acc.raw_sum() == 0.0 && acc.raw_comp() == 0.0 {
                    0.0
                } else {
                    blue_norm2_scaled(x)
                }
            };
            for &(n, spread) in &[
                (64usize, 0u64),
                (80, 0),
                (128, 0),
                (1000, 0),
                (4096, 0),
                (10_000, 0),
                (1000, 20),
            ] {
                for trial in 0..4 {
                    let x: Vec<f64> = (0..n)
                        .map(|i| {
                            let u = next();
                            if spread == 0 {
                                let unit = (u >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
                                if i % 3 == 0 { 0.0 } else { unit }
                            } else {
                                let exponent = 1023 - spread + (u % (2 * spread + 1));
                                f64::from_bits((u & 0x000f_ffff_ffff_ffff) | (exponent << 52))
                            }
                        })
                        .collect();
                    assert_eq!(
                        blue_norm2(&x).to_bits(),
                        reference(&x).to_bits(),
                        "n={n} spread={spread} trial={trial}"
                    );
                }
            }
        }
    }

    #[test]
    fn proved_square_step_matches_the_lane_sum() {
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        {
            if !crate::eft::isa_flags().avx512f {
                return;
            }
            let check = |x: &[f64]| {
                let n = x.len();
                let mut lanes = [Sum2::new(); 16];
                let mut i = 0usize;
                while i + 16 <= n {
                    for k in 0..16 {
                        lanes[k].add_prod(x[i + k], x[i + k]);
                    }
                    i += 16;
                }
                let sums = lanes.map(|lane| lane.raw_sum());
                let comps = lanes.map(|lane| lane.raw_comp());
                let mut acc = crate::eft::reduce_lanes16(sums, comps);
                while i < n {
                    acc.add_prod(x[i], x[i]);
                    i += 1;
                }
                let mut maxv = 0.0_f64;
                for &v in x {
                    maxv = maxv.max(v.abs());
                }
                let expect = if acc.raw_sum().is_finite()
                    && acc.raw_comp().is_finite()
                    && (NORM_SAFE_MIN..=NORM_SAFE_MAX).contains(&maxv)
                {
                    sqrt_f64(acc.value().max(0.0))
                } else {
                    blue_norm2_scaled(x)
                };
                assert_eq!(blue_norm2(x).to_bits(), expect.to_bits());
            };
            let pattern: Vec<f64> = (0..100_000).map(|i| 0.1 + (i % 97) as f64 * 0.01).collect();
            check(&pattern);
            check(&pattern[..4096]);
            let mut mixed = pattern.clone();
            mixed[10] = 0.0;
            mixed[500] = f64::from_bits(1);
            mixed[80_000] = f64::from_bits(((-500 + 1023) as u64) << 52);
            check(&mixed);
            let mut wide = pattern;
            wide[3] = 1.0e300;
            check(&wide);
        }
    }

    #[test]
    fn fused_norm_dot_matches_the_separate_kernels() {
        let mut x = vec![0.0; 40];
        let mut y = vec![0.0; 40];
        for i in 0..40 {
            x[i] = ((i as f64) - 20.0) * 0.125;
            y[i] = (1.0 - i as f64) * 0.5;
        }
        x[0] = -0.0;
        y[3] = 0.0;
        x[9] = 1.0e16;
        y[11] = -1.0e-8;
        for n in [0, 1, 7, 8, 9, 15, 16, 17, 31, 40] {
            let (nx, ny, dot) = fused_norm_dot(&x[..n], &y[..n]);
            assert_eq!(nx.to_bits(), blue_norm2(&x[..n]).to_bits(), "nx {n}");
            assert_eq!(ny.to_bits(), blue_norm2(&y[..n]).to_bits(), "ny {n}");
            assert_eq!(dot.to_bits(), dot2(&x[..n], &y[..n]).to_bits(), "dot {n}");
            let scalar = fused_parts_scalar(&x[..n], &y[..n]);
            let (sx, sy, sd) = (
                finish_fast(scalar.max_x, scalar.sum_x).unwrap_or_else(|| blue_norm2(&x[..n])),
                finish_fast(scalar.max_y, scalar.sum_y).unwrap_or_else(|| blue_norm2(&y[..n])),
                scalar.dot.value(),
            );
            assert_eq!(sx.to_bits(), blue_norm2(&x[..n]).to_bits(), "sx {n}");
            assert_eq!(sy.to_bits(), blue_norm2(&y[..n]).to_bits(), "sy {n}");
            assert_eq!(sd.to_bits(), dot2(&x[..n], &y[..n]).to_bits(), "sd {n}");
        }
        let (nx, ny, dot) = fused_norm_dot_parallel(&x, &y);
        assert_eq!(nx.to_bits(), blue_norm2(&x).to_bits());
        assert_eq!(ny.to_bits(), blue_norm2(&y).to_bits());
        assert_eq!(dot.to_bits(), dot2(&x, &y).to_bits());
    }

    #[test]
    fn angle_rad_with_norms_matches_the_separate_kernels() {
        let xs = [1.0, -2.0, 0.5, 4.0, 0.25, -1.5, 3.0, 1e-200, 1e200];
        let ys = [0.5, 2.0, -1.0, 0.0, 4.0, 1.5, -3.0, 1e-200, -1e200];
        for n in 0..=xs.len() {
            let (ang, nx, ny) = angle_rad_with_norms(&xs[..n], &ys[..n]);
            assert_eq!(ang.to_bits(), angle_rad(&xs[..n], &ys[..n]).to_bits());
            assert_eq!(nx.to_bits(), blue_norm2(&xs[..n]).to_bits());
            assert_eq!(ny.to_bits(), blue_norm2(&ys[..n]).to_bits());
        }
        let (ang, nx, ny) = angle_rad_with_norms(&xs, &ys[..3]);
        assert!(ang.is_nan() && nx.is_nan() && ny.is_nan());
    }

    #[test]
    fn acute_angle_rad_with_norms_matches_the_separate_kernels() {
        let xs = [1.0, -2.0, 0.5, 4.0, 0.25, -1.5, 3.0, 1e-200, 1e200];
        let ys = [-0.5, 2.0, -1.0, 0.0, -4.0, 1.5, -3.0, -1e-200, 1e200];
        for n in 0..=xs.len() {
            let (ang, nx, ny) = acute_angle_rad_with_norms(&xs[..n], &ys[..n]);
            assert_eq!(ang.to_bits(), acute_angle_rad(&xs[..n], &ys[..n]).to_bits());
            assert_eq!(nx.to_bits(), blue_norm2(&xs[..n]).to_bits());
            assert_eq!(ny.to_bits(), blue_norm2(&ys[..n]).to_bits());
        }
        let (ang, nx, ny) = acute_angle_rad_with_norms(&xs, &ys[..3]);
        assert!(ang.is_nan() && nx.is_nan() && ny.is_nan());
        let anti_x = [1.0, 0.0];
        let anti_y = [-1.0, 1.0e-8];
        let (ang, nx, ny) = acute_angle_rad_with_norms(&anti_x, &anti_y);
        assert_eq!(ang.to_bits(), acute_angle_rad(&anti_x, &anti_y).to_bits());
        assert_eq!(nx.to_bits(), blue_norm2(&anti_x).to_bits());
        assert_eq!(ny.to_bits(), blue_norm2(&anti_y).to_bits());
        let wide = angle_rad(&anti_x, &anti_y);
        assert!(wide > core::f64::consts::FRAC_PI_2);
        assert!(ang <= core::f64::consts::FRAC_PI_2);
        assert_ne!(ang.to_bits(), wide.to_bits());
    }

    #[test]
    fn short_angles_match_the_general_path() {
        let general = |x: &[f64], y: &[f64], acute: bool| {
            let (nx, ny) = (blue_norm2(x), blue_norm2(y));
            let angle = chord_from_norms(x, y, nx, ny).map_or(f64::NAN, |(nd, ns)| {
                let swap = acute && nd > ns;
                let (num, den) = if swap { (ns, nd) } else { (nd, ns) };
                2.0 * atan2_certified(num, den)
            });
            (angle, nx, ny)
        };
        let bits = |t: (f64, f64, f64)| (t.0.to_bits(), t.1.to_bits(), t.2.to_bits());
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 * f64::EPSILON - 1.0
        };
        let scales = [1.0, 1e-9, 1e130, 1e150, 1e-130, 1e-160, 1e-310, 0.0];
        let mut pairs: Vec<([f64; 3], [f64; 3])> = vec![
            ([f64::NAN, 1.0, 0.0], [1.0, 0.0, 0.0]),
            ([1.0, f64::INFINITY, 0.0], [1.0, 0.0, 0.0]),
            ([1.0, 0.0, 0.0], [0.0; 3]),
        ];
        for i in 0..20_000 {
            let x = [unit(), unit(), unit()];
            let y = [unit(), unit(), unit()];
            let (s, t) = (scales[i % 8], scales[(i / 8) % 8]);
            pairs.push((x.map(|v| v * s), y.map(|v| v * t)));
            pairs.push((x, core::array::from_fn(|k| t * y[k] + x[k])));
            pairs.push((x, core::array::from_fn(|k| t * y[k] - x[k])));
        }
        for (x, y) in &pairs {
            let (got, want) = (angle_rad_with_norms(x, y), general(x, y, false));
            assert_eq!(bits(got), bits(want), "{x:?} {y:?}");
            let (got, want) = (acute_angle_rad_with_norms(x, y), general(x, y, true));
            assert_eq!(bits(got), bits(want), "acute {x:?} {y:?}");
        }
    }

    #[test]
    fn blue_norm2_extreme_exponents_and_subnormals() {
        let big = [1e305, 1e305, 1e305, 1e305];
        let n_big = blue_norm2(&big);
        assert!(((n_big - 2e305) / 2e305).abs() < 1e-15, "got {n_big}");

        let tiny = [1e-305, 1e-305, 1e-305, 1e-305];
        let n_tiny = blue_norm2(&tiny);
        assert!(((n_tiny - 2e-305) / 2e-305).abs() < 1e-15, "got {n_tiny}");

        let sub = [1e-318, 1e-318, 1e-318, 1e-318];
        let n_sub = blue_norm2(&sub);
        let expected = 2.0 * 1e-318_f64;
        assert!(((n_sub - expected) / expected).abs() < 1e-8, "got {n_sub}");
    }

    #[test]
    fn kahan_sec12_tiny_angle_accuracy() {
        // Kahan Mindless.pdf Sec.12: naive acos collapses 1e-12 rad to 0.0!
        let theta_true = 1e-12_f64;
        let x = [1.0, 0.0, 0.0];
        let y = [1.0, theta_true, 0.0];
        let naive = (1.0_f64 / (1.0 + theta_true * theta_true).sqrt())
            .min(1.0)
            .acos();
        assert_eq!(naive, 0.0, "naive acos loses ALL digits at 1e-12 rad");

        let kahan = angle_rad(&x, &y);
        assert!(
            ((kahan - theta_true) / theta_true).abs() < 1e-14,
            "kahan={kahan:e}, true={theta_true:e}"
        );

        // Extreme scaling invariance (1e250 vs 1e-250)
        let xs = [1e250, 0.0, 0.0];
        let ys = [1e-250, 1e-250 * theta_true, 0.0];
        let kahan_scaled = angle_rad(&xs, &ys);
        assert!(((kahan_scaled - theta_true) / theta_true).abs() < 1e-14);

        // Antipodal (pi - 1e-12)
        let y_anti = [-1.0, theta_true, 0.0];
        let a_anti = angle_rad(&x, &y_anti);
        assert!(((PI - a_anti) - theta_true).abs() < 1e-15);

        // Acute unsigned axis angle
        let acute = acute_angle_rad(&x, &y_anti);
        assert!(((acute - theta_true) / theta_true).abs() < 1e-14);
    }

    #[test]
    fn knyazev_argentati_subspace_angles_tiny_and_orthogonal() {
        // 2D subspace in R^4 rotated by theta1 = 1e-11 rad and theta2 = 0.7 rad
        let t1 = 1e-11_f64;
        let t2 = 0.7_f64;
        // Column-major 4 x 2 bases:
        let qa = [
            1.0, 0.0, 0.0, 0.0, // col 0 = e0
            0.0, 1.0, 0.0, 0.0, // col 1 = e1
        ];
        let c1 = (1.0 - t1 * t1).sqrt();
        let qb = [
            c1,
            0.0,
            t1,
            0.0, // col 0 rotated by t1 in (e0, e2)
            0.0,
            t2.cos(),
            0.0,
            t2.sin(), // col 1 rotated by t2 in (e1, e3)
        ];
        let ang = subspace_angles_rad(&qa, &qb, 4, 2, 2);
        assert_eq!(ang.len(), 2);
        assert!(
            ((ang[0] - t1) / t1).abs() < 1e-10,
            "small angle got {:e}",
            ang[0]
        );
        assert!((ang[1] - t2).abs() < 1e-14, "large angle got {:e}", ang[1]);
    }

    #[test]
    fn log1mexp_slice_returns_the_scalar_bits() {
        crate::lanes::check_limits::<Log1mExp, 1>(
            &[LOG1MEXP_FIRST, 1.0e-300, 1.0e-17, LN2_HI, 4.852, 7.0, 45.0],
            |a| (LOG1MEXP_FIRST..=45.0).contains(&a),
        );
        // Even steps, steps of the exponent, and the neighbours of both changes of formula.
        let mut a: Vec<f64> = (1..60_000).map(|i| f64::from(i) * 7.6e-4).collect();
        a.extend(
            (0..60_000).map(|i| f64::from_bits(0x0170_0000_0000_0000 + i * 0x0000_44ab_57b1_9e63)),
        );
        for limit in [LN2_HI, 128.0_f64.ln(), 45.0] {
            let bits = limit.to_bits();
            a.extend((bits - 2000..bits + 2000).map(f64::from_bits));
        }
        a.extend([
            0.0,
            -0.0,
            -1.0,
            5e-324,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            700.0,
            800.0,
        ]);
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        crate::lanes::assert_isas_match_scalar::<Log1mExp, 1>(&a);
        let mut out = vec![0.0; a.len()];
        log1mexp_slice(&a, &mut out);
        for (&x, y) in a.iter().zip(&out) {
            let want = log1mexp(x);
            assert!(
                y.to_bits() == want.to_bits() || (y.is_nan() && want.is_nan()),
                "{x:e}"
            );
        }
    }

    #[test]
    fn machler_log1mexp_and_log_sinh_no_cancellation() {
        // Tiny a = 1e-12: log(1 - exp(-a)) ~ log(a) - a/2
        let a = 1e-12_f64;
        let got = log1mexp(a);
        let expected = a.ln() - 0.5 * a;
        assert!(
            (got - expected).abs() < 1e-14,
            "got={got}, expected={expected}"
        );

        // Large x = 1000 (sinh overflows f64, log_sinh_positive stays finite!)
        let ls = log_sinh_positive(1000.0);
        assert!((ls - (1000.0 - core::f64::consts::LN_2)).abs() < 1e-12);

        // Small x = 1e-10
        let ls_small = log_sinh_positive(1e-10);
        assert!((ls_small - (1e-10_f64).ln()).abs() < 1e-14);
    }

    #[test]
    fn asinc_and_analytic_derivative_accuracy() {
        assert!((asinc_certified(1.0) - 1.0).abs() < 1e-15);
        assert!((asinc_deriv_certified(1.0) - (-1.0 / 3.0)).abs() < 1e-15);
        // Continuity across x = 0.97 splice
        let left = asinc_deriv_certified(0.97 - 1e-12);
        let right = asinc_deriv_certified(0.97 + 1e-12);
        assert!((left - right).abs() < 1e-9, "left={left}, right={right}");
        // Near x = -1 where 1 - x*x cancels: compare against the true IEEE-754 input gap eps = 1 + xm
        let xm = -1.0 + 1e-12;
        let eps = 1.0 + xm;
        let val = asinc_certified(xm);
        let expected = xm.acos() / (eps * (2.0 - eps)).sqrt();
        assert!(
            ((val - expected) / expected).abs() < 1e-14,
            "val={val:e}, expected={expected:e}"
        );
    }

    #[test]
    fn chan_golub_leveque_no_cancellation() {
        // Naive sum_sq/n - mean^2 loses ALL precision on 1e9 + {1,2,3,4}
        let xs = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0];
        let st = welford_stats(&xs);
        assert!(
            (st.variance_pop() - 1.25).abs() < 1e-12,
            "got {}",
            st.variance_pop()
        );

        let a = welford_stats(&xs[..2]);
        let b = welford_stats(&xs[2..]);
        let merged = chan_merge(a, b);
        assert_eq!(merged.count, 4);
        assert!((merged.variance_pop() - 1.25).abs() < 1e-12);

        let bad = welford_stats(&[1.0, f64::NAN, 2.0]);
        assert!(bad.variance_pop().is_nan() && bad.variance_sample().is_nan());
        assert!(chan_merge(a, bad).m2.is_nan() && chan_merge(bad, a).m2.is_nan());
        let rounded = WelfordState {
            count: 2,
            mean: 0.0,
            m2: -1e-20,
        };
        assert_eq!(rounded.variance_pop(), 0.0);
    }

    #[test]
    fn ruiz_equilibrate_reports_an_entry_that_is_not_finite() {
        let good = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for at in 0..6 {
                for colmajor in [false, true] {
                    let mut a = good;
                    a[at] = bad;
                    let (dr, dc, iters) = if colmajor {
                        ruiz_equilibrate_with_iters_colmajor(&mut a, 2, 3, 50, 1e-12)
                    } else {
                        ruiz_equilibrate_with_iters(&mut a, 2, 3, 50, 1e-12)
                    };
                    assert_eq!((dr.len(), dc.len(), iters), (2, 3, 0));
                    assert!(a.iter().chain(&dr).chain(&dc).all(|v| v.is_nan()));
                }
            }
        }
        let (dr, dc, iters) = ruiz_equilibrate_with_iters(&mut [], 2, 0, 50, 1e-12);
        assert_eq!((dr, dc, iters), (vec![1.0; 2], vec![], 0));
    }

    #[test]
    fn ruiz_equilibrate_mixed_scale_matrix() {
        // Mixed-scale 3x3 matrix (energy + force blocks spanning 1e8)
        let mut a = [1e4, 1e-4, 1e0, 1e-4, 1e-4, 1e-2, 1e0, 1e-2, 1e4];
        let orig = a;
        let (dr, dc) = ruiz_equilibrate(&mut a, 3, 3, 50, 1e-12);
        // Check every row/col inf-norm is ~1.0
        for i in 0..3 {
            let rmax = (0..3).map(|j| a[i * 3 + j].abs()).fold(0.0_f64, f64::max);
            assert!((rmax - 1.0).abs() < 1e-10, "row {i} max={rmax}");
        }
        // Check exact reconstruction diag(dr) * orig * diag(dc) == a
        for i in 0..3 {
            for j in 0..3 {
                let rec = dr[i] * orig[i * 3 + j] * dc[j];
                assert!((rec - a[i * 3 + j]).abs() < 1e-14);
            }
        }
    }

    /// The vector walks give the bits of the plain loops, on every width and with specials.
    #[test]
    fn ruiz_walks_match_the_plain_loops() {
        let values = [
            1.5,
            -0.0,
            0.0,
            -3.25,
            1e-310,
            -1e300,
            f64::NAN,
            7.0,
            f64::INFINITY,
            -2.5,
            1e-200,
        ];
        for (m, n) in [(1, 1), (3, 7), (5, 8), (4, 9), (9, 31), (2, 64)] {
            for skip in [1, 2, 3, 5] {
                let a: Vec<f64> = (0..m * n).map(|i| values[i * skip % 11]).collect();
                let (mut rows, mut cols) = (vec![0.0_f64; m], vec![0.0_f64; n]);
                for (i, row) in a.chunks(n).enumerate() {
                    for (j, v) in row.iter().enumerate() {
                        rows[i] = rows[i].max(v.abs());
                        cols[j] = cols[j].max(v.abs());
                    }
                }
                let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                let mut b = a.clone();
                let (mut r, mut c) = (vec![f64::NAN; m], vec![0.0; n]);
                ruiz_wide(RuizStep::Maxima, &mut b, &mut r, &mut c);
                assert_eq!((bits(&b), bits(&r)), (bits(&a), bits(&rows)));
                assert_eq!(bits(&c), bits(&cols));

                let mut scaled = a.clone();
                for (at, v) in scaled.iter_mut().enumerate().filter(|(_, v)| **v != 0.0) {
                    *v = (*v * rows[at / n]) * cols[at % n];
                }
                ruiz_wide(RuizStep::Scale, &mut b, &mut r, &mut c);
                // The sign of a NaN that `inf * 0` makes is the one of the hardware.
                assert_eq!(bits(&b), bits(&scaled));
            }
        }
    }

    #[test]
    fn rump_fast_acc_sum_exact_sign_and_fab_sum() {
        let hard = [1e16, 1e-16, -1e16];
        assert_eq!(exact_sum_sign(&hard), 1);
        assert!((fast_acc_sum(&hard) - 1e-16).abs() < 1e-30);

        let hard_neg = [1e16, -1e-16, -1e16];
        assert_eq!(exact_sum_sign(&hard_neg), -1);

        let zero_sum = [1e16, -1e16, 1e-16, -1e-16];
        assert_eq!(exact_sum_sign(&zero_sum), 0);

        // FABsum over 4096 entries: compare against exact ReproAcc sum of the IEEE-754 inputs
        // Backward error bound O(b * u * sum |x_i|) = O(64 * 1.1e-16 * 4096) ~ 3e-11
        let xs: Vec<f64> = (0..4096)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 + 1e-12 })
            .collect();
        let got = fab_sum(&xs, 64);
        let exact = fast_acc_sum(&xs);
        assert!((got - exact).abs() < 1e-12, "got={got:e}, exact={exact:e}");
    }

    #[test]
    fn kahan_compensated_quadratic_and_extreme_scale() {
        // Kahan (2004) textbook cancellation: x^2 - 1e8 x + 1 = 0 -> roots ~1e-8 and 1e8
        let (r1, r2) = solve_quadratic_real(1.0, -1e8, 1.0).unwrap();
        assert!(((r1 - 1e-8) / 1e-8).abs() < 1e-15, "r1={r1:e}");
        assert!(((r2 - 1e8) / 1e8).abs() < 1e-15, "r2={r2:e}");

        // Near-double root where naive b*b - 4*a*c loses all bits:
        // (x - (1 + 1e-7))(x - (1 - 1e-7)) = x^2 - 2x + (1 - 1e-14)
        // Use exact dyadic perturbation: a = 1, b = -2, c = 1 - 2^-48 -> roots 1 +/- 2^-24
        let delta = ldexp_f64(1.0, -24);
        let c = 1.0 - ldexp_f64(1.0, -48);
        let (d1, d2) = solve_quadratic_real(1.0, -2.0, c).unwrap();
        assert!((d1 - (1.0 - delta)).abs() < 1e-15, "d1={d1:e}");
        assert!((d2 - (1.0 + delta)).abs() < 1e-15, "d2={d2:e}");

        // Extreme scaling: 1e250 * (x^2 - 3x + 2) = 0 -> roots 1 and 2 (naive overflows!)
        let (s1, s2) = solve_quadratic_real(1e250, -3e250, 2e250).unwrap();
        assert!((s1 - 1.0).abs() < 1e-15 && (s2 - 2.0).abs() < 1e-15);
    }

    #[test]
    fn kahan_needle_triangle_area() {
        // Kahan (2000) needle triangle: sides (100000.0, 99999.9999999, 0.0000002)
        // Exact area ~ 0.008660254... whereas naive Heron gives 0 or huge error
        let a = 1.0e8_f64;
        let b = 1.0e8_f64;
        let c = 1.0_f64;
        // Isosceles triangle with base c=1, legs a=b=1e8 -> height = sqrt(1e16 - 0.25) ~ 1e8, area ~ 0.5e8
        let area = kahan_triangle_area(a, b, c);
        assert!(((area - 0.5e8) / 0.5e8).abs() < 1e-14, "area={area:e}");

        // Extreme scale: equilateral triangle of side 1e150 -> area = sqrt(3)/4 * 1e300
        let big_area = kahan_triangle_area(1e150, 1e150, 1e150);
        let expected_big = (3.0_f64.sqrt() / 4.0) * 1e300;
        assert!(((big_area - expected_big) / expected_big).abs() < 1e-14);
    }

    #[test]
    fn graillat_comp_horner_near_multiple_root() {
        // (x - 1)^5 = x^5 - 5x^4 + 10x^3 - 10x^2 + 5x - 1 evaluated at x = 1 + 2^-10
        let coeffs = [1.0, -5.0, 10.0, -10.0, 5.0, -1.0];
        let eps = ldexp_f64(1.0, -10);
        let x = 1.0 + eps;
        let true_val = ldexp_f64(1.0, -50);
        let got = comp_horner(&coeffs, x);
        // Plain Horner loses ~15 decimal digits here; CompHorner recovers near-full precision!
        assert!(
            ((got - true_val) / true_val).abs() < 1e-12,
            "comp_horner={got:e}, true={true_val:e}"
        );
    }

    #[test]
    fn comp_clenshaw_recovers_cancelling_chebyshev_series() {
        assert_eq!(comp_clenshaw(&[], 0.5), (0.0, 0.0));
        assert_eq!(comp_clenshaw(&[3.5], 0.5), (3.5, 0.0));
        // Exact evaluation of 1 + 2*T_1(0.25) = 1.5
        let (v0, b0) = comp_clenshaw(&[1.0, 2.0], 0.25);
        assert!((v0 - 1.5).abs() <= 1e-15 && b0 > 0.0 && b0 < 1e-14);
        // Ill-conditioned cancelling Chebyshev series at x = 0.5 where T_k(0.5) is periodic:
        // [1, 0.5, -0.5, -1, -0.5, 0.5]
        let t_half = |k: usize| match k % 6 {
            0 => 1.0,
            1 => 0.5,
            2 => -0.5,
            3 => -1.0,
            4 => -0.5,
            _ => 0.5,
        };
        let mut coeffs = [0.0_f64; 16];
        for (k, coeff) in coeffs.iter_mut().enumerate() {
            let mut term = if k % 2 == 0 { 1.0e16 } else { -1.0e16 };
            if k == 0 {
                term += 4096.0;
            }
            *coeff = term / t_half(k);
        }
        let (val, bnd) = comp_clenshaw(&coeffs, 0.5);
        assert!(
            (val - 4096.0).abs() <= 1e-6,
            "comp_clenshaw={val:e}, bound={bnd:e}"
        );
        assert!(bnd.is_finite() && bnd >= 0.0);
    }

    #[test]
    fn comp_clenshaw_bound_covers_underflow() {
        // The exact value is 2^-1075, which is no binary64 number.
        let tiny = f64::from_bits(1);
        let (value, bound) = comp_clenshaw(&[0.0, tiny], 0.5);
        assert!(value == 0.0 || value == tiny);
        assert!(bound >= tiny, "{bound:e}");

        // Multiples of the smallest number, so that integers give the exact value
        // 2^-1074 sum_k c_k T_k(p / 8) = 2^-1074 / 8^(n - 1) sum_k c_k 8^(n - 1) T_k(p / 8).
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for case in 0..20_000 {
            let mut c = [0_i128; 6];
            for c in &mut c {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *c = i128::from(state >> 32) - (1 << 31);
            }
            let p = i128::from(case % 49) - 24;
            let coeffs = c.map(|c| c as f64 * tiny);
            let (value, bound) = comp_clenshaw(&coeffs, p as f64 / 8.0);
            let one = 1_i128 << 15;
            let (mut before, mut now) = (one, one / 8 * p);
            let mut exact = c[0] * before;
            for &c in &c[1..] {
                exact += c * now;
                (before, now) = (now, 2 * p * now / 8 - before);
            }
            let units = |v: f64| i128::from(v.abs().to_bits()) * v.signum() as i128;
            let error = (exact - units(value) * one).abs();
            assert!(
                error <= units(bound) * one,
                "{coeffs:?} at {p}/8: {value:e} {bound:e}"
            );
        }
    }

    #[test]
    fn comp_clenshaw_bound_stays_finite_and_exact_zeros_stay_exact() {
        assert_eq!(comp_clenshaw(&[0.0; 5], 0.5), (0.0, 0.0));
        let mut coeffs = [0.0; 900];
        coeffs[..2].copy_from_slice(&[1.0, 2.0]);
        let (value, bound) = comp_clenshaw(&coeffs, 10.0);
        assert_eq!(value, 21.0);
        assert!(bound < 1e-14, "{bound:e}");
        let (_, normal) = comp_clenshaw(&[1.0, 2.0], 0.25);
        assert!(normal < 1e-15, "{normal:e}");
    }

    #[test]
    fn baudin_smith_robust_complex_div_extreme_exponents() {
        // Overflow test: (1e307 + 1e307 i) / (1e307 - 1e307 i) = i
        let (re, im) = robust_complex_div(1e307, 1e307, 1e307, -1e307);
        assert!(
            re.abs() < 1e-15 && (im - 1.0).abs() < 1e-15,
            "got ({re}, {im})"
        );

        // Underflow test: (1e-307 + 1e-307 i) / (1e-307 + 1e-307 i) = 1
        let (re2, im2) = robust_complex_div(1e-307, 1e-307, 1e-307, 1e-307);
        assert!(
            (re2 - 1.0).abs() < 1e-15 && im2.abs() < 1e-15,
            "got ({re2}, {im2})"
        );

        // NaN inputs must never be swallowed by f64::max (maxNum) into 0.0
        for &(ar, ai, br, bi) in &[
            (0.0, f64::NAN, 1.0, 0.0),
            (0.0, 0.0, f64::NAN, 1.0),
            (1.0, 0.0, 0.0, f64::NAN),
            (f64::NAN, 0.0, 1.0, 1.0),
        ] {
            let (nr, ni) = robust_complex_div(ar, ai, br, bi);
            assert!(
                nr.is_nan() && ni.is_nan(),
                "expected (NaN, NaN) for ({ar}, {ai}) / ({br}, {bi}), got ({nr}, {ni})"
            );
        }
    }

    #[test]
    fn anderson_toms978_safe_givens_extreme_exponents() {
        let (c, s, r) = safe_givens(3e305, 4e305);
        assert!(((r - 5e305) / 5e305).abs() < 1e-15);
        assert!((c - 0.6).abs() < 1e-15 && (s - 0.8).abs() < 1e-15);

        let (cn, sn, rn) = safe_givens(3e-305, 4e-305);
        assert!(((rn - 5e-305) / 5e-305).abs() < 1e-15);
        assert!((cn - 0.6).abs() < 1e-15 && (sn - 0.8).abs() < 1e-15);

        // Subnormal inputs: 3e-315 has ~30-bit subnormal mantissa (1 ULP ~ 1e-9)
        let (c2, s2, r2) = safe_givens(3e-315, 4e-315);
        assert!(((r2 - 5e-315) / 5e-315).abs() < 1e-8, "r2={r2:e}");
        assert!((c2 - 0.6).abs() < 1e-8 && (s2 - 0.8).abs() < 1e-8);

        // NaN inputs must propagate to all three outputs even when the other is 0
        for &(f, g) in &[(0.0, f64::NAN), (f64::NAN, 0.0), (1.0, f64::NAN)] {
            let (nc, ns, nr) = safe_givens(f, g);
            assert!(
                nc.is_nan() && ns.is_nan() && nr.is_nan(),
                "expected (NaN, NaN, NaN) for ({f}, {g}), got ({nc}, {ns}, {nr})"
            );
        }

        let f_flush = -f64::from_bits(1);
        let (cf, sf, rf) = safe_givens(f_flush, 2.0);
        assert!(!cf.is_sign_negative(), "c bits {:016x}", cf.to_bits());
        assert_eq!(sf, -1.0);
        assert_eq!(rf, -2.0);
    }

    #[cfg(not(feature = "std"))]
    #[test]
    fn software_sqrt_no_std_matches_the_wasm_nan_bits() {
        assert_eq!(sqrt_f64_software(-1.0).to_bits(), 0xfff8_0000_0000_0000);
        assert_eq!(
            sqrt_f64_software(f64::NEG_INFINITY).to_bits(),
            0xfff8_0000_0000_0000
        );
        let signaling = f64::from_bits(0x7ff0_0000_0000_0001);
        assert_eq!(
            sqrt_f64_software(signaling).to_bits(),
            0x7ff8_0000_0000_0001
        );
        let negative = f64::from_bits(0xfff0_0000_0000_0001);
        assert_eq!(sqrt_f64_software(negative).to_bits(), 0xfff8_0000_0000_0001);
        assert_eq!(sqrt_f64_software(-0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(sqrt_f64_software(0.0).to_bits(), 0);
        assert_eq!(sqrt_f64_software(4.0), 2.0);
        assert_eq!(
            sqrt_f64_software(f64::INFINITY).to_bits(),
            f64::INFINITY.to_bits()
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn ldexp_and_software_sqrt_match_libm_edges() {
        let scaled = f64::from_bits(0x3fe0_0000_0000_0001);
        assert_eq!(ldexp_f64(scaled, -1074).to_bits(), 1);
        let samples = [
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1.0,
            f64::MAX,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::from_bits(0x001b_dbfc_a060_e7d8),
            f64::NAN,
            f64::from_bits(0x7ff0_0000_0000_0001),
            f64::from_bits(0xfff8_0000_0000_0001),
        ];
        for x in samples {
            let got = sqrt_f64_software(x);
            let expect = x.sqrt();
            assert_eq!(
                got.to_bits(),
                expect.to_bits(),
                "sqrt {:016x} got {:016x}",
                x.to_bits(),
                got.to_bits()
            );
        }
    }

    #[test]
    fn mgs2_reports_a_column_that_is_not_finite() {
        let good = [3.0, 4.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 2.0];
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for at in 0..9 {
                let mut q = good;
                q[at] = bad;
                let clean = at / 3;
                assert_eq!(mgs2_reorthogonalize(&mut q, 3, 3), clean);
                let mut expected = good;
                mgs2_reorthogonalize(&mut expected[..3 * clean], 3, clean);
                assert_eq!(q[..3 * clean], expected[..3 * clean]);
                assert!(q[3 * clean..].iter().all(|v| v.is_nan()));
            }
        }
        // A zero or a dependent column still gives a zero column and a lower rank.
        let mut q = [3.0, 4.0, 0.0, 0.0, 0.0, 2.0];
        assert_eq!(mgs2_reorthogonalize(&mut q, 2, 3), 2);
        assert_eq!(q[2..4], [0.0, 0.0]);
    }

    #[test]
    fn mgs2_keeps_the_direction_of_large_and_small_columns() {
        for scale in [
            1.0,
            2.0_f64.powi(1022),
            2.0_f64.powi(-1022),
            2.0_f64.powi(-1060),
        ] {
            let mut q = [scale, scale, scale, scale, 0.0, scale];
            let mut unit = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0];
            assert_eq!(mgs2_reorthogonalize(&mut unit, 3, 2), 2);
            assert_eq!(mgs2_reorthogonalize(&mut q, 3, 2), 2);
            for (a, b) in q.iter().zip(&unit) {
                assert!((a - b).abs() < 1e-3, "{scale:e}: {q:?}");
            }
            assert!((blue_norm2(&q[..3]) - 1.0).abs() < 1e-15);
            assert!((blue_norm2(&q[3..]) - 1.0).abs() < 1e-15);
        }
    }

    #[test]
    fn mgs2_lauchli_orthogonality() {
        // Lauchli matrix: 4 x 3 with eps = 1e-7 -> kappa ~ 1e7, single-pass MGS loses orthogonality
        let eps = 1e-7_f64;
        // Column-major 4 x 3:
        let mut q = [1.0, eps, 0.0, 0.0, 1.0, 0.0, eps, 0.0, 1.0, 0.0, 0.0, eps];
        let rank = mgs2_reorthogonalize(&mut q, 4, 3);
        assert_eq!(rank, 3);
        // Verify ||Q^T Q - I||_max < 1e-14
        for i in 0..3 {
            for j in 0..3 {
                let mut d = 0.0;
                for row in 0..4 {
                    d += q[i * 4 + row] * q[j * 4 + row];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((d - expected).abs() < 1e-14, "Q^TQ[{i},{j}]={d:e}");
            }
        }
    }

    #[test]
    fn blue_norm2_is_within_four_ulps_of_the_exact_norm() {
        let v: Vec<f64> = (0..257)
            .map(|i| crate::special::sinpi_certified(i as f64 * 0.1178) * 3.5)
            .collect();
        let want = sqrt_f64(crate::repro::repro_dot(&v, &v));
        let got = blue_norm2(&v);
        assert!(
            (got - want).abs() <= 4.0 * f64::EPSILON * want,
            "{got} for {want}"
        );
    }

    #[test]
    fn blue_norm2_simd_lengths_edges_and_rows() {
        for n in [
            0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257,
        ] {
            let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() * 3.5).collect();
            let got = blue_norm2(&v);
            let ref_val = blue_norm2_scaled(&v);
            if n == 0 {
                assert_eq!(got, 0.0);
            } else {
                let rel = (got - ref_val).abs() / ref_val.max(1e-300);
                assert!(
                    rel <= 4.0 * f64::EPSILON,
                    "n={n}: got={got:e} ref={ref_val:e}"
                );
            }
        }
        assert_eq!(blue_norm2(&[0.0; 33]), 0.0);
        assert_eq!(blue_norm2(&[-0.0; 17]), 0.0);
        assert!(blue_norm2(&[1.0, 2.0, f64::NAN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).is_nan());
        let mut with_nan = vec![1.0; 24];
        with_nan[0] = f64::NAN;
        assert!(blue_norm2(&with_nan).is_nan());
        let mut with_inf = vec![1.0; 24];
        with_inf[19] = f64::INFINITY;
        assert!(blue_norm2(&with_inf).is_infinite());

        // Batched row norms match blue_norm2 bit-for-bit.
        let rows = 11usize;
        let cols = 19usize;
        let mat: Vec<f64> = (0..rows * cols)
            .map(|i| {
                if i / cols == 5 {
                    1e305
                } else {
                    ((i as f64) + 1.0) * 0.1
                }
            })
            .collect();
        let mut out = vec![0.0; rows];
        blue_norm2_rows(&mat, rows, cols, &mut out);
        for r in 0..rows {
            assert_eq!(
                out[r].to_bits(),
                blue_norm2(&mat[r * cols..(r + 1) * cols]).to_bits()
            );
        }
    }

    #[test]
    fn kahan_sec12_sub_1e154_chord_underflow_fixed() {
        // Previously underflowed to 0.0 because ||u - v||^2 < 2^-1022 for theta < 1.5e-154.
        for &theta in &[1e-160_f64, 1e-220_f64, 1e-290_f64] {
            for &n in &[3usize, 12, 33] {
                let mut x = vec![0.0; n];
                let mut y = vec![0.0; n];
                x[0] = 1.0;
                y[0] = 1.0;
                y[1] = theta;
                let a = angle_rad(&x, &y);
                assert!(
                    ((a - theta) / theta).abs() < 1e-14,
                    "n={n}, theta={theta:e}, got={a:e}"
                );
                let mut y_neg = vec![0.0; n];
                y_neg[0] = -1.0;
                y_neg[1] = theta;
                let ac = acute_angle_rad(&x, &y_neg);
                assert!(
                    ((ac - theta) / theta).abs() < 1e-14,
                    "acute n={n}, theta={theta:e}, got={ac:e}"
                );
                // Simultaneous extreme norm (1e305) + tiny angle (1e-160)
                let mut xs = vec![0.0; n];
                let mut ys = vec![0.0; n];
                xs[0] = 1e305;
                ys[0] = 1e305;
                ys[1] = 1e305 * theta;
                let a_ext = angle_rad(&xs, &ys);
                assert!(
                    ((a_ext - theta) / theta).abs() < 1e-14,
                    "extreme n={n}, theta={theta:e}, got={a_ext:e}"
                );
            }
        }
    }

    #[test]
    fn ruiz_equilibrate_colmajor_matches_rowmajor() {
        let m = 4usize;
        let n = 3usize;
        let mut a_rm = vec![
            1e4, 1e-4, 1e0, 1e-4, 1e-4, 1e-2, 1e0, 1e-2, 1e4, 1e2, 1e-3, 1e1,
        ];
        let mut a_cm = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                a_cm[j * m + i] = a_rm[i * n + j];
            }
        }
        let orig_cm = a_cm.clone();
        let (dr_rm, dc_rm, it_rm) = ruiz_equilibrate_with_iters(&mut a_rm, m, n, 50, 1e-12);
        let (dr_cm, dc_cm, it_cm) =
            ruiz_equilibrate_with_iters_colmajor(&mut a_cm, m, n, 50, 1e-12);
        assert_eq!(it_rm, it_cm);
        for i in 0..m {
            assert!(((dr_cm[i] - dr_rm[i]) / dr_rm[i]).abs() < 1e-14);
        }
        for j in 0..n {
            assert!(((dc_cm[j] - dc_rm[j]) / dc_rm[j]).abs() < 1e-14);
        }
        for i in 0..m {
            for j in 0..n {
                let rec = dr_cm[i] * orig_cm[j * m + i] * dc_cm[j];
                assert!((rec - a_cm[j * m + i]).abs() < 1e-14);
                assert!((a_cm[j * m + i] - a_rm[i * n + j]).abs() < 1e-14);
            }
        }
    }

    #[test]
    // The scalar references are only compared inside the x86_64 blocks.
    #[cfg_attr(
        not(all(feature = "std", target_arch = "x86_64")),
        allow(unused_variables)
    )]
    fn cross_isa_blue_norm2_and_angles_bit_exact() {
        let mut lengths: Vec<usize> = (0..=67).collect();
        lengths.extend_from_slice(&[127, 128, 129, 257]);
        for &n in &lengths {
            let x: Vec<f64> = (0..n)
                .map(|i| {
                    let t = ((i * 29 + 5) as f64) * 0.071;
                    let (s, c) = crate::special::sincospi_certified(t);
                    if i % 13 == 0 {
                        s * 3.5 + 1.0e-7
                    } else {
                        c * 1.25
                    }
                })
                .collect();
            let y: Vec<f64> = (0..n)
                .map(|i| {
                    let t = ((i * 29 + 5) as f64) * 0.071;
                    let (s, c) = crate::special::sincospi_certified(t);
                    if i % 13 == 0 {
                        s * 3.5 + 1.0e-7 + 1.0e-12
                    } else {
                        c * 1.25 - 1.0e-11 * ((i + 1) as f64)
                    }
                })
                .collect();

            let (ref_max, ref_acc) = blue_norm2_pass_scalar(&x);
            if n > 0 {
                assert_eq!(
                    blue_norm2(&x).to_bits(),
                    sqrt_f64(ref_acc.value().max(0.0)).to_bits(),
                    "blue_norm2 dispatch vs scalar n={n}"
                );
            }
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            {
                if n >= 8
                    && std::is_x86_feature_detected!("avx2")
                    && std::is_x86_feature_detected!("fma")
                {
                    let (m2, a2) = unsafe { blue_norm2_pass_avx2_fma(&x) };
                    assert_eq!(m2.to_bits(), ref_max.to_bits(), "blue_norm2 avx2 max n={n}");
                    assert_eq!(
                        a2.raw_sum().to_bits(),
                        ref_acc.raw_sum().to_bits(),
                        "blue_norm2 avx2 sum n={n}"
                    );
                    assert_eq!(
                        a2.raw_comp().to_bits(),
                        ref_acc.raw_comp().to_bits(),
                        "blue_norm2 avx2 comp n={n}"
                    );
                }
                if n >= 8 && std::is_x86_feature_detected!("avx512f") {
                    let (m5, a5) = unsafe { blue_norm2_pass_avx512(&x) };
                    assert_eq!(
                        m5.to_bits(),
                        ref_max.to_bits(),
                        "blue_norm2 avx512 max n={n}"
                    );
                    assert_eq!(
                        a5.raw_sum().to_bits(),
                        ref_acc.raw_sum().to_bits(),
                        "blue_norm2 avx512 sum n={n}"
                    );
                    assert_eq!(
                        a5.raw_comp().to_bits(),
                        ref_acc.raw_comp().to_bits(),
                        "blue_norm2 avx512 comp n={n}"
                    );
                }
                #[cfg(not(target_feature = "fma"))]
                if std::is_x86_feature_detected!("fma") {
                    let (mf, af) = unsafe { blue_norm2_pass_fma(&x) };
                    assert_eq!(mf.to_bits(), ref_max.to_bits(), "blue_norm2 fma max n={n}");
                    assert_eq!(
                        af.raw_sum().to_bits(),
                        ref_acc.raw_sum().to_bits(),
                        "blue_norm2 fma sum n={n}"
                    );
                    assert_eq!(
                        af.raw_comp().to_bits(),
                        ref_acc.raw_comp().to_bits(),
                        "blue_norm2 fma comp n={n}"
                    );
                }
            }
            if n > 0 {
                let inv_nx = 1.0 / blue_norm2(&x);
                let inv_ny = 1.0 / blue_norm2(&y);
                let (rmd, rad, rms, ras) = chord_pass_safe_scalar(&x, &y, inv_nx, inv_ny);
                #[cfg(all(feature = "std", target_arch = "x86_64"))]
                {
                    if n >= 4
                        && std::is_x86_feature_detected!("avx2")
                        && std::is_x86_feature_detected!("fma")
                    {
                        let (md, ad, ms, as_) =
                            unsafe { chord_pass_safe_avx2_fma(&x, &y, inv_nx, inv_ny) };
                        assert_eq!(md.to_bits(), rmd.to_bits(), "chord avx2 md n={n}");
                        assert_eq!(ms.to_bits(), rms.to_bits(), "chord avx2 ms n={n}");
                        assert_eq!(
                            ad.raw_sum().to_bits(),
                            rad.raw_sum().to_bits(),
                            "chord avx2 ad.sum n={n}"
                        );
                        assert_eq!(
                            ad.raw_comp().to_bits(),
                            rad.raw_comp().to_bits(),
                            "chord avx2 ad.comp n={n}"
                        );
                        assert_eq!(
                            as_.raw_sum().to_bits(),
                            ras.raw_sum().to_bits(),
                            "chord avx2 as.sum n={n}"
                        );
                        assert_eq!(
                            as_.raw_comp().to_bits(),
                            ras.raw_comp().to_bits(),
                            "chord avx2 as.comp n={n}"
                        );
                    }
                    if n >= 8 && std::is_x86_feature_detected!("avx512f") {
                        let (md, ad, ms, as_) =
                            unsafe { chord_pass_safe_avx512(&x, &y, inv_nx, inv_ny) };
                        assert_eq!(md.to_bits(), rmd.to_bits(), "chord avx512 md n={n}");
                        assert_eq!(ms.to_bits(), rms.to_bits(), "chord avx512 ms n={n}");
                        assert_eq!(
                            ad.raw_sum().to_bits(),
                            rad.raw_sum().to_bits(),
                            "chord avx512 ad.sum n={n}"
                        );
                        assert_eq!(
                            ad.raw_comp().to_bits(),
                            rad.raw_comp().to_bits(),
                            "chord avx512 ad.comp n={n}"
                        );
                        assert_eq!(
                            as_.raw_sum().to_bits(),
                            ras.raw_sum().to_bits(),
                            "chord avx512 as.sum n={n}"
                        );
                        assert_eq!(
                            as_.raw_comp().to_bits(),
                            ras.raw_comp().to_bits(),
                            "chord avx512 as.comp n={n}"
                        );
                    }
                    #[cfg(not(target_feature = "fma"))]
                    if std::is_x86_feature_detected!("fma") {
                        let (md, ad, ms, as_) =
                            unsafe { chord_pass_safe_fma(&x, &y, inv_nx, inv_ny) };
                        assert_eq!(md.to_bits(), rmd.to_bits(), "chord fma md n={n}");
                        assert_eq!(ms.to_bits(), rms.to_bits(), "chord fma ms n={n}");
                        assert_eq!(
                            ad.raw_sum().to_bits(),
                            rad.raw_sum().to_bits(),
                            "chord fma ad.sum n={n}"
                        );
                        assert_eq!(
                            ad.raw_comp().to_bits(),
                            rad.raw_comp().to_bits(),
                            "chord fma ad.comp n={n}"
                        );
                        assert_eq!(
                            as_.raw_sum().to_bits(),
                            ras.raw_sum().to_bits(),
                            "chord fma as.sum n={n}"
                        );
                        assert_eq!(
                            as_.raw_comp().to_bits(),
                            ras.raw_comp().to_bits(),
                            "chord fma as.comp n={n}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn dominating_norm_keeps_twosum_bits() {
        let lengths = [
            16usize, 17, 23, 24, 31, 32, 63, 64, 127, 255, 256, 1024, 4097,
        ];
        for &n in &lengths {
            let mut uniform = vec![0.0; n];
            let mut rising = vec![0.0; n];
            let mut falling = vec![0.0; n];
            let mut wide = vec![0.0; n];
            let mut signed = vec![0.0; n];
            let mut tiny = vec![1.0; n];
            for i in 0..n {
                uniform[i] = ((i * 17 + 3) % 97) as f64 * 0.01 + 0.25;
                rising[i] = (i + 1) as f64;
                falling[i] = (n - i) as f64;
                let exp = if i % 7 == 0 {
                    -300
                } else {
                    (i % 50) as i32 - 20
                };
                wide[i] = f64::from_bits(((exp + 1023) as u64) << 52);
                signed[i] = if i % 2 == 0 { uniform[i] } else { -uniform[i] };
            }
            tiny[n / 3] = f64::from_bits(511_u64 << 52);
            tiny[n - 2] = -0.0;
            let mut huge = vec![1.0; n];
            huge[n / 2] = 1.0e200;
            let mut nonfin = vec![1.0; n];
            nonfin[1] = f64::INFINITY;
            nonfin[n / 2] = f64::NAN;
            let mut sub = vec![0.5; n];
            sub[0] = f64::from_bits(1);
            let vectors = [
                uniform, rising, falling, wide, signed, tiny, huge, nonfin, sub,
            ];
            for (case, x) in vectors.iter().enumerate() {
                let (scalar_max, scalar) = blue_norm2_pass_scalar(x);
                let finite = x.iter().all(|v| v.is_finite());
                #[cfg(all(feature = "std", target_arch = "x86_64"))]
                {
                    if std::is_x86_feature_detected!("avx512f") {
                        let (old_max, old) = unsafe { blue_norm2_avx512_twosum(x) };
                        let (new_max, new) = unsafe { blue_norm2_pass_avx512(x) };
                        assert_eq!(new_max.to_bits(), old_max.to_bits(), "max {n} {case}");
                        assert_eq!(
                            new.raw_sum().to_bits(),
                            old.raw_sum().to_bits(),
                            "sum {n} {case}"
                        );
                        assert_eq!(
                            new.raw_comp().to_bits(),
                            old.raw_comp().to_bits(),
                            "comp {n} {case}"
                        );
                        if finite && case <= 4 {
                            let fast = unsafe {
                                blue_norm2_avx512_dominating::<false, true>(
                                    x,
                                    0,
                                    0,
                                    NORM_TWOSUM_PREFIX,
                                )
                            };
                            let (fast_max, fast_acc) = fast.expect("in-range vector");
                            assert_eq!(fast_max.to_bits(), scalar_max.to_bits(), "fast max {n}");
                            assert_eq!(fast_acc.raw_sum().to_bits(), scalar.raw_sum().to_bits());
                            assert_eq!(fast_acc.raw_comp().to_bits(), scalar.raw_comp().to_bits());
                        }
                    }
                    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
                    {
                        let (old_max, old) = unsafe { blue_norm2_avx2_twosum(x) };
                        let (new_max, new) = unsafe { blue_norm2_pass_avx2_fma(x) };
                        assert_eq!(new_max.to_bits(), old_max.to_bits(), "avx2 max {n} {case}");
                        assert_eq!(
                            new.raw_sum().to_bits(),
                            old.raw_sum().to_bits(),
                            "avx2 sum {n} {case}"
                        );
                        assert_eq!(
                            new.raw_comp().to_bits(),
                            old.raw_comp().to_bits(),
                            "avx2 comp {n} {case}"
                        );
                        if finite && case <= 4 {
                            let fast = unsafe { blue_norm2_avx2_dominating::<false>(x, 0, 0) };
                            let (fast_max, fast_acc) = fast.expect("in-range avx2 vector");
                            assert_eq!(fast_max.to_bits(), scalar_max.to_bits(), "avx2 fast {n}");
                            assert_eq!(fast_acc.raw_sum().to_bits(), scalar.raw_sum().to_bits());
                            assert_eq!(fast_acc.raw_comp().to_bits(), scalar.raw_comp().to_bits());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn failed_norm_tail_matches_the_twosum() {
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        {
            if !std::is_x86_feature_detected!("avx512f") {
                return;
            }
            let check = |x: &[f64]| {
                let (old_max, old) = unsafe { blue_norm2_avx512_twosum(x) };
                let (new_max, new) = unsafe { blue_norm2_pass_avx512(x) };
                assert_eq!(new_max.to_bits(), old_max.to_bits(), "max");
                assert_eq!(new.raw_sum().to_bits(), old.raw_sum().to_bits(), "sum");
                assert_eq!(new.raw_comp().to_bits(), old.raw_comp().to_bits(), "comp");
            };
            for &n in &[2048usize, 2176, 4096, 8192, 16384, 100_000] {
                let mut positive = vec![0.0; n];
                let mut zeros = vec![0.0; n];
                let mut late = vec![0.0; n];
                let mut huge = vec![1.0; n];
                let mut tiny = vec![0.5; n];
                for i in 0..n {
                    let value = 0.25 + (i % 17) as f64 * 0.01;
                    positive[i] = value;
                    zeros[i] = if i % 3 == 0 { 0.0 } else { value };
                    late[i] = value;
                    huge[i] = value;
                    tiny[i] = value;
                }
                if n > 1 {
                    late[n - 1] = 0.0;
                }
                huge[n / 2] = 1.0e200;
                tiny[(n / 2).saturating_sub(1)] = f64::from_bits(1);
                check(&positive);
                check(&zeros);
                check(&late);
                check(&huge);
                check(&tiny);
                let mut nonfin = positive.clone();
                nonfin[n / 2] = f64::NAN;
                check(&nonfin);
            }
        }
    }

    #[test]
    fn weighted_welford_and_chan_merge_match_exact_and_cancel_free() {
        let base = 1.0e9_f64;
        let xs = [base + 1.0, base + 2.0, base + 3.0, base + 4.0];
        let ws = [1.0, 1.0, 1.0, 1.0];
        let uw = welford_stats(&xs);
        let ww = weighted_welford_stats(&xs, &ws);
        assert_eq!(ww.count, uw.count);
        assert!((ww.mean - uw.mean).abs() < 1e-12);
        assert!((ww.variance_pop() - uw.variance_pop()).abs() < 1e-12);
        assert!((ww.variance_reliability() - uw.variance_sample()).abs() < 1e-12);
        assert!((ww.effective_sample_size() - 4.0).abs() < 1e-12);

        let xs2 = [base + 1.0, base + 2.0, base + 5.0, base + 9.0, base + 10.0];
        let ws2 = [0.5, 2.0, 0.0, 1.5, 3.0];
        let full = weighted_welford_stats(&xs2, &ws2);
        assert_eq!(full.count, 4);
        // Exact analytical weighted M2 = 706 / 7 (recovered to full binary64 precision at 1e9).
        assert!((full.m2 - 706.0 / 7.0).abs() < 1e-13);
        let left = weighted_welford_stats(&xs2[..2], &ws2[..2]);
        let right = weighted_welford_stats(&xs2[2..], &ws2[2..]);
        let merged = weighted_chan_merge(left, right);
        assert_eq!(merged.count, full.count);
        assert!((merged.w_sum - full.w_sum).abs() < 1e-13);
        assert!((merged.w_sum2 - full.w_sum2).abs() < 1e-13);
        assert!((merged.mean - full.mean).abs() < 1e-11);
        // Scalar binary64 sub-block means at 1e9 have ULP = 2^-23 ~ 1.19e-7, bounding merge delta^2 error to ~2e-7.
        assert!((merged.m2 - full.m2).abs() < 1e-6);
        assert!(merged.standard_error().is_finite() && merged.standard_error() > 0.0);

        // When sub-block means are exact in f64 at 1e9 (1e9 + 1.75 and 1e9 + 9.625), Chan merge is exact.
        let ws_exact = [1.0, 3.0, 0.0, 1.5, 2.5];
        let full_ex = weighted_welford_stats(&xs2, &ws_exact);
        let merged_ex = weighted_chan_merge(
            weighted_welford_stats(&xs2[..2], &ws_exact[..2]),
            weighted_welford_stats(&xs2[2..], &ws_exact[2..]),
        );
        assert!((merged_ex.m2 - full_ex.m2).abs() < 1e-12);

        let empty = WeightedWelfordState::new();
        assert_eq!(weighted_chan_merge(empty, full), full);
        assert_eq!(weighted_chan_merge(full, empty), full);

        let mut bad = WeightedWelfordState::new();
        bad.push(1.0, -0.5);
        assert!(bad.mean.is_nan() && bad.w_sum.is_nan());
    }

    #[test]
    fn flyvbjerg_petersen_and_suffix_equilibration_detect_plateau_and_burnin() {
        // AR(1) correlated chain around 1e9: variance must never suffer cancellation.
        let n = 512usize;
        let mut chain = vec![0.0_f64; n];
        let mut cur = 0.0_f64;
        for (i, slot) in chain.iter_mut().enumerate() {
            let noise = if (i * 37 + 11) % 2 == 0 { 1.0 } else { -1.0 };
            cur = 0.75 * cur + noise;
            *slot = 1.0e9 + cur;
        }
        let levels = flyvbjerg_petersen_blocking(&chain);
        assert!(levels.len() >= 7);
        assert_eq!(levels[0].block_size, 1);
        assert_eq!(levels[0].n_blocks, n);
        assert!(
            levels
                .iter()
                .all(|lv| lv.variance >= 0.0 && lv.se.is_finite())
        );
        let cert = flyvbjerg_petersen_certified_se(&chain);
        assert!(cert.se >= levels[0].se);
        assert!(cert.n_blocks >= 4);

        // Exponential transient followed by stationary signal around 1e9.
        let mut traj = vec![0.0_f64; 200];
        for (t, slot) in traj.iter_mut().enumerate() {
            let transient = if t < 50 {
                50.0 * crate::elem::exp_certified(-(t as f64) / 8.0)
            } else {
                0.0
            };
            let osc = if t % 2 == 0 { 0.1 } else { -0.1 };
            *slot = 1.0e9 + transient + osc;
        }
        let eq = suffix_scatter_equilibration(&traj);
        assert!(
            eq.burn_in >= 25 && eq.burn_in <= 150,
            "burn_in={}",
            eq.burn_in
        );
        assert!(eq.n_eff >= 50);
        assert!(eq.se < 0.05, "se={}", eq.se);
        assert!((eq.mean - 1.0e9).abs() < 0.2);

        assert!(flyvbjerg_petersen_blocking(&[1.0]).is_empty());
        assert!(flyvbjerg_petersen_certified_se(&[1.0]).se.is_nan());
        assert!(suffix_scatter_equilibration(&[1.0]).se.is_nan());

        // Weighted Flyvbjerg-Petersen blocking matches unweighted blocking for uniform weights,
        // is invariant under arbitrary positive power-of-two weight rescaling, and eliminates
        // cancellation on large offsets with unequal weights.
        let ones = vec![1.0_f64; n];
        let w_uniform = flyvbjerg_petersen_weighted_blocking(&chain, &ones);
        assert_eq!(w_uniform.len(), levels.len());
        for (u, w) in levels.iter().zip(w_uniform.iter()) {
            assert_eq!(u.block_size, w.block_size);
            assert_eq!(u.n_blocks, w.n_blocks);
            assert!((u.mean - w.mean).abs() <= 1.0e-12 * u.mean.abs());
            assert!((u.se - w.se).abs() <= 1.0e-12 * u.se.abs().max(1.0e-15));
        }
        let weights: Vec<f64> = (0..32).map(|i| 1.0 + ((i % 5) as f64) * 0.5).collect();
        let w_big: Vec<f64> = weights.iter().map(|&w| ldexp_f64(w, 600)).collect();
        let w_tiny: Vec<f64> = weights.iter().map(|&w| ldexp_f64(w, -600)).collect();
        let sub_chain = &chain[..32];
        let lv_base = flyvbjerg_petersen_weighted_blocking(sub_chain, &weights);
        let lv_big = flyvbjerg_petersen_weighted_blocking(sub_chain, &w_big);
        let lv_tiny = flyvbjerg_petersen_weighted_blocking(sub_chain, &w_tiny);
        assert_eq!(lv_base, lv_big);
        assert_eq!(lv_base, lv_tiny);

        // White (1997) MSER-1 equilibration with bounded max_discard = n / 2.
        let mser = mser_equilibration(&traj, traj.len() / 2);
        assert!(mser.burn_in >= 20 && mser.burn_in <= traj.len() / 2);
        assert_eq!(mser.n_eff, traj.len() - mser.burn_in);
        let short = &traj[..20];
        let mser_short = mser_equilibration(short, short.len() / 2);
        assert!(mser_short.burn_in <= short.len() / 2);
        assert!(mser_equilibration(&[1.0], 0).se.is_nan());
    }

    #[test]
    fn lp_norm_and_distance_certified_rank_invariant_and_overflow_safe() {
        let x = [1.0e16, 1.0, -1.0e16, 0.25];
        let y = [1.0e16, 0.0, -1.0e16, -0.75];
        let l1 = l1_distance_certified(&x, &y);
        assert_eq!(l1, 2.0);
        let xr = [0.25, -1.0e16, 1.0, 1.0e16];
        let yr = [-0.75, -1.0e16, 0.0, 1.0e16];
        assert_eq!(l1.to_bits(), l1_distance_certified(&xr, &yr).to_bits());

        // Extreme scale + subnormal exact cancellation (no overflow/underflow).
        let huge = [3.0e305, 4.0e305];
        assert!(((lp_norm_certified(&huge, 2.0) - 5.0e305) / 5.0e305).abs() < 1e-15);
        assert!(
            ((lp_norm_certified(&huge, 3.0) - crate::power::cbrt_certified(91.0) * 1e305) / 1e305)
                .abs()
                < 1e-14
        );
        assert_eq!(lp_norm_certified(&huge, f64::INFINITY), 4.0e305);

        let sub = [3.0e-318, 4.0e-318];
        let lp_sub = lp_norm_certified(&sub, 2.0);
        assert!(((lp_sub - 5.0e-318) / 5.0e-318).abs() < 1e-5);
        let lp_sub3 = lp_norm_certified(&sub, 3.0);
        assert!(lp_sub3 > 4.0e-318 && lp_sub3 < 5.0e-318);

        // Simultaneous huge cancelling coordinate + subnormal non-zero difference.
        let x_mix = [1.0e308, 1.0e-320];
        let y_mix = [1.0e308, 0.0];
        assert_eq!(lp_distance_certified(&x_mix, &y_mix, 3.0), 1.0e-320);
        assert_eq!(lp_distance_certified(&x_mix, &y_mix, 2.0), 1.0e-320);
        assert_eq!(
            lp_distance_certified(&x_mix, &y_mix, f64::INFINITY),
            1.0e-320
        );

        // Overflowing single coordinate difference still yields +inf (not NaN).
        assert!(lp_distance_certified(&[1.0e308], &[-1.0e308], 2.0).is_infinite());
        assert!(l1_distance_certified(&[1.0e308], &[-1.0e308]).is_infinite());

        // Permutation invariance for non-integer p = 1.5.
        let a = [1.0, 1.0e-7, 3.5, 2.25, 1.0e-12];
        let b = [0.25, -1.0e-7, 3.5, 0.5, 0.0];
        let ar = [1.0e-12, 2.25, 3.5, 1.0e-7, 1.0];
        let br = [0.0, 0.5, 3.5, -1.0e-7, 0.25];
        assert_eq!(
            lp_distance_certified(&a, &b, 1.5).to_bits(),
            lp_distance_certified(&ar, &br, 1.5).to_bits()
        );
        assert!(lp_norm_certified(&a, 0.0).is_nan());
        assert!(lp_distance_certified(&a, &b, -1.0).is_nan());
    }

    #[test]
    fn weiszfeld_geometric_median_vardi_zhang_rank_invariant_and_scale_safe() {
        // 1. Symmetric cross with center point: exact optimum at data point (0, 0).
        let cross = [
            -1.0, 0.0, //
            1.0, 0.0, //
            0.0, -1.0, //
            0.0, 1.0, //
            0.0, 0.0,
        ];
        let res = weiszfeld_geometric_median_certified(&cross, &[], 5, 2, 200, 1.0e-13).unwrap();
        assert!(res.converged);
        assert!(res.median[0].abs() < 1.0e-14 && res.median[1].abs() < 1.0e-14);
        assert_eq!(res.subgrad_norm, 0.0);
        assert!((res.objective - 4.0).abs() < 1.0e-14);

        // 2. Coincidence at NON-optimal data point: centroid hits (0, 0) where weight 0.2 < ||R||.
        // Points: (-2, 0) w=1, (1, 1) w=1, (1, -1) w=1, (0, 0) w=0.2 => centroid = (0, 0),
        // R(0, 0) = (1 - 2/sqrt(2), 0) = (1 - sqrt(2), 0), |R| = 0.4142 > 0.2 so median shifts right!
        let pts_sing = [
            -2.0, 0.0, //
            1.0, 1.0, //
            1.0, -1.0, //
            0.0, 0.0,
        ];
        let w_sing = [1.0, 1.0, 1.0, 0.2];
        let res_s =
            weiszfeld_geometric_median_certified(&pts_sing, &w_sing, 4, 2, 500, 1.0e-13).unwrap();
        assert!(res_s.converged);
        assert!(res_s.median[0] > 0.05 && res_s.median[1].abs() < 1.0e-13);
        assert!(res_s.subgrad_norm < 1.0e-11);

        // 3. Exact bit-for-bit permutation (rank) invariance.
        let pts_perm = [
            0.0, 0.0, //
            1.0, -1.0, //
            -2.0, 0.0, //
            1.0, 1.0,
        ];
        let w_perm = [0.2, 1.0, 1.0, 1.0];
        let res_p =
            weiszfeld_geometric_median_certified(&pts_perm, &w_perm, 4, 2, 500, 1.0e-13).unwrap();
        assert_eq!(res_s.median[0].to_bits(), res_p.median[0].to_bits());
        assert_eq!(res_s.median[1].to_bits(), res_p.median[1].to_bits());
        assert_eq!(res_s.objective.to_bits(), res_p.objective.to_bits());

        // 4. Extreme scale (1e300) and large offset (1e9 + delta) without overflow/cancellation.
        let huge = [
            -1.0e300, 0.0, //
            1.0e300, 0.0, //
            0.0, -1.0e300, //
            0.0, 1.0e300,
        ];
        let res_h = weiszfeld_geometric_median_certified(&huge, &[], 4, 2, 200, 1.0e-12).unwrap();
        assert!(res_h.converged && res_h.objective.is_finite());
        assert!(((res_h.objective - 4.0e300) / 4.0e300).abs() < 1.0e-14);

        let off = 1.0e9;
        let shifted = [
            off - 1.0,
            off, //
            off + 1.0,
            off, //
            off,
            off - 1.0, //
            off,
            off + 1.0,
        ];
        let res_off =
            weiszfeld_geometric_median_certified(&shifted, &[], 4, 2, 200, 1.0e-13).unwrap();
        assert!((res_off.median[0] - off).abs() < 1.0e-14);
        assert!((res_off.median[1] - off).abs() < 1.0e-14);

        // 5. Invalid inputs rejected.
        assert!(weiszfeld_geometric_median_certified(&[], &[], 0, 2, 10, 1e-9).is_none());
        assert!(
            weiszfeld_geometric_median_certified(
                &cross,
                &[-1.0, 1.0, 1.0, 1.0, 1.0],
                5,
                2,
                10,
                1e-9
            )
            .is_none()
        );
    }
}

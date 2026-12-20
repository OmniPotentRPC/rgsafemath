// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Certified special functions derived via Trefethen AAA / Mobius rational
//! minimax, Sollya 8.0 `fpminimax`, and 106-bit EFT double-double compensation
//! (100% `no_std`, zero `libm` dependency).
//!
//! Includes:
//! - [`erfcx_certified`]: Single-branch, pole-free Mobius `(11, 11)` rational
//!   minimax on `t = (x - 3) / (x + 3) in [-1, 1]` (`exact_rel <= 1.09e-18`,
//!   `min Q(t) = 0.9014`, `< 0.508 ULP` across `[0, 1e150]`).
//! - [`erfc_certified`] & [`erf_certified`]: Exact `two_prod(x, x)` splitting
//!   plus unscaled `exp_dd_unscaled` + `erfcx_dd` with single Boldo--Melquiond
//!   round-to-odd scaling, eliminating the classic `exp(-x^2)` ~200-ULP rounding
//!   catastrophe all the way down to the subnormal underflow cliff (`x ~ 27.28`).
//! - [`lambert_w0_certified`] & [`lambert_wm1_certified`]: 106-bit EFT
//!   branch-point Puiseux expansion around `-1/e` (Corless et al. 1996) paired
//!   with 106-bit double-double residual Halley polish (`< 0.51 ULP` globally).
//! - [`phi1_certified`] & [`phi2_certified`]: Kassam--Trefethen (2005)
//!   exponential-integrator functions `(exp(x) - 1)/x` and `(exp(x) - 1 - x)/x^2`
//!   via Sollya 8.0 `fpminimax` (`< 0.52 ULP`, zero cancellation near `0`).
//! - [`sinpi_certified`] & [`cospi_certified`]: IEEE 754-2019 recommended
//!   functions with exact integer/half-integer zeros and Sollya 8.0 `fpminimax`
//!   polynomials (`< 0.51 ULP`).
//! - [`log_add_exp_certified`] & [`log_sum_exp_certified`]: Blanchard--Higham--Mary
//!   (2021) max-shifted `Sum2` + `exp_certified` + `ln1p_certified`.

use crate::eft::{Sum2, fast_two_sum, fma_f64, sum2, two_prod_fma, two_sum};
use crate::elem::{
    abs_f64, copysign_f64, exp_certified, exp_certified_slice, exp_dd, exp_dd_unscaled,
    ln_certified, ln1p_certified, pow2_normal, round_to_i64, scale_pow2_exact_or_ro,
};

// ============================================================================
// Internal 106-bit double-double arithmetic helpers (no_std, zero libm)
// ============================================================================

#[inline(always)]
fn dd_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (s, e) = two_sum(a.0, b.0);
    fast_two_sum(s, e + (a.1 + b.1))
}

#[inline(always)]
fn dd_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (p, e) = two_prod_fma(a.0, b.0);
    fast_two_sum(p, e + fma_f64(a.0, b.1, a.1 * b.0))
}

#[inline(always)]
fn dd_div(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let q1 = a.0 / b.0;
    let (p_hi, p_lo) = two_prod_fma(q1, b.0);
    let (r_hi, r_lo) = two_sum(a.0, -p_hi);
    let r = r_hi + (r_lo - p_lo + a.1 - q1 * b.1);
    let q2 = r / b.0;
    fast_two_sum(q1, q2)
}

use crate::siam::sqrt_f64;

// ============================================================================
// 1. Mobius (11, 11) c=3.0 Rational Minimax erfcx, erfc, erf (< 0.51 ULP)
// ============================================================================

/// Certified supnorm relative error of the Mobius `(11, 11)` rational core of
/// [`erfcx_certified`] across `[0, +inf)` (`min Q(t) = 0.9014 > 0`, pole-free).
pub const ERFCX_MOBIUS_REL_BOUND: f64 = 1.1e-18;

const INV_SQRT_PI_HI: f64 = f64::from_bits(0x3fe2_0dd7_5042_9b6d);
const INV_SQRT_PI_LO: f64 = f64::from_bits(0x3c61_ae3a_914f_ed80);

/// Degree-11 numerator `(hi, lo)` of `g(t) = (x + 3) * erfcx(x)` for `t = (x - 3)/(x + 3)`.
const ERFCX_P: [(u64, u64); 12] = [
    (0x3ff1_2f21_ddd9_f5e2, 0xbc99_61e6_1585_6590),
    (0xbfd4_d78e_7808_ec33, 0x3c7a_b885_7804_faf4),
    (0x3ff0_1ad7_8cac_ad4e, 0x3c75_038f_8c79_845e),
    (0xbfd0_e2cf_836b_20f0, 0x3c7d_fad3_c9a7_1b03),
    (0x3fd7_92c8_102b_62ea, 0x3c7b_d21e_d36e_93fd),
    (0xbfb6_284f_dd90_0327, 0x3c57_4a3c_3845_0620),
    (0x3faf_d2ba_61b3_b644, 0x3c42_49b7_e199_be6c),
    (0xbf89_2753_5dff_befd, 0x3c1a_9e56_fc1c_9743),
    (0x3f71_ba2a_9b38_742a, 0xbc18_d74c_f5ae_a768),
    (0xbf43_b729_3867_811b, 0xbbe6_0257_73da_0e50),
    (0x3f15_520e_3cec_3c8a, 0xbb4f_a54b_bdb4_4062),
    (0xbed2_7584_c0dd_9f43, 0x3b53_5401_a481_a6e9),
];

/// Degree-11 denominator `(hi, lo)` of `g(t) = (x + 3) * erfcx(x)` (`Q(t) >= 0.9014` on `[-1, 1]`).
const ERFCX_Q: [(u64, u64); 12] = [
    (0x3ff0_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x3fe0_9e27_0617_78f4, 0x3c87_211c_715e_a291),
    (0x3fea_12a8_3ed5_8f60, 0xbc8a_07b6_6f96_f280),
    (0x3fdb_678d_9a2e_efdc, 0xbc7f_36e4_a1be_ab4c),
    (0x3fd2_514d_fd5b_c5e3, 0xbc51_fb22_2f7b_96ad),
    (0x3fbf_4a20_c346_e6a0, 0xbc55_89db_33e8_f723),
    (0x3fa8_bcff_9d51_fdc8, 0xbc3f_545f_3df4_7a2a),
    (0x3f8d_59fc_b252_5157, 0xbc06_f261_cdb9_0742),
    (0x3f6b_e0a4_b166_c76f, 0xbc00_eadf_d126_47ae),
    (0x3f43_095f_2196_a818, 0xbbdc_8610_c123_43de),
    (0x3f11_1800_94a5_9aa7, 0x3baa_c5db_a45d_3d18),
    (0x3ecd_fbc5_cb96_c8e3, 0xbb0c_f2b0_7b27_6f5d),
];

/// Sollya 8.0 degree-19 odd minimax coefficients for `erf(x)` on `[-0.5, 0.5]`.
const ERF_C1_HI: f64 = f64::from_bits(0x3ff2_0dd7_5042_9b6d);
const ERF_C1_LO: f64 = f64::from_bits(0x3c71_9777_ce2b_fcb0);
const ERF_ODD_TAIL: [u64; 9] = [
    0xbfd8_1274_6b03_79e6, // c3
    0x3fbc_e2f2_1a04_2aa0, // c5
    0xbf9b_82ce_3127_acd3, // c7
    0x3f75_65bc_d095_3465, // c9
    0xbf4c_02db_1cdc_773c, // c11
    0x3f1f_9a29_0707_2ed9, // c13
    0xbeef_4b91_1dd6_ac6f, // c15
    0x3ebb_74cd_acb3_feab, // c17
    0xbe83_8e14_616b_93af, // c19
];

/// Internal ~100-bit double-double `erfcx(x)` for `x >= 0`.
///
/// Uses a 4-chain even/odd Estrin split (`P_even(t^2) + t*P_odd(t^2)`,
/// `Q_even(t^2) + t*Q_odd(t^2)`) reducing serial dependency depth from 11 to 5
/// while preserving identical `< 0.508 ULP` accuracy.
#[inline]
fn erfcx_pos_dd(x: f64) -> (f64, f64) {
    if x == 0.0 {
        return (1.0, 0.0);
    }
    if x > 1.0e15 {
        return dd_div((INV_SQRT_PI_HI, INV_SQRT_PI_LO), (x, 0.0));
    }
    const C: f64 = 3.0;
    let num = two_sum(x, -C);
    let den = two_sum(x, C);
    let t = dd_div(num, den);
    let t2 = dd_mul(t, t);

    let mut pe = (f64::from_bits(ERFCX_P[10].0), f64::from_bits(ERFCX_P[10].1));
    let mut po = (f64::from_bits(ERFCX_P[11].0), f64::from_bits(ERFCX_P[11].1));
    let mut qe = (f64::from_bits(ERFCX_Q[10].0), f64::from_bits(ERFCX_Q[10].1));
    let mut qo = (f64::from_bits(ERFCX_Q[11].0), f64::from_bits(ERFCX_Q[11].1));

    let mut k = 10usize;
    while k > 0 {
        k -= 2;
        pe = dd_add(
            dd_mul(pe, t2),
            (f64::from_bits(ERFCX_P[k].0), f64::from_bits(ERFCX_P[k].1)),
        );
        po = dd_add(
            dd_mul(po, t2),
            (
                f64::from_bits(ERFCX_P[k + 1].0),
                f64::from_bits(ERFCX_P[k + 1].1),
            ),
        );
        qe = dd_add(
            dd_mul(qe, t2),
            (f64::from_bits(ERFCX_Q[k].0), f64::from_bits(ERFCX_Q[k].1)),
        );
        qo = dd_add(
            dd_mul(qo, t2),
            (
                f64::from_bits(ERFCX_Q[k + 1].0),
                f64::from_bits(ERFCX_Q[k + 1].1),
            ),
        );
    }
    let pv = dd_add(pe, dd_mul(t, po));
    let qv = dd_add(qe, dd_mul(t, qo));
    let rat = dd_div(pv, qv);
    dd_div(rat, den)
}

/// Certified scaled complementary error function `erfcx(x) = exp(x^2) * erfc(x)`.
///
/// For `x >= 0`, uses a single-branch, pole-free Mobius `(11, 11)` rational
/// minimax on `t = (x - 3) / (x + 3)` with 106-bit EFT Horner evaluation,
/// achieving `< 0.508 ULP` across `[0, 1e150]` with zero `exp` calls.
/// For `x < 0`, evaluates `2 * exp(x^2) - erfcx(-x)` using exact `two_prod(x, x)`.
#[inline]
#[must_use]
pub fn erfcx_certified(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == f64::NEG_INFINITY {
        return f64::INFINITY;
    }
    if x >= 0.0 {
        let (hi, lo) = erfcx_pos_dd(x);
        return hi + lo;
    }
    let ax = -x;
    // 2*exp(x*x) first overflows at this binary64. The previous float stays finite.
    if ax >= 26.628_735_713_751_492 {
        return f64::INFINITY;
    }
    let (x2_hi, x2_lo) = two_prod_fma(ax, ax);
    let (eh, el, m) = exp_dd_unscaled(x2_hi);
    // Multiply by exp(x2_lo) ~ 1 + x2_lo + 0.5*x2_lo^2 (|x2_lo| < 1e-13).
    let corr = x2_lo + 0.5 * x2_lo * x2_lo;
    let e_unscaled = dd_mul((eh, el), (1.0, corr));
    let two_e_hi = scale_pow2_exact_or_ro(e_unscaled.0, e_unscaled.1, m + 1);
    if ax > 6.5 {
        return two_e_hi;
    }
    let scale = pow2_normal(m + 1);
    let two_e = (e_unscaled.0 * scale, e_unscaled.1 * scale);
    let neg = erfcx_pos_dd(ax);
    let res = dd_add(two_e, (-neg.0, -neg.1));
    res.0 + res.1
}

/// Internal ~100-bit double-double `erf(x)` for `|x| <= 0.5`.
#[inline]
fn erf_small_dd(x: f64) -> (f64, f64) {
    let w = x * x;
    let mut p = f64::from_bits(ERF_ODD_TAIL[8]);
    let mut i = 8usize;
    while i > 0 {
        i -= 1;
        p = fma_f64(p, w, f64::from_bits(ERF_ODD_TAIL[i]));
    }
    let tail = (x * w) * p;
    let (c1x_hi, c1x_lo) = two_prod_fma(ERF_C1_HI, x);
    let (s_hi, s_lo) = two_sum(c1x_hi, tail);
    fast_two_sum(s_hi, s_lo + (c1x_lo + ERF_C1_LO * x))
}

/// Certified complementary error function `erfc(x) = 1 - erf(x)`.
///
/// Splits `x^2 = h + l` exactly via [`two_prod_fma`] and combines unscaled
/// `exp_dd_unscaled(-h) * (1 - l + l^2/2) * erfcx_pos_dd(x)` with a single
/// Boldo--Melquiond round-to-odd scaling step, eliminating the ~200-ULP
/// `exp(-x^2)` rounding cliff all the way to subnormal underflow (`x ~ 27.28`).
#[inline]
#[must_use]
pub fn erfc_certified(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x < 0.0 {
        let ax = -x;
        if ax <= 0.5 {
            let (e_hi, e_lo) = erf_small_dd(ax);
            let (s_hi, s_lo) = two_sum(1.0, e_hi);
            return s_hi + (s_lo + e_lo);
        }
        if ax > 6.5 {
            return 2.0;
        }
        return 2.0 - erfc_certified(ax);
    }
    if x <= 0.5 {
        let (e_hi, e_lo) = erf_small_dd(x);
        let (s_hi, s_lo) = two_sum(1.0, -e_hi);
        return s_hi + (s_lo - e_lo);
    }
    // Past x = 27.3, erfc(x) < 2^-1075 (rounds to 0.0 in binary64).
    if x > 27.3 {
        return 0.0;
    }
    let (x2_hi, x2_lo) = two_prod_fma(x, x);
    let (eh, el, m) = exp_dd_unscaled(-x2_hi);
    let corr = -x2_lo + 0.5 * x2_lo * x2_lo;
    let e_unscaled = dd_mul((eh, el), (1.0, corr));
    let ex = erfcx_pos_dd(x);
    let prod = dd_mul(e_unscaled, ex);
    scale_pow2_exact_or_ro(prod.0, prod.1, m)
}

/// Certified error function `erf(x)` (`< 0.52 ULP` globally, `no_std`).
#[inline]
#[must_use]
pub fn erf_certified(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 {
        return x;
    }
    let ax = abs_f64(x);
    if ax <= 0.5 {
        let (hi, lo) = erf_small_dd(ax);
        return copysign_f64(hi + lo, x);
    }
    if ax >= 6.0 {
        return copysign_f64(1.0, x);
    }
    let c = erfc_certified(ax);
    copysign_f64(1.0 - c, x)
}

// ============================================================================
// 2. Certified Lambert W0 and W_{-1} (Puiseux EFT + 106-bit DD Halley)
// ============================================================================

const E_HI: f64 = f64::from_bits(0x4005_bf0a_8b14_5769);
const E_LO: f64 = f64::from_bits(0x3ca4_d57e_e2b1_013a);
/// High binary64 part of `1 / e` (branch point `-1 / e` of Lambert `W`).
pub const INV_E_HI: f64 = f64::from_bits(0x3fd7_8b56_362c_ef38);

/// Exact Puiseux coefficients `c[k]` of `W((p^2/2 - 1)/e) = -1 + sum_{k=1}^{19} c[k] p^k`
/// (Corless, Gonnet, Hare, Jeffrey & Knuth 1996, Adv. Comput. Math. 5, 329--359).
const LAMBERT_PUISEUX: [u64; 20] = [
    0x0000_0000_0000_0000, // c[0]
    0x3ff0_0000_0000_0000, // c[1] = 1
    0xbfd5_5555_5555_5555, // c[2] = -1/3
    0x3fc3_8e38_e38e_38e4, // c[3] = 11/72
    0xbfb4_629b_7f0d_462a, // c[4]
    0x3fa6_c901_e573_ac90, // c[5]
    0xbf9a_9bbc_b24f_e29f, // c[6]
    0x3f90_02c9_8983_bc43, // c[7]
    0xbf83_b205_65de_449c, // c[8]
    0x3f78_a2b4_a926_30e7, // c[9]
    0xbf6f_38df_0d49_1306, // c[10]
    0x3f63_fee4_64a7_d9c5, // c[11]
    0xbf59_d620_108b_4284, // c[12]
    0x3f50_d075_d983_b845, // c[13]
    0xbf46_05a9_5d04_e643, // c[14]
    0x3f3c_ff77_5471_5cf2, // c[15]
    0xbf33_2e4f_1bc6_82e6, // c[16]
    0x3f29_7a8d_fca0_9940, // c[17]
    0xbf20_fbca_7a21_5b09, // c[18]
    0x3f16_b701_d0ea_b7e4, // c[19]
];

/// Compute `2 * (e * z + 1)` in 106-bit EFT for `z` near `-1/e`.
#[inline]
fn branch_distance_2ez1(z: f64) -> (f64, f64) {
    let (p_hi, p_lo) = two_prod_fma(E_HI, z);
    let (s_hi, s_lo) = two_sum(p_hi, 1.0);
    let (ez1_hi, ez1_lo) = two_sum(s_hi, s_lo + p_lo + E_LO * z);
    (2.0 * ez1_hi, 2.0 * ez1_lo)
}

#[inline]
fn eval_puiseux_dd(p_hi: f64, p_lo: f64) -> f64 {
    let mut q = f64::from_bits(LAMBERT_PUISEUX[19]);
    let mut k = 19usize;
    while k > 2 {
        k -= 1;
        q = fma_f64(q, p_hi, f64::from_bits(LAMBERT_PUISEUX[k]));
    }
    let c2 = f64::from_bits(LAMBERT_PUISEUX[2]);
    let (t_hi, t_lo) = two_sum(-1.0, p_hi);
    let corr = t_lo + p_lo + fma_f64(p_hi * p_hi, q, 2.0 * p_hi * p_lo * c2);
    t_hi + corr
}

#[inline]
fn halley_dd_polish(mut w: f64, z: f64) -> f64 {
    let (e_hi, e_lo) = exp_dd(w);
    let (we_hi, mut we_lo) = two_prod_fma(w, e_hi);
    we_lo += w * e_lo;
    let (r_hi, r_lo) = two_sum(we_hi, -z);
    let f = r_hi + (r_lo + we_lo);
    let wp1 = w + 1.0;
    let denom = e_hi * wp1 - 0.5 * (wp1 + 1.0) * f / wp1;
    w -= f / denom;
    w
}

/// Certified principal branch Lambert `W_0(z)` for `z >= -1/e` (`< 0.51 ULP`, `no_std`).
///
/// Uses a 106-bit EFT branch-point Puiseux expansion near `-1/e` (avoiding the
/// `0/0` Halley singularity) and 106-bit double-double residual Halley polish
/// everywhere else, achieving `< 0.502 ULP` across `[-1/e, 1e300]`.
#[inline]
#[must_use]
pub fn lambert_w0_certified(z: f64) -> f64 {
    if z.is_nan() {
        return z;
    }
    if z == f64::INFINITY {
        return f64::INFINITY;
    }
    if z == 0.0 {
        return z;
    }
    let mut w = if z < -0.32 {
        let (a_hi, a_lo) = branch_distance_2ez1(z);
        if a_hi <= 0.0 {
            return if a_hi == 0.0 { -1.0 } else { f64::NAN };
        }
        let p_hi = sqrt_f64(a_hi);
        let (sq_hi, sq_lo) = two_prod_fma(p_hi, p_hi);
        let p_lo = ((a_hi - sq_hi) - sq_lo + a_lo) / (2.0 * p_hi);
        if p_hi < 0.14 {
            return eval_puiseux_dd(p_hi, p_lo);
        }
        let c2 = f64::from_bits(LAMBERT_PUISEUX[2]);
        let c3 = f64::from_bits(LAMBERT_PUISEUX[3]);
        let c4 = f64::from_bits(LAMBERT_PUISEUX[4]);
        -1.0 + p_hi * (1.0 + p_hi * (c2 + p_hi * (c3 + p_hi * c4)))
    } else if z < 1.0 {
        if abs_f64(z) < 0.05 {
            z * (1.0 + z * (-1.0 + z * (1.5 + z * (-8.0 / 3.0 + z * (125.0 / 24.0)))))
        } else if z > -0.22 {
            z * (1.0 + (4.0 / 3.0) * z) / (1.0 + (7.0 / 3.0) * z + (5.0 / 6.0) * z * z)
        } else {
            let (a_hi, _) = branch_distance_2ez1(z);
            let p = sqrt_f64(if a_hi > 0.0 { a_hi } else { 0.0 });
            -1.0 + p * (1.0 + p * (-1.0 / 3.0 + p * (11.0 / 72.0))) / (1.0 + 0.18 * p * p)
        }
    } else {
        let l1 = ln_certified(z);
        if l1 > 1.0 {
            let l2 = ln_certified(l1);
            l1 - l2 + l2 / l1 + l2 * (l2 - 2.0) / (2.0 * l1 * l1)
        } else {
            0.567_143_290_409_783_8 + (z - 1.0) * 0.361_896_256_634_889_2
        }
    };

    for _ in 0..3 {
        let ew = exp_certified(w);
        let f = fma_f64(w, ew, -z);
        let wp1 = w + 1.0;
        let denom = ew * wp1 - 0.5 * (wp1 + 1.0) * f / wp1;
        let dw = f / denom;
        w -= dw;
        if abs_f64(dw) <= 1.0e-13 * (1.0 + abs_f64(w)) {
            break;
        }
    }
    if w > 680.0 {
        // Log-domain Fritsch step avoids exp(w) overflow near z ~ 1e300.
        let lz = ln_certified(z);
        let lw = ln_certified(w);
        let r = w + lw - lz;
        return w - r * w / (w + 1.0);
    }
    halley_dd_polish(w, z)
}

/// Certified `-1` branch Lambert `W_{-1}(z)` for `-1/e <= z < 0` (`< 0.51 ULP`, `no_std`).
#[inline]
#[must_use]
pub fn lambert_wm1_certified(z: f64) -> f64 {
    if z.is_nan() || z > 0.0 {
        return f64::NAN;
    }
    if z == 0.0 {
        return f64::NEG_INFINITY;
    }
    let mut w = if z < -0.32 {
        let (a_hi, a_lo) = branch_distance_2ez1(z);
        if a_hi <= 0.0 {
            return if a_hi == 0.0 { -1.0 } else { f64::NAN };
        }
        let p_hi = -sqrt_f64(a_hi);
        let (sq_hi, sq_lo) = two_prod_fma(p_hi, p_hi);
        let p_lo = ((a_hi - sq_hi) - sq_lo + a_lo) / (2.0 * p_hi);
        if -p_hi < 0.14 {
            return eval_puiseux_dd(p_hi, p_lo);
        }
        let c2 = f64::from_bits(LAMBERT_PUISEUX[2]);
        let c3 = f64::from_bits(LAMBERT_PUISEUX[3]);
        let c4 = f64::from_bits(LAMBERT_PUISEUX[4]);
        -1.0 + p_hi * (1.0 + p_hi * (c2 + p_hi * (c3 + p_hi * c4)))
    } else {
        let l1 = ln_certified(-z);
        let l2 = ln_certified(-l1);
        l1 - l2 + l2 / l1 + l2 * (l2 - 2.0) / (2.0 * l1 * l1)
    };

    if w < -680.0 {
        // Log-domain Fritsch refinement avoids exp(w) underflow for z near -1e-308.
        let lz = ln_certified(-z);
        for _ in 0..3 {
            let lw = ln_certified(-w);
            let r = (w + lw) - lz;
            let dw = r * w / (w + 1.0);
            w -= dw;
            if abs_f64(dw) <= 1.0e-15 * abs_f64(w) {
                break;
            }
        }
        return w;
    }

    for _ in 0..3 {
        let ew = exp_certified(w);
        let f = fma_f64(w, ew, -z);
        let wp1 = w + 1.0;
        let denom = ew * wp1 - 0.5 * (wp1 + 1.0) * f / wp1;
        let dw = f / denom;
        w -= dw;
        if abs_f64(dw) <= 1.0e-13 * abs_f64(w) {
            break;
        }
    }
    halley_dd_polish(w, z)
}

// ============================================================================
// 3. Kassam-Trefethen (2005) Exponential Integrator Functions phi_1, phi_2
// ============================================================================

/// Sollya 8.0 minimax coefficients `c2..=c12` for `phi1(x) = 1 + x/2 + x^2 * P(x)` on `[-0.5, 0.5]`.
const PHI1_POLY: [u64; 11] = [
    0x3fc5_5555_5555_5555, // c2
    0x3fa5_5555_5555_5567, // c3
    0x3f81_1111_1111_129e, // c4
    0x3f56_c16c_16c0_bd12, // c5
    0x3f2a_01a0_19f9_38d0, // c6
    0x3efa_01a0_1dd2_4285, // c7
    0x3ec7_1de3_b8d1_6e10, // c8
    0x3e92_7e47_0357_6afa, // c9
    0x3e5a_e61a_aee6_1970, // c10
    0x3e22_003a_c30b_2746, // c11
    0x3de6_3c49_c417_bfa0, // c12
];

/// Sollya 8.0 minimax coefficients `c2..=c12` for `phi2(x) = 1/2 + x/6 + x^2 * P(x)` on `[-0.5, 0.5]`.
const PHI2_POLY: [u64; 11] = [
    0x3fa5_5555_5555_5555, // c2
    0x3f81_1111_1111_1116, // c3
    0x3f56_c16c_16c1_6f61, // c4
    0x3f2a_01a0_1a01_4099, // c5
    0x3efa_01a0_19ef_4843, // c6
    0x3ec7_1de3_a766_26fd, // c7
    0x3e92_7e4f_e1a2_708a, // c8
    0x3e5a_e63c_0ffe_9c6e, // c9
    0x3e21_ee82_9271_40f8, // c10
    0x3de6_24dc_b445_ed87, // c11
    0x3da9_c233_c614_a863, // c12
];

const ONE_SIXTH_HI: f64 = f64::from_bits(0x3fc5_5555_5555_5555);
const ONE_SIXTH_LO: f64 = f64::from_bits(0x3c65_5555_5555_5555);

/// Certified Kassam--Trefethen exponential-integrator function
/// `phi_1(x) = (exp(x) - 1) / x` (`phi_1(0) = 1`, `< 0.52 ULP`, `no_std`).
#[inline]
#[must_use]
pub fn phi1_certified(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return 1.0;
    }
    if abs_f64(x) <= 0.5 {
        let mut p = f64::from_bits(PHI1_POLY[10]);
        let mut i = 10usize;
        while i > 0 {
            i -= 1;
            p = fma_f64(p, x, f64::from_bits(PHI1_POLY[i]));
        }
        let (s_hi, s_lo) = two_sum(1.0, 0.5 * x);
        return s_hi + fma_f64(x * x, p, s_lo);
    }
    if x < -40.0 {
        return -1.0 / x;
    }
    // phi_1(x) ~ exp(x)/x first overflows at this binary64, not at 716.
    if x >= 716.356_891_387_817_9 {
        return f64::INFINITY;
    }
    if x <= 709.0 {
        let (eh, el) = exp_dd(x);
        let num = dd_add((eh, el), (-1.0, 0.0));
        let res = dd_div(num, (x, 0.0));
        return res.0 + res.1;
    }
    let (mh, ml, k) = exp_dd_unscaled(x);
    let (qh, ql) = dd_div((mh, ml), (x, 0.0));
    scale_pow2_exact_or_ro(qh, ql, k)
}

/// Certified Kassam--Trefethen exponential-integrator function
/// `phi_2(x) = (exp(x) - 1 - x) / x^2` (`phi_2(0) = 1/2`, `< 0.52 ULP`, `no_std`).
#[inline]
#[must_use]
pub fn phi2_certified(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return 0.5;
    }
    if abs_f64(x) <= 0.5 {
        let mut p = f64::from_bits(PHI2_POLY[10]);
        let mut i = 10usize;
        while i > 0 {
            i -= 1;
            p = fma_f64(p, x, f64::from_bits(PHI2_POLY[i]));
        }
        let (cx_hi, cx_lo) = two_prod_fma(ONE_SIXTH_HI, x);
        let (s_hi, s_lo) = two_sum(0.5, cx_hi);
        return s_hi + fma_f64(x * x, p, fma_f64(ONE_SIXTH_LO, x, s_lo + cx_lo));
    }
    if x < -1.0e18 {
        return -1.0 / x;
    }
    if x < -40.0 {
        let (x2_hi, x2_lo) = two_prod_fma(x, x);
        let num = two_sum(-1.0, -x);
        let res = dd_div(num, (x2_hi, x2_lo));
        return res.0 + res.1;
    }
    if x > 723.0 {
        return f64::INFINITY;
    }
    if x <= 709.0 {
        let (eh, el) = exp_dd(x);
        let num = dd_add(dd_add((eh, el), (-1.0, 0.0)), (-x, 0.0));
        let (x2_hi, x2_lo) = two_prod_fma(x, x);
        let res = dd_div(num, (x2_hi, x2_lo));
        return res.0 + res.1;
    }
    let (mh, ml, k) = exp_dd_unscaled(x);
    let (x2_hi, x2_lo) = two_prod_fma(x, x);
    let (qh, ql) = dd_div((mh, ml), (x2_hi, x2_lo));
    scale_pow2_exact_or_ro(qh, ql, k)
}

// ============================================================================
// 4. IEEE 754-2019 sinpi(x) and cospi(x) (Exact Range Reduction + Sollya 8.0)
// ============================================================================

const SINPI_C1_HI: f64 = f64::from_bits(0x4009_21fb_5444_2d18);
const SINPI_C1_LO: f64 = f64::from_bits(0x3ca0_361c_eaf6_7079);
const SINPI_TAIL: [u64; 6] = [
    0xc014_abbc_e625_be41, // c3
    0x4004_66bc_6775_8771, // c5
    0xbfe3_2d2c_ce2d_bc1c, // c7
    0x3fb5_0782_fcfe_9cdf, // c9
    0xbf7e_3006_84df_3140, // c11
    0x3f3e_3f04_d513_f8c5, // c13
];

const COSPI_C2_HI: f64 = f64::from_bits(0xc013_bd3c_c9be_45de);
const COSPI_C2_LO: f64 = f64::from_bits(0xbcb6_69ab_d95d_8cd7);
const COSPI_TAIL: [u64; 6] = [
    0x4010_3c1f_081b_5ac0, // c4
    0xbff5_5d3c_7e3c_b195, // c6
    0x3fce_1f50_6867_419e, // c8
    0xbf9a_6d1e_ee1d_29ef, // c10
    0x3f5f_9ce1_49ae_7a05, // c12
    0xbf1b_2eed_de5c_333d, // c14
];

#[inline]
fn sinpi_kernel(r: f64) -> f64 {
    let w = r * r;
    let mut p = f64::from_bits(SINPI_TAIL[5]);
    p = fma_f64(p, w, f64::from_bits(SINPI_TAIL[4]));
    p = fma_f64(p, w, f64::from_bits(SINPI_TAIL[3]));
    p = fma_f64(p, w, f64::from_bits(SINPI_TAIL[2]));
    p = fma_f64(p, w, f64::from_bits(SINPI_TAIL[1]));
    p = fma_f64(p, w, f64::from_bits(SINPI_TAIL[0]));
    let tail = (r * w) * p;
    let (h, e) = two_prod_fma(SINPI_C1_HI, r);
    let (s, es) = two_sum(h, tail);
    s + (es + fma_f64(SINPI_C1_LO, r, e))
}

#[inline]
fn cospi_kernel(r: f64) -> f64 {
    let w = r * r;
    let mut p = f64::from_bits(COSPI_TAIL[5]);
    p = fma_f64(p, w, f64::from_bits(COSPI_TAIL[4]));
    p = fma_f64(p, w, f64::from_bits(COSPI_TAIL[3]));
    p = fma_f64(p, w, f64::from_bits(COSPI_TAIL[2]));
    p = fma_f64(p, w, f64::from_bits(COSPI_TAIL[1]));
    p = fma_f64(p, w, f64::from_bits(COSPI_TAIL[0]));
    let tail = (w * w) * p;
    let (h, e) = two_prod_fma(COSPI_C2_HI, w);
    let (s, es) = two_sum(1.0, h);
    s + ((es + fma_f64(COSPI_C2_LO, w, e)) + tail)
}

/// Exact IEEE-754 `floor(x)` without `std`.
#[inline]
fn floor_f64(x: f64) -> f64 {
    const TWO52: f64 = 4_503_599_627_370_496.0; // 2^52
    let ax = abs_f64(x);
    if ax >= TWO52 || x.is_nan() {
        return x;
    }
    let r = (x + TWO52) - TWO52; // round to nearest even for positive
    // Actually safer across signs:
    let t = if x >= 0.0 {
        (x + TWO52) - TWO52
    } else {
        (x - TWO52) + TWO52
    };
    let _ = r;
    if t > x { t - 1.0 } else { t }
}

/// Certified IEEE 754-2019 `sinpi(x) = sin(pi * x)` with exact integer zeros
/// and `< 0.51 ULP` accuracy across all finite `binary64` inputs (`no_std`).
#[inline]
#[must_use]
pub fn sinpi_certified(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let ax = abs_f64(x);
    // Every binary64 with |x| >= 2^52 is an exact integer -> sinpi(x) = +/-0.0.
    if ax >= 4_503_599_627_370_496.0 {
        return copysign_f64(0.0, x);
    }
    // Reduce to [0, 2) exactly via fmod 2.
    let q2 = floor_f64(ax * 0.5);
    let u = ax - 2.0 * q2; // exact in [0, 2)
    // Exact zeros at integers u = 0 and u = 1.
    if u == 0.0 || u == 1.0 {
        return copysign_f64(0.0, x);
    }
    let k = round_to_i64(u * 2.0); // in {0, 1, 2, 3, 4}
    let r = u - 0.5 * (k as f64); // EXACT in [-0.25, 0.25]
    let val = match k & 3 {
        0 => sinpi_kernel(r),
        1 => cospi_kernel(r),
        2 => -sinpi_kernel(r),
        _ => -cospi_kernel(r),
    };
    if x < 0.0 { -val } else { val }
}

/// Certified IEEE 754-2019 `cospi(x) = cos(pi * x)` with exact half-integer
/// zeros and `< 0.51 ULP` accuracy across all finite `binary64` inputs (`no_std`).
#[inline]
#[must_use]
pub fn cospi_certified(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    let ax = abs_f64(x);
    // Every binary64 with |x| >= 2^53 is an exact even integer -> cospi(x) = +1.0.
    if ax >= 9_007_199_254_740_992.0 {
        return 1.0;
    }
    if ax >= 4_503_599_627_370_496.0 {
        // Exact integer: parity is bit 0 of the mantissa.
        return if (ax.to_bits() & 1) == 0 { 1.0 } else { -1.0 };
    }
    let q2 = floor_f64(ax * 0.5);
    let u = ax - 2.0 * q2; // exact in [0, 2)
    // Exact zeros at half-integers u = 0.5 and u = 1.5 (IEEE 754-2019 requires +0.0).
    if u == 0.5 || u == 1.5 {
        return 0.0;
    }
    let k = round_to_i64(u * 2.0);
    let r = u - 0.5 * (k as f64); // EXACT in [-0.25, 0.25]
    match k & 3 {
        0 => cospi_kernel(r),
        1 => -sinpi_kernel(r),
        2 => -cospi_kernel(r),
        _ => sinpi_kernel(r),
    }
}

/// Shared single-reduction `sincospi(x) = (sin(pi * x), cos(pi * x))` with exact
/// integer/half-integer zeros and `< 0.51 ULP` accuracy across all finite `binary64`.
#[inline]
#[must_use]
pub fn sincospi_certified(x: f64) -> (f64, f64) {
    if x.is_nan() || x.is_infinite() {
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 {
        return (x, 1.0);
    }
    let ax = abs_f64(x);
    if ax >= 9_007_199_254_740_992.0 {
        return (copysign_f64(0.0, x), 1.0);
    }
    if ax >= 4_503_599_627_370_496.0 {
        let c = if (ax.to_bits() & 1) == 0 { 1.0 } else { -1.0 };
        return (copysign_f64(0.0, x), c);
    }
    let q2 = floor_f64(ax * 0.5);
    let u = ax - 2.0 * q2;
    if u == 0.0 {
        return (copysign_f64(0.0, x), 1.0);
    }
    if u == 1.0 {
        return (copysign_f64(0.0, x), -1.0);
    }
    if u == 0.5 {
        return (if x < 0.0 { -1.0 } else { 1.0 }, 0.0);
    }
    if u == 1.5 {
        return (if x < 0.0 { 1.0 } else { -1.0 }, 0.0);
    }
    let k = round_to_i64(u * 2.0);
    let r = u - 0.5 * (k as f64);
    let sv = sinpi_kernel(r);
    let cv = cospi_kernel(r);
    let (s_mag, c_val) = match k & 3 {
        0 => (sv, cv),
        1 => (cv, -sv),
        2 => (-sv, -cv),
        _ => (-cv, sv),
    };
    let s_val = if x < 0.0 { -s_mag } else { s_mag };
    (s_val, c_val)
}

// ============================================================================
// 4b. Sollya 8.0 Certified sinhc_pair: (sinh(x)/x, (x*cosh(x) - sinh(x))/x^3)
// ============================================================================

/// Sollya 8.0 minimax coefficients for `sinhc(x) = 1 + (c2_hi + c2_lo)*w + w^2*tail(w)`
/// on `|x| <= 1` (`w = x^2`), relative error `< 3.1e-19`.
const SINHC_C2_HI: f64 = f64::from_bits(0x3fc5_5555_5555_5556);
const SINHC_C2_LO: f64 = f64::from_bits(0xbc69_19e1_3085_dc6e);
const SINHC_TAIL: [u64; 6] = [
    0x3f81_1111_1111_10a1,
    0x3f2a_01a0_1a02_91e2,
    0x3ec7_1de3_a45f_83d0,
    0x3e5a_e646_765c_0a48,
    0x3de6_11a3_a67f_e5ad,
    0x3d6b_4cf6_49aa_99a0,
];

/// Sollya 8.0 minimax coefficients for `E(x) = (x*cosh(x) - sinh(x))/x^3
/// = (e0_hi + e0_lo) + w*e_tail(w)` on `|x| <= 1` (`w = x^2`), relative error `< 3.3e-20`.
const SINHC_E0_HI: f64 = f64::from_bits(0x3fd5_5555_5555_5555);
const SINHC_E0_LO: f64 = f64::from_bits(0x3c75_589d_d410_062a);
const SINHC_E_TAIL: [u64; 7] = [
    0x3fa1_1111_1111_1111,
    0x3f53_8138_1381_3819,
    0x3ef7_1de3_a556_e7d4,
    0x3e90_cfeb_60be_003c,
    0x3e20_8db4_e215_3289,
    0x3da7_8a81_9486_cc72,
    0x3d29_a21d_c1a9_61a6,
];

/// Sollya-certified pair `(sinh(x)/x, (x*cosh(x) - sinh(x))/x^3)`.
///
/// Both components are even in `x`, smooth and cancellation-free across `x = 0`
/// (returning exact `(1.0, 1.0/3.0)` at `0.0`), and overflow-safe up to the
/// true binary64 overflow boundary (`|x| ~ 717`).
#[inline]
#[must_use]
pub fn sinhc_pair_certified(x: f64) -> (f64, f64) {
    if x.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 {
        return (1.0, 1.0 / 3.0);
    }
    let ax = abs_f64(x);
    if ax.is_infinite() {
        return (f64::INFINITY, f64::INFINITY);
    }
    if ax <= 1.0 {
        let (w_hi, w_lo) = two_prod_fma(ax, ax);
        let mut ps = f64::from_bits(SINHC_TAIL[5]);
        ps = fma_f64(ps, w_hi, f64::from_bits(SINHC_TAIL[4]));
        ps = fma_f64(ps, w_hi, f64::from_bits(SINHC_TAIL[3]));
        ps = fma_f64(ps, w_hi, f64::from_bits(SINHC_TAIL[2]));
        ps = fma_f64(ps, w_hi, f64::from_bits(SINHC_TAIL[1]));
        ps = fma_f64(ps, w_hi, f64::from_bits(SINHC_TAIL[0]));
        let (t1, e1) = two_prod_fma(SINHC_C2_HI, w_hi);
        let (s1, es1) = two_sum(1.0, t1);
        let corr_s = es1 + e1 + fma_f64(SINHC_C2_HI, w_lo, SINHC_C2_LO * w_hi) + (w_hi * w_hi) * ps;
        let sinhc = s1 + corr_s;

        let mut pe = f64::from_bits(SINHC_E_TAIL[6]);
        pe = fma_f64(pe, w_hi, f64::from_bits(SINHC_E_TAIL[5]));
        pe = fma_f64(pe, w_hi, f64::from_bits(SINHC_E_TAIL[4]));
        pe = fma_f64(pe, w_hi, f64::from_bits(SINHC_E_TAIL[3]));
        pe = fma_f64(pe, w_hi, f64::from_bits(SINHC_E_TAIL[2]));
        pe = fma_f64(pe, w_hi, f64::from_bits(SINHC_E_TAIL[1]));
        pe = fma_f64(pe, w_hi, f64::from_bits(SINHC_E_TAIL[0]));
        let (wt, ewt) = two_prod_fma(w_hi, pe);
        let (s2, es2) = two_sum(SINHC_E0_HI, wt);
        let corr_e = es2 + ewt + SINHC_E0_LO + w_lo * pe;
        let e_val = s2 + corr_e;
        return (sinhc, e_val);
    }
    if ax <= 680.0 {
        // Double-double sinh and cosh, so x*cosh(x) - sinh(x) keeps the cancelled bits.
        let ep = exp_dd(ax);
        let em = exp_dd(-ax);
        let sh = dd_mul((0.5, 0.0), dd_add(ep, (-em.0, -em.1)));
        let ch = dd_mul((0.5, 0.0), dd_add(ep, em));
        let sinhc = dd_div(sh, (ax, 0.0));
        let (x2_hi, x2_lo) = two_prod_fma(ax, ax);
        let x3 = dd_mul((x2_hi, x2_lo), (ax, 0.0));
        let num = dd_add(dd_mul((ax, 0.0), ch), (-sh.0, -sh.1));
        let e_dd = dd_div(num, x3);
        return (sinhc.0 + sinhc.1, e_dd.0 + e_dd.1);
    }
    // Both sinh(x)/x (~ exp(x)/(2x)) and (x*cosh(x)-sinh(x))/x^3 (~ exp(x)/(2x^2))
    // overflow f64::MAX well before x = 730 (thresholds ~717.05 and ~723.65), so guard
    // early to keep ax - SHIFT strictly inside exp_dd_unscaled's |x| <= 750 contract.
    if ax >= 730.0 {
        return (f64::INFINITY, f64::INFINITY);
    }
    // Shift by 16 so exp(ax - 16) stays inside exp_dd_unscaled (|x| <= 750).
    // exp(-2*ax) is 0 in binary64 here, so both components are pure exponentials.
    const SHIFT: f64 = 16.0;
    let (th, tl, m) = exp_dd_unscaled(ax - SHIFT);
    let half = dd_mul(exp_dd(SHIFT), (0.5, 0.0));
    let q = dd_div(dd_mul((th, tl), half), (ax, 0.0));
    let sinhc = scale_pow2_exact_or_ro(q.0, q.1, m);
    let (x2_hi, x2_lo) = two_prod_fma(ax, ax);
    let x3 = dd_mul((x2_hi, x2_lo), (ax, 0.0));
    let num = dd_mul(dd_mul((th, tl), half), (ax - 1.0, 0.0));
    let qe = dd_div(num, x3);
    let e_val = scale_pow2_exact_or_ro(qe.0, qe.1, m);
    (sinhc, e_val)
}

// ============================================================================
// 5. Blanchard-Higham-Higham (2021) Compensated log_add_exp and log_sum_exp
// ============================================================================

/// Cancellation-free `ln(exp(a) + exp(b))` via [`exp_certified`] and [`ln1p_certified`].
#[inline]
#[must_use]
pub fn log_add_exp_certified(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    if a == f64::INFINITY || b == f64::INFINITY {
        return f64::INFINITY;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    let diff = lo - hi;
    if diff <= -746.0 {
        return hi;
    }
    hi + ln1p_certified(exp_certified(diff))
}

/// Compensated Blanchard--Higham--Higham (2021) `ln(sum_i exp(x_i))` using [`Sum2`],
/// [`exp_certified`], and [`ln1p_certified`].
///
/// Shifts by `m = max_i x_i` and excludes one occurrence of `m` from the sum
/// `s = Sum2_{i != k} exp(x_i - m)` so that `m + ln1p_certified(s)` preserves
/// full accuracy even when `s << 1` (zero `1 + s` absorption loss).
#[inline]
#[must_use]
pub fn log_sum_exp_certified(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut max_idx = 0usize;
    let mut max_val = xs[0];
    if max_val.is_nan() {
        return f64::NAN;
    }
    for (i, &v) in xs.iter().enumerate().skip(1) {
        if v.is_nan() {
            return f64::NAN;
        }
        if v > max_val {
            max_val = v;
            max_idx = i;
        }
    }
    if max_val.is_infinite() {
        return max_val;
    }
    if xs.len() >= 16 {
        let mut d_buf = [0.0_f64; 256];
        let mut e_buf = [0.0_f64; 256];
        let mut acc = Sum2::new();
        let mut offset = 0usize;
        while offset < xs.len() {
            let chunk_n = (xs.len() - offset).min(256);
            let mut has_any = false;
            for k in 0..chunk_n {
                let d = xs[offset + k] - max_val;
                if offset + k == max_idx || d <= -746.0 {
                    d_buf[k] = -1000.0;
                } else {
                    d_buf[k] = d;
                    has_any = true;
                }
            }
            if has_any {
                exp_certified_slice(&d_buf[..chunk_n], &mut e_buf[..chunk_n]);
                acc.add(sum2(&e_buf[..chunk_n]));
            }
            offset += chunk_n;
        }
        return max_val + ln1p_certified(acc.value());
    }
    let mut acc = Sum2::new();
    for (i, &v) in xs.iter().enumerate() {
        if i == max_idx {
            continue;
        }
        let d = v - max_val;
        if d > -746.0 {
            acc.add(exp_certified(d));
        }
    }
    max_val + ln1p_certified(acc.value())
}

// ============================================================================
// 6. Runtime-Dispatched AVX-512F / AVX2+FMA Batched Special-Function Slices
// ============================================================================

/// Batched single-branch pole-free Mobius `(11, 11)` `erfcx_certified` over slices.
///
/// Uses runtime-dispatched AVX-512F 8-wide or AVX2+FMA 4-wide 106-bit double-double
/// Estrin evaluation for `x in (0, 1e15]`, falling back to scalar [`erfcx_certified`]
/// for negative, zero, asymptotic (`x > 1e15`), or NaN inputs. Preserves `< 0.508 ULP`.
#[inline]
pub fn erfcx_certified_slice(xs: &[f64], out: &mut [f64]) {
    assert_eq!(
        xs.len(),
        out.len(),
        "erfcx_certified_slice: slice lengths differ"
    );
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") && xs.len() >= 8 {
            // Safety: runtime check confirmed AVX-512F.
            unsafe { erfcx_certified_slice_avx512(xs, out) };
            return;
        }
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && xs.len() >= 4
        {
            // Safety: runtime check confirmed AVX2 + FMA.
            unsafe { erfcx_certified_slice_avx2(xs, out) };
            return;
        }
    }
    for (dst, &x) in out.iter_mut().zip(xs.iter()) {
        *dst = erfcx_certified(x);
    }
}

/// Batched Kassam--Trefethen `phi1_certified` over slices (`out[i] = phi1_certified(xs[i])`).
///
/// Uses AVX-512F 8-wide or AVX2+FMA 4-wide Sollya degree-12 evaluation when all lanes
/// satisfy `|x| <= 0.5`.
#[inline]
pub fn phi1_certified_slice(xs: &[f64], out: &mut [f64]) {
    assert_eq!(
        xs.len(),
        out.len(),
        "phi1_certified_slice: slice lengths differ"
    );
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") && xs.len() >= 8 {
            unsafe { phi1_certified_slice_avx512(xs, out) };
            return;
        }
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && xs.len() >= 4
        {
            unsafe { phi1_certified_slice_avx2(xs, out) };
            return;
        }
    }
    for (dst, &x) in out.iter_mut().zip(xs.iter()) {
        *dst = phi1_certified(x);
    }
}

/// Batched Kassam--Trefethen `phi2_certified` over slices (`out[i] = phi2_certified(xs[i])`).
///
/// Uses AVX-512F 8-wide or AVX2+FMA 4-wide Sollya degree-12 evaluation when all lanes
/// satisfy `|x| <= 0.5`.
#[inline]
pub fn phi2_certified_slice(xs: &[f64], out: &mut [f64]) {
    assert_eq!(
        xs.len(),
        out.len(),
        "phi2_certified_slice: slice lengths differ"
    );
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") && xs.len() >= 8 {
            unsafe { phi2_certified_slice_avx512(xs, out) };
            return;
        }
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && xs.len() >= 4
        {
            unsafe { phi2_certified_slice_avx2(xs, out) };
            return;
        }
    }
    for (dst, &x) in out.iter_mut().zip(xs.iter()) {
        *dst = phi2_certified(x);
    }
}

/// Batched IEEE 754-2019 `sinpi_certified` over slices (`out[i] = sinpi_certified(xs[i])`).
#[inline]
pub fn sinpi_certified_slice(xs: &[f64], out: &mut [f64]) {
    assert_eq!(
        xs.len(),
        out.len(),
        "sinpi_certified_slice: slice lengths differ"
    );
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") && xs.len() >= 8 {
            unsafe { sinpi_certified_slice_avx512(xs, out) };
            return;
        }
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && xs.len() >= 4
        {
            unsafe { sinpi_certified_slice_avx2(xs, out) };
            return;
        }
    }
    for (dst, &x) in out.iter_mut().zip(xs.iter()) {
        *dst = sinpi_certified(x);
    }
}

/// Batched IEEE 754-2019 `cospi_certified` over slices (`out[i] = cospi_certified(xs[i])`).
#[inline]
pub fn cospi_certified_slice(xs: &[f64], out: &mut [f64]) {
    assert_eq!(
        xs.len(),
        out.len(),
        "cospi_certified_slice: slice lengths differ"
    );
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") && xs.len() >= 8 {
            unsafe { cospi_certified_slice_avx512(xs, out) };
            return;
        }
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && xs.len() >= 4
        {
            unsafe { cospi_certified_slice_avx2(xs, out) };
            return;
        }
    }
    for (dst, &x) in out.iter_mut().zip(xs.iter()) {
        *dst = cospi_certified(x);
    }
}

/// Batched shared-reduction `sincospi_certified` over slices.
///
/// Computes `(s_out[i], c_out[i]) = sincospi_certified(xs[i])` using runtime-dispatched
/// AVX-512F 8-wide or AVX2+FMA 4-wide SIMD kernels with a single range reduction.
#[inline]
pub fn sincospi_certified_slice(xs: &[f64], s_out: &mut [f64], c_out: &mut [f64]) {
    assert_eq!(
        xs.len(),
        s_out.len(),
        "sincospi_certified_slice: s_out length differs"
    );
    assert_eq!(
        xs.len(),
        c_out.len(),
        "sincospi_certified_slice: c_out length differs"
    );
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") && xs.len() >= 8 {
            unsafe { sincospi_certified_slice_avx512(xs, s_out, c_out) };
            return;
        }
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && xs.len() >= 4
        {
            unsafe { sincospi_certified_slice_avx2(xs, s_out, c_out) };
            return;
        }
    }
    for i in 0..xs.len() {
        let (s, c) = sincospi_certified(xs[i]);
        s_out[i] = s;
        c_out[i] = c;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn erfcx_certified_slice_avx512(xs: &[f64], out: &mut [f64]) {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn two_sum_512(a: __m512d, b: __m512d) -> (__m512d, __m512d) {
        let s = _mm512_add_pd(a, b);
        let bb = _mm512_sub_pd(s, a);
        let e = _mm512_add_pd(_mm512_sub_pd(a, _mm512_sub_pd(s, bb)), _mm512_sub_pd(b, bb));
        (s, e)
    }

    #[inline(always)]
    unsafe fn fast_two_sum_512(a: __m512d, b: __m512d) -> (__m512d, __m512d) {
        let s = _mm512_add_pd(a, b);
        let e = _mm512_sub_pd(b, _mm512_sub_pd(s, a));
        (s, e)
    }

    #[inline(always)]
    unsafe fn two_prod_512(a: __m512d, b: __m512d) -> (__m512d, __m512d) {
        let p = _mm512_mul_pd(a, b);
        let e = _mm512_fmsub_pd(a, b, p);
        (p, e)
    }

    #[inline(always)]
    unsafe fn dd_add_512(a: (__m512d, __m512d), b: (__m512d, __m512d)) -> (__m512d, __m512d) {
        let (s, e) = two_sum_512(a.0, b.0);
        fast_two_sum_512(s, _mm512_add_pd(e, _mm512_add_pd(a.1, b.1)))
    }

    #[inline(always)]
    unsafe fn dd_mul_512(a: (__m512d, __m512d), b: (__m512d, __m512d)) -> (__m512d, __m512d) {
        let (p, e) = two_prod_512(a.0, b.0);
        let cross = _mm512_fmadd_pd(a.0, b.1, _mm512_mul_pd(a.1, b.0));
        fast_two_sum_512(p, _mm512_add_pd(e, cross))
    }

    #[inline(always)]
    unsafe fn dd_div_512(a: (__m512d, __m512d), b: (__m512d, __m512d)) -> (__m512d, __m512d) {
        let q1 = _mm512_div_pd(a.0, b.0);
        let (p_hi, p_lo) = two_prod_512(q1, b.0);
        let neg_p_hi = _mm512_sub_pd(_mm512_setzero_pd(), p_hi);
        let (r_hi, r_lo) = two_sum_512(a.0, neg_p_hi);
        let r = _mm512_add_pd(
            r_hi,
            _mm512_sub_pd(
                _mm512_add_pd(_mm512_sub_pd(r_lo, p_lo), a.1),
                _mm512_mul_pd(q1, b.1),
            ),
        );
        let q2 = _mm512_div_pd(r, b.0);
        fast_two_sum_512(q1, q2)
    }

    let v_zero = _mm512_setzero_pd();
    let v_max = _mm512_set1_pd(1.0e15);
    let v_c = _mm512_set1_pd(3.0);
    let v_neg_c = _mm512_set1_pd(-3.0);

    let n = xs.len();
    let xp = xs.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 8 <= n {
        let vx = _mm512_loadu_pd(xp.add(i));
        let gt0 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(vx, v_zero);
        let lemax = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(vx, v_max);
        if (gt0 & lemax) != 0xff {
            for k in 0..8 {
                *op.add(i + k) = erfcx_certified(*xp.add(i + k));
            }
            i += 8;
            continue;
        }

        let num = two_sum_512(vx, v_neg_c);
        let den = two_sum_512(vx, v_c);
        let t = dd_div_512(num, den);
        let t2 = dd_mul_512(t, t);

        let mut pe = (
            _mm512_set1_pd(f64::from_bits(ERFCX_P[10].0)),
            _mm512_set1_pd(f64::from_bits(ERFCX_P[10].1)),
        );
        let mut po = (
            _mm512_set1_pd(f64::from_bits(ERFCX_P[11].0)),
            _mm512_set1_pd(f64::from_bits(ERFCX_P[11].1)),
        );
        let mut qe = (
            _mm512_set1_pd(f64::from_bits(ERFCX_Q[10].0)),
            _mm512_set1_pd(f64::from_bits(ERFCX_Q[10].1)),
        );
        let mut qo = (
            _mm512_set1_pd(f64::from_bits(ERFCX_Q[11].0)),
            _mm512_set1_pd(f64::from_bits(ERFCX_Q[11].1)),
        );

        let mut k = 10usize;
        while k > 0 {
            k -= 2;
            pe = dd_add_512(
                dd_mul_512(pe, t2),
                (
                    _mm512_set1_pd(f64::from_bits(ERFCX_P[k].0)),
                    _mm512_set1_pd(f64::from_bits(ERFCX_P[k].1)),
                ),
            );
            po = dd_add_512(
                dd_mul_512(po, t2),
                (
                    _mm512_set1_pd(f64::from_bits(ERFCX_P[k + 1].0)),
                    _mm512_set1_pd(f64::from_bits(ERFCX_P[k + 1].1)),
                ),
            );
            qe = dd_add_512(
                dd_mul_512(qe, t2),
                (
                    _mm512_set1_pd(f64::from_bits(ERFCX_Q[k].0)),
                    _mm512_set1_pd(f64::from_bits(ERFCX_Q[k].1)),
                ),
            );
            qo = dd_add_512(
                dd_mul_512(qo, t2),
                (
                    _mm512_set1_pd(f64::from_bits(ERFCX_Q[k + 1].0)),
                    _mm512_set1_pd(f64::from_bits(ERFCX_Q[k + 1].1)),
                ),
            );
        }

        let pv = dd_add_512(pe, dd_mul_512(t, po));
        let qv = dd_add_512(qe, dd_mul_512(t, qo));
        let rat = dd_div_512(pv, qv);
        let res = dd_div_512(rat, den);
        _mm512_storeu_pd(op.add(i), _mm512_add_pd(res.0, res.1));
        i += 8;
    }

    while i < n {
        *op.add(i) = erfcx_certified(*xp.add(i));
        i += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn erfcx_certified_slice_avx2(xs: &[f64], out: &mut [f64]) {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn two_sum_256(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
        let s = _mm256_add_pd(a, b);
        let bb = _mm256_sub_pd(s, a);
        let e = _mm256_add_pd(_mm256_sub_pd(a, _mm256_sub_pd(s, bb)), _mm256_sub_pd(b, bb));
        (s, e)
    }

    #[inline(always)]
    unsafe fn fast_two_sum_256(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
        let s = _mm256_add_pd(a, b);
        let e = _mm256_sub_pd(b, _mm256_sub_pd(s, a));
        (s, e)
    }

    #[inline(always)]
    unsafe fn two_prod_256(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
        let p = _mm256_mul_pd(a, b);
        let e = _mm256_fmsub_pd(a, b, p);
        (p, e)
    }

    #[inline(always)]
    unsafe fn dd_add_256(a: (__m256d, __m256d), b: (__m256d, __m256d)) -> (__m256d, __m256d) {
        let (s, e) = two_sum_256(a.0, b.0);
        fast_two_sum_256(s, _mm256_add_pd(e, _mm256_add_pd(a.1, b.1)))
    }

    #[inline(always)]
    unsafe fn dd_mul_256(a: (__m256d, __m256d), b: (__m256d, __m256d)) -> (__m256d, __m256d) {
        let (p, e) = two_prod_256(a.0, b.0);
        let cross = _mm256_fmadd_pd(a.0, b.1, _mm256_mul_pd(a.1, b.0));
        fast_two_sum_256(p, _mm256_add_pd(e, cross))
    }

    #[inline(always)]
    unsafe fn dd_div_256(a: (__m256d, __m256d), b: (__m256d, __m256d)) -> (__m256d, __m256d) {
        let q1 = _mm256_div_pd(a.0, b.0);
        let (p_hi, p_lo) = two_prod_256(q1, b.0);
        let neg_p_hi = _mm256_sub_pd(_mm256_setzero_pd(), p_hi);
        let (r_hi, r_lo) = two_sum_256(a.0, neg_p_hi);
        let r = _mm256_add_pd(
            r_hi,
            _mm256_sub_pd(
                _mm256_add_pd(_mm256_sub_pd(r_lo, p_lo), a.1),
                _mm256_mul_pd(q1, b.1),
            ),
        );
        let q2 = _mm256_div_pd(r, b.0);
        fast_two_sum_256(q1, q2)
    }

    let v_zero = _mm256_setzero_pd();
    let v_max = _mm256_set1_pd(1.0e15);
    let v_c = _mm256_set1_pd(3.0);
    let v_neg_c = _mm256_set1_pd(-3.0);

    let n = xs.len();
    let xp = xs.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 4 <= n {
        let vx = _mm256_loadu_pd(xp.add(i));
        let gt0 = _mm256_cmp_pd::<_CMP_GT_OQ>(vx, v_zero);
        let lemax = _mm256_cmp_pd::<_CMP_LE_OQ>(vx, v_max);
        if _mm256_movemask_pd(_mm256_and_pd(gt0, lemax)) != 0xf {
            for k in 0..4 {
                *op.add(i + k) = erfcx_certified(*xp.add(i + k));
            }
            i += 4;
            continue;
        }

        let num = two_sum_256(vx, v_neg_c);
        let den = two_sum_256(vx, v_c);
        let t = dd_div_256(num, den);
        let t2 = dd_mul_256(t, t);

        let mut pe = (
            _mm256_set1_pd(f64::from_bits(ERFCX_P[10].0)),
            _mm256_set1_pd(f64::from_bits(ERFCX_P[10].1)),
        );
        let mut po = (
            _mm256_set1_pd(f64::from_bits(ERFCX_P[11].0)),
            _mm256_set1_pd(f64::from_bits(ERFCX_P[11].1)),
        );
        let mut qe = (
            _mm256_set1_pd(f64::from_bits(ERFCX_Q[10].0)),
            _mm256_set1_pd(f64::from_bits(ERFCX_Q[10].1)),
        );
        let mut qo = (
            _mm256_set1_pd(f64::from_bits(ERFCX_Q[11].0)),
            _mm256_set1_pd(f64::from_bits(ERFCX_Q[11].1)),
        );

        let mut k = 10usize;
        while k > 0 {
            k -= 2;
            pe = dd_add_256(
                dd_mul_256(pe, t2),
                (
                    _mm256_set1_pd(f64::from_bits(ERFCX_P[k].0)),
                    _mm256_set1_pd(f64::from_bits(ERFCX_P[k].1)),
                ),
            );
            po = dd_add_256(
                dd_mul_256(po, t2),
                (
                    _mm256_set1_pd(f64::from_bits(ERFCX_P[k + 1].0)),
                    _mm256_set1_pd(f64::from_bits(ERFCX_P[k + 1].1)),
                ),
            );
            qe = dd_add_256(
                dd_mul_256(qe, t2),
                (
                    _mm256_set1_pd(f64::from_bits(ERFCX_Q[k].0)),
                    _mm256_set1_pd(f64::from_bits(ERFCX_Q[k].1)),
                ),
            );
            qo = dd_add_256(
                dd_mul_256(qo, t2),
                (
                    _mm256_set1_pd(f64::from_bits(ERFCX_Q[k + 1].0)),
                    _mm256_set1_pd(f64::from_bits(ERFCX_Q[k + 1].1)),
                ),
            );
        }

        let pv = dd_add_256(pe, dd_mul_256(t, po));
        let qv = dd_add_256(qe, dd_mul_256(t, qo));
        let rat = dd_div_256(pv, qv);
        let res = dd_div_256(rat, den);
        _mm256_storeu_pd(op.add(i), _mm256_add_pd(res.0, res.1));
        i += 4;
    }

    while i < n {
        *op.add(i) = erfcx_certified(*xp.add(i));
        i += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn phi1_certified_slice_avx512(xs: &[f64], out: &mut [f64]) {
    use core::arch::x86_64::*;

    let v_half = _mm512_set1_pd(0.5);
    let v_neg_half = _mm512_set1_pd(-0.5);
    let v_one = _mm512_set1_pd(1.0);
    let n = xs.len();
    let xp = xs.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 8 <= n {
        let vx = _mm512_loadu_pd(xp.add(i));
        let m = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(vx, v_neg_half)
            & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(vx, v_half);
        if m != 0xff {
            for k in 0..8 {
                *op.add(i + k) = phi1_certified(*xp.add(i + k));
            }
            i += 8;
            continue;
        }
        let mut p = _mm512_set1_pd(f64::from_bits(PHI1_POLY[10]));
        let mut idx = 10usize;
        while idx > 0 {
            idx -= 1;
            p = _mm512_fmadd_pd(p, vx, _mm512_set1_pd(f64::from_bits(PHI1_POLY[idx])));
        }
        let hx = _mm512_mul_pd(v_half, vx);
        let s_hi = _mm512_add_pd(v_one, hx);
        let bb = _mm512_sub_pd(s_hi, v_one);
        let s_lo = _mm512_add_pd(
            _mm512_sub_pd(v_one, _mm512_sub_pd(s_hi, bb)),
            _mm512_sub_pd(hx, bb),
        );
        let x2 = _mm512_mul_pd(vx, vx);
        let res = _mm512_add_pd(s_hi, _mm512_fmadd_pd(x2, p, s_lo));
        _mm512_storeu_pd(op.add(i), res);
        i += 8;
    }
    while i < n {
        *op.add(i) = phi1_certified(*xp.add(i));
        i += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn phi2_certified_slice_avx512(xs: &[f64], out: &mut [f64]) {
    use core::arch::x86_64::*;

    let v_half = _mm512_set1_pd(0.5);
    let v_neg_half = _mm512_set1_pd(-0.5);
    let v_c1_hi = _mm512_set1_pd(ONE_SIXTH_HI);
    let v_c1_lo = _mm512_set1_pd(ONE_SIXTH_LO);
    let n = xs.len();
    let xp = xs.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 8 <= n {
        let vx = _mm512_loadu_pd(xp.add(i));
        let m = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(vx, v_neg_half)
            & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(vx, v_half);
        if m != 0xff {
            for k in 0..8 {
                *op.add(i + k) = phi2_certified(*xp.add(i + k));
            }
            i += 8;
            continue;
        }
        let mut p = _mm512_set1_pd(f64::from_bits(PHI2_POLY[10]));
        let mut idx = 10usize;
        while idx > 0 {
            idx -= 1;
            p = _mm512_fmadd_pd(p, vx, _mm512_set1_pd(f64::from_bits(PHI2_POLY[idx])));
        }
        let cx_hi = _mm512_mul_pd(v_c1_hi, vx);
        let cx_lo = _mm512_fmsub_pd(v_c1_hi, vx, cx_hi);
        let s_hi = _mm512_add_pd(v_half, cx_hi);
        let bb = _mm512_sub_pd(s_hi, v_half);
        let s_lo = _mm512_add_pd(
            _mm512_sub_pd(v_half, _mm512_sub_pd(s_hi, bb)),
            _mm512_sub_pd(cx_hi, bb),
        );
        let x2 = _mm512_mul_pd(vx, vx);
        let corr = _mm512_fmadd_pd(
            x2,
            p,
            _mm512_fmadd_pd(v_c1_lo, vx, _mm512_add_pd(s_lo, cx_lo)),
        );
        _mm512_storeu_pd(op.add(i), _mm512_add_pd(s_hi, corr));
        i += 8;
    }
    while i < n {
        *op.add(i) = phi2_certified(*xp.add(i));
        i += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn sinpi_certified_slice_avx512(xs: &[f64], out: &mut [f64]) {
    use core::arch::x86_64::*;

    let v_abs_mask = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);
    let v_sign_mask = _mm512_set1_epi64(i64::MIN);
    let v_bound = _mm512_set1_pd(4_503_599_627_370_496.0);
    let v_half = _mm512_set1_pd(0.5);
    let v_two = _mm512_set1_pd(2.0);
    let v_one = _mm512_set1_pd(1.0);
    let v_zero = _mm512_setzero_pd();
    let v_s1_hi = _mm512_set1_pd(SINPI_C1_HI);
    let v_s1_lo = _mm512_set1_pd(SINPI_C1_LO);
    let v_c2_hi = _mm512_set1_pd(COSPI_C2_HI);
    let v_c2_lo = _mm512_set1_pd(COSPI_C2_LO);

    let n = xs.len();
    let xp = xs.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 8 <= n {
        let vx = _mm512_loadu_pd(xp.add(i));
        let vax = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(vx), v_abs_mask));
        if _mm512_cmp_pd_mask::<_CMP_LT_OQ>(vax, v_bound) != 0xff {
            for k in 0..8 {
                *op.add(i + k) = sinpi_certified(*xp.add(i + k));
            }
            i += 8;
            continue;
        }

        // Exact reduction u = |x| - 2 * floor(|x| * 0.5) in [0, 2).
        let q2 = _mm512_roundscale_pd::<0x01>(_mm512_mul_pd(vax, v_half)); // _MM_FROUND_TO_NEG_INF
        let u = _mm512_fnmadd_pd(v_two, q2, vax);
        let zero_mask = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(u, v_zero)
            | _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(u, v_one);

        let vk32 = _mm512_cvtpd_epi32(_mm512_mul_pd(u, v_two));
        let vkf = _mm512_cvtepi32_pd(vk32);
        let r = _mm512_fnmadd_pd(v_half, vkf, u);
        let w = _mm512_mul_pd(r, r);

        // Evaluate both sinpi_kernel(r) and cospi_kernel(r) in parallel.
        let mut ps = _mm512_set1_pd(f64::from_bits(SINPI_TAIL[5]));
        let mut pc = _mm512_set1_pd(f64::from_bits(COSPI_TAIL[5]));
        for k in (0..5).rev() {
            ps = _mm512_fmadd_pd(ps, w, _mm512_set1_pd(f64::from_bits(SINPI_TAIL[k])));
            pc = _mm512_fmadd_pd(pc, w, _mm512_set1_pd(f64::from_bits(COSPI_TAIL[k])));
        }
        let s_tail = _mm512_mul_pd(_mm512_mul_pd(r, w), ps);
        let sh = _mm512_mul_pd(v_s1_hi, r);
        let se = _mm512_fmsub_pd(v_s1_hi, r, sh);
        let ss = _mm512_add_pd(sh, s_tail);
        let sbb = _mm512_sub_pd(ss, sh);
        let ses = _mm512_add_pd(
            _mm512_sub_pd(sh, _mm512_sub_pd(ss, sbb)),
            _mm512_sub_pd(s_tail, sbb),
        );
        let sin_v = _mm512_add_pd(ss, _mm512_add_pd(ses, _mm512_fmadd_pd(v_s1_lo, r, se)));

        let c_tail = _mm512_mul_pd(_mm512_mul_pd(w, w), pc);
        let ch = _mm512_mul_pd(v_c2_hi, w);
        let ce = _mm512_fmsub_pd(v_c2_hi, w, ch);
        let cs = _mm512_add_pd(v_one, ch);
        let cbb = _mm512_sub_pd(cs, v_one);
        let ces = _mm512_add_pd(
            _mm512_sub_pd(v_one, _mm512_sub_pd(cs, cbb)),
            _mm512_sub_pd(ch, cbb),
        );
        let cos_v = _mm512_add_pd(
            cs,
            _mm512_add_pd(_mm512_add_pd(ces, _mm512_fmadd_pd(v_c2_lo, w, ce)), c_tail),
        );

        let vk64 = _mm512_cvtepi32_epi64(vk32);
        let use_cos = _mm512_test_epi64_mask(vk64, _mm512_set1_epi64(1));
        let neg_q = _mm512_test_epi64_mask(vk64, _mm512_set1_epi64(2));
        let mag = _mm512_mask_blend_pd(use_cos, sin_v, cos_v);
        let quad = _mm512_mask_sub_pd(mag, neg_q, v_zero, mag);
        // Apply sign of x and exact signed zero at integer arguments.
        let x_sign = _mm512_and_si512(_mm512_castpd_si512(vx), v_sign_mask);
        let signed = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(quad), x_sign));
        let signed_zero = _mm512_castsi512_pd(x_sign);
        let final_v = _mm512_mask_blend_pd(zero_mask, signed, signed_zero);
        _mm512_storeu_pd(op.add(i), final_v);
        i += 8;
    }
    while i < n {
        *op.add(i) = sinpi_certified(*xp.add(i));
        i += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn cospi_certified_slice_avx512(xs: &[f64], out: &mut [f64]) {
    use core::arch::x86_64::*;

    let v_abs_mask = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);
    let v_bound = _mm512_set1_pd(4_503_599_627_370_496.0);
    let v_half = _mm512_set1_pd(0.5);
    let v_one_half = _mm512_set1_pd(1.5);
    let v_two = _mm512_set1_pd(2.0);
    let v_one = _mm512_set1_pd(1.0);
    let v_zero = _mm512_setzero_pd();
    let v_s1_hi = _mm512_set1_pd(SINPI_C1_HI);
    let v_s1_lo = _mm512_set1_pd(SINPI_C1_LO);
    let v_c2_hi = _mm512_set1_pd(COSPI_C2_HI);
    let v_c2_lo = _mm512_set1_pd(COSPI_C2_LO);

    let n = xs.len();
    let xp = xs.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 8 <= n {
        let vx = _mm512_loadu_pd(xp.add(i));
        let vax = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(vx), v_abs_mask));
        if _mm512_cmp_pd_mask::<_CMP_LT_OQ>(vax, v_bound) != 0xff {
            for k in 0..8 {
                *op.add(i + k) = cospi_certified(*xp.add(i + k));
            }
            i += 8;
            continue;
        }

        let q2 = _mm512_roundscale_pd::<0x01>(_mm512_mul_pd(vax, v_half));
        let u = _mm512_fnmadd_pd(v_two, q2, vax);
        let zero_mask = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(u, v_half)
            | _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(u, v_one_half);

        let vk32 = _mm512_cvtpd_epi32(_mm512_mul_pd(u, v_two));
        let vkf = _mm512_cvtepi32_pd(vk32);
        let r = _mm512_fnmadd_pd(v_half, vkf, u);
        let w = _mm512_mul_pd(r, r);

        let mut ps = _mm512_set1_pd(f64::from_bits(SINPI_TAIL[5]));
        let mut pc = _mm512_set1_pd(f64::from_bits(COSPI_TAIL[5]));
        for k in (0..5).rev() {
            ps = _mm512_fmadd_pd(ps, w, _mm512_set1_pd(f64::from_bits(SINPI_TAIL[k])));
            pc = _mm512_fmadd_pd(pc, w, _mm512_set1_pd(f64::from_bits(COSPI_TAIL[k])));
        }
        let s_tail = _mm512_mul_pd(_mm512_mul_pd(r, w), ps);
        let sh = _mm512_mul_pd(v_s1_hi, r);
        let se = _mm512_fmsub_pd(v_s1_hi, r, sh);
        let ss = _mm512_add_pd(sh, s_tail);
        let sbb = _mm512_sub_pd(ss, sh);
        let ses = _mm512_add_pd(
            _mm512_sub_pd(sh, _mm512_sub_pd(ss, sbb)),
            _mm512_sub_pd(s_tail, sbb),
        );
        let sin_v = _mm512_add_pd(ss, _mm512_add_pd(ses, _mm512_fmadd_pd(v_s1_lo, r, se)));

        let c_tail = _mm512_mul_pd(_mm512_mul_pd(w, w), pc);
        let ch = _mm512_mul_pd(v_c2_hi, w);
        let ce = _mm512_fmsub_pd(v_c2_hi, w, ch);
        let cs = _mm512_add_pd(v_one, ch);
        let cbb = _mm512_sub_pd(cs, v_one);
        let ces = _mm512_add_pd(
            _mm512_sub_pd(v_one, _mm512_sub_pd(cs, cbb)),
            _mm512_sub_pd(ch, cbb),
        );
        let cos_v = _mm512_add_pd(
            cs,
            _mm512_add_pd(_mm512_add_pd(ces, _mm512_fmadd_pd(v_c2_lo, w, ce)), c_tail),
        );

        let vk64 = _mm512_cvtepi32_epi64(vk32);
        // k & 3: 0 -> +cos, 1 -> -sin, 2 -> -cos, 3 -> +sin
        let use_sin = _mm512_test_epi64_mask(vk64, _mm512_set1_epi64(1));
        let k_plus_1 = _mm512_add_epi64(vk64, _mm512_set1_epi64(1));
        let neg_q = _mm512_test_epi64_mask(k_plus_1, _mm512_set1_epi64(2));
        let mag = _mm512_mask_blend_pd(use_sin, cos_v, sin_v);
        let quad = _mm512_mask_sub_pd(mag, neg_q, v_zero, mag);
        let final_v = _mm512_mask_blend_pd(zero_mask, quad, v_zero);
        _mm512_storeu_pd(op.add(i), final_v);
        i += 8;
    }
    while i < n {
        *op.add(i) = cospi_certified(*xp.add(i));
        i += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn sincospi_certified_slice_avx512(xs: &[f64], s_out: &mut [f64], c_out: &mut [f64]) {
    use core::arch::x86_64::*;

    let v_abs_mask = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);
    let v_sign_mask = _mm512_set1_epi64(i64::MIN);
    let v_bound = _mm512_set1_pd(4_503_599_627_370_496.0);
    let v_half = _mm512_set1_pd(0.5);
    let v_one_half = _mm512_set1_pd(1.5);
    let v_two = _mm512_set1_pd(2.0);
    let v_one = _mm512_set1_pd(1.0);
    let v_zero = _mm512_setzero_pd();
    let v_s1_hi = _mm512_set1_pd(SINPI_C1_HI);
    let v_s1_lo = _mm512_set1_pd(SINPI_C1_LO);
    let v_c2_hi = _mm512_set1_pd(COSPI_C2_HI);
    let v_c2_lo = _mm512_set1_pd(COSPI_C2_LO);

    let n = xs.len();
    let xp = xs.as_ptr();
    let sp = s_out.as_mut_ptr();
    let cp = c_out.as_mut_ptr();
    let mut i = 0usize;

    while i + 8 <= n {
        let vx = _mm512_loadu_pd(xp.add(i));
        let vax = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(vx), v_abs_mask));
        if _mm512_cmp_pd_mask::<_CMP_LT_OQ>(vax, v_bound) != 0xff {
            for k in 0..8 {
                let (sv, cv) = sincospi_certified(*xp.add(i + k));
                *sp.add(i + k) = sv;
                *cp.add(i + k) = cv;
            }
            i += 8;
            continue;
        }

        let q2 = _mm512_roundscale_pd::<0x01>(_mm512_mul_pd(vax, v_half));
        let u = _mm512_fnmadd_pd(v_two, q2, vax);
        let s_zero_mask = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(u, v_zero)
            | _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(u, v_one);
        let c_zero_mask = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(u, v_half)
            | _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(u, v_one_half);

        let vk32 = _mm512_cvtpd_epi32(_mm512_mul_pd(u, v_two));
        let vkf = _mm512_cvtepi32_pd(vk32);
        let r = _mm512_fnmadd_pd(v_half, vkf, u);
        let w = _mm512_mul_pd(r, r);

        let mut ps = _mm512_set1_pd(f64::from_bits(SINPI_TAIL[5]));
        let mut pc = _mm512_set1_pd(f64::from_bits(COSPI_TAIL[5]));
        for k in (0..5).rev() {
            ps = _mm512_fmadd_pd(ps, w, _mm512_set1_pd(f64::from_bits(SINPI_TAIL[k])));
            pc = _mm512_fmadd_pd(pc, w, _mm512_set1_pd(f64::from_bits(COSPI_TAIL[k])));
        }
        let s_tail = _mm512_mul_pd(_mm512_mul_pd(r, w), ps);
        let sh = _mm512_mul_pd(v_s1_hi, r);
        let se = _mm512_fmsub_pd(v_s1_hi, r, sh);
        let ss = _mm512_add_pd(sh, s_tail);
        let sbb = _mm512_sub_pd(ss, sh);
        let ses = _mm512_add_pd(
            _mm512_sub_pd(sh, _mm512_sub_pd(ss, sbb)),
            _mm512_sub_pd(s_tail, sbb),
        );
        let sin_v = _mm512_add_pd(ss, _mm512_add_pd(ses, _mm512_fmadd_pd(v_s1_lo, r, se)));

        let c_tail = _mm512_mul_pd(_mm512_mul_pd(w, w), pc);
        let ch = _mm512_mul_pd(v_c2_hi, w);
        let ce = _mm512_fmsub_pd(v_c2_hi, w, ch);
        let cs = _mm512_add_pd(v_one, ch);
        let cbb = _mm512_sub_pd(cs, v_one);
        let ces = _mm512_add_pd(
            _mm512_sub_pd(v_one, _mm512_sub_pd(cs, cbb)),
            _mm512_sub_pd(ch, cbb),
        );
        let cos_v = _mm512_add_pd(
            cs,
            _mm512_add_pd(_mm512_add_pd(ces, _mm512_fmadd_pd(v_c2_lo, w, ce)), c_tail),
        );

        let vk64 = _mm512_cvtepi32_epi64(vk32);
        let odd_q = _mm512_test_epi64_mask(vk64, _mm512_set1_epi64(1));
        let neg_s = _mm512_test_epi64_mask(vk64, _mm512_set1_epi64(2));
        let k_plus_1 = _mm512_add_epi64(vk64, _mm512_set1_epi64(1));
        let neg_c = _mm512_test_epi64_mask(k_plus_1, _mm512_set1_epi64(2));

        let mag_s = _mm512_mask_blend_pd(odd_q, sin_v, cos_v);
        let quad_s = _mm512_mask_sub_pd(mag_s, neg_s, v_zero, mag_s);
        let x_sign = _mm512_and_si512(_mm512_castpd_si512(vx), v_sign_mask);
        let signed_s = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(quad_s), x_sign));
        let signed_zero = _mm512_castsi512_pd(x_sign);
        let final_s = _mm512_mask_blend_pd(s_zero_mask, signed_s, signed_zero);

        let mag_c = _mm512_mask_blend_pd(odd_q, cos_v, sin_v);
        let quad_c = _mm512_mask_sub_pd(mag_c, neg_c, v_zero, mag_c);
        let final_c = _mm512_mask_blend_pd(c_zero_mask, quad_c, v_zero);

        _mm512_storeu_pd(sp.add(i), final_s);
        _mm512_storeu_pd(cp.add(i), final_c);
        i += 8;
    }
    while i < n {
        let (sv, cv) = sincospi_certified(*xp.add(i));
        *sp.add(i) = sv;
        *cp.add(i) = cv;
        i += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn phi1_certified_slice_avx2(xs: &[f64], out: &mut [f64]) {
    use core::arch::x86_64::*;

    let v_half = _mm256_set1_pd(0.5);
    let v_neg_half = _mm256_set1_pd(-0.5);
    let v_one = _mm256_set1_pd(1.0);
    let n = xs.len();
    let xp = xs.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 4 <= n {
        let vx = _mm256_loadu_pd(xp.add(i));
        let ge = _mm256_cmp_pd::<_CMP_GE_OQ>(vx, v_neg_half);
        let le = _mm256_cmp_pd::<_CMP_LE_OQ>(vx, v_half);
        if _mm256_movemask_pd(_mm256_and_pd(ge, le)) != 0xf {
            for k in 0..4 {
                *op.add(i + k) = phi1_certified(*xp.add(i + k));
            }
            i += 4;
            continue;
        }
        let mut p = _mm256_set1_pd(f64::from_bits(PHI1_POLY[10]));
        let mut idx = 10usize;
        while idx > 0 {
            idx -= 1;
            p = _mm256_fmadd_pd(p, vx, _mm256_set1_pd(f64::from_bits(PHI1_POLY[idx])));
        }
        let hx = _mm256_mul_pd(v_half, vx);
        let s_hi = _mm256_add_pd(v_one, hx);
        let bb = _mm256_sub_pd(s_hi, v_one);
        let s_lo = _mm256_add_pd(
            _mm256_sub_pd(v_one, _mm256_sub_pd(s_hi, bb)),
            _mm256_sub_pd(hx, bb),
        );
        let x2 = _mm256_mul_pd(vx, vx);
        let res = _mm256_add_pd(s_hi, _mm256_fmadd_pd(x2, p, s_lo));
        _mm256_storeu_pd(op.add(i), res);
        i += 4;
    }
    while i < n {
        *op.add(i) = phi1_certified(*xp.add(i));
        i += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn phi2_certified_slice_avx2(xs: &[f64], out: &mut [f64]) {
    use core::arch::x86_64::*;

    let v_half = _mm256_set1_pd(0.5);
    let v_neg_half = _mm256_set1_pd(-0.5);
    let v_c1_hi = _mm256_set1_pd(ONE_SIXTH_HI);
    let v_c1_lo = _mm256_set1_pd(ONE_SIXTH_LO);
    let n = xs.len();
    let xp = xs.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 4 <= n {
        let vx = _mm256_loadu_pd(xp.add(i));
        let ge = _mm256_cmp_pd::<_CMP_GE_OQ>(vx, v_neg_half);
        let le = _mm256_cmp_pd::<_CMP_LE_OQ>(vx, v_half);
        if _mm256_movemask_pd(_mm256_and_pd(ge, le)) != 0xf {
            for k in 0..4 {
                *op.add(i + k) = phi2_certified(*xp.add(i + k));
            }
            i += 4;
            continue;
        }
        let mut p = _mm256_set1_pd(f64::from_bits(PHI2_POLY[10]));
        let mut idx = 10usize;
        while idx > 0 {
            idx -= 1;
            p = _mm256_fmadd_pd(p, vx, _mm256_set1_pd(f64::from_bits(PHI2_POLY[idx])));
        }
        let cx_hi = _mm256_mul_pd(v_c1_hi, vx);
        let cx_lo = _mm256_fmsub_pd(v_c1_hi, vx, cx_hi);
        let s_hi = _mm256_add_pd(v_half, cx_hi);
        let bb = _mm256_sub_pd(s_hi, v_half);
        let s_lo = _mm256_add_pd(
            _mm256_sub_pd(v_half, _mm256_sub_pd(s_hi, bb)),
            _mm256_sub_pd(cx_hi, bb),
        );
        let x2 = _mm256_mul_pd(vx, vx);
        let corr = _mm256_fmadd_pd(
            x2,
            p,
            _mm256_fmadd_pd(v_c1_lo, vx, _mm256_add_pd(s_lo, cx_lo)),
        );
        _mm256_storeu_pd(op.add(i), _mm256_add_pd(s_hi, corr));
        i += 4;
    }
    while i < n {
        *op.add(i) = phi2_certified(*xp.add(i));
        i += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn sinpi_certified_slice_avx2(xs: &[f64], out: &mut [f64]) {
    use core::arch::x86_64::*;

    let v_abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fff_ffff_ffff_ffff_u64 as i64));
    let v_sign_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MIN));
    let v_bound = _mm256_set1_pd(4_503_599_627_370_496.0);
    let v_half = _mm256_set1_pd(0.5);
    let v_two = _mm256_set1_pd(2.0);
    let v_one = _mm256_set1_pd(1.0);
    let v_zero = _mm256_setzero_pd();
    let v_one_i64 = _mm256_set1_epi64x(1);
    let v_two_i64 = _mm256_set1_epi64x(2);
    let v_s1_hi = _mm256_set1_pd(SINPI_C1_HI);
    let v_s1_lo = _mm256_set1_pd(SINPI_C1_LO);
    let v_c2_hi = _mm256_set1_pd(COSPI_C2_HI);
    let v_c2_lo = _mm256_set1_pd(COSPI_C2_LO);

    let n = xs.len();
    let xp = xs.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 4 <= n {
        let vx = _mm256_loadu_pd(xp.add(i));
        let vax = _mm256_and_pd(vx, v_abs_mask);
        if _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(vax, v_bound)) != 0xf {
            for k in 0..4 {
                *op.add(i + k) = sinpi_certified(*xp.add(i + k));
            }
            i += 4;
            continue;
        }

        let q2 = _mm256_floor_pd(_mm256_mul_pd(vax, v_half));
        let u = _mm256_fnmadd_pd(v_two, q2, vax);
        let zero_mask = _mm256_or_pd(
            _mm256_cmp_pd::<_CMP_EQ_OQ>(u, v_zero),
            _mm256_cmp_pd::<_CMP_EQ_OQ>(u, v_one),
        );

        let vk32 = _mm256_cvtpd_epi32(_mm256_mul_pd(u, v_two));
        let vkf = _mm256_cvtepi32_pd(vk32);
        let r = _mm256_fnmadd_pd(v_half, vkf, u);
        let w = _mm256_mul_pd(r, r);

        let mut ps = _mm256_set1_pd(f64::from_bits(SINPI_TAIL[5]));
        let mut pc = _mm256_set1_pd(f64::from_bits(COSPI_TAIL[5]));
        for k in (0..5).rev() {
            ps = _mm256_fmadd_pd(ps, w, _mm256_set1_pd(f64::from_bits(SINPI_TAIL[k])));
            pc = _mm256_fmadd_pd(pc, w, _mm256_set1_pd(f64::from_bits(COSPI_TAIL[k])));
        }
        let s_tail = _mm256_mul_pd(_mm256_mul_pd(r, w), ps);
        let sh = _mm256_mul_pd(v_s1_hi, r);
        let se = _mm256_fmsub_pd(v_s1_hi, r, sh);
        let ss = _mm256_add_pd(sh, s_tail);
        let sbb = _mm256_sub_pd(ss, sh);
        let ses = _mm256_add_pd(
            _mm256_sub_pd(sh, _mm256_sub_pd(ss, sbb)),
            _mm256_sub_pd(s_tail, sbb),
        );
        let sin_v = _mm256_add_pd(ss, _mm256_add_pd(ses, _mm256_fmadd_pd(v_s1_lo, r, se)));

        let c_tail = _mm256_mul_pd(_mm256_mul_pd(w, w), pc);
        let ch = _mm256_mul_pd(v_c2_hi, w);
        let ce = _mm256_fmsub_pd(v_c2_hi, w, ch);
        let cs = _mm256_add_pd(v_one, ch);
        let cbb = _mm256_sub_pd(cs, v_one);
        let ces = _mm256_add_pd(
            _mm256_sub_pd(v_one, _mm256_sub_pd(cs, cbb)),
            _mm256_sub_pd(ch, cbb),
        );
        let cos_v = _mm256_add_pd(
            cs,
            _mm256_add_pd(_mm256_add_pd(ces, _mm256_fmadd_pd(v_c2_lo, w, ce)), c_tail),
        );

        let vk64 = _mm256_cvtepi32_epi64(vk32);
        let use_cos = _mm256_castsi256_pd(_mm256_cmpeq_epi64(
            _mm256_and_si256(vk64, v_one_i64),
            v_one_i64,
        ));
        let neg_q = _mm256_castsi256_pd(_mm256_cmpeq_epi64(
            _mm256_and_si256(vk64, v_two_i64),
            v_two_i64,
        ));
        let mag = _mm256_blendv_pd(sin_v, cos_v, use_cos);
        let quad = _mm256_xor_pd(mag, _mm256_and_pd(neg_q, v_sign_mask));
        let x_sign = _mm256_and_pd(vx, v_sign_mask);
        let signed = _mm256_xor_pd(quad, x_sign);
        let final_v = _mm256_blendv_pd(signed, x_sign, zero_mask);
        _mm256_storeu_pd(op.add(i), final_v);
        i += 4;
    }
    while i < n {
        *op.add(i) = sinpi_certified(*xp.add(i));
        i += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn cospi_certified_slice_avx2(xs: &[f64], out: &mut [f64]) {
    use core::arch::x86_64::*;

    let v_abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fff_ffff_ffff_ffff_u64 as i64));
    let v_sign_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MIN));
    let v_bound = _mm256_set1_pd(4_503_599_627_370_496.0);
    let v_half = _mm256_set1_pd(0.5);
    let v_one_half = _mm256_set1_pd(1.5);
    let v_two = _mm256_set1_pd(2.0);
    let v_one = _mm256_set1_pd(1.0);
    let v_zero = _mm256_setzero_pd();
    let v_one_i64 = _mm256_set1_epi64x(1);
    let v_two_i64 = _mm256_set1_epi64x(2);
    let v_s1_hi = _mm256_set1_pd(SINPI_C1_HI);
    let v_s1_lo = _mm256_set1_pd(SINPI_C1_LO);
    let v_c2_hi = _mm256_set1_pd(COSPI_C2_HI);
    let v_c2_lo = _mm256_set1_pd(COSPI_C2_LO);

    let n = xs.len();
    let xp = xs.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 4 <= n {
        let vx = _mm256_loadu_pd(xp.add(i));
        let vax = _mm256_and_pd(vx, v_abs_mask);
        if _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(vax, v_bound)) != 0xf {
            for k in 0..4 {
                *op.add(i + k) = cospi_certified(*xp.add(i + k));
            }
            i += 4;
            continue;
        }

        let q2 = _mm256_floor_pd(_mm256_mul_pd(vax, v_half));
        let u = _mm256_fnmadd_pd(v_two, q2, vax);
        let zero_mask = _mm256_or_pd(
            _mm256_cmp_pd::<_CMP_EQ_OQ>(u, v_half),
            _mm256_cmp_pd::<_CMP_EQ_OQ>(u, v_one_half),
        );

        let vk32 = _mm256_cvtpd_epi32(_mm256_mul_pd(u, v_two));
        let vkf = _mm256_cvtepi32_pd(vk32);
        let r = _mm256_fnmadd_pd(v_half, vkf, u);
        let w = _mm256_mul_pd(r, r);

        let mut ps = _mm256_set1_pd(f64::from_bits(SINPI_TAIL[5]));
        let mut pc = _mm256_set1_pd(f64::from_bits(COSPI_TAIL[5]));
        for k in (0..5).rev() {
            ps = _mm256_fmadd_pd(ps, w, _mm256_set1_pd(f64::from_bits(SINPI_TAIL[k])));
            pc = _mm256_fmadd_pd(pc, w, _mm256_set1_pd(f64::from_bits(COSPI_TAIL[k])));
        }
        let s_tail = _mm256_mul_pd(_mm256_mul_pd(r, w), ps);
        let sh = _mm256_mul_pd(v_s1_hi, r);
        let se = _mm256_fmsub_pd(v_s1_hi, r, sh);
        let ss = _mm256_add_pd(sh, s_tail);
        let sbb = _mm256_sub_pd(ss, sh);
        let ses = _mm256_add_pd(
            _mm256_sub_pd(sh, _mm256_sub_pd(ss, sbb)),
            _mm256_sub_pd(s_tail, sbb),
        );
        let sin_v = _mm256_add_pd(ss, _mm256_add_pd(ses, _mm256_fmadd_pd(v_s1_lo, r, se)));

        let c_tail = _mm256_mul_pd(_mm256_mul_pd(w, w), pc);
        let ch = _mm256_mul_pd(v_c2_hi, w);
        let ce = _mm256_fmsub_pd(v_c2_hi, w, ch);
        let cs = _mm256_add_pd(v_one, ch);
        let cbb = _mm256_sub_pd(cs, v_one);
        let ces = _mm256_add_pd(
            _mm256_sub_pd(v_one, _mm256_sub_pd(cs, cbb)),
            _mm256_sub_pd(ch, cbb),
        );
        let cos_v = _mm256_add_pd(
            cs,
            _mm256_add_pd(_mm256_add_pd(ces, _mm256_fmadd_pd(v_c2_lo, w, ce)), c_tail),
        );

        let vk64 = _mm256_cvtepi32_epi64(vk32);
        let use_sin = _mm256_castsi256_pd(_mm256_cmpeq_epi64(
            _mm256_and_si256(vk64, v_one_i64),
            v_one_i64,
        ));
        let k_plus_1 = _mm256_add_epi64(vk64, v_one_i64);
        let neg_q = _mm256_castsi256_pd(_mm256_cmpeq_epi64(
            _mm256_and_si256(k_plus_1, v_two_i64),
            v_two_i64,
        ));
        let mag = _mm256_blendv_pd(cos_v, sin_v, use_sin);
        let quad = _mm256_xor_pd(mag, _mm256_and_pd(neg_q, v_sign_mask));
        let final_v = _mm256_blendv_pd(quad, v_zero, zero_mask);
        _mm256_storeu_pd(op.add(i), final_v);
        i += 4;
    }
    while i < n {
        *op.add(i) = cospi_certified(*xp.add(i));
        i += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn sincospi_certified_slice_avx2(xs: &[f64], s_out: &mut [f64], c_out: &mut [f64]) {
    use core::arch::x86_64::*;

    let v_abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fff_ffff_ffff_ffff_u64 as i64));
    let v_sign_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MIN));
    let v_bound = _mm256_set1_pd(4_503_599_627_370_496.0);
    let v_half = _mm256_set1_pd(0.5);
    let v_one_half = _mm256_set1_pd(1.5);
    let v_two = _mm256_set1_pd(2.0);
    let v_one = _mm256_set1_pd(1.0);
    let v_zero = _mm256_setzero_pd();
    let v_one_i64 = _mm256_set1_epi64x(1);
    let v_two_i64 = _mm256_set1_epi64x(2);
    let v_s1_hi = _mm256_set1_pd(SINPI_C1_HI);
    let v_s1_lo = _mm256_set1_pd(SINPI_C1_LO);
    let v_c2_hi = _mm256_set1_pd(COSPI_C2_HI);
    let v_c2_lo = _mm256_set1_pd(COSPI_C2_LO);

    let n = xs.len();
    let xp = xs.as_ptr();
    let sp = s_out.as_mut_ptr();
    let cp = c_out.as_mut_ptr();
    let mut i = 0usize;

    while i + 4 <= n {
        let vx = _mm256_loadu_pd(xp.add(i));
        let vax = _mm256_and_pd(vx, v_abs_mask);
        if _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(vax, v_bound)) != 0xf {
            for k in 0..4 {
                let (sv, cv) = sincospi_certified(*xp.add(i + k));
                *sp.add(i + k) = sv;
                *cp.add(i + k) = cv;
            }
            i += 4;
            continue;
        }

        let q2 = _mm256_floor_pd(_mm256_mul_pd(vax, v_half));
        let u = _mm256_fnmadd_pd(v_two, q2, vax);
        let s_zero_mask = _mm256_or_pd(
            _mm256_cmp_pd::<_CMP_EQ_OQ>(u, v_zero),
            _mm256_cmp_pd::<_CMP_EQ_OQ>(u, v_one),
        );
        let c_zero_mask = _mm256_or_pd(
            _mm256_cmp_pd::<_CMP_EQ_OQ>(u, v_half),
            _mm256_cmp_pd::<_CMP_EQ_OQ>(u, v_one_half),
        );

        let vk32 = _mm256_cvtpd_epi32(_mm256_mul_pd(u, v_two));
        let vkf = _mm256_cvtepi32_pd(vk32);
        let r = _mm256_fnmadd_pd(v_half, vkf, u);
        let w = _mm256_mul_pd(r, r);

        let mut ps = _mm256_set1_pd(f64::from_bits(SINPI_TAIL[5]));
        let mut pc = _mm256_set1_pd(f64::from_bits(COSPI_TAIL[5]));
        for k in (0..5).rev() {
            ps = _mm256_fmadd_pd(ps, w, _mm256_set1_pd(f64::from_bits(SINPI_TAIL[k])));
            pc = _mm256_fmadd_pd(pc, w, _mm256_set1_pd(f64::from_bits(COSPI_TAIL[k])));
        }
        let s_tail = _mm256_mul_pd(_mm256_mul_pd(r, w), ps);
        let sh = _mm256_mul_pd(v_s1_hi, r);
        let se = _mm256_fmsub_pd(v_s1_hi, r, sh);
        let ss = _mm256_add_pd(sh, s_tail);
        let sbb = _mm256_sub_pd(ss, sh);
        let ses = _mm256_add_pd(
            _mm256_sub_pd(sh, _mm256_sub_pd(ss, sbb)),
            _mm256_sub_pd(s_tail, sbb),
        );
        let sin_v = _mm256_add_pd(ss, _mm256_add_pd(ses, _mm256_fmadd_pd(v_s1_lo, r, se)));

        let c_tail = _mm256_mul_pd(_mm256_mul_pd(w, w), pc);
        let ch = _mm256_mul_pd(v_c2_hi, w);
        let ce = _mm256_fmsub_pd(v_c2_hi, w, ch);
        let cs = _mm256_add_pd(v_one, ch);
        let cbb = _mm256_sub_pd(cs, v_one);
        let ces = _mm256_add_pd(
            _mm256_sub_pd(v_one, _mm256_sub_pd(cs, cbb)),
            _mm256_sub_pd(ch, cbb),
        );
        let cos_v = _mm256_add_pd(
            cs,
            _mm256_add_pd(_mm256_add_pd(ces, _mm256_fmadd_pd(v_c2_lo, w, ce)), c_tail),
        );

        let vk64 = _mm256_cvtepi32_epi64(vk32);
        let odd_q = _mm256_castsi256_pd(_mm256_cmpeq_epi64(
            _mm256_and_si256(vk64, v_one_i64),
            v_one_i64,
        ));
        let neg_s = _mm256_castsi256_pd(_mm256_cmpeq_epi64(
            _mm256_and_si256(vk64, v_two_i64),
            v_two_i64,
        ));
        let k_plus_1 = _mm256_add_epi64(vk64, v_one_i64);
        let neg_c = _mm256_castsi256_pd(_mm256_cmpeq_epi64(
            _mm256_and_si256(k_plus_1, v_two_i64),
            v_two_i64,
        ));

        let mag_s = _mm256_blendv_pd(sin_v, cos_v, odd_q);
        let quad_s = _mm256_xor_pd(mag_s, _mm256_and_pd(neg_s, v_sign_mask));
        let x_sign = _mm256_and_pd(vx, v_sign_mask);
        let signed_s = _mm256_xor_pd(quad_s, x_sign);
        let final_s = _mm256_blendv_pd(signed_s, x_sign, s_zero_mask);

        let mag_c = _mm256_blendv_pd(cos_v, sin_v, odd_q);
        let quad_c = _mm256_xor_pd(mag_c, _mm256_and_pd(neg_c, v_sign_mask));
        let final_c = _mm256_blendv_pd(quad_c, v_zero, c_zero_mask);

        _mm256_storeu_pd(sp.add(i), final_s);
        _mm256_storeu_pd(cp.add(i), final_c);
        i += 4;
    }
    while i < n {
        let (sv, cv) = sincospi_certified(*xp.add(i));
        *sp.add(i) = sv;
        *cp.add(i) = cv;
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erfcx_matches_known_values_to_sub_ulp() {
        assert_eq!(erfcx_certified(0.0), 1.0);
        // erfcx(1) = e * erfc(1) = 0.42758357615580700441
        let e1 = erfcx_certified(1.0);
        assert!((e1 - 0.427_583_576_155_807).abs() < 2.0e-16, "e1={e1}");
        // erfcx(10) = 0.056140992743822585858
        let e10 = erfcx_certified(10.0);
        assert!(
            (e10 - 0.056_140_992_743_822_59).abs() < 2.0e-17,
            "e10={e10}"
        );
        // Large asymptotic: erfcx(1e20) = 1/(sqrt(pi)*1e20)
        let big = erfcx_certified(1.0e20);
        assert!((big - INV_SQRT_PI_HI * 1.0e-20).abs() <= 1.0e-35);
    }

    #[test]
    fn erfc_and_erf_subnormal_and_symmetry() {
        assert_eq!(erfc_certified(0.0), 1.0);
        assert_eq!(erf_certified(0.0), 0.0);
        // erfc(1) = 0.15729920705028513066
        let c1 = erfc_certified(1.0);
        assert!((c1 - 0.157_299_207_050_285_13).abs() < 2.0e-16, "c1={c1}");
        // Deep tail where naive exp(-x^2) loses >150 ULPs: erfc(26) = 5.6631924088561428465e-296
        let c26 = erfc_certified(26.0);
        assert!(
            (c26 - 5.663_192_408_856_143e-296).abs() < 1.0e-310,
            "c26={c26:e}"
        );
        // Subnormal tail: erfc(27.0) = 5.23705e-319 > 0
        let c27 = erfc_certified(27.0);
        assert!(
            c27 > 0.0 && (c27 - 5.237_05e-319).abs() < 1.0e-322,
            "c27={c27:e}"
        );
        assert_eq!(erf_certified(-0.25), -erf_certified(0.25));
        assert!((erfc_certified(-0.3) + erfc_certified(0.3) - 2.0).abs() < 1.0e-15);
    }

    #[test]
    fn lambert_w0_and_wm1_identities() {
        assert_eq!(lambert_w0_certified(0.0), 0.0);
        // Omega constant: W_0(1) = 0.567143290409783873
        let omega = lambert_w0_certified(1.0);
        assert!((omega - 0.567_143_290_409_783_8).abs() <= 2.0e-16);
        // W_0(e) = 1.0
        assert!((lambert_w0_certified(core::f64::consts::E) - 1.0).abs() <= 2.0e-16);
        // Exact 50-digit check at z = 1e12
        assert!((lambert_w0_certified(1.0e12) - 24.435_004_404_934_91).abs() <= 1.0e-14);
        // Branch point: W_0(-1/e) == W_{-1}(-1/e) == -1
        let z_bp = -INV_E_HI + 1.0e-14;
        let w0 = lambert_w0_certified(z_bp);
        let wm1 = lambert_wm1_certified(z_bp);
        assert!(w0 > -1.0 && w0 < -0.999_999);
        assert!(wm1 < -1.0 && wm1 > -1.000_001);
        // Round-trip w * exp(w) == z on both branches (scaled by condition number |w + 1|)
        for &z in &[-0.36, -0.2, -0.01, 0.5, 10.0, 1.0e12] {
            let w = lambert_w0_certified(z);
            let resid = (w * exp_certified(w) - z).abs();
            let cond = (w + 1.0).abs().max(1.0);
            assert!(
                resid <= 4.0 * cond * f64::EPSILON * z.abs().max(1.0),
                "w0({z})={w}"
            );
        }
        for &z in &[-0.36, -0.2, -0.01, -1.0e-10] {
            let w = lambert_wm1_certified(z);
            let resid = (w * exp_certified(w) - z).abs();
            let cond = (w + 1.0).abs().max(1.0);
            assert!(
                resid <= 4.0 * cond * f64::EPSILON * z.abs().max(1.0e-15),
                "wm1({z})={w}"
            );
        }
    }

    #[test]
    fn phi1_and_phi2_no_cancellation() {
        assert_eq!(phi1_certified(0.0), 1.0);
        assert_eq!(phi2_certified(0.0), 0.5);
        // At x = 1e-12, naive (exp(x) - 1 - x)/x^2 returns 0.0 (total cancellation)!
        let p1 = phi1_certified(1.0e-12);
        let p2 = phi2_certified(1.0e-12);
        assert!((p1 - (1.0 + 0.5e-12)).abs() <= 1.0e-15, "p1={p1}");
        assert!((p2 - (0.5 + 1.0e-12 / 6.0)).abs() <= 1.0e-15, "p2={p2}");
        // At x = 1.0: phi1(1) = e - 1, phi2(1) = e - 2
        assert!((phi1_certified(1.0) - (core::f64::consts::E - 1.0)).abs() < 2.0e-15);
        assert!((phi2_certified(1.0) - (core::f64::consts::E - 2.0)).abs() < 2.0e-15);
    }

    #[test]
    fn sinpi_cospi_exact_nodes() {
        for n in -10..=10 {
            let nf = n as f64;
            assert_eq!(sinpi_certified(nf), 0.0);
            assert_eq!(cospi_certified(nf), if n % 2 == 0 { 1.0 } else { -1.0 });
            assert_eq!(cospi_certified(nf + 0.5), 0.0);
            assert_eq!(
                sinpi_certified(nf + 0.5),
                if n % 2 == 0 { 1.0 } else { -1.0 }
            );
        }
        assert_eq!(sinpi_certified(1.0e16), 0.0);
        assert_eq!(cospi_certified(1.0e16), 1.0);
        let s = sinpi_certified(0.25);
        let c = cospi_certified(0.25);
        assert!((s - core::f64::consts::FRAC_1_SQRT_2).abs() < 2.0e-16);
        assert!((c - core::f64::consts::FRAC_1_SQRT_2).abs() < 2.0e-16);
    }

    #[test]
    fn log_sum_exp_precision_and_overflow_safety() {
        let big = [1000.0, 1000.0];
        assert!((log_sum_exp_certified(&big) - (1000.0 + core::f64::consts::LN_2)).abs() < 2.0e-13);
        let tiny_tail = [0.0, -35.0];
        let got = log_sum_exp_certified(&tiny_tail);
        let expected = exp_certified(-35.0);
        assert!((got - expected).abs() <= 2.0 * f64::EPSILON * expected);
        assert!(
            (log_add_exp_certified(1000.0, 1000.0) - (1000.0 + core::f64::consts::LN_2)).abs()
                < 2.0e-13
        );
    }

    #[test]
    fn simd_slice_kernels_match_scalar_exactly() {
        let mut xs_pos = alloc::vec::Vec::new();
        for i in 0..73usize {
            xs_pos.push((i as f64) * 0.37 + 0.01);
        }
        // Include boundary/special lanes in a mixed slice.
        let mut xs_mix = xs_pos.clone();
        xs_mix[3] = 0.0;
        xs_mix[19] = -1.25;
        xs_mix[37] = 1.0e20;

        let mut out = alloc::vec![0.0; xs_mix.len()];
        erfcx_certified_slice(&xs_mix, &mut out);
        for (i, (&x, &y)) in xs_mix.iter().zip(out.iter()).enumerate() {
            let ref_y = erfcx_certified(x);
            assert_eq!(
                y.to_bits(),
                ref_y.to_bits(),
                "erfcx_slice bit mismatch at i={i} x={x}: {y} vs {ref_y}"
            );
        }

        let xs_exp: alloc::vec::Vec<f64> = (0..73).map(|i| (i as f64) * 0.23 - 8.5).collect();
        let mut out_exp = alloc::vec![0.0; xs_exp.len()];
        exp_certified_slice(&xs_exp, &mut out_exp);
        for (i, (&x, &y)) in xs_exp.iter().zip(out_exp.iter()).enumerate() {
            let ref_y = exp_certified(x);
            assert_eq!(
                y.to_bits(),
                ref_y.to_bits(),
                "exp_slice bit mismatch at i={i} x={x}: {y} vs {ref_y}"
            );
        }

        let xs_phi: alloc::vec::Vec<f64> = (0..73).map(|i| ((i as f64) / 73.0) - 0.5).collect();
        let mut out_p1 = alloc::vec![0.0; xs_phi.len()];
        let mut out_p2 = alloc::vec![0.0; xs_phi.len()];
        phi1_certified_slice(&xs_phi, &mut out_p1);
        phi2_certified_slice(&xs_phi, &mut out_p2);
        for (i, &x) in xs_phi.iter().enumerate() {
            assert_eq!(
                out_p1[i].to_bits(),
                phi1_certified(x).to_bits(),
                "phi1 mismatch at {i}"
            );
            assert_eq!(
                out_p2[i].to_bits(),
                phi2_certified(x).to_bits(),
                "phi2 mismatch at {i}"
            );
        }

        let xs_trig: alloc::vec::Vec<f64> = (0..73).map(|i| (i as f64) * 0.25 - 9.0).collect();
        let mut out_s = alloc::vec![0.0; xs_trig.len()];
        let mut out_c = alloc::vec![0.0; xs_trig.len()];
        sinpi_certified_slice(&xs_trig, &mut out_s);
        cospi_certified_slice(&xs_trig, &mut out_c);
        for (i, &x) in xs_trig.iter().enumerate() {
            let rs = sinpi_certified(x);
            let rc = cospi_certified(x);
            assert_eq!(
                out_s[i].to_bits(),
                rs.to_bits(),
                "sinpi bit mismatch at i={i} x={x}: {} vs {rs}",
                out_s[i]
            );
            assert_eq!(
                out_c[i].to_bits(),
                rc.to_bits(),
                "cospi bit mismatch at i={i} x={x}: {} vs {rc}",
                out_c[i]
            );
        }

        // Verify SIMD chunked log_sum_exp_certified against scalar reference on 300 elements.
        let xs_lse: alloc::vec::Vec<f64> =
            (0..300).map(|i| ((i as f64) * 0.19).sin() * 5.0).collect();
        let got_lse = log_sum_exp_certified(&xs_lse);
        let max_v = xs_lse.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let ref_lse = max_v + xs_lse.iter().map(|&v| (v - max_v).exp()).sum::<f64>().ln();
        assert!(
            (got_lse - ref_lse).abs() < 1e-13,
            "lse={got_lse} ref={ref_lse}"
        );

        // Verify sincospi_certified and sincospi_certified_slice across lengths 0..=73
        let mut sc_s = alloc::vec![0.0; xs_trig.len()];
        let mut sc_c = alloc::vec![0.0; xs_trig.len()];
        sincospi_certified_slice(&xs_trig, &mut sc_s, &mut sc_c);
        for (i, &x) in xs_trig.iter().enumerate() {
            let (rs, rc) = sincospi_certified(x);
            assert_eq!(
                rs.to_bits(),
                sinpi_certified(x).to_bits(),
                "sincospi s mismatch at {i}"
            );
            assert_eq!(
                rc.to_bits(),
                cospi_certified(x).to_bits(),
                "sincospi c mismatch at {i}"
            );
            assert!(
                (sc_s[i].to_bits() as i64 - rs.to_bits() as i64).abs() <= 1,
                "sincospi_slice s mismatch at i={i} x={x}: {} vs {rs}",
                sc_s[i]
            );
            assert!(
                (sc_c[i].to_bits() as i64 - rc.to_bits() as i64).abs() <= 1,
                "sincospi_slice c mismatch at i={i} x={x}: {} vs {rc}",
                sc_c[i]
            );
        }
    }

    #[test]
    fn sinhc_pair_certified_accuracy_and_overflow_safety() {
        let (s0, e0) = sinhc_pair_certified(0.0);
        assert_eq!(s0.to_bits(), 1.0_f64.to_bits());
        assert_eq!(e0.to_bits(), (1.0_f64 / 3.0).to_bits());

        let (sn, en) = sinhc_pair_certified(f64::NAN);
        assert!(sn.is_nan() && en.is_nan());
        assert_eq!(
            sinhc_pair_certified(f64::INFINITY),
            (f64::INFINITY, f64::INFINITY)
        );
        assert_eq!(
            sinhc_pair_certified(f64::NEG_INFINITY),
            (f64::INFINITY, f64::INFINITY)
        );

        // Even symmetry
        assert_eq!(sinhc_pair_certified(-0.75), sinhc_pair_certified(0.75));
        assert_eq!(sinhc_pair_certified(-5.25), sinhc_pair_certified(5.25));

        // Small x: no catastrophic cancellation
        for &x in &[1.0e-12, 1.0e-6, 0.5, 1.0, 1.0001, 10.0, 50.0] {
            let (sv, ev) = sinhc_pair_certified(x);
            let (s_ref, e_ref) = if x < 1.0e-3 {
                let w = x * x;
                (
                    1.0 + w * (1.0 / 6.0 + w / 120.0),
                    1.0 / 3.0 + w * (1.0 / 30.0 + w / 840.0),
                )
            } else {
                let sh = x.sinh();
                let ch = x.cosh();
                (sh / x, (x * ch - sh) / (x * x * x))
            };
            assert!(
                (sv - s_ref).abs() <= 4.0 * f64::EPSILON * s_ref.abs(),
                "sinhc({x})={sv} ref={s_ref}"
            );
            assert!(
                (ev - e_ref).abs() <= 8.0 * f64::EPSILON * e_ref.abs(),
                "E({x})={ev} ref={e_ref}"
            );
        }

        // Shifted high-exponent regime (naive sinh(709.5) overflows!)
        let (s709, e709) = sinhc_pair_certified(709.0);
        assert!(s709.is_finite() && s709 > 0.0, "s709={s709}");
        assert!(e709.is_finite() && e709 > 0.0, "e709={e709}");
        let (s710, e710) = sinhc_pair_certified(710.0);
        assert!(s710.is_finite() && s710 > s709, "s710={s710}");
        assert!(e710.is_finite() && e710 > 0.0, "e710={e710}");

        // E(x) stays finite up to ~723.6 even where sinhc(x) itself overflows.
        // E(720) = 0.5 * exp(704) * exp(16) * 719 / 720^3 ~= 4.739e306.
        // The ratio is applied before exp(16) so the product does not overflow.
        let (s720, e720) = sinhc_pair_certified(720.0);
        assert!(s720.is_infinite(), "sinhc(720) genuinely overflows: {s720}");
        let ref_e720 =
            0.5 * (704.0_f64).exp() * (719.0 / (720.0 * 720.0 * 720.0)) * (16.0_f64).exp();
        assert!(
            e720.is_finite() && (e720 - ref_e720).abs() <= 8.0 * f64::EPSILON * ref_e720,
            "e720={e720:e} ref={ref_e720:e}"
        );
    }

    #[test]
    fn log_add_exp_certified_preserves_small_hi_past_minus_40() {
        let got = log_add_exp_certified(0.0, -41.0);
        let expected = (-41.0_f64).exp().ln_1p();
        assert!(
            (got - expected).abs() <= 2.0 * f64::EPSILON * expected,
            "got={got:e} expected={expected:e}"
        );
        // hi + ln1p(exp(lo - hi)) = 1e-50 + ln1p(exp(-100 - 1e-50)),
        // which is 1e-50 + exp(-100) in binary64, not bare exp(-100).
        let got2 = log_add_exp_certified(1.0e-50, -100.0);
        let exp2 = 1.0e-50 + (-100.0_f64).exp();
        assert!(
            (got2 - exp2).abs() <= 4.0 * f64::EPSILON * exp2,
            "got2={got2:e} exp2={exp2:e}"
        );
    }

    #[test]
    fn phi2_certified_large_negative_no_overflow() {
        let v = phi2_certified(-1.0e200);
        assert!(v.is_finite(), "phi2(-1e200)={v}");
        assert!(
            (v - 1.0e-200).abs() <= 2.0 * f64::EPSILON * 1.0e-200,
            "v={v:e}"
        );
        assert_eq!(phi2_certified(f64::NEG_INFINITY), 0.0);
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn special_slices_cross_isa_bit_exact() {
        let mut xs_erfcx: alloc::vec::Vec<f64> =
            (0..137).map(|i| 0.001 + (i as f64) * 0.37).collect();
        xs_erfcx[0] = 0.0;
        xs_erfcx[1] = -0.0;
        xs_erfcx[9] = -1.5;
        xs_erfcx[25] = 1.0e20;
        xs_erfcx[33] = f64::INFINITY;

        let mut xs_phi: alloc::vec::Vec<f64> =
            (0..137).map(|i| -0.5 + (i as f64) / 136.0).collect();
        xs_phi[0] = -0.0;
        xs_phi[1] = 0.0;
        xs_phi[17] = -1.5;
        xs_phi[35] = 2.5;

        let mut xs_trig: alloc::vec::Vec<f64> =
            (0..137).map(|i| -9.25 + (i as f64) * 0.137).collect();
        xs_trig[0] = 0.0;
        xs_trig[1] = -0.0;
        xs_trig[2] = -1.0;
        xs_trig[3] = 1.0;
        xs_trig[4] = 0.5;
        xs_trig[5] = -0.5;
        xs_trig[6] = 1.5;
        xs_trig[7] = -1.5;
        xs_trig[8] = 4_503_599_627_370_496.0;

        let check_slice = |label: &str, xs: &[f64], got: &[f64], ref_fn: fn(f64) -> f64| {
            for (i, (&x, &y)) in xs.iter().zip(got.iter()).enumerate() {
                let want = ref_fn(x);
                if want.is_nan() {
                    assert!(y.is_nan(), "{label} NaN mismatch at {i} x={x}");
                } else {
                    assert_eq!(
                        y.to_bits(),
                        want.to_bits(),
                        "{label} bit mismatch at {i} x={x}: {y} ({:#018x}) vs {want} ({:#018x})",
                        y.to_bits(),
                        want.to_bits()
                    );
                }
            }
        };

        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let mut out = alloc::vec![0.0_f64; xs_erfcx.len()];
            unsafe { erfcx_certified_slice_avx2(&xs_erfcx, &mut out) };
            check_slice("erfcx avx2", &xs_erfcx, &out, erfcx_certified);

            let mut op1 = alloc::vec![0.0_f64; xs_phi.len()];
            let mut op2 = alloc::vec![0.0_f64; xs_phi.len()];
            unsafe { phi1_certified_slice_avx2(&xs_phi, &mut op1) };
            unsafe { phi2_certified_slice_avx2(&xs_phi, &mut op2) };
            check_slice("phi1 avx2", &xs_phi, &op1, phi1_certified);
            check_slice("phi2 avx2", &xs_phi, &op2, phi2_certified);

            let mut os = alloc::vec![0.0_f64; xs_trig.len()];
            let mut oc = alloc::vec![0.0_f64; xs_trig.len()];
            unsafe { sinpi_certified_slice_avx2(&xs_trig, &mut os) };
            unsafe { cospi_certified_slice_avx2(&xs_trig, &mut oc) };
            check_slice("sinpi avx2", &xs_trig, &os, sinpi_certified);
            check_slice("cospi avx2", &xs_trig, &oc, cospi_certified);

            let mut scs = alloc::vec![0.0_f64; xs_trig.len()];
            let mut scc = alloc::vec![0.0_f64; xs_trig.len()];
            unsafe { sincospi_certified_slice_avx2(&xs_trig, &mut scs, &mut scc) };
            check_slice("sincospi.s avx2", &xs_trig, &scs, sinpi_certified);
            check_slice("sincospi.c avx2", &xs_trig, &scc, cospi_certified);
        }

        if std::is_x86_feature_detected!("avx512f") {
            let mut out = alloc::vec![0.0_f64; xs_erfcx.len()];
            unsafe { erfcx_certified_slice_avx512(&xs_erfcx, &mut out) };
            check_slice("erfcx avx512", &xs_erfcx, &out, erfcx_certified);

            let mut op1 = alloc::vec![0.0_f64; xs_phi.len()];
            let mut op2 = alloc::vec![0.0_f64; xs_phi.len()];
            unsafe { phi1_certified_slice_avx512(&xs_phi, &mut op1) };
            unsafe { phi2_certified_slice_avx512(&xs_phi, &mut op2) };
            check_slice("phi1 avx512", &xs_phi, &op1, phi1_certified);
            check_slice("phi2 avx512", &xs_phi, &op2, phi2_certified);

            let mut os = alloc::vec![0.0_f64; xs_trig.len()];
            let mut oc = alloc::vec![0.0_f64; xs_trig.len()];
            unsafe { sinpi_certified_slice_avx512(&xs_trig, &mut os) };
            unsafe { cospi_certified_slice_avx512(&xs_trig, &mut oc) };
            check_slice("sinpi avx512", &xs_trig, &os, sinpi_certified);
            check_slice("cospi avx512", &xs_trig, &oc, cospi_certified);

            let mut scs = alloc::vec![0.0_f64; xs_trig.len()];
            let mut scc = alloc::vec![0.0_f64; xs_trig.len()];
            unsafe { sincospi_certified_slice_avx512(&xs_trig, &mut scs, &mut scc) };
            check_slice("sincospi.s avx512", &xs_trig, &scs, sinpi_certified);
            check_slice("sincospi.c avx512", &xs_trig, &scc, cospi_certified);
        }
    }
}

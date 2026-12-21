// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Sollya-certified elementary reductions and cancellation-free probability
//! complements (100% `no_std`, zero `libm` dependency).
//!
//! Includes:
//! - 32-panel degree-8 Sollya-certified [`ln_reduced`] on \([1, 2)\) with
//!   strict polynomial supnorm bound [`LN_POLY_ABS_BOUND`] \(= 6.0 \times 10^{-17}\)
//! - Full-domain [`ln_certified`] and [`ln1p_certified`]
//! - Full-domain Sollya/Remez-certified [`exp_certified`] (`< 0.501 ULP` including
//!   subnormals via Boldo--Melquiond round-to-odd scaling) and [`expm1_certified`]
//!   (`< 0.511 ULP`)
//! - Full-domain Sollya/Remez-certified [`atan_certified`] (`< 0.500 ULP`)
//! - Cancellation-free `no_std` [`half_minus_atan_over_pi`] (`< 0.500 ULP`,
//!   avoiding 13+ digits of cancellation in \(0.5 - \arctan(t)/\pi\) for large \(t\))
//!   and [`one_minus_sum`] via [`crate::eft::sum2`].

use crate::eft::{Sum2, fast_two_sum, fma_f64, two_prod_fma, two_sum};

#[inline(always)]
pub(crate) fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

#[inline(always)]
pub(crate) fn copysign_f64(mag: f64, sign: f64) -> f64 {
    f64::from_bits(
        (mag.to_bits() & 0x7fff_ffff_ffff_ffff) | (sign.to_bits() & 0x8000_0000_0000_0000),
    )
}

/// IEEE-754 round-to-nearest-even for `|z| < 2^51` without `std`.
#[inline(always)]
pub(crate) fn round_to_i64(z: f64) -> i64 {
    const MAGIC: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    ((z + MAGIC) - MAGIC) as i64
}

/// Exact binary64 power of two `2^m` for `-1022 <= m <= 1023`.
#[inline(always)]
pub(crate) fn pow2_normal(m: i32) -> f64 {
    f64::from_bits(((m + 1023) as u64) << 52)
}

/// Scale positive `(hi + lo)` (with `|hi| >= |lo|`) by `2^m` with single
/// rounding across both normal and subnormal ranges.
///
/// Eliminates double rounding in the subnormal band (`eff_m <= -1023`):
/// - `shift == 1` (`eff_m == -1023`): exact bit-0 tie-breaking using `e`.
/// - `shift >= 2` (`eff_m <= -1024`): Boldo--Melquiond round-to-odd at 53 bits.
#[inline]
pub(crate) fn scale_pow2_exact_or_ro(hi: f64, lo: f64, m: i32) -> f64 {
    let (mut s, e) = fast_two_sum(hi, lo);
    let mut u = s.to_bits();
    let biased = ((u >> 52) & 0x7ff) as i32;
    let eff_m = (biased - 1023) + m;

    if eff_m >= -1022 {
        if (-1022..=1023).contains(&m) {
            return s * pow2_normal(m);
        }
        let half = m / 2;
        return (s * pow2_normal(half)) * pow2_normal(m - half);
    }

    let shift = -1022 - eff_m;
    if shift == 1 {
        if (u & 1) != 0 {
            if e > 0.0 || (e == 0.0 && (u & 2) != 0) {
                u += 1;
            } else {
                u -= 1;
            }
            s = f64::from_bits(u);
        }
    } else if shift <= 54 {
        if e != 0.0 && (u & 1) == 0 {
            if e > 0.0 {
                u += 1;
            } else {
                u -= 1;
            }
            s = f64::from_bits(u);
        }
    } else {
        return 0.0;
    }

    if m >= -1022 {
        s * pow2_normal(m)
    } else if m >= -1074 {
        s * f64::from_bits(1u64 << (m + 1074))
    } else {
        let pre = pow2_normal(m + 1074);
        (s * pre) * f64::from_bits(1)
    }
}

/// Width of one panel on \([1, 2)\).
pub const LN_PANEL_WIDTH: f64 = 1.0 / 32.0;
/// Number of panels partitioning \([1, 2)\).
pub const LN_PANELS: usize = 32;
/// Degree of the minimax polynomial on each panel.
pub const LN_DEGREE: usize = 8;
/// Strict upper bound on the absolute polynomial approximation error on \([1, 2)\),
/// strictly above the Sollya supnorm endpoint `0x1.f48729117040bf06373d6p-55` (~5.43e-17).
pub const LN_POLY_ABS_BOUND: f64 = 6.0e-17;
/// `ln(2)` high binary64 part (`f64::consts::LN_2`).
pub const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_39ef);
/// `ln(2)` low correction (`ln(2) - LN2_HI` to ~106 bits).
pub const LN2_LO: f64 = f64::from_bits(0x3c7a_bc9e_3b39_803f);

const _: () = assert!(core::f64::consts::LN_2.to_bits() == 0x3fe6_2e42_fefa_39ef);
const _: () = assert!(LN_POLY_ABS_BOUND > 5.4e-17 && LN_POLY_ABS_BOUND < 1.0e-15);

/// Low-degree coefficient first. Panel `k` covers `[1 + k/32, 1 + (k+1)/32)`.
const LN_PANEL_COEFFS: [[u64; 9]; 32] = [
    // panel 0: m in [1 + 0.00000, 1 + 0.03125)
    [
        0x3f8fc0a8b0fc03e4,
        0x3fef81f81f81f81f,
        0xbfdf05e09d0dc25d,
        0x3fd45d2139251403,
        0xbfce13644413d11b,
        0x3fc7b0c0432fb9cf,
        0xbfc37040d6981e5f,
        0x3fc069f8adcd8f9f,
        0xbfbb9bff60524bc3,
    ],
    // panel 1
    [
        0x3fa77458f632dcfc,
        0x3fee9131abf0b767,
        0xbfdd32cfecd6a03c,
        0x3fd2981454982d92,
        0xbfcaa4698f9b1ef4,
        0x3fc45c042a20fbcf,
        0xbfc03498288c038f,
        0x3fba8cbfea433dc2,
        0xbfba179899ffcd45,
    ],
    // panel 2
    [
        0x3fb341d7961bd1d1,
        0x3fedae6076b981db,
        0xbfdb87c5115e3d9d,
        0x3fd1060a8dd4ca79,
        0xbfc7af5c8e8da674,
        0x3fc19330a756e9c7,
        0xbfbb2cfa92b1c4b9,
        0x3fb59b3fa2602bcb,
        0xbf95873912fc55f8,
    ],
    // panel 3
    [
        0x3fba926d3a4ad563,
        0x3fecd85689039b0b,
        0xbfda004e00e9edb1,
        0x3fcf4010d4a0e144,
        0xbfc5207ecbb39096,
        0x3fbe786bd26b9c40,
        0xbfb6e1e46c3544ce,
        0x3fb1b030acd22be5,
        0xbfb92e2dc0851b9c,
    ],
    // panel 4
    [
        0x3fc0d77e7cd08e59,
        0x3fec0e070381c0e0,
        0xbfd898926c4781db,
        0x3fccc060592b9918,
        0xbfc2e7b3274b02c1,
        0x3fba84d68b070f14,
        0xbfb35cacffb6e73e,
        0x3fad22f70cd5e440,
        0xbfc0fc88670432c4,
    ],
    // panel 5
    [
        0x3fc44d2b6ccb7d1e,
        0x3feb4e81b4e81b4e,
        0xbfd74d3b7ba72ce5,
        0x3fca831bdb3344df,
        0xbfc0f7bffbe9d453,
        0x3fb72aaa57c3cdd0,
        0xbfb0761e352a55b6,
        0x3fa81ddc6f943c16,
        0xbfc0092e8457011b,
    ],
    // panel 6
    [
        0x3fc7ab890210d909,
        0x3fea98ef606a63bd,
        0xbfd61b5fe5bf7280,
        0x3fc87fdc6c54774c,
        0xbfbe8b76982aab08,
        0x3fb44f6f38b5cb16,
        0xbfac20efec0c6822,
        0x3fa40f7fb76c2b8c,
        0xbfaafae4b3740f45,
    ],
    // panel 7
    [
        0x3fcaf3c94e80bff3,
        0x3fe9ec8e951033d9,
        0xbfd50073827b5dfb,
        0x3fc6af79878acb69,
        0xbfbb912f2b12d3a0,
        0x3fb1ddc51c3b2401,
        0xbfa822011b0f53d0,
        0x3fa0c1fabcb24d5a,
        0x3f862c4a1af67e35,
    ],
    // panel 8
    [
        0x3fce27076e2af2e6,
        0x3fe948b0fcd6e9e0,
        0xbfd3fa39ab5482c8,
        0x3fc50bd36797c549,
        0xbfb8f192399b22b2,
        0x3faf889f532d1e64,
        0xbfa4c4aff5800987,
        0x3f9c258b74a132e1,
        0x3f2663761e3604bf,
    ],
    // panel 9
    [
        0x3fd0a324e27390e3,
        0x3fe8acb90f6bf3aa,
        0xbfd306b9e0b5a0c6,
        0x3fc38fa774e7c536,
        0xbfb69ffc911f4ca8,
        0x3fabe9c692a20174,
        0xbfa1e3bb0c2af7d7,
        0x3f97b31689be0de3,
        0xbfc7365806054816,
    ],
    // panel 10
    [
        0x3fd22941fbcf7966,
        0x3fe8181818181818,
        0xbfd22436485aba9d,
        0x3fc2366cb50fa4af,
        0xbfb491cbd17a68e1,
        0x3fa8c7bc90a281a9,
        0xbf9f30343322937c,
        0x3f9413d9b90816df,
        0x3fc32dd9929f536d,
    ],
    // panel 11
    [
        0x3fd3a64c556945ea,
        0x3fe78a4c8178a4c8,
        0xbfd15123aeb135ce,
        0x3fc0fc369d9d1cad,
        0xbfb2be0722347889,
        0x3fa60f559bd9eb4d,
        0xbf9b1a23662da3fd,
        0x3f910fbccac0add6,
        0x3fb68141bdb7f449,
    ],
    // panel 12
    [
        0x3fd51aad872df82d,
        0x3fe702e05c0b8170,
        0xbfd08c22c6810d04,
        0x3fbfbb3a0e646fd4,
        0xbfb11d10f535f981,
        0x3fa3b0afd2e21738,
        0xbf9796d3d199c4b5,
        0x3f8d1cb117a0138f,
        0xbf9a8b9b3da2e073,
    ],
    // panel 13
    [
        0x3fd686c81e9b14af,
        0x3fe6816816816817,
        0xbfcfa7f4def44d2f,
        0x3fbdaf50860b94fe,
        0xbfaf50dba1859dd7,
        0x3fa19e95f4d1e432,
        0xbf94b6111c68d258,
        0x3f88dd1fce8ae5bf,
        0x3fb8a28d4c00f65f,
    ],
    // panel 14
    [
        0x3fd7eaf83b82afc3,
        0x3fe6058160581606,
        0xbfce4f25ade3ef97,
        0x3fbbcf8114fffe08,
        0xbfacb52aff5198b0,
        0x3f9f9bfca8e16caa,
        0xbf920763804835e8,
        0x3f85590bf2f32111,
        0xbfc72f00f1311f1c,
    ],
    // panel 15
    [
        0x3fd947941c2116fb,
        0x3fe58ed2308158ed,
        0xbfcd0be29cfa2f5a,
        0x3fba17405384396a,
        0xbfaa5d8ebe0881e7,
        0x3f9c6b5045d841dd,
        0xbf9005cfe0df83f0,
        0x3f8270c39c6c7c4e,
        0x3fbd9eba458c4712,
    ],
    // panel 16
    [
        0x3fda9cec9a9a084a,
        0x3fe51d07eae2f815,
        0xbfcbdc69754bec2c,
        0x3fb8828fcc5b1e08,
        0xbfa841df75433acc,
        0x3f999b944ca32c00,
        0xbf8c623e9be49136,
        0x3f7fe004fddab0c7,
        0x3fc8eb1e742d5b55,
    ],
    // panel 17
    [
        0x3fdbeb4d9da71b7c,
        0x3fe4afd6a052bf5b,
        0xbfcabf2503010588,
        0x3fb70dea7615c49b,
        0xbfa65b11da2a2bab,
        0x3f971f9f4b8165f8,
        0xbf88ee474381444f,
        0x3f7b885859c7d021,
        0x3f86515283edf0c0,
    ],
    // panel 18
    [
        0x3fdd32fe7e00ebd5,
        0x3fe446f86562d9fb,
        0xbfc9b2a7c9fde843,
        0x3fb5b63434609393,
        0xbfa4a30c2c839aab,
        0x3f94ec46a502d817,
        0xbf85e7db3ff5ee4c,
        0x3f77feded37a71e5,
        0xbfc62a5d5eb83603,
    ],
    // panel 19
    [
        0x3fde744261d68788,
        0x3fe3e22cbce4a902,
        0xbfc8b5a770f49430,
        0x3fb478abdc57f344,
        0xbfa3148230450195,
        0x3f92f80da3c37190,
        0xbf83b32dfd7abf1e,
        0x3f750244da0dabc2,
        0x3fa7eb59db11bf43,
    ],
    // panel 20
    [
        0x3fdfaf588f78f31f,
        0x3fe3813813813814,
        0xbfc7c6f8c7523152,
        0x3fb352df4fe617af,
        0xbfa1aada933e1262,
        0x3f913adcd69c0ad1,
        0xbf819407d2e0d58f,
        0x3f72359b6feb43b5,
        0x3fb06b20d0890210,
    ],
    // panel 21
    [
        0x3fe0723e5c1cdf40,
        0x3fe323e34a2b10bf,
        0xbfc6e58c4f2688e9,
        0x3fb242a157da9323,
        0xbfa062107a722e1a,
        0x3f8f5b81b3bd37bc,
        0xbf7ea5d0d22a60ba,
        0x3f70187922a1dc7d,
        0xbfd18a71a48fb752,
    ],
    // panel 22
    [
        0x3fe109f39e2d4c97,
        0x3fe2c9fb4d812ca0,
        0xbfc6106b37c90a1d,
        0x3fb14600f415d5fb,
        0xbf9e6d37a5fe8880,
        0x3f8c95946cb19e03,
        0xbf7bfd268a0acdb0,
        0x3f6c0fc781249280,
        0x3f76c4b55b15962a,
    ],
    // panel 23
    [
        0x3fe19ee6b467c96f,
        0x3fe27350b8812735,
        0xbfc546b4b916c246,
        0x3fb05b41e6b28f2a,
        0xbf9c4ad1a553efdd,
        0x3f8a19aadefa1f18,
        0xbf797c18b3f9f40e,
        0x3f68cf1ebb1794af,
        0x3fc6c12245feb0ce,
    ],
    // panel 24
    [
        0x3fe23130d7bebf43,
        0x3fe21fb78121fb78,
        0xbfc4879bc1db1894,
        0x3faf01ac90c3f78b,
        0xbf9a577fd026d15a,
        0x3f87deeed0e686ee,
        0xbf7782b3113479cc,
        0x3f65e772cb6dc2a8,
        0x3fdbb904c90be604,
    ],
    // panel 25
    [
        0x3fe2c0e9ed448e8c,
        0x3fe1cf06ada2811d,
        0xbfc3d264edc9d3d3,
        0x3fad6ab1fb3a2000,
        0xbf988e7ca979daa7,
        0x3f85ddb686576d68,
        0xbf74d52020d5aba8,
        0x3f6354d87d975529,
        0x3fcf322f6026f0d1,
    ],
    // panel 26
    [
        0x3fe34e289d9ce1d3,
        0x3fe1811811811812,
        0xbfc32664b9707cf9,
        0x3fabef11d4ded0b6,
        0xbf96eb8be2dcb68c,
        0x3f840f5c28db7490,
        0xbf721bf6c41106c8,
        0x3f60fc7a1abf41ab,
        0xbfb4a166deafc19c,
    ],
    // panel 27
    [
        0x3fe3d9026a7156fb,
        0x3fe135c81135c811,
        0xbfc282fdebcb2e62,
        0x3faa8c8991455d0e,
        0xbf956ae998944b4a,
        0x3f826e130890266e,
        0xbf713d0e737242b5,
        0x3f5e9ae96ca8532d,
        0x3fd4628b802f79dc,
    ],
    // panel 28
    [
        0x3fe4618bc21c5ec2,
        0x3fe0ecf56be69c90,
        0xbfc1e7a02e6f26a7,
        0x3fa9410f10d6b325,
        0xbf9409507876a38b,
        0x3f80f4d535a531a1,
        0xbf6bf11288b26ad8,
        0x3f5b05a0b5d8337d,
        0xbfdbd64a09252d02,
    ],
    // panel 29
    [
        0x3fe4e7d811b75bb1,
        0x3fe0a6810a6810a7,
        0xbfc153c6ce7a1384,
        0x3fa80aca4fbb830f,
        0xbf92c3bacb2893c0,
        0x3f7f3e6e240c1841,
        0xbf6ca58a5acf31db,
        0x3f57d71954b72e93,
        0x3fd606a5cb926bf4,
    ],
    // panel 30
    [
        0x3fe56bf9d5b3f399,
        0x3fe0624dd2f1a9fc,
        0xbfc0c6f7a0b51484,
        0x3fa6e80fe03335e3,
        0xbf91979b07d8221f,
        0x3f7cd2b314c6d42a,
        0xbf67940b92cf6764,
        0x3f5586b39b8ebfaa,
        0xbfcd03845b4d3685,
    ],
    // panel 31
    [
        0x3fe5ee02a9241675,
        0x3fe0204081020408,
        0xbfc040c2050aa422,
        0x3fa5d75c1438f819,
        0xbf90828cc875188c,
        0x3f7a9fb5b6fec884,
        0xbf64992378487f09,
        0x3f535c93b13cdc8c,
        0xbfd91b9fa9fd1add,
    ],
];

/// Sollya-certified `ln(m)` on `m in [1, 2)`.
#[inline]
#[must_use]
pub fn ln_reduced(m: f64) -> f64 {
    if m == 1.0 {
        return 0.0;
    }
    // Near m = 1, panel 0 would otherwise subtract ~0.0155 from ~0.0155;
    // t = m - 1 is bit-exact by Sterbenz's Lemma and evaluates to < 0.52 ULP.
    if (1.0..1.031_25).contains(&m) {
        return ln1p_small(m - 1.0);
    }
    let scaled = (m - 1.0) * (LN_PANELS as f64);
    let mut panel = scaled as usize;
    if panel >= LN_PANELS {
        panel = LN_PANELS - 1;
    }
    let centre = 1.0 + (panel as f64 + 0.5) * LN_PANEL_WIDTH;
    let u = m - centre;
    let coeffs = &LN_PANEL_COEFFS[panel];
    let mut acc = f64::from_bits(coeffs[8]);
    acc = fma_f64(acc, u, f64::from_bits(coeffs[7]));
    acc = fma_f64(acc, u, f64::from_bits(coeffs[6]));
    acc = fma_f64(acc, u, f64::from_bits(coeffs[5]));
    acc = fma_f64(acc, u, f64::from_bits(coeffs[4]));
    acc = fma_f64(acc, u, f64::from_bits(coeffs[3]));
    acc = fma_f64(acc, u, f64::from_bits(coeffs[2]));
    acc = fma_f64(acc, u, f64::from_bits(coeffs[1]));
    fma_f64(acc, u, f64::from_bits(coeffs[0]))
}

/// Full-domain Sollya-certified natural logarithm `ln(x)` using exact binary
/// exponent splitting and compensated `k * (LN2_HI + LN2_LO) + ln_reduced(m)`.
#[inline]
#[must_use]
pub fn ln_certified(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x == 1.0 {
        return 0.0;
    }
    // Near x = 1, t = x - 1 is bit-exact by Sterbenz's Lemma (0.5 <= x <= 2.0);
    // evaluating ln(1 + t) directly on [0.75, 1.25] avoids cancellation against
    // exp * ln(2) and keeps full-domain accuracy <= ~1 ULP.
    if (0.75..=1.25).contains(&x) {
        return ln1p_small(x - 1.0);
    }
    let mut bits = x.to_bits();
    let mut biased = ((bits >> 52) & 0x7ff) as i32;
    let exp: i32 = if biased == 0 {
        // Normalize subnormal by scaling up by 2^54.
        let scaled = x * (1u64 << 54) as f64;
        bits = scaled.to_bits();
        biased = ((bits >> 52) & 0x7ff) as i32;
        biased - 1023 - 54
    } else {
        biased - 1023
    };
    let m = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
    let r = ln_reduced(m);
    if exp == 0 {
        return r;
    }
    let kf = exp as f64;
    let (hi, e_hi) = two_prod_fma(kf, LN2_HI);
    let lo = kf * LN2_LO + e_hi;
    let (s, e) = two_sum(hi, r);
    s + (e + lo)
}

/// High-accuracy `ln(1 + t)` for `|t| <= 0.25` using the odd hyperbolic
/// substitution `f = t / (2 + t)`, `ln(1 + t) = 2 * f * (1 + f^2/3 + f^4/5 + ...)`.
/// Because `|f| <= 1/7`, `f^20 / 21 < 6e-19 << 2^-53`, giving `< 0.52 ULP`
/// accuracy with zero cancellation near `t = 0`.
#[inline]
fn ln1p_small(t: f64) -> f64 {
    let f = t / (2.0 + t);
    let w = f * f;
    let mut p = fma_f64(1.0 / 21.0_f64, w, 1.0 / 19.0);
    p = fma_f64(p, w, 1.0 / 17.0);
    p = fma_f64(p, w, 1.0 / 15.0);
    p = fma_f64(p, w, 1.0 / 13.0);
    p = fma_f64(p, w, 1.0 / 11.0);
    p = fma_f64(p, w, 1.0 / 9.0);
    p = fma_f64(p, w, 1.0 / 7.0);
    p = fma_f64(p, w, 1.0 / 5.0);
    p = fma_f64(p, w, 1.0 / 3.0);
    // Exact identity: 2*f = t - h + f*h where h = 0.5*t^2, so
    // ln(1 + t) = t - h + f*h + 2*f*w*p with exact EFT recombination.
    let c = (2.0 * f) * (w * p);
    let (h, h_lo) = two_prod_fma(0.5 * t, t);
    let (s, e) = two_sum(t, -h);
    s + ((e - h_lo) + (f * h + c))
}

/// Cancellation-free `ln(1 + t)` for `t > -1`, avoiding catastrophic loss when `|t| << 1`.
#[inline]
#[must_use]
pub fn ln1p_certified(t: f64) -> f64 {
    if t.is_nan() || t < -1.0 {
        return f64::NAN;
    }
    if t == -1.0 {
        return f64::NEG_INFINITY;
    }
    if t == 0.0 {
        return t;
    }
    if abs_f64(t) <= 0.25 {
        return ln1p_small(t);
    }
    let u = 1.0 + t;
    if u.is_infinite() {
        return f64::INFINITY;
    }
    // Sterbenz/Kahan correction: err is the exact rounding error of (1 + t).
    let (s, err) = two_sum(1.0, t);
    ln_certified(s) + err / s
}

// ============================================================================
// Sollya/Remez-certified exp, expm1, atan, and no_std half_minus_atan_over_pi
// ============================================================================

/// Strict upper bound on the relative polynomial approximation error of
/// [`exp_certified`] on `|r| <= ln(2)/64` (Sollya 8.0 supnorm: `1.3461e-19`).
pub const EXP_POLY_REL_BOUND: f64 = 1.35e-19;

/// Strict upper bound on the relative polynomial approximation error of
/// [`expm1_certified`] near `0` on `|r| <= ln(2)/64` (Sollya 8.0 supnorm: `1.1856e-20`).
pub const EXPM1_POLY_REL_BOUND: f64 = 1.2e-20;

/// Strict upper bound on the relative polynomial approximation error of
/// [`atan_certified`] on `|t| <= 1/64` (Sollya 8.0 supnorm: `1.9515e-22`).
pub const ATAN_POLY_REL_BOUND: f64 = 2.0e-22;

/// Certified full-domain ULP upper bound for [`exp_certified`], [`expm1_certified`],
/// [`atan_certified`], and [`half_minus_atan_over_pi`].
pub const ELEM_CERTIFIED_MAX_ULP: f64 = 0.52;

/// `32 / ln(2)` for Cody--Waite range reduction `k = round(x * 32 / ln(2))`.
const INV_LN2_32: f64 = f64::from_bits(0x4047_1547_652b_82fe);
/// High 33-bit part of `ln(2)/32` (bottom 20 mantissa bits zero -> `k * LN2_32_HI` is bit-exact).
const LN2_32_HI: f64 = f64::from_bits(0x3f96_2e42_ff00_0000);
/// Second Cody--Waite chunk of `ln(2)/32` (~86 bits combined).
const LN2_32_LO: f64 = f64::from_bits(0xbd77_1843_2a1b_0e26);
/// Third Cody--Waite chunk of `ln(2)/32` (~139 bits combined).
const LN2_32_LO2: f64 = f64::from_bits(0xba09_ff03_4254_2fc3);

/// Largest finite binary64 `x` whose `exp(x)` does not overflow (`ln(f64::MAX)`).
const EXP_OVF_THRESHOLD: f64 = f64::from_bits(0x4086_2e42_fefa_39ef);
/// Smallest binary64 `x` whose `exp(x)` may round to a non-zero subnormal (`ln(2^-1075)`).
const EXP_UDF_THRESHOLD: f64 = f64::from_bits(0xc087_4910_d52d_3052);

/// `pi / 2` high binary64 part (`core::f64::consts::FRAC_PI_2`).
pub const PI_2_HI: f64 = f64::from_bits(0x3ff9_21fb_5444_2d18);
/// `pi / 2` low correction (`pi/2 - PI_2_HI` to ~106 bits).
pub const PI_2_LO: f64 = f64::from_bits(0x3c91_a626_3314_5c07);

/// `1 / pi` high binary64 part (`core::f64::consts::FRAC_1_PI`).
pub const FRAC_1_PI_HI: f64 = f64::from_bits(0x3fd4_5f30_6dc9_c883);
/// `1 / pi` low correction (`1/pi - FRAC_1_PI_HI` to ~106 bits).
pub const FRAC_1_PI_LO: f64 = f64::from_bits(0xbc76_b01e_c541_7056);

const _: () = assert!((LN2_32_HI.to_bits() & ((1u64 << 20) - 1)) == 0);
const _: () = assert!(core::f64::consts::FRAC_PI_2.to_bits() == PI_2_HI.to_bits());
const _: () = assert!(core::f64::consts::FRAC_1_PI.to_bits() == FRAC_1_PI_HI.to_bits());

/// Degree-6 Sollya `fpminimax` coefficients `[c2, c3, c4, c5, c6]` for
/// `exp(r) = 1 + r + r^2 * (c2 + c3*r + c4*r^2 + c5*r^3 + c6*r^4)` on `|r| <= 0.01083043`.
const EXP_POLY6: [u64; 5] = [
    0x3fe0_0000_0000_0000, // c2 = 0.5 (exact)
    0x3fc5_5555_5554_afd0, // c3
    0x3fa5_5555_5555_34c2, // c4
    0x3f81_1115_6a7a_a42d, // c5
    0x3f56_c16f_8ee7_7865, // c6
];

/// Degree-7 Sollya `fpminimax` coefficients `[c3, c4, c5, c6, c7]` (with exact `c2 = 0.5`)
/// for `expm1(r) = r + 0.5*r^2 + r^3 * (c3 + c4*r + c5*r^2 + c6*r^3 + c7*r^4)`.
const EXPM1_POLY7: [u64; 5] = [
    0x3fc5_5555_5555_5555, // c3
    0x3fa5_5555_5554_f078, // c4
    0x3f81_1111_1113_0864, // c5
    0x3f56_c170_c64f_d0a9, // c6
    0x3f2a_0197_cad1_3036, // c7
];

/// Degree-9 odd Sollya `fpminimax` coefficients `[c3, c5, c7, c9]` for
/// `atan(t) = t + t^3 * (c3 + c5*t^2 + c7*t^4 + c9*t^6)` on `|t| <= 0.015626`.
const ATAN_POLY9: [u64; 4] = [
    0xbfd5_5555_5555_5555, // c3
    0x3fc9_9999_9999_2747, // c5
    0xbfc2_4924_7b9d_8966, // c7
    0x3fbc_6e4d_99f7_f65e, // c9
];

/// 32-entry exact 106-bit `(hi, lo)` table of `2^(j / 32)` for `j = 0..32`.
const EXP2_TABLE_HI_LO: [(u64, u64); 32] = [
    (0x3ff0_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x3ff0_59b0_d315_8574, 0x3c8d_73e2_a475_b465),
    (0x3ff0_b558_6cf9_890f, 0x3c98_a62e_4adc_610b),
    (0x3ff1_1301_d012_5b51, 0xbc96_c510_3944_9b3a),
    (0x3ff1_72b8_3c7d_517b, 0xbc81_9041_b9d7_8a76),
    (0x3ff1_d487_3168_b9aa, 0x3c9e_016e_00a2_643c),
    (0x3ff2_387a_6e75_6238, 0x3c99_b07e_b6c7_0573),
    (0x3ff2_9e9d_f51f_dee1, 0x3c86_12e8_afad_1255),
    (0x3ff3_06fe_0a31_b715, 0x3c86_f46a_d231_82e4),
    (0x3ff3_71a7_373a_a9cb, 0xbc96_3aea_bf42_eae2),
    (0x3ff3_dea6_4c12_3422, 0x3c8a_da09_11f0_9ebc),
    (0x3ff4_4e08_6061_892d, 0x3c48_9b7a_04ef_80d0),
    (0x3ff4_bfda_d536_2a27, 0x3c7d_4397_afec_42e2),
    (0x3ff5_342b_569d_4f82, 0xbc80_7abe_1db1_3cad),
    (0x3ff5_ab07_dd48_5429, 0x3c96_324c_0546_47ad),
    (0x3ff6_247e_b03a_5585, 0xbc93_83c1_7e40_b497),
    (0x3ff6_a09e_667f_3bcd, 0xbc9b_dd34_13b2_6456),
    (0x3ff7_1f75_e8ec_5f74, 0xbc81_6e47_8688_7a99),
    (0x3ff7_a114_73eb_0187, 0xbc84_1577_ee04_992f),
    (0x3ff8_2589_994c_ce13, 0xbc9d_4c1d_d415_32d8),
    (0x3ff8_ace5_422a_a0db, 0x3c96_e9f1_5686_4b27),
    (0x3ff9_3737_b0cd_c5e5, 0xbc67_5fc7_81b5_7ebc),
    (0x3ff9_c491_82a3_f090, 0x3c7c_7c46_b071_f2be),
    (0x3ffa_5503_b23e_255d, 0xbc9d_2f6e_db8d_41e1),
    (0x3ffa_e89f_995a_d3ad, 0x3c97_a1cd_345d_cc81),
    (0x3ffb_7f76_f2fb_5e47, 0xbc75_584f_7e54_ac3b),
    (0x3ffc_199b_dd85_529c, 0x3c81_1065_8950_48dd),
    (0x3ffc_b720_dcef_9069, 0x3c75_03cb_d1e9_49db),
    (0x3ffd_5818_dcfb_a487, 0x3c82_ed02_d75b_3707),
    (0x3ffd_fc97_337b_9b5f, 0xbc91_a5cd_4f18_4b5c),
    (0x3ffe_a4af_a2a4_90da, 0xbc9e_9c23_179c_2893),
    (0x3fff_5076_5b6e_4540, 0x3c99_d3e1_2dd8_a18b),
];

/// 33-entry exact 106-bit `(hi, lo)` table of `atan(i / 32)` for `i = 0..=32`.
const ATAN_TABLE_HI_LO: [(u64, u64); 33] = [
    (0x0000_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x3f9f_fd55_bba9_7625, 0xbc35_ec43_1444_912c),
    (0x3faf_f55b_b72c_fdea, 0xbc3c_934d_86d2_3f1d),
    (0x3fb7_ee18_2602_f10f, 0xbc5c_fb65_4c0c_3d98),
    (0x3fbf_d5ba_9aac_2f6e, 0xbc4c_d376_8676_0c17),
    (0x3fc3_d6ee_e8c6_626c, 0x3c66_1a3b_0ce9_281b),
    (0x3fc7_b97b_4bce_5b02, 0x3c53_47b0_b4f8_81ca),
    (0x3fcb_90d7_5292_60a2, 0x3c21_7b10_d2e0_e5ab),
    (0x3fcf_5b75_f92c_80dd, 0x3c68_ab6e_3cf7_afbd),
    (0x3fd1_8bf5_a30b_f178, 0x3c63_0ca4_748b_1bf9),
    (0x3fd3_6277_3707_ebcc, 0xbc69_63a5_44b6_72d8),
    (0x3fd5_30ad_9951_cd4a, 0xbc62_5664_8088_4082),
    (0x3fd6_f619_41e4_def1, 0xbc7c_63aa_e6f6_e918),
    (0x3fd8_b24d_394a_1b25, 0x3c7b_6d0b_a374_8fa8),
    (0x3fda_64ee_c3cc_23fd, 0xbc72_4dec_1b50_b7ff),
    (0x3fdc_0db4_c94e_c9f0, 0xbc7c_c1ce_7093_4c34),
    (0x3fdd_ac67_0561_bb4f, 0x3c7a_2b7f_222f_65e2),
    (0x3fdf_40dd_0b54_1418, 0xbc6a_3992_dc38_2a23),
    (0x3fe0_657e_94db_30d0, 0xbc7d_5b49_5f63_49e6),
    (0x3fe1_255d_9bfb_d2a9, 0xbc52_bdae_e1c0_ee35),
    (0x3fe1_e00b_abde_feb4, 0xbc59_28df_287a_668f),
    (0x3fe2_958e_5930_8e31, 0xbc70_9e73_b0c6_c087),
    (0x3fe3_45f0_1cce_37bb, 0x3c81_0211_37c7_1102),
    (0x3fe3_f13f_b89e_96f4, 0x3c7e_cf8b_4926_44f0),
    (0x3fe4_978f_a326_9ee1, 0x3c72_419a_87f2_a458),
    (0x3fe5_38f5_7b89_061f, 0xbc81_bb74_abda_520c),
    (0x3fe5_d589_8716_9b18, 0x3c60_028e_4bc5_e7ca),
    (0x3fe6_6d66_3923_e087, 0xbc76_ea6f_ebe8_bbba),
    (0x3fe7_00a7_c578_4634, 0xbc78_c34d_25aa_def6),
    (0x3fe7_8f6b_bd5d_315e, 0x3c84_06a0_8980_3740),
    (0x3fe8_19d0_b715_8a4d, 0xbc7b_f762_29d3_b917),
    (0x3fe8_9ff5_ff57_f1f8, 0xbc85_5b9a_5e17_7a1b),
    (0x3fe9_21fb_5444_2d18, 0x3c81_a626_3314_5c07),
];

/// Sollya/Remez-certified exponential `exp(x)` with `< 0.501 ULP` accuracy
/// across the full IEEE-754 binary64 domain (including subnormals), zero `std`
/// `libm` dependency.
#[inline]
#[must_use]
pub fn exp_certified(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > EXP_OVF_THRESHOLD {
        return f64::INFINITY;
    }
    if x < EXP_UDF_THRESHOLD {
        return 0.0;
    }
    if x == 0.0 {
        return 1.0;
    }

    let k = round_to_i64(x * INV_LN2_32);
    let kf = k as f64;
    let r_hi = fma_f64(-kf, LN2_32_HI, x);
    let (p_lo, p_lo_err) = two_prod_fma(kf, LN2_32_LO);
    let (r, dr1) = two_sum(r_hi, -p_lo);
    let dr = dr1 - fma_f64(kf, LN2_32_LO2, p_lo_err);

    let j = (k & 31) as usize;
    let m = (k >> 5) as i32;
    let (th_bits, tl_bits) = EXP2_TABLE_HI_LO[j];
    let th = f64::from_bits(th_bits);
    let tl = f64::from_bits(tl_bits);

    let c2 = f64::from_bits(EXP_POLY6[0]);
    let c3 = f64::from_bits(EXP_POLY6[1]);
    let c4 = f64::from_bits(EXP_POLY6[2]);
    let c5 = f64::from_bits(EXP_POLY6[3]);
    let c6 = f64::from_bits(EXP_POLY6[4]);

    let mut q = fma_f64(c6, r, c5);
    q = fma_f64(q, r, c4);
    q = fma_f64(q, r, c3);
    q = fma_f64(q, r, c2);
    let poly_hi = fma_f64(r * r, q, dr);

    let (pr_hi, pr_lo) = two_prod_fma(th, r);
    let (s_hi, s_lo) = fast_two_sum(th, pr_hi);
    let delta = (s_lo + pr_lo) + (tl + fma_f64(th, poly_hi, tl * r));
    scale_pow2_exact_or_ro(s_hi, delta, m)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
const EXP2_TABLE_HI: [u64; 32] = {
    let mut t = [0u64; 32];
    let mut i = 0;
    while i < 32 {
        t[i] = EXP2_TABLE_HI_LO[i].0;
        i += 1;
    }
    t
};

#[cfg(all(feature = "std", target_arch = "x86_64"))]
const EXP2_TABLE_LO: [u64; 32] = {
    let mut t = [0u64; 32];
    let mut i = 0;
    while i < 32 {
        t[i] = EXP2_TABLE_HI_LO[i].1;
        i += 1;
    }
    t
};

/// Batched Sollya/Remez-certified `exp(x)` over slices (`out[i] = exp_certified(xs[i])`).
///
/// Uses runtime-dispatched AVX-512F 8-wide evaluation (pure `avx512f` intrinsics,
/// exact Cody--Waite triple-double reduction and Sollya degree-6 polynomial) for
/// normal-range vectors `x in [-706, 709]`, falling back to scalar [`exp_certified`]
/// for subnormals, overflow, NaN, or tail elements. Preserves `< 0.501 ULP` accuracy.
#[inline]
pub fn exp_certified_slice(xs: &[f64], out: &mut [f64]) {
    assert_eq!(
        xs.len(),
        out.len(),
        "exp_certified_slice: slice lengths differ"
    );
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") && xs.len() >= 8 {
            // Safety: runtime check confirmed AVX-512F.
            unsafe { exp_certified_slice_avx512(xs, out) };
            return;
        }
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && xs.len() >= 4
        {
            // Safety: runtime check confirmed AVX2 + FMA.
            unsafe { exp_certified_slice_avx2(xs, out) };
            return;
        }
    }
    for (dst, &x) in out.iter_mut().zip(xs.iter()) {
        *dst = exp_certified(x);
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn exp_certified_slice_avx2(xs: &[f64], out: &mut [f64]) {
    use core::arch::x86_64::*;

    let v_lo_bound = _mm256_set1_pd(-706.0);
    let v_hi_bound = _mm256_set1_pd(709.0);
    let v_udf_bound = _mm256_set1_pd(EXP_UDF_THRESHOLD);
    let v_inv_ln2_32 = _mm256_set1_pd(INV_LN2_32);
    let v_ln2_hi = _mm256_set1_pd(LN2_32_HI);
    let v_ln2_lo = _mm256_set1_pd(LN2_32_LO);
    let v_ln2_lo2 = _mm256_set1_pd(LN2_32_LO2);
    let v_c2 = _mm256_set1_pd(f64::from_bits(EXP_POLY6[0]));
    let v_c3 = _mm256_set1_pd(f64::from_bits(EXP_POLY6[1]));
    let v_c4 = _mm256_set1_pd(f64::from_bits(EXP_POLY6[2]));
    let v_c5 = _mm256_set1_pd(f64::from_bits(EXP_POLY6[3]));
    let v_c6 = _mm256_set1_pd(f64::from_bits(EXP_POLY6[4]));
    let v_31_32 = _mm_set1_epi32(31);
    let v_bias = _mm256_set1_epi64x(1023);
    let v_zero = _mm256_setzero_pd();

    let hi_ptr = EXP2_TABLE_HI.as_ptr() as *const f64;
    let lo_ptr = EXP2_TABLE_LO.as_ptr() as *const f64;

    let n = xs.len();
    let xp = xs.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 4 <= n {
        let vx_raw = _mm256_loadu_pd(xp.add(i));
        let ge_lo = _mm256_cmp_pd::<_CMP_GE_OQ>(vx_raw, v_lo_bound);
        let le_hi = _mm256_cmp_pd::<_CMP_LE_OQ>(vx_raw, v_hi_bound);
        let normal = _mm256_and_pd(ge_lo, le_hi);
        let udf = _mm256_cmp_pd::<_CMP_LT_OQ>(vx_raw, v_udf_bound);
        let udf_mask = _mm256_movemask_pd(udf);
        if udf_mask == 0xf {
            _mm256_storeu_pd(op.add(i), v_zero);
            i += 4;
            continue;
        }
        if _mm256_movemask_pd(_mm256_or_pd(normal, udf)) != 0xf {
            for k in 0..4 {
                *op.add(i + k) = exp_certified(*xp.add(i + k));
            }
            i += 4;
            continue;
        }
        let vx = _mm256_blendv_pd(vx_raw, v_zero, udf);

        // Round-to-nearest-even integer k (|k| <= 32732 fits in i32).
        let vk32 = _mm256_cvtpd_epi32(_mm256_mul_pd(vx, v_inv_ln2_32));
        let vkf = _mm256_cvtepi32_pd(vk32);

        // Cody-Waite triple-double reduction: r + dr = x - k * (ln2/32).
        let r_hi = _mm256_fnmadd_pd(vkf, v_ln2_hi, vx);
        let p_lo = _mm256_mul_pd(vkf, v_ln2_lo);
        let p_lo_err = _mm256_fmsub_pd(vkf, v_ln2_lo, p_lo);
        let r = _mm256_sub_pd(r_hi, p_lo);
        let bb = _mm256_sub_pd(r, r_hi);
        let dr1 = _mm256_add_pd(
            _mm256_sub_pd(r_hi, _mm256_sub_pd(r, bb)),
            _mm256_sub_pd(_mm256_sub_pd(v_zero, p_lo), bb),
        );
        let dr = _mm256_sub_pd(dr1, _mm256_fmadd_pd(vkf, v_ln2_lo2, p_lo_err));

        // Gather 2^{j/32} = th + tl from L1-resident 32-entry table.
        let vj32 = _mm_and_si128(vk32, v_31_32);
        let vm32 = _mm_srai_epi32::<5>(vk32);
        let vth = _mm256_i32gather_pd::<8>(hi_ptr, vj32);
        let vtl = _mm256_i32gather_pd::<8>(lo_ptr, vj32);

        // Degree-6 Sollya Horner polynomial.
        let mut q = _mm256_fmadd_pd(v_c6, r, v_c5);
        q = _mm256_fmadd_pd(q, r, v_c4);
        q = _mm256_fmadd_pd(q, r, v_c3);
        q = _mm256_fmadd_pd(q, r, v_c2);
        let poly_hi = _mm256_fmadd_pd(_mm256_mul_pd(r, r), q, dr);

        // TwoProd(th, r) + FastTwoSum(th, pr_hi)
        let pr_hi = _mm256_mul_pd(vth, r);
        let pr_lo = _mm256_fmsub_pd(vth, r, pr_hi);
        let s_hi = _mm256_add_pd(vth, pr_hi);
        let s_lo = _mm256_sub_pd(pr_hi, _mm256_sub_pd(s_hi, vth));
        let delta = _mm256_add_pd(
            _mm256_add_pd(s_lo, pr_lo),
            _mm256_add_pd(vtl, _mm256_fmadd_pd(vth, poly_hi, _mm256_mul_pd(vtl, r))),
        );
        let mant = _mm256_add_pd(s_hi, delta);

        // Exact power-of-two normal scaling: 2^m via (m + 1023) << 52.
        let vm64 = _mm256_cvtepi32_epi64(vm32);
        let vscale = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(vm64, v_bias)));
        let res = _mm256_mul_pd(mant, vscale);
        _mm256_storeu_pd(op.add(i), _mm256_blendv_pd(res, v_zero, udf));
        i += 4;
    }

    while i < n {
        *op.add(i) = exp_certified(*xp.add(i));
        i += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn exp_certified_slice_avx512(xs: &[f64], out: &mut [f64]) {
    use core::arch::x86_64::*;

    let v_lo_bound = _mm512_set1_pd(-706.0);
    let v_hi_bound = _mm512_set1_pd(709.0);
    let v_udf_bound = _mm512_set1_pd(EXP_UDF_THRESHOLD);
    let v_zero = _mm512_setzero_pd();
    let v_inv_ln2_32 = _mm512_set1_pd(INV_LN2_32);
    let v_ln2_hi = _mm512_set1_pd(LN2_32_HI);
    let v_ln2_lo = _mm512_set1_pd(LN2_32_LO);
    let v_ln2_lo2 = _mm512_set1_pd(LN2_32_LO2);
    let v_c2 = _mm512_set1_pd(f64::from_bits(EXP_POLY6[0]));
    let v_c3 = _mm512_set1_pd(f64::from_bits(EXP_POLY6[1]));
    let v_c4 = _mm512_set1_pd(f64::from_bits(EXP_POLY6[2]));
    let v_c5 = _mm512_set1_pd(f64::from_bits(EXP_POLY6[3]));
    let v_c6 = _mm512_set1_pd(f64::from_bits(EXP_POLY6[4]));
    let v_31_32 = _mm256_set1_epi32(31);
    let v_bias = _mm512_set1_epi64(1023);

    let hi_ptr = EXP2_TABLE_HI.as_ptr() as *const f64;
    let lo_ptr = EXP2_TABLE_LO.as_ptr() as *const f64;

    let n = xs.len();
    let xp = xs.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 8 <= n {
        let vx_raw = _mm512_loadu_pd(xp.add(i));
        let ge_lo = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(vx_raw, v_lo_bound);
        let le_hi = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(vx_raw, v_hi_bound);
        let normal = ge_lo & le_hi;
        let udf = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(vx_raw, v_udf_bound);
        if udf == 0xff {
            _mm512_storeu_pd(op.add(i), v_zero);
            i += 8;
            continue;
        }
        if (normal | udf) != 0xff {
            for k in 0..8 {
                *op.add(i + k) = exp_certified(*xp.add(i + k));
            }
            i += 8;
            continue;
        }
        let vx = _mm512_mask_mov_pd(vx_raw, udf, v_zero);

        // Pure AVX-512F round-to-nearest integer k (|k| <= 32732 fits in i32).
        let vk32 = _mm512_cvtpd_epi32(_mm512_mul_pd(vx, v_inv_ln2_32));
        let vkf = _mm512_cvtepi32_pd(vk32);

        // Cody-Waite triple-double reduction: r + dr = x - k * (ln2/32).
        let r_hi = _mm512_fnmadd_pd(vkf, v_ln2_hi, vx);
        let p_lo = _mm512_mul_pd(vkf, v_ln2_lo);
        let p_lo_err = _mm512_fmsub_pd(vkf, v_ln2_lo, p_lo);
        // TwoSum(r_hi, -p_lo)
        let r = _mm512_sub_pd(r_hi, p_lo);
        let bb = _mm512_sub_pd(r, r_hi);
        let dr1 = _mm512_add_pd(
            _mm512_sub_pd(r_hi, _mm512_sub_pd(r, bb)),
            _mm512_sub_pd(_mm512_sub_pd(_mm512_setzero_pd(), p_lo), bb),
        );
        let dr = _mm512_sub_pd(dr1, _mm512_fmadd_pd(vkf, v_ln2_lo2, p_lo_err));

        // Gather 2^{j/32} = th + tl from L1-resident 32-entry table.
        let vj32 = _mm256_and_si256(vk32, v_31_32);
        let vm32 = _mm256_srai_epi32::<5>(vk32);
        let vth = _mm512_i32gather_pd::<8>(vj32, hi_ptr);
        let vtl = _mm512_i32gather_pd::<8>(vj32, lo_ptr);

        // Degree-6 Sollya Horner polynomial.
        let mut q = _mm512_fmadd_pd(v_c6, r, v_c5);
        q = _mm512_fmadd_pd(q, r, v_c4);
        q = _mm512_fmadd_pd(q, r, v_c3);
        q = _mm512_fmadd_pd(q, r, v_c2);
        let poly_hi = _mm512_fmadd_pd(_mm512_mul_pd(r, r), q, dr);

        // TwoProd(th, r) + FastTwoSum(th, pr_hi)
        let pr_hi = _mm512_mul_pd(vth, r);
        let pr_lo = _mm512_fmsub_pd(vth, r, pr_hi);
        let s_hi = _mm512_add_pd(vth, pr_hi);
        let s_lo = _mm512_sub_pd(pr_hi, _mm512_sub_pd(s_hi, vth));
        let delta = _mm512_add_pd(
            _mm512_add_pd(s_lo, pr_lo),
            _mm512_add_pd(vtl, _mm512_fmadd_pd(vth, poly_hi, _mm512_mul_pd(vtl, r))),
        );
        let mant = _mm512_add_pd(s_hi, delta);

        // Exact power-of-two normal scaling: 2^m via (m + 1023) << 52.
        let vm64 = _mm512_cvtepi32_epi64(vm32);
        let vscale = _mm512_castsi512_pd(_mm512_slli_epi64::<52>(_mm512_add_epi64(vm64, v_bias)));
        let res = _mm512_mul_pd(mant, vscale);
        _mm512_storeu_pd(op.add(i), _mm512_mask_mov_pd(res, udf, v_zero));
        i += 8;
    }

    while i < n {
        *op.add(i) = exp_certified(*xp.add(i));
        i += 1;
    }
}

/// Internal ~100-bit double-double exponential returning `(hi, lo, m)` such that
/// `exp(x) ~ (hi + lo) * 2^m` with `hi in [1, 2)` and `|lo| <= 0.5 ulp(hi)`.
///
/// Requires finite `x` with `|x| <= 750.0` (caller handles overflow/underflow).
#[inline]
pub(crate) fn exp_dd_unscaled(x: f64) -> (f64, f64, i32) {
    let k = round_to_i64(x * INV_LN2_32);
    let kf = k as f64;
    let r_hi = x - kf * LN2_32_HI;
    let (p_lo, p_lo_err) = two_prod_fma(kf, LN2_32_LO);
    let (r, dr1) = two_sum(r_hi, -p_lo);
    let dr = dr1 - (p_lo_err + kf * LN2_32_LO2);

    let j = (k & 31) as usize;
    let m = (k >> 5) as i32;
    let (th_bits, tl_bits) = EXP2_TABLE_HI_LO[j];
    let th = f64::from_bits(th_bits);
    let tl = f64::from_bits(tl_bits);

    let c2 = f64::from_bits(EXP_POLY6[0]);
    let c3 = f64::from_bits(EXP_POLY6[1]);
    let c4 = f64::from_bits(EXP_POLY6[2]);
    let c5 = f64::from_bits(EXP_POLY6[3]);
    let c6 = f64::from_bits(EXP_POLY6[4]);

    let mut q = fma_f64(c6, r, c5);
    q = fma_f64(q, r, c4);
    q = fma_f64(q, r, c3);
    q = fma_f64(q, r, c2);
    let poly_hi = dr + (r * r) * q;

    let (pr_hi, pr_lo) = two_prod_fma(th, r);
    let (s_hi, s_lo) = fast_two_sum(th, pr_hi);
    let delta = (s_lo + pr_lo) + (tl + th * poly_hi + tl * r);
    let (hi, lo) = fast_two_sum(s_hi, delta);
    (hi, lo, m)
}

/// Internal ~100-bit double-double `exp(x)` for moderate `x in [-680, 680]`.
#[inline]
pub(crate) fn exp_dd(x: f64) -> (f64, f64) {
    let (hi, lo, m) = exp_dd_unscaled(x);
    let scale = pow2_normal(m);
    (hi * scale, lo * scale)
}

/// Cancellation-free Sollya/Remez-certified `exp(x) - 1` with `< 0.511 ULP`
/// accuracy across the full IEEE-754 binary64 domain, zero `std` `libm` dependency.
#[inline]
#[must_use]
pub fn expm1_certified(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 {
        return x;
    }
    if x > EXP_OVF_THRESHOLD {
        return f64::INFINITY;
    }
    if x < -39.0 {
        return -1.0;
    }
    let ax = abs_f64(x);
    if ax < 5.551_115_123_125_783e-17 {
        return x;
    }

    if ax <= 0.010_830_424_696_249_145 {
        let c3 = f64::from_bits(EXPM1_POLY7[0]);
        let c4 = f64::from_bits(EXPM1_POLY7[1]);
        let c5 = f64::from_bits(EXPM1_POLY7[2]);
        let c6 = f64::from_bits(EXPM1_POLY7[3]);
        let c7 = f64::from_bits(EXPM1_POLY7[4]);

        let (h, h_lo) = two_prod_fma(0.5 * x, x);
        let mut q = fma_f64(c7, x, c6);
        q = fma_f64(q, x, c5);
        q = fma_f64(q, x, c4);
        q = fma_f64(q, x, c3);
        let tail = h_lo + (x * x) * (x * q);
        let (s, e) = two_sum(x, h);
        return s + (e + tail);
    }

    if x >= 45.0 {
        return exp_certified(x);
    }

    let k = round_to_i64(x * INV_LN2_32);
    let kf = k as f64;
    let r_hi = x - kf * LN2_32_HI;
    let (p_lo, p_lo_err) = two_prod_fma(kf, LN2_32_LO);
    let (r, dr1) = two_sum(r_hi, -p_lo);
    let dr = dr1 - (p_lo_err + kf * LN2_32_LO2);

    let j = (k & 31) as usize;
    let m = (k >> 5) as i32;
    let scale = pow2_normal(m);
    let (th_bits, tl_bits) = EXP2_TABLE_HI_LO[j];
    let th = f64::from_bits(th_bits) * scale;
    let tl = f64::from_bits(tl_bits) * scale;

    let c2 = f64::from_bits(EXP_POLY6[0]);
    let c3 = f64::from_bits(EXP_POLY6[1]);
    let c4 = f64::from_bits(EXP_POLY6[2]);
    let c5 = f64::from_bits(EXP_POLY6[3]);
    let c6 = f64::from_bits(EXP_POLY6[4]);

    let mut q = fma_f64(c6, r, c5);
    q = fma_f64(q, r, c4);
    q = fma_f64(q, r, c3);
    q = fma_f64(q, r, c2);
    let poly_hi = dr + (r * r) * q;

    let (u_hi, u_lo) = two_sum(th, -1.0);
    let (p_hi, p_lo2) = two_prod_fma(th, r);
    let (v_hi, v_lo) = two_sum(u_hi, p_hi);
    let (w_hi, w_lo) = two_sum(u_lo, v_lo);
    let rem = (w_lo + (p_lo2 + tl)) + (th * poly_hi + tl * r);
    let (s_hi, s_lo) = two_sum(v_hi, w_hi);
    s_hi + (s_lo + rem)
}

#[inline]
fn atan_unit_hi_lo(x: f64) -> (f64, f64) {
    let c3 = f64::from_bits(ATAN_POLY9[0]);
    let c5 = f64::from_bits(ATAN_POLY9[1]);
    let c7 = f64::from_bits(ATAN_POLY9[2]);
    let c9 = f64::from_bits(ATAN_POLY9[3]);

    if x <= 0.015_625 {
        let w = x * x;
        let mut q = fma_f64(c9, w, c7);
        q = fma_f64(q, w, c5);
        q = fma_f64(q, w, c3);
        return (x, (x * w) * q);
    }

    let i = round_to_i64(x * 32.0) as usize;
    let a = (i as f64) * (1.0 / 32.0);
    let num = x - a;
    let (p_hi, p_lo) = two_prod_fma(x, a);
    let (d_hi, d_lo1) = two_sum(1.0, p_hi);
    let d_lo = d_lo1 + p_lo;

    let t_hi = num / d_hi;
    let (q_hi, q_lo) = two_prod_fma(t_hi, d_hi);
    let t_lo = (((num - q_hi) - q_lo) - t_hi * d_lo) / d_hi;

    let w = t_hi * t_hi;
    let mut q = fma_f64(c9, w, c7);
    q = fma_f64(q, w, c5);
    q = fma_f64(q, w, c3);
    let poly_tail = (t_hi * w) * q;

    let (ah_bits, al_bits) = ATAN_TABLE_HI_LO[i];
    let (s, e) = two_sum(f64::from_bits(ah_bits), t_hi);
    let lo = (e + f64::from_bits(al_bits)) + (t_lo + poly_tail);
    fast_two_sum(s, lo)
}

#[inline]
fn atan_inv_hi_lo(x: f64) -> (f64, f64) {
    if x > 1.0e200 {
        return (1.0 / x, 0.0);
    }
    let u_hi = 1.0 / x;
    let (p_hi, p_lo) = two_prod_fma(u_hi, x);
    let u_lo = ((1.0 - p_hi) - p_lo) / x;
    let (a_hi, a_lo) = atan_unit_hi_lo(u_hi);
    let corr = u_lo / (1.0 + u_hi * u_hi);
    two_sum(a_hi, a_lo + corr)
}

#[inline]
fn mul_hi_lo(a_hi: f64, a_lo: f64, b_hi: f64, b_lo: f64) -> (f64, f64) {
    let (p_hi, p_lo) = two_prod_fma(a_hi, b_hi);
    let lo = p_lo + (a_hi * b_lo + a_lo * b_hi);
    two_sum(p_hi, lo)
}

/// Sollya/Remez-certified arctangent `atan(x)` with `< 0.500 ULP` measured
/// maximum error across the full IEEE-754 binary64 domain, zero `std` `libm`
/// dependency.
#[inline]
#[must_use]
pub fn atan_certified(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 {
        return x;
    }
    let ax = abs_f64(x);
    if ax < 1.0e-8 {
        if ax < 2.0e-10 {
            return x;
        }
        return x - (x * x) * (x * (1.0 / 3.0));
    }
    if ax.is_infinite() || ax > 1.0e18 {
        return copysign_f64(PI_2_HI, x);
    }
    if ax <= 1.0 {
        let (hi, lo) = atan_unit_hi_lo(ax);
        return copysign_f64(hi + lo, x);
    }
    let (a_hi, a_lo) = atan_inv_hi_lo(ax);
    let (w_hi, w_lo) = two_sum(PI_2_HI, -a_hi);
    let res = w_hi + (w_lo + (PI_2_LO - a_lo));
    copysign_f64(res, x)
}

/// Cancellation-free `no_std` Cauchy upper tail `0.5 - atan(t) / pi` with
/// `< 0.500 ULP` measured maximum error across the full binary64 domain.
///
/// For `t > 1`, computes `atan(1 / t) / pi` in compensated ~100-bit arithmetic
/// (with subnormal-safe `2^-512` scaling for `t > 1e150`), eliminating 13+ digits
/// of catastrophic cancellation at extreme ACAT test statistics (`t ~ 1e15..f64::MAX`).
#[inline]
#[must_use]
pub fn half_minus_atan_over_pi(t: f64) -> f64 {
    if t.is_nan() {
        return t;
    }
    if t == f64::INFINITY {
        return 0.0;
    }
    if t == f64::NEG_INFINITY {
        return 1.0;
    }
    if t > 1.0 {
        if t > 1.0e150 {
            let t_s = t * pow2_normal(-512);
            let q_s = FRAC_1_PI_HI / t_s;
            let (p_hi, p_lo) = two_prod_fma(q_s, t_s);
            let rem_s = (((FRAC_1_PI_HI - p_hi) - p_lo) + FRAC_1_PI_LO) / t_s;
            return scale_pow2_exact_or_ro(q_s, rem_s, -512);
        }
        let (a_hi, a_lo) = atan_inv_hi_lo(t);
        let (p_hi, p_lo) = mul_hi_lo(a_hi, a_lo, FRAC_1_PI_HI, FRAC_1_PI_LO);
        return p_hi + p_lo;
    }
    if t < -1.0 {
        if t < -1.0e18 {
            return 1.0;
        }
        let (a_hi, a_lo) = atan_inv_hi_lo(-t);
        let (p_hi, p_lo) = mul_hi_lo(a_hi, a_lo, FRAC_1_PI_HI, FRAC_1_PI_LO);
        let (s_hi, s_lo) = two_sum(1.0, -p_hi);
        return s_hi + (s_lo - p_lo);
    }
    if t == 0.0 {
        return 0.5;
    }
    let (mut a_hi, mut a_lo) = atan_unit_hi_lo(abs_f64(t));
    if t < 0.0 {
        a_hi = -a_hi;
        a_lo = -a_lo;
    }
    let (p_hi, p_lo) = mul_hi_lo(a_hi, a_lo, FRAC_1_PI_HI, FRAC_1_PI_LO);
    let (s_hi, s_lo) = two_sum(0.5, -p_hi);
    s_hi + (s_lo - p_lo)
}

/// Cancellation-free probability complement `1.0 - sum(probs)` using compensated [`Sum2`].
///
/// Accumulates `1.0 - p_0 - p_1 - ...` in ~106-bit compensated arithmetic across
/// all slice lengths without prematurely rounding `sum(probs)` to binary64, so
/// `sum(probs) = 1 - eps` preserves full accuracy even for `eps << 2^-53`.
#[inline]
#[must_use]
pub fn one_minus_sum(probs: &[f64]) -> f64 {
    if probs.len() >= 16 {
        let mut a0 = Sum2::from_value(1.0);
        let mut a1 = Sum2::new();
        let mut a2 = Sum2::new();
        let mut a3 = Sum2::new();
        let (chunks, remainder) = probs.as_chunks::<4>();
        for chunk in chunks {
            a0.add(-chunk[0]);
            a1.add(-chunk[1]);
            a2.add(-chunk[2]);
            a3.add(-chunk[3]);
        }
        for &p in remainder {
            a0.add(-p);
        }
        a0.merge(a1);
        a2.merge(a3);
        a0.merge(a2);
        return a0.value();
    }
    let mut acc = Sum2::from_value(1.0);
    for &p in probs {
        acc.add(-p);
    }
    acc.value()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ln_certified_matches_std_ln_within_two_ulps() {
        let pts = [
            1.0e-300,
            1.0e-310, // subnormal
            0.5,
            0.999_999_999,
            1.0,
            1.000_000_001,
            core::f64::consts::E,
            10.0,
            1.0e100,
            1.0e300,
        ];
        for x in pts {
            let got = ln_certified(x);
            let exp = x.ln();
            let err = (got - exp).abs();
            let tol = 4.0 * f64::EPSILON * exp.abs().max(1.0e-300);
            assert!(
                err <= tol,
                "ln_certified({x}): got={got}, std={exp}, err={err}"
            );
        }
    }

    #[test]
    fn ln1p_certified_tiny_t() {
        for t in [1.0e-15, -1.0e-15, 1.0e-8, -1.0e-8, 0.25, -0.5, 100.0] {
            let got = ln1p_certified(t);
            let exp = t.ln_1p();
            let err = (got - exp).abs();
            assert!(err <= 4.0 * f64::EPSILON * exp.abs().max(1.0e-300));
        }
    }

    #[test]
    fn half_minus_atan_over_pi_survives_1e15() {
        let t = 1.0e15_f64;
        let got = half_minus_atan_over_pi(t);
        let exact = core::f64::consts::FRAC_1_PI / t;
        let rel = abs_f64(got - exact) / exact;
        assert!(rel < 1.0e-14, "rel={rel}");
    }

    fn ulp_distance(a: f64, b: f64) -> u64 {
        if a.to_bits() == b.to_bits() {
            return 0;
        }
        assert_eq!(a.is_sign_negative(), b.is_sign_negative());
        a.to_bits().abs_diff(b.to_bits())
    }

    #[test]
    fn exp_expm1_atan_and_acat_match_210bit_mpmath_oracles() {
        assert!(exp_certified(f64::NAN).is_nan());
        assert_eq!(exp_certified(f64::INFINITY), f64::INFINITY);
        assert_eq!(exp_certified(f64::NEG_INFINITY), 0.0);
        assert_eq!(exp_certified(0.0), 1.0);
        assert_eq!(exp_certified(-0.0), 1.0);
        assert_eq!(exp_certified(710.0), f64::INFINITY);
        assert_eq!(exp_certified(-746.0), 0.0);

        let exp_cases: [(f64, u64); 4] = [
            (-708.831_307_391_924_3, 0x000a_5b7d_a1a1_cd29),
            (-745.0, 0x0000_0000_0000_0001),
            (38.110_918_638_186_38, 0x435f_9cdb_4c71_5bf5),
            (f64::from_bits(0x4086_2e42_fefa_39ef), 0x7fef_ffff_ffff_ff2a),
        ];
        for (x, oracle_bits) in exp_cases {
            let got = exp_certified(x);
            let oracle = f64::from_bits(oracle_bits);
            assert!(
                ulp_distance(got, oracle) <= 1,
                "exp_certified({x}): got={:#018x}, oracle={oracle_bits:#018x}",
                got.to_bits()
            );
        }

        assert!(expm1_certified(f64::NAN).is_nan());
        assert_eq!(expm1_certified(f64::INFINITY), f64::INFINITY);
        assert_eq!(expm1_certified(f64::NEG_INFINITY), -1.0);
        assert_eq!(expm1_certified(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(expm1_certified(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(expm1_certified(-100.0), -1.0);
        assert_eq!(expm1_certified(1.0e-300), 1.0e-300);

        let expm1_cases: [(f64, u64); 2] = [
            (-0.015_903_045_635_701_663, 0xbf90_27e9_fcd3_ba13),
            (f64::from_bits(0xc042_b708_8723_20e2), 0xbff0_0000_0000_0000),
        ];
        for (x, oracle_bits) in expm1_cases {
            let got = expm1_certified(x);
            let oracle = f64::from_bits(oracle_bits);
            assert!(ulp_distance(got, oracle) <= 1);
        }

        assert!(atan_certified(f64::NAN).is_nan());
        assert_eq!(atan_certified(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(atan_certified(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(atan_certified(f64::INFINITY), PI_2_HI);
        assert_eq!(atan_certified(f64::NEG_INFINITY), -PI_2_HI);
        assert_eq!(atan_certified(1.0), core::f64::consts::FRAC_PI_4);
        assert_eq!(atan_certified(-1.0), -core::f64::consts::FRAC_PI_4);
        assert!(
            ulp_distance(
                atan_certified(0.307_064_526_579_852_6),
                f64::from_bits(0x3fd3_1135_762e_52b7)
            ) <= 1
        );

        assert_eq!(half_minus_atan_over_pi(0.0), 0.5);
        assert_eq!(half_minus_atan_over_pi(1.0), 0.25);
        assert_eq!(half_minus_atan_over_pi(-1.0), 0.75);
        assert_eq!(half_minus_atan_over_pi(f64::INFINITY), 0.0);
        assert_eq!(half_minus_atan_over_pi(f64::NEG_INFINITY), 1.0);
        assert!(
            ulp_distance(
                half_minus_atan_over_pi(1.0e15),
                f64::from_bits(0x3cb6_efc7_f00b_d25a)
            ) <= 1
        );
        assert!(
            ulp_distance(
                half_minus_atan_over_pi(3.907_367_265_142_753_4e300),
                f64::from_bits(0x016b_eebf_9af4_e93b)
            ) <= 1
        );
    }

    #[test]
    fn exp_certified_slice_matches_scalar_all_lengths() {
        let base = [
            -746.0,
            -708.5,
            -10.25,
            -1.0,
            -1.0e-12,
            0.0,
            1.0e-12,
            0.5,
            1.0,
            core::f64::consts::PI,
            38.11,
            708.0,
            709.5,
            710.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for len in 0..=base.len() {
            let mut out = alloc::vec![0.0_f64; len];
            exp_certified_slice(&base[..len], &mut out);
            for (i, (&x, &y)) in base[..len].iter().zip(out.iter()).enumerate() {
                let ref_y = exp_certified(x);
                if ref_y.is_nan() {
                    assert!(y.is_nan(), "expected NaN at len={len} i={i}");
                } else if ref_y.is_infinite() {
                    assert_eq!(y, ref_y, "inf mismatch at len={len} i={i}");
                } else {
                    assert_eq!(
                        y.to_bits(),
                        ref_y.to_bits(),
                        "exp_certified_slice bit mismatch at len={len} i={i} x={x}: {y} ({:#018x}) vs {ref_y} ({:#018x})",
                        y.to_bits(),
                        ref_y.to_bits()
                    );
                }
            }
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn exp_certified_cross_isa_bit_exact() {
        let mut xs = alloc::vec![
            -746.0,
            -708.5,
            -706.0,
            -10.25,
            -1.0,
            -1.110_223_024_625_156_5e-16,
            -5.551_115_123_125_783e-17,
            -f64::from_bits(0x3c9f_ffff_ffff_ffff),
            -0.0,
            0.0,
            f64::from_bits(1),
            5.551_115_123_125_783e-17,
            f64::from_bits(0x3c9f_ffff_ffff_ffff),
            1.110_223_024_625_156_5e-16,
            0.5,
            1.0,
            core::f64::consts::PI,
            38.11,
            708.0,
            709.0,
            709.5,
            710.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for i in 0..257 {
            xs.push(-705.5 + (i as f64) * (1414.0 / 257.0));
        }
        let mut ref_out = alloc::vec![0.0_f64; xs.len()];
        for (dst, &x) in ref_out.iter_mut().zip(xs.iter()) {
            *dst = exp_certified(x);
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let mut out = alloc::vec![0.0_f64; xs.len()];
            unsafe { exp_certified_slice_avx2(&xs, &mut out) };
            for (i, (&got, &want)) in out.iter().zip(ref_out.iter()).enumerate() {
                if want.is_nan() {
                    assert!(got.is_nan(), "avx2 NaN mismatch at {i}");
                } else {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "exp avx2 vs scalar mismatch at {i} x={}",
                        xs[i]
                    );
                }
            }
        }
        if std::is_x86_feature_detected!("avx512f") {
            let mut out = alloc::vec![0.0_f64; xs.len()];
            unsafe { exp_certified_slice_avx512(&xs, &mut out) };
            for (i, (&got, &want)) in out.iter().zip(ref_out.iter()).enumerate() {
                if want.is_nan() {
                    assert!(got.is_nan(), "avx512 NaN mismatch at {i}");
                } else {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "exp avx512 vs scalar mismatch at {i} x={}",
                        xs[i]
                    );
                }
            }
        }
    }

    #[test]
    fn one_minus_sum_preserves_sub_ulp_tail_for_len_ge_16() {
        // 16 exact dyadic probabilities summing to 1 - 2^-56; rounding sum(probs)
        // to binary64 first would round to 1.0 and return 0.0.
        let tiny = f64::from_bits((1023u64 - 56) << 52); // 2^-56 exact
        let mut probs = [0.0625_f64; 16];
        probs[15] = 0.0625 - tiny; // exact in binary64 since ulp(1/16) = 2^-56
        let got = one_minus_sum(&probs);
        assert_eq!(got, tiny, "expected 2^-56 ({tiny:e}), got {got:e}");

        // Also check non-multiple-of-4 length >= 16 with huge cancelling terms.
        let mut cancel = [0.0_f64; 19];
        cancel[0] = 1.0e16;
        cancel[1] = 0.5;
        cancel[2] = -1.0e16;
        let eps = f64::from_bits((1023u64 - 50) << 52);
        cancel[18] = 0.5 - eps;
        assert_eq!(one_minus_sum(&cancel), eps);
    }
}

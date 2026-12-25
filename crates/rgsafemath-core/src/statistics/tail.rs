// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Tails of the gamma and beta distributions as integrals, divided by their density.
//!
//! The variable `tau` is the logarithm of the argument, for the beta distribution that of
//! its odds. A tail is the density of this variable at `x` times the integral of `exp(-E)`
//! over the path from `tau = 0` away from the mean:
//!
//! - gamma: `E = x (exp(tau) - 1) - a tau`
//! - beta: `E = n ln(1 + x (exp(tau) - 1)) - a tau` with `n = a + b`
//!
//! `E` is convex with `E(0) = 0` and `E'(0) = -lambda`, so the integrand falls from 1 on. The
//! path ends where `E` reaches 46, and what it leaves out is below `2^-66` of the integral.
//! On a path of up to about 1, a few terms of the power series give `E`. The coefficients are
//! the cumulants of the Poisson and of the binomial distribution, which are cheap, and nothing
//! cancels. On a longer path the parameters are so small that the formulas above keep enough
//! digits.
//!
//! The nodes of the quadrature rule are independent of each other. A [`Job`] takes eight at a
//! time and adds in a fixed order, so the result has the same bits on every CPU.

use super::{Dd, dd_neg, dd_sub};
use crate::eft::fma_f64;
use crate::elem::{
    abs_f64, exp_inline, exp_neg_lanes, expm1_dd_lanes, expm1_inline, ln_inline, ln_of_dd_lanes,
    ln1p_dd, ln1p_small_lanes,
};
use crate::lanes::packed::{Eight, Four, Job, dispatch};
use crate::lanes::{Lanes, fast_two_sum, two_sum};
use crate::siam::sqrt_f64;
use crate::special::dd_mul;

/// The value of `E` at the end of the path.
const END: f64 = 46.0;
/// The longest path, as [`path_start`] estimates it, that takes the power series.
const SHORT_PATH: f64 = 0.89;

/// Nodes of the quadrature rule on `(0, 1)`.
///
/// It is the Gauss-Legendre rule in the variable `v` with `s = v (1 + 0.3 v^2) / 1.3`, which
/// moves the nodes towards the start of the path. They have 42 bits, so that the product
/// with a length of 11 bits is exact.
const TAIL_NODES: [u64; 32] = [
    0x3f51_3dec_77ee_2000, // s_1
    0x3f76_aaf2_0313_6800, // s_2
    0x3f8b_c253_66c3_e000, // s_3
    0x3f99_a527_d1c7_e000, // s_4
    0x3fa4_6ee7_4e87_c000, // s_5
    0x3fad_b6a6_1df2_7800, // s_6
    0x3fb4_4cae_d68c_c800, // s_7
    0x3fba_82f9_4859_7000, // s_8
    0x3fc0_bad7_62eb_b800, // s_9
    0x3fc4_8e4a_8c74_b800, // s_10
    0x3fc8_b7e8_6ce0_e800, // s_11
    0x3fcd_33e4_ec05_1800, // s_12
    0x3fd0_ff37_0538_f000, // s_13
    0x3fd3_89b5_fea2_3800, // s_14
    0x3fd6_3716_6a4c_5800, // s_15
    0x3fd9_0480_fbfb_d000, // s_16
    0x3fdb_ee6b_daae_c000, // s_17
    0x3fde_f068_391c_a000, // s_18
    0x3fe1_027b_6793_d000, // s_19
    0x3fe2_92b4_10a5_a800, // s_20
    0x3fe4_24e6_79e4_1800, // s_21
    0x3fe5_b47d_29ba_c000, // s_22
    0x3fe7_3c51_ab1c_7000, // s_23
    0x3fe8_b6c4_9874_e800, // s_24
    0x3fea_1de0_4e9b_3000, // s_25
    0x3feb_6b84_f438_b800, // s_26
    0x3fec_999b_c29f_b800, // s_27
    0x3fed_a24e_deaa_6800, // s_28
    0x3fee_8042_a152_6800, // s_29
    0x3fef_2ecd_00fe_d000, // s_30
    0x3fef_aa28_1d5d_1800, // s_31
    0x3fef_efa1_7dae_6800, // s_32
];
/// The weights of `TAIL_NODES`, which belong to the rounded nodes.
const TAIL_WEIGHTS: [(u64, u64); 32] = [
    (0x3f66_1d32_e2d8_ec0f, 0xbc0f_5cbc_68c0_bb7d), // w_1
    (0x3f79_a3be_7ccd_384c, 0xbbe6_56e8_0b96_1b46), // w_2
    (0x3f84_01b8_9085_708b, 0x3bf5_1924_f9ba_82ed), // w_3
    (0x3f8b_05e3_1bf9_e8df, 0xbc02_d256_1397_324d), // w_4
    (0x3f90_e95b_cf8f_4af2, 0x3c37_e29b_518a_e959), // w_5
    (0x3f94_301c_3e2d_45ea, 0x3c05_4063_7fbf_7585), // w_6
    (0x3f97_5507_c2f9_b5bb, 0x3c2a_ccaf_efed_61d0), // w_7
    (0x3f9a_579a_63a8_ac3f, 0xbc3a_6bbd_7b22_1fa8), // w_8
    (0x3f9d_3893_e566_adcf, 0xbc36_faae_7403_a707), // w_9
    (0x3f9f_f963_93f9_e807, 0xbc3d_ce53_06cc_bb86), // w_10
    (0x3fa1_4db7_cedd_628e, 0x3c4b_59ae_9176_6674), // w_11
    (0x3fa2_8fa4_76b3_96ad, 0x3c41_8ea6_4c32_e283), // w_12
    (0x3fa3_c1ef_a488_d85c, 0x3c42_4a12_9af9_9d30), // w_13
    (0x3fa4_e2e5_4d17_e526, 0x3c2b_787e_28cc_d51c), // w_14
    (0x3fa5_ef5e_c0a6_30ca, 0xbc39_2bc1_5745_a1bc), // w_15
    (0x3fa6_e299_5fce_1c7a, 0xbc46_5a23_6dc5_e6c4), // w_16
    (0x3fa7_b631_5fb5_f726, 0xbc4f_9565_4c9d_1abc), // w_17
    (0x3fa8_6244_775b_bca0, 0x3c32_c384_8d7c_0882), // w_18
    (0x3fa8_ddbd_1300_10f8, 0x3c3e_0b30_148d_5563), // w_19
    (0x3fa9_1ec3_4073_a9fe, 0xbc3d_a120_e8c4_9bc4), // w_20
    (0x3fa9_1b4d_3740_0811, 0xbbf1_f257_dcbe_ae67), // w_21
    (0x3fa8_c9c6_7279_ce98, 0xbc14_6aea_4e2c_67e6), // w_22
    (0x3fa8_21c2_07b1_1e7b, 0xbc44_82bb_411d_2d51), // w_23
    (0x3fa7_1cab_7375_28e6, 0x3c46_7156_0c9b_2453), // w_24
    (0x3fa5_b668_9b81_2878, 0x3c44_d605_e60d_ae80), // w_25
    (0x3fa3_ede0_5855_4128, 0x3c00_e70a_24d1_5643), // w_26
    (0x3fa1_c55a_6f68_9530, 0x3c41_9de0_41d4_934f), // w_27
    (0x3f9e_8560_dd02_e9b0, 0x3c35_a7c6_e0ac_c060), // w_28
    (0x3f98_de94_839b_6678, 0x3c29_18d5_e2e9_54a4), // w_29
    (0x3f92_afcc_7e8a_40f2, 0xbc28_9d56_82ff_9711), // w_30
    (0x3f88_30ec_1701_2fd4, 0xbc17_48e4_acf6_8265), // w_31
    (0x3f74_fb2a_04d0_5b5c, 0xbc00_a2c7_ac3f_5586), // w_32
];

/// Eight nodes and their weights, whose second parts are in `rests`.
#[repr(C, align(64))]
struct Nodes {
    nodes: [f64; 8],
    weights: [f64; 8],
    rests: [f64; 8],
}

static RULE: [Nodes; TAIL_NODES.len() / 8] = {
    let mut rule = [const {
        Nodes {
            nodes: [0.0; 8],
            weights: [0.0; 8],
            rests: [0.0; 8],
        }
    }; TAIL_NODES.len() / 8];
    let mut i = 0;
    while i < TAIL_NODES.len() {
        let eight = &mut rule[i / 8];
        eight.nodes[i % 8] = f64::from_bits(TAIL_NODES[i]);
        eight.weights[i % 8] = f64::from_bits(TAIL_WEIGHTS[i].0);
        eight.rests[i % 8] = f64::from_bits(TAIL_WEIGHTS[i].1);
        i += 1;
    }
    rule
};

/// `E` at the distance `s >= 0` from the start of the path, as an unevaluated sum.
trait Exponent {
    fn at<L: Lanes>(&self, s: L) -> (L, L);
}

/// The integral of `exp(-E)` over a path.
#[derive(Clone, Copy)]
struct Integral<X> {
    exponent: X,
    /// The length of the path, with at most 11 bits
    length: f64,
}

impl<X: Exponent> Integral<X> {
    /// `length` counts to about 1%, so 11 bits of it suffice.
    #[inline(always)]
    fn new(exponent: X, length: f64) -> Self {
        const ELEVEN_BITS: u64 = 0xffff_fc00_0000_0000;
        Self {
            exponent,
            length: f64::from_bits(length.to_bits() & ELEVEN_BITS),
        }
    }
}

impl<X: Exponent> Job for Integral<X> {
    type Out = Dd;

    #[inline(always)]
    fn run<E: Eight>(self) -> Dd {
        let (mut sum, mut rest) = (E::splat(0.0), E::splat(0.0));
        for eight in &RULE {
            let s = E::load(&eight.nodes) * E::splat(self.length);
            let (e, e_lo) = self.exponent.at(s);
            let (f, f_lo) = exp_neg_lanes(e, e_lo);
            let (w, w_lo) = (E::load(&eight.weights), E::load(&eight.rests));
            let (p, p_err) = w.two_prod(f);
            let (t, t_err) = two_sum(sum, p);
            sum = t;
            rest = rest + (t_err + w.fma(f_lo, w_lo.fma(f, p_err)));
        }
        dd_mul(sum_of_lanes(sum, rest), (self.length, 0.0))
    }
}

/// The sum of all lanes of `sum + rest`.
#[inline(always)]
pub(super) fn sum_of_lanes<E: Eight>(sum: E, rest: E) -> Dd {
    let [a, b] = sum.halves();
    let [a_rest, b_rest] = rest.halves();
    let (t, t_err) = two_sum(a, b);
    let [t0, t1, t2, t3] = t.array();
    let [r0, r1, r2, r3] = (t_err + (a_rest + b_rest)).array();
    let (p, p_err) = two_sum(t0, t1);
    let (q, q_err) = two_sum(t2, t3);
    let (s, s_err) = two_sum(p, q);
    let r = ((r0 + r1) + (r2 + r3)) + (p_err + q_err);
    fast_two_sum(s, s_err + r)
}

/// The length on which the first two terms of the power series, `slope s + curvature s^2 / 2`,
/// reach [`END`].
#[inline(always)]
fn path_start(slope: f64, curvature: f64) -> f64 {
    const TWICE: f64 = 2.0 * END;
    TWICE / (slope + sqrt_f64(slope * slope + TWICE * curvature))
}

/// The power series of `E` in `s` to the term `s^20`.
#[derive(Clone, Copy)]
struct Series {
    /// `|lambda|`
    slope: Dd,
    /// The coefficients of `s^2`, `s^3` and `s^4`
    head: [Dd; 3],
    /// Those of `s^5` to `s^20`
    tail: [[f64; 4]; 4],
}

/// `CUMULANTS[j][i]` is the coefficient of `z^j` in `p_k(z) / k!` for `k = i + 5`.
///
/// The cumulants of a Bernoulli variable with the probabilities `x` and `y` are polynomials in
/// `z = x y`: `z p_k(z)` for an even `k` and `z (y - x) p_k(z)` for an odd one. The derivative
/// for the logarithm of the odds leads from each to the next one.
static CUMULANTS: [[f64; 16]; 10] = {
    let mut rows = [[0.0; 16]; 10];
    // p_2 = 1, with 2!
    let mut p = [0i128; 11];
    p[0] = 1;
    let mut factorial = 2.0;
    let mut k = 2;
    while k < 20 {
        let mut next = [0; 11];
        next[0] = p[0];
        let mut j = 1;
        while j < 11 {
            next[j] = (j as i128 + 1) * p[j];
            if k % 2 == 1 {
                next[j] -= (4 * j as i128 + 2) * p[j - 1];
            }
            j += 1;
        }
        p = next;
        k += 1;
        factorial *= k as f64;
        if k >= 5 {
            let mut j = 0;
            while j < 10 {
                rows[j][k - 5] = p[j] as f64 / factorial;
                j += 1;
            }
        }
    }
    rows
};

impl Series {
    /// The series for the cumulants of a sum of Bernoulli variables, whose variance is
    /// `variance`, with `z = x y` and `skew = y - x`. For `z = 0` and `skew = 1` it is the
    /// Poisson distribution.
    #[inline(always)]
    fn new(lambda: Dd, variance: Dd, z: Dd, skew: Dd) -> Self {
        const SIXTH: Dd = (1.0 / 6.0, f64::from_bits(0x3c65_5555_5555_5555));
        const TWENTY_FOURTH: Dd = (1.0 / 24.0, f64::from_bits(0x3c45_5555_5555_5555));
        // On the path to a negative tau, the odd terms change their signs.
        let (slope, skew) = if lambda.0 < 0.0 {
            (dd_neg(lambda), skew)
        } else {
            (lambda, dd_neg(skew))
        };
        let mut p = CUMULANTS[0];
        if z.0 > 0.0 {
            p = CUMULANTS[9];
            for row in CUMULANTS[..9].iter().rev() {
                for (p, &c) in p.iter_mut().zip(row) {
                    *p = fma_f64(*p, z.0, c);
                }
            }
        }
        let odd = variance.0 * skew.0;
        let mut tail = [[0.0; 4]; 4];
        for (i, &p) in p.iter().enumerate() {
            tail[i / 4][i % 4] = p * if i % 2 == 0 { odd } else { variance.0 };
        }
        let c4 = dd_mul(TWENTY_FOURTH, dd_sub((1.0, 0.0), dd_mul((6.0, 0.0), z)));
        Self {
            slope,
            head: [
                (0.5 * variance.0, 0.5 * variance.1),
                dd_mul(variance, dd_mul(SIXTH, skew)),
                dd_mul(variance, c4),
            ],
            tail,
        }
    }

    /// The integral over the path, for the length `s` of [`path_start`].
    ///
    /// The quadratic part of `E` is [`END`] there. One step of Halley's method on the terms up
    /// to `s^5` gives the length to 0.3%.
    #[inline(always)]
    fn integral(self, s: f64) -> Integral<Self> {
        let [c2, c3, c4] = [self.head[0].0, self.head[1].0, self.head[2].0];
        let c5 = self.tail[0][0];
        let excess = s * s * s * (c3 + s * (c4 + s * c5));
        let first = self.slope.0 + s * (2.0 * c2 + s * (3.0 * c3 + s * (4.0 * c4 + s * 5.0 * c5)));
        let second = 2.0 * c2 + s * (6.0 * c3 + s * (12.0 * c4 + s * 20.0 * c5));
        let step = excess * first / (first * first - 0.5 * excess * second);
        Integral::new(self, s - step)
    }
}

/// `y s + c` as an unevaluated sum.
#[inline(always)]
fn horner_step<L: Lanes>(y: (L, L), s: L, c: Dd) -> (L, L) {
    let (p, p_err) = y.0.two_prod(s);
    let (h, h_err) = two_sum(L::splat(c.0), p);
    (h, h_err + y.1.fma(s, p_err + L::splat(c.1)))
}

impl Exponent for Series {
    #[inline(always)]
    fn at<L: Lanes>(&self, s: L) -> (L, L) {
        // Four interleaved Horner schemes in s^4 for the terms from s^5 on
        let s2 = s * s;
        let s4 = s2 * s2;
        let [r0, r1, r2, r3] = &self.tail;
        let mut sums = [
            L::splat(r3[0]),
            L::splat(r3[1]),
            L::splat(r3[2]),
            L::splat(r3[3]),
        ];
        for row in [r2, r1, r0] {
            for (sum, &c) in sums.iter_mut().zip(row) {
                *sum = sum.fma(s4, L::splat(c));
            }
        }
        let [p0, p1, p2, p3] = sums;
        let p = p3.fma(s, p2).fma(s2, p1.fma(s, p0));

        let [c2, c3, c4] = self.head;
        let y = horner_step((p, L::splat(0.0)), s, c4);
        let y = horner_step(y, s, c3);
        let y = horner_step(y, s, c2);
        let y = horner_step(y, s, self.slope);
        let (e, e_err) = y.0.two_prod(s);
        (e, y.1.fma(s, e_err))
    }
}

/// `E` of the gamma distribution for `tau = sign s`.
#[derive(Clone, Copy)]
struct GammaPath {
    a: f64,
    x: f64,
    sign: f64,
}

impl GammaPath {
    /// The integral over the path, for a first estimate `s` of its length.
    ///
    /// `E = END` has the form `s = g(s)` with a flat `g`. Two steps of Newton's method give the
    /// length to 0.01%.
    #[inline(always)]
    fn integral(self, mut s: f64) -> Integral<Self> {
        let Self { a, x, sign } = self;
        for _ in 0..2 {
            let (g, slope) = if sign > 0.0 {
                let u = END + x + a * s;
                (ln_inline(u / x), a / u)
            } else {
                let e = x * exp_inline(-s);
                ((END + x - e) / a, e / a)
            };
            s -= (s - g) / (1.0 - slope);
        }
        Integral::new(self, s)
    }
}

impl Exponent for GammaPath {
    #[inline(always)]
    fn at<L: Lanes>(&self, s: L) -> (L, L) {
        let tau = s * L::splat(self.sign);
        let x = L::splat(self.x);
        let (e, e_lo) = expm1_dd_lanes(tau);
        let (p, p_err) = x.two_prod(e);
        let (q, q_err) = L::splat(-self.a).two_prod(tau);
        let (h, h_err) = two_sum(p, q);
        (h, h_err + ((p_err + q_err) + x * e_lo))
    }
}

/// `E` of the beta distribution for `tau = sign s`. `NEAR` says that `x (exp(tau) - 1)` stays
/// below `2^-7`.
#[derive(Clone, Copy)]
struct BetaPath<const NEAR: bool> {
    a: f64,
    n: Dd,
    x: Dd,
    sign: f64,
}

impl<const NEAR: bool> BetaPath<NEAR> {
    /// The integral over the path, for a first estimate `s` of its length. The steps are those
    /// for the gamma distribution.
    #[inline(always)]
    fn integral(self, mut s: f64) -> Integral<Self> {
        let (a, n, x) = (self.a, self.n.0, self.x.0);
        for _ in 0..2 {
            let (g, slope) = if self.sign > 0.0 {
                let e = expm1_inline((END + a * s) / n);
                let u = x + e;
                (ln_inline(u / x), a / n * (1.0 + e) / u)
            } else {
                let w = x * expm1_inline(-s);
                let (l, l_lo) = ln1p_dd(w, 0.0);
                ((END - n * (l + l_lo)) / a, n / a * (x + w) / (1.0 + w))
            };
            s -= (s - g) / (1.0 - slope);
        }
        Integral::new(self, s)
    }
}

impl<const NEAR: bool> Exponent for BetaPath<NEAR> {
    #[inline(always)]
    fn at<L: Lanes>(&self, s: L) -> (L, L) {
        let tau = s * L::splat(self.sign);
        let x = (L::splat(self.x.0), L::splat(self.x.1));
        let (w, w_lo) = dd_mul(expm1_dd_lanes(tau), x);
        let (l, l_lo) = if NEAR {
            ln1p_small_lanes(w, w_lo)
        } else {
            let (v, v_err) = two_sum(L::splat(1.0), w);
            ln_of_dd_lanes(v, v_err + w_lo)
        };
        let n = L::splat(self.n.0);
        let (p, p_err) = l.two_prod(n);
        let (q, q_err) = L::splat(-self.a).two_prod(tau);
        let (h, h_err) = two_sum(p, q);
        let p_lo = l_lo.fma(n, l.fma(L::splat(self.n.1), p_err));
        (h, h_err + (q_err + p_lo))
    }
}

/// The tail of the gamma distribution on the side of `x` away from the mean, divided by
/// `x^a exp(-x) / Gamma(a)`, for `lambda = a - x`. For `lambda >= 0` it is the lower one.
///
/// Requires `x >= 3` on the upper side and `a >= 12` on the lower one.
#[inline(always)]
pub(super) fn gamma_tail_integral(a: f64, x: f64, lambda: Dd) -> Dd {
    let start = path_start(abs_f64(lambda.0), x);
    if start <= SHORT_PATH {
        let series = Series::new(lambda, (x, 0.0), (0.0, 0.0), (1.0, 0.0));
        return dispatch(series.integral(start));
    }
    let sign = if lambda.0 < 0.0 { 1.0 } else { -1.0 };
    dispatch(GammaPath { a, x, sign }.integral(start))
}

/// The tail of the beta distribution on the side of `x <= 1/2` away from the mean, divided by
/// `x^a y^b / B(a, b)`, for `y = 1 - x`, `n = a + b` and `lambda = a y - b x`. For `lambda >= 0`
/// it is the lower one.
///
/// Requires `b x >= 3`, and on the lower side `a >= 12`.
#[inline(always)]
pub(super) fn beta_tail_integral(a: f64, n: Dd, x: Dd, y: Dd, lambda: Dd) -> Dd {
    // From there on, x (exp(tau) - 1) stays below 2^-7 on every path.
    const TWO_M12: f64 = 1.0 / 4096.0;
    let z = dd_mul(x, y);
    let variance = dd_mul(n, z);
    let start = path_start(abs_f64(lambda.0), variance.0);
    if start <= SHORT_PATH {
        return dispatch(Series::new(lambda, variance, z, dd_sub(y, x)).integral(start));
    }
    let sign = if lambda.0 < 0.0 { 1.0 } else { -1.0 };
    if x.0 <= TWO_M12 {
        dispatch(BetaPath::<true> { a, n, x, sign }.integral(start))
    } else {
        dispatch(BetaPath::<false> { a, n, x, sign }.integral(start))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::packed::testing::{Bits, on_every_isa};
    use crate::special::{dd_add, dd_div};

    const ONE: Dd = (1.0, 0.0);
    const TWO_M63: f64 = 1.0 / 9_223_372_036_854_775_808.0;

    /// The distance of `got` from `want`, divided by `want`.
    fn error(got: Dd, want: Dd) -> f64 {
        let (d, d_lo) = dd_sub(got, want);
        (d + d_lo) / want.0
    }

    /// The upper tail of the gamma distribution divided by its density, for an integer `a`:
    /// `(1 + (a - 1)/x (1 + (a - 2)/x (...))) / x`.
    fn upper_gamma(a: u32, x: f64) -> Dd {
        let mut y = ONE;
        for m in 1..a {
            y = dd_add(ONE, dd_div(dd_mul(y, (f64::from(m), 0.0)), (x, 0.0)));
        }
        dd_div(y, (x, 0.0))
    }

    /// The lower one: `(1 + x/(a + 1) (1 + x/(a + 2) (...))) / a`.
    fn lower_gamma(a: f64, x: f64) -> Dd {
        let mut y = ONE;
        for m in (1..2000).rev() {
            let c = two_sum(a, f64::from(m));
            y = dd_add(ONE, dd_div(dd_mul(y, (x, 0.0)), c));
        }
        dd_div(y, (a, 0.0))
    }

    /// The upper tail of the beta distribution divided by its density, for an integer `a`.
    fn upper_beta(a: u32, b: f64, x: f64) -> Dd {
        let odds = dd_div(two_sum(1.0, -x), (x, 0.0));
        let mut z = ONE;
        for m in 1..a {
            let c = two_sum(b, f64::from(a - m));
            z = dd_add(ONE, dd_div(dd_mul(dd_mul(z, odds), (f64::from(m), 0.0)), c));
        }
        dd_div(z, dd_mul((b, 0.0), (x, 0.0)))
    }

    /// The lower one, a power series with positive terms.
    fn lower_beta(a: f64, b: f64, x: f64) -> Dd {
        let mut z = ONE;
        for k in (0..2000).rev() {
            let k = f64::from(k);
            let top = dd_add(two_sum(a, b), (k, 0.0));
            z = dd_add(
                ONE,
                dd_div(dd_mul(dd_mul(z, top), (x, 0.0)), two_sum(a, k + 1.0)),
            );
        }
        dd_div(z, (a, 0.0))
    }

    /// Steps away from the mean, in standard deviations.
    const STEPS: [f64; 12] = [
        0.0, 0.01, 0.1, 0.3, 0.7, 1.0, 1.7, 3.0, 5.0, 8.0, 14.0, 35.0,
    ];

    #[test]
    fn gamma_tails_are_those_of_the_finite_sums() {
        for a in [1, 2, 3, 5, 8, 11, 12, 13, 17, 25, 40, 70, 110, 200, 600] {
            let mean = f64::from(a);
            let first = if a < 12 { (1.3 * mean).max(3.0) } else { mean };
            for step in STEPS {
                let x = first + step * sqrt_f64(mean);
                let got = gamma_tail_integral(mean, x, two_sum(mean, -x));
                if x > mean {
                    let e = error(got, upper_gamma(a, x));
                    assert!(abs_f64(e) <= TWO_M63, "upper tail, a = {a}, x = {x}: {e:e}");
                }
                let x = mean * exp_inline(-step / sqrt_f64(mean));
                if a >= 12 {
                    let got = gamma_tail_integral(mean, x, two_sum(mean, -x));
                    let e = error(got, lower_gamma(mean, x));
                    assert!(abs_f64(e) <= TWO_M63, "lower tail, a = {a}, x = {x}: {e:e}");
                }
            }
        }
    }

    #[test]
    fn beta_tails_are_those_of_the_finite_sums() {
        for a in [1, 2, 3, 5, 8, 11, 12, 13, 17, 25, 40, 110, 600] {
            let c = f64::from(a);
            for x in [
                0.5, 0.499, 0.43, 0.3, 0.21, 0.1, 0.02, 1e-3, 2.5e-4, 2.4e-4, 1e-9, 1e-30,
            ] {
                let y = two_sum(1.0, -x);
                // The b that puts the mean at x
                let center = c * (1.0 - x) / x;
                for step in STEPS {
                    let factor = exp_inline(step / sqrt_f64(c * (1.0 - x)));
                    let b = (if a < 12 { 1.3 } else { 1.0 } * center * factor).max(3.001 / x);
                    let lambda = super::super::excess(c, b, x, y);
                    if lambda.0 < 0.0 {
                        let got = beta_tail_integral(c, two_sum(c, b), (x, 0.0), y, lambda);
                        let e = error(got, upper_beta(a, b, x));
                        assert!(abs_f64(e) <= TWO_M63, "upper, {a}, {b}, {x}: {e:e}");
                    }
                    let b = center / factor;
                    let lambda = super::super::excess(c, b, x, y);
                    if a >= 12 && b * x > 3.0 && lambda.0 >= 0.0 {
                        let got = beta_tail_integral(c, two_sum(c, b), (x, 0.0), y, lambda);
                        let e = error(got, lower_beta(c, b, x));
                        assert!(abs_f64(e) <= TWO_M63, "lower, {a}, {b}, {x}: {e:e}");
                    }
                }
            }
        }
    }

    fn assert_same_bits<X: Exponent + Copy>(integral: Integral<X>, what: &str) {
        let results = on_every_isa(integral);
        let (hi, lo) = results[0].1;
        for (isa, got) in results {
            let same = got.0.to_bits() == hi.to_bits() && got.1.to_bits() == lo.to_bits();
            assert!(same, "{what} on {isa}: {got:?} for {hi:e}, {lo:e}");
        }
    }

    #[test]
    fn every_vector_width_gives_the_same_bits() {
        let mut bits = Bits(0x7461_696c);
        for _ in 0..200 {
            let mut uniform = || (bits.next() >> 11) as f64 / 9_007_199_254_740_992.0;
            let (u, v, w) = (uniform(), uniform(), uniform());
            for sign in [1.0, -1.0] {
                let (a, x) = if sign > 0.0 {
                    (12.0 * u, 3.0 + 16.0 * u + 30.0 * v)
                } else {
                    (12.0 + 80.0 * u, (12.0 + 80.0 * u) * v)
                };
                let start = path_start(abs_f64(a - x), x);
                assert_same_bits(GammaPath { a, x, sign }.integral(start), "gamma");
                for share in [0.5 * w, 1e-4 * w] {
                    // b x = x of the gamma distribution
                    let n = two_sum(a, x / share);
                    let start = path_start(abs_f64(a - x), x * (1.0 - share));
                    let x = (share, 0.0);
                    if share <= 1e-4 {
                        let path = BetaPath::<true> { a, n, x, sign };
                        assert_same_bits(path.integral(start), "beta, small x");
                    }
                    let path = BetaPath::<false> { a, n, x, sign };
                    assert_same_bits(path.integral(start), "beta");
                }
            }
            let (x, variance) = (0.5 * u, (exp_inline(5.0 + 200.0 * v), 0.0));
            let lambda = ((w - 0.5) * 30.0 * sqrt_f64(variance.0), 0.0);
            let y = two_sum(1.0, -x);
            let start = path_start(abs_f64(lambda.0), variance.0);
            let beta = Series::new(lambda, variance, dd_mul((x, 0.0), y), dd_sub(y, (x, 0.0)));
            assert_same_bits(beta.integral(start), "series of the beta distribution");
            let gamma = Series::new(lambda, variance, (0.0, 0.0), ONE);
            assert_same_bits(gamma.integral(start), "series of the gamma distribution");
        }
    }

    #[test]
    fn weights_add_up_to_one() {
        let mut sum = (0.0, 0.0);
        for eight in &RULE {
            for (&weight, &rest) in eight.weights.iter().zip(&eight.rests) {
                sum = dd_add(sum, (weight, rest));
            }
        }
        let e = error(sum, ONE);
        assert!(abs_f64(e) <= 1e-30, "{e:e}");
    }
}

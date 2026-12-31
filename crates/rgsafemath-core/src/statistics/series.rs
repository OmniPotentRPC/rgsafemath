// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Power series of the lower tails of the gamma and beta distributions.
//!
//! - `P(a, x) = x^a (1 + a S) / Gamma(a + 1)` with the factors `f_k = -x`
//! - `I_x(a, b) = x^a (1 + a S) / (a B(a, b))` with the factors `f_k = (k - b) x`
//!
//! Here `S = sum_{n >= 1} r_n / (a + n)` with `r_n = f_1 ... f_n / n!`. A [`Job`] keeps eight
//! terms with consecutive `n` in one vector. A step multiplies each of them by the next eight
//! factors at once and divides by `(n + 1) ... (n + 8)`, which is an exact binary64 number
//! with a stored reciprocal. The sum has a fixed order, so the result has the same bits on
//! every CPU.

use super::Dd;
use super::tail::sum_of_lanes;
use crate::elem::{abs_f64, pow2_normal};
use crate::lanes::packed::{Eight, Four, Job, dispatch};
use crate::lanes::{Lanes, two_sum};
use crate::special::{dd_add, dd_mul};

const TWO_M20: f64 = 1.0 / 1_048_576.0;
const TWO_M72: f64 = f64::from_bits(0x3b70_0000_0000_0000);
const TWO_M90: f64 = f64::from_bits(0x3a50_0000_0000_0000);

/// The numbers `n` of eight terms, with `d = (n + 1) ... (n + 8)` and `1 / d`.
#[repr(C, align(64))]
struct Step {
    n: [f64; 8],
    divisors: [f64; 8],
    reciprocals: [f64; 8],
}

/// The steps up to `n = 96`. The series ends before that.
static STEPS: [Step; 12] = {
    let mut steps = [const {
        Step {
            n: [0.0; 8],
            divisors: [0.0; 8],
            reciprocals: [0.0; 8],
        }
    }; 12];
    let mut i = 0;
    while i < 96 {
        let n = i as u64 + 1;
        // At most 57 bits, the last seven of them zero
        let mut d = 1;
        let mut k = 1;
        while k <= 8 {
            d *= n + k;
            k += 1;
        }
        let step = &mut steps[i / 8];
        step.n[i % 8] = n as f64;
        step.divisors[i % 8] = d as f64;
        step.reciprocals[i % 8] = 1.0 / d as f64;
        i += 1;
    }
    steps
};

/// `1/1!` to `1/8!` as sums of two binary64 numbers.
static INVERSE_FACTORIALS: [[f64; 8]; 2] = [
    [
        1.0,
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5_040.0,
        1.0 / 40_320.0,
    ],
    [
        0.0,
        0.0,
        f64::from_bits(0x3c65_5555_5555_5555),
        f64::from_bits(0x3c45_5555_5555_5555),
        f64::from_bits(0x3c01_1111_1111_1111),
        f64::from_bits(0xbbef_49f4_9f49_f49f),
        f64::from_bits(0x3b6a_01a0_1a01_a01a),
        f64::from_bits(0x3b3a_01a0_1a01_a01a),
    ],
];

/// The factors `f_k` of the terms.
trait Factors {
    /// `f_k` in each lane.
    fn factor<L: Lanes>(&self, k: L) -> (L, L);
    /// `f_(n+1) ... f_(n+8)` in each lane.
    fn next_eight<L: Lanes>(&self, n: L) -> (L, L);
    /// The same in binary64.
    fn next_eight_rounded<L: Lanes>(&self, n: L) -> L;
}

/// `f_k = -x`
#[derive(Clone, Copy)]
struct Power {
    x: f64,
    /// `x^8`
    eighth: Dd,
}

impl Factors for Power {
    #[inline(always)]
    fn factor<L: Lanes>(&self, _: L) -> (L, L) {
        (L::splat(-self.x), L::splat(0.0))
    }
    #[inline(always)]
    fn next_eight<L: Lanes>(&self, _: L) -> (L, L) {
        (L::splat(self.eighth.0), L::splat(self.eighth.1))
    }
    #[inline(always)]
    fn next_eight_rounded<L: Lanes>(&self, _: L) -> L {
        L::splat(self.eighth.0)
    }
}

/// `f_k = (k - b) x`
#[derive(Clone, Copy)]
struct Binomial {
    b: f64,
    x: Dd,
    /// `7 x`
    seven: Dd,
    /// `6 x^2`, `10 x^2` and `12 x^2`
    squares: [Dd; 3],
}

impl Factors for Binomial {
    #[inline(always)]
    fn factor<L: Lanes>(&self, k: L) -> (L, L) {
        let x = (L::splat(self.x.0), L::splat(self.x.1));
        dd_mul(two_sum(k, L::splat(-self.b)), x)
    }

    /// With `t = f_(n+1) f_(n+8)`, the products `f_(n+2) f_(n+7)`, `f_(n+3) f_(n+6)` and
    /// `f_(n+4) f_(n+5)` are `t + 6 x^2`, `t + 10 x^2` and `t + 12 x^2`.
    #[inline(always)]
    fn next_eight<L: Lanes>(&self, n: L) -> (L, L) {
        let first = self.factor(n + L::splat(1.0));
        let last = dd_add(first, (L::splat(self.seven.0), L::splat(self.seven.1)));
        let t = dd_mul(first, last);
        let [p, q, r] = self.squares;
        let p = dd_add(t, (L::splat(p.0), L::splat(p.1)));
        let q = dd_add(t, (L::splat(q.0), L::splat(q.1)));
        let r = dd_add(t, (L::splat(r.0), L::splat(r.1)));
        dd_mul(dd_mul(t, p), dd_mul(q, r))
    }

    #[inline(always)]
    fn next_eight_rounded<L: Lanes>(&self, n: L) -> L {
        let first = (n + L::splat(1.0 - self.b)) * L::splat(self.x.0);
        let t = first * (first + L::splat(self.seven.0));
        let [p, q, r] = self.squares;
        (t * (t + L::splat(p.0))) * ((t + L::splat(q.0)) * (t + L::splat(r.0)))
    }
}

/// The sum `S`.
#[derive(Clone, Copy)]
struct PowerSeries<F> {
    a: f64,
    factors: F,
    /// A lower bound of `1 + a S`, a power of two
    floor: f64,
}

/// `f_1 / 1!`, `f_1 f_2 / 2!` and so on to `f_1 ... f_8 / 8!`.
#[inline(always)]
fn first_terms<E: Eight>(f: (E, E)) -> (E, E) {
    let (mut hi, mut lo) = ([0.0; 8], [0.0; 8]);
    f.0.store(&mut hi);
    f.1.store(&mut lo);
    let f = |k: usize| (hi[k], lo[k]);
    let p2 = dd_mul(f(0), f(1));
    let p3 = dd_mul(p2, f(2));
    let p4 = dd_mul(p2, dd_mul(f(2), f(3)));
    let p5 = dd_mul(p4, f(4));
    let p6 = dd_mul(p4, dd_mul(f(4), f(5)));
    let p7 = dd_mul(p6, f(6));
    let p8 = dd_mul(p6, dd_mul(f(6), f(7)));
    let p = [f(0), p2, p3, p4, p5, p6, p7, p8];
    let hi = [
        p[0].0, p[1].0, p[2].0, p[3].0, p[4].0, p[5].0, p[6].0, p[7].0,
    ];
    let lo = [
        p[0].1, p[1].1, p[2].1, p[3].1, p[4].1, p[5].1, p[6].1, p[7].1,
    ];
    let [c, c_lo] = &INVERSE_FACTORIALS;
    dd_mul((E::load(&hi), E::load(&lo)), (E::load(c), E::load(c_lo)))
}

/// The magnitude of the last lane.
#[inline(always)]
fn last_magnitude<E: Eight>(v: E) -> f64 {
    let [_, high] = v.halves();
    abs_f64(high.array()[3])
}

impl<F: Factors> Job for PowerSeries<F> {
    type Out = Dd;

    /// From the eighth term on, each term is smaller than the one before it, and soon by a
    /// factor of two. So the last one of a vector bounds the rest of the series.
    #[inline(always)]
    fn run<E: Eight>(self) -> Dd {
        let (a, one) = (E::splat(self.a), E::splat(1.0));
        let mut r = first_terms(self.factors.factor(E::load(&STEPS[0].n)));
        let (mut sum, mut rest) = (E::splat(0.0), E::splat(0.0));
        let mut steps = STEPS.iter();
        let mut size = 1.0;
        for step in steps.by_ref() {
            let n = E::load(&step.n);
            // r / (a + n)
            let (d, d_lo) = two_sum(a, n);
            let inverse = one / d;
            let q = r.0 * inverse;
            let left = (-q).fma(d, r.0) + (-q).fma(d_lo, r.1);
            let (s, s_err) = two_sum(sum, q);
            sum = s;
            rest = rest + left.fma(inverse, s_err);
            size = last_magnitude(r.0);
            // The next eight terms
            let (p, p_lo) = dd_mul(r, self.factors.next_eight(n));
            let reciprocal = E::load(&step.reciprocals);
            let q = p * reciprocal;
            let left = (-q).fma(E::load(&step.divisors), p) + p_lo;
            r = (q, left * reciprocal);
            if size <= TWO_M20 * self.floor {
                break;
            }
        }
        // The terms are so small that their low parts do not count.
        let mut r = r.0;
        for step in steps {
            if size <= TWO_M72 * self.floor {
                break;
            }
            let n = E::load(&step.n);
            rest = rest + r / (a + n);
            size = last_magnitude(r);
            r = r * (self.factors.next_eight_rounded(n) * E::load(&step.reciprocals));
        }
        sum_of_lanes(sum, rest)
    }
}

/// `S = sum_{n >= 1} (-x)^n / (n! (a + n))` for `a > 0` and `0 < x <= 13`. The error of
/// `1 + a S` is about `2^-75` of it.
#[inline(always)]
pub(super) fn gamma_series(a: f64, x: f64) -> Dd {
    if x < TWO_M90 {
        return (0.0, 0.0);
    }
    let square = dd_mul((x, 0.0), (x, 0.0));
    let fourth = dd_mul(square, square);
    let factors = Power {
        x,
        eighth: dd_mul(fourth, fourth),
    };
    // 1 + a S >= exp(-x)
    let floor = pow2_normal(-((1.45 * x) as i32) - 1);
    dispatch(PowerSeries { a, factors, floor })
}

/// `S = sum_{n >= 1} x^n / (a + n) prod_{k <= n} (k - b) / k` for `a > 0`, `x <= 1/2` and
/// `b x <= 13`. The error of `1 + a S` is about `2^-75` of it.
#[inline(always)]
pub(super) fn beta_series(a: f64, b: f64, x: Dd) -> Dd {
    if x.0 * b.max(1.0) < TWO_M90 {
        return (0.0, 0.0);
    }
    let square = dd_mul(x, x);
    let factors = Binomial {
        b,
        x,
        seven: dd_mul((7.0, 0.0), x),
        squares: [
            dd_mul((6.0, 0.0), square),
            dd_mul((10.0, 0.0), square),
            dd_mul((12.0, 0.0), square),
        ],
    };
    // 1 + a S >= min(1, (1 - x)^(b - 1)) >= 4^(-b x)
    let floor = pow2_normal(-((2.0 * b * x.0) as i32) - 1);
    dispatch(PowerSeries { a, factors, floor })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::packed::testing::{Bits, on_every_isa};
    use crate::special::dd_div;

    /// The sum term by term in double-double.
    fn plain(a: f64, f: impl Fn(f64) -> Dd) -> Dd {
        let (mut r, mut sum) = ((1.0, 0.0), (0.0, 0.0));
        for n in 1..200 {
            let n = f64::from(n);
            r = dd_mul(r, dd_div(f(n), (n, 0.0)));
            sum = dd_add(sum, dd_div(r, two_sum(a, n)));
        }
        sum
    }

    /// The difference of two sums, divided by `1 + a S`.
    fn error(a: f64, got: Dd, want: Dd) -> f64 {
        let (d, d_lo) = dd_add(got, (-want.0, -want.1));
        let (value, _) = dd_add((1.0, 0.0), dd_mul((a, 0.0), want));
        a * (d + d_lo) / value
    }

    fn uniform(bits: &mut Bits) -> f64 {
        (bits.next() >> 11) as f64 / 9_007_199_254_740_992.0
    }

    /// A parameter below 12. Every second one is small.
    fn parameter(bits: &mut Bits, i: u32) -> f64 {
        let u = uniform(bits);
        12.0 * if i.is_multiple_of(2) {
            u
        } else {
            u * u * u * u * u * u
        }
    }

    /// `x` or `b x`, up to a little above the mean.
    fn argument(bits: &mut Bits, a: f64) -> f64 {
        uniform(bits) * (a + 1.0).max(3.0)
    }

    #[test]
    fn eight_terms_at_a_time_give_the_sum_of_single_terms() {
        const TWO_M70: f64 = TWO_M72 * 4.0;
        let mut bits = Bits(0x7365_7269);
        for i in 0..400 {
            let a = parameter(&mut bits, i);
            let x = argument(&mut bits, a);
            let e = error(a, gamma_series(a, x), plain(a, |_| (-x, 0.0)));
            assert!(abs_f64(e) <= TWO_M70, "gamma, a = {a}, x = {x}: {e:e}");

            let u = uniform(&mut bits);
            let x = if i % 3 == 0 { 0.5 } else { 0.5 * u };
            let mut b = argument(&mut bits, a) / x;
            if i % 5 == 0 {
                b = f64::from((b as u32).max(1));
            }
            let f = |k| dd_mul(two_sum(k, -b), (x, 0.0));
            let e = error(a, beta_series(a, b, (x, 0.0)), plain(a, f));
            assert!(abs_f64(e) <= TWO_M70, "beta, {a}, {b}, {x}: {e:e}");

            // For b x <= 3 there is no limit to a.
            let (a, b) = (1e3 * a, argument(&mut bits, 0.0) / x);
            let f = |k| dd_mul(two_sum(k, -b), (x, 0.0));
            let e = error(a, beta_series(a, b, (x, 0.0)), plain(a, f));
            assert!(abs_f64(e) <= TWO_M70, "beta, {a}, {b}, {x}: {e:e}");
        }
    }

    #[test]
    fn tiny_arguments_leave_the_first_term() {
        for x in [1e-300, 1e-200, 1e-30, 1e-28, 1e-27, 1e-25, 1e-20] {
            let (s, _) = gamma_series(1.5, x);
            assert!(abs_f64(s + x / 2.5) <= 1e-27 + x * 2.0 * x, "x = {x}: {s}");
            let (s, _) = beta_series(1.5, 0.25, (x, 0.0));
            assert!(abs_f64(s - 0.3 * x) <= 1e-27 + x * 2.0 * x, "x = {x}: {s}");
        }
    }

    fn assert_same_bits<F: Factors + Copy>(series: PowerSeries<F>, what: &str) {
        let results = on_every_isa(series);
        let (hi, lo) = results[0].1;
        for (isa, got) in results {
            let same = got.0.to_bits() == hi.to_bits() && got.1.to_bits() == lo.to_bits();
            assert!(same, "{what} on {isa}: {got:?} for {hi:e}, {lo:e}");
        }
    }

    #[test]
    fn every_vector_width_gives_the_same_bits() {
        let mut bits = Bits(0x6569_6768);
        for i in 0..200 {
            let a = parameter(&mut bits, i);
            let x = uniform(&mut bits);
            let floor = pow2_normal(-((i % 20) as i32));
            let square = dd_mul((9.0 * x, 0.0), (9.0 * x, 0.0));
            let fourth = dd_mul(square, square);
            let factors = Power {
                x: 9.0 * x,
                eighth: dd_mul(fourth, fourth),
            };
            assert_same_bits(PowerSeries { a, factors, floor }, "gamma");
            let share = (0.5 * x, 1e-17 * x);
            let square = dd_mul(share, share);
            let factors = Binomial {
                b: 20.0 * uniform(&mut bits),
                x: share,
                seven: dd_mul((7.0, 0.0), share),
                squares: [6.0, 10.0, 12.0].map(|c| dd_mul((c, 0.0), square)),
            };
            assert_same_bits(PowerSeries { a, factors, floor }, "beta");
        }
    }
}

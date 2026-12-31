// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Running sums of numbers and products that keep what each operation rounds away.
//!
//! [`Acc`] holds a rounded sum `s` and the sum `c` of the errors of its additions and
//! multiplications, which are binary64 numbers themselves (Ogita, Rump and Oishi, SIAM J.
//! Sci. Comput. 26, 2005). `s + c` is about as good as a sum in twice the precision.
//!
//! # The certificate
//!
//! With `CERT`, a third sum `g` holds the magnitudes of all terms that went into `c`. The
//! exact sum then differs from `s + c` by the rounding of `c` alone. No term passes through
//! more than `m + 12` additions when a lane takes `m` terms and at most five merges follow,
//! so with `u = 2^-53` the difference is below `(m + 12) u (1 + 2^-11) g`, plus what
//! products next to the smallest numbers lose. If both ends of that interval round to the
//! same number, it is the exact sum, correctly rounded.

use super::packed::{Eight, Four, Job, dispatch};
use super::{Lanes, two_sum};

/// A running sum in every lane.
#[derive(Clone, Copy)]
pub struct Acc<L, const CERT: bool> {
    s: L,
    c: L,
    g: L,
}

impl<L: Lanes, const CERT: bool> Acc<L, CERT> {
    /// The sum of one number. An infinity has no error, so its sum has the error NaN, as in
    /// all other sums with a term that is not finite.
    #[inline(always)]
    pub fn new(x: L) -> Self {
        Self {
            s: x,
            c: x + -x,
            g: L::splat(0.0),
        }
    }

    /// The sum of the one product `a * b`.
    #[inline(always)]
    pub fn product(a: L, b: L) -> Self {
        let (s, c) = a.two_prod(b);
        Self { s, c, g: c.abs() }
    }

    /// The sum of the one product `(hi + lo) * b`.
    #[inline(always)]
    pub fn product3((hi, lo): (L, L), b: L) -> Self {
        let s = hi * b;
        let c = lo.fma(b, hi.fma(b, -s));
        Self { s, c, g: c.abs() }
    }

    #[allow(clippy::should_implement_trait)]
    #[inline(always)]
    pub fn add(self, x: L) -> Self {
        let (s, e) = two_sum(self.s, x);
        let c = self.c + e;
        if CERT {
            let g = self.g + e.abs();
            return Self { s, c, g };
        }
        Self { s, c, g: self.g }
    }

    /// Adds `a * b`.
    #[inline(always)]
    pub fn add_product(self, a: L, b: L) -> Self {
        if CERT {
            let (h, lost) = a.two_prod(b);
            let (s, e) = two_sum(self.s, h);
            let e = e + lost;
            let (c, g) = (self.c + e, self.g + e.abs());
            return Self { s, c, g };
        }
        let s = self.s + a * b;
        let z = s - self.s;
        // One operation for the errors of the product and of its half of the addition.
        let e = (self.s - (s - z)) + a.fma(b, -z);
        Self {
            s,
            c: self.c + e,
            g: self.g,
        }
    }

    /// Adds `(hi + lo) * b`, where `hi + lo` is an exact product.
    #[inline(always)]
    pub fn add_product3(self, (hi, lo): (L, L), b: L) -> Self {
        let h = hi * b;
        if CERT {
            let (s, e) = two_sum(self.s, h);
            let lost = lo.fma(b, hi.fma(b, -h));
            let e = e + lost;
            // `lost` is rounded once more than the errors of the other sums.
            let (c, g) = (self.c + e, self.g + (e.abs() + lost.abs()));
            return Self { s, c, g };
        }
        let s = self.s + h;
        let z = s - self.s;
        let e = (self.s - (s - z)) + lo.fma(b, hi.fma(b, -z));
        Self {
            s,
            c: self.c + e,
            g: self.g,
        }
    }

    /// Adds `x` when neither this sum nor any term added to it is negative.
    ///
    /// Uses Dekker's fast two-sum assuming the running sum is at least as large as `x`.
    /// Whenever `x > self.s`, the running sum at least doubles, so the geometric series of
    /// missed half-ulps stays below `2 u` of the final sum.
    #[inline(always)]
    pub fn add_upward(self, x: L) -> Self {
        let s = self.s + x;
        let c = self.c + (x - (s - self.s));
        Self { s, c, g: self.g }
    }

    /// Adds `a * b` when neither this sum nor any product added to it is negative.
    ///
    /// It takes the sum for the larger operand of the addition. Where the product is larger,
    /// the error may miss `u` of that product, but there the sum at least doubles, so that
    /// all of these together stay below `2 u` of the final sum.
    #[inline(always)]
    pub fn add_product_upward(self, a: L, b: L) -> Self {
        let s = self.s + a * b;
        let c = self.c + a.fma(b, -(s - self.s));
        Self { s, c, g: self.g }
    }

    #[inline(always)]
    pub fn merge(self, other: Self) -> Self {
        let (s, e) = two_sum(self.s, other.s);
        let c = (self.c + other.c) + e;
        if CERT {
            let g = (self.g + other.g) + e.abs();
            return Self { s, c, g };
        }
        Self { s, c, g: self.g }
    }

    /// The compensated sum.
    #[inline(always)]
    pub fn value(self) -> L {
        self.s + self.c
    }

    /// Raw `(sum, comp)` lane pair.
    #[inline(always)]
    pub fn raw_parts(self) -> (L, L) {
        (self.s, self.c)
    }

    /// Construct an uncertified accumulator from raw `(sum, comp)` lanes.
    #[inline(always)]
    pub fn from_raw(s: L, c: L) -> Self {
        Self {
            s,
            c,
            g: L::splat(0.0),
        }
    }
}

impl<F: Four, const CERT: bool> Acc<F, CERT> {
    /// The sums of the single lanes.
    #[inline(always)]
    pub fn numbers(self) -> [Acc<f64, CERT>; 4] {
        let ([s0, s1, s2, s3], [c0, c1, c2, c3]) = (self.s.array(), self.c.array());
        let [g0, g1, g2, g3] = if CERT { self.g.array() } else { [0.0; 4] };
        [
            Acc {
                s: s0,
                c: c0,
                g: g0,
            },
            Acc {
                s: s1,
                c: c1,
                g: g1,
            },
            Acc {
                s: s2,
                c: c2,
                g: g2,
            },
            Acc {
                s: s3,
                c: c3,
                g: g3,
            },
        ]
    }

    /// The sum over the four lanes.
    #[inline(always)]
    pub fn fold4(self) -> Acc<f64, CERT> {
        let [a, b, c, d] = self.numbers();
        a.merge(c).merge(b.merge(d))
    }

    /// The sum of four vectors, given by their fields.
    #[inline(always)]
    fn merge4([s0, s1, s2, s3]: [F; 4], [c0, c1, c2, c3]: [F; 4], g: [F; 4]) -> Self {
        let [g0, g1, g2, g3] = g;
        let a = Self {
            s: s0,
            c: c0,
            g: g0,
        }
        .merge(Self {
            s: s1,
            c: c1,
            g: g1,
        });
        let b = Self {
            s: s2,
            c: c2,
            g: g2,
        }
        .merge(Self {
            s: s3,
            c: c3,
            g: g3,
        });
        a.merge(b)
    }
}

impl<E: Eight, const CERT: bool> Acc<E, CERT> {
    #[inline(always)]
    fn halves(self) -> [Acc<E::Half, CERT>; 2] {
        let ([s0, s1], [c0, c1]) = (self.s.halves(), self.c.halves());
        let [g0, g1] = if CERT { self.g.halves() } else { [s0, s1] };
        [
            Acc {
                s: s0,
                c: c0,
                g: g0,
            },
            Acc {
                s: s1,
                c: c1,
                g: g1,
            },
        ]
    }

    /// The sums of lanes `k` and `k + 4`.
    #[inline(always)]
    fn half(self) -> Acc<E::Half, CERT> {
        let [a, b] = self.halves();
        a.merge(b)
    }

    /// The sum over the eight lanes.
    #[inline(always)]
    pub fn fold8(self) -> Acc<f64, CERT> {
        self.half().fold4()
    }

    /// The sum over the eight lanes for each of four vectors.
    #[inline(always)]
    pub fn fold8_each([a, b, c, d]: [Self; 4]) -> Acc<E::Half, CERT> {
        let (a, b, c, d) = (a.half(), b.half(), c.half(), d.half());
        let s = E::Half::transpose([a.s, b.s, c.s, d.s]);
        let e = E::Half::transpose([a.c, b.c, c.c, d.c]);
        let g = if CERT {
            E::Half::transpose([a.g, b.g, c.g, d.g])
        } else {
            s
        };
        Acc::merge4(s, e, g)
    }

    /// The sums of the three columns of eight packed rows, then one without a meaning.
    #[inline(always)]
    pub(crate) fn fold8_rows([p, q, r]: [Self; 3]) -> Acc<E::Half, CERT> {
        let ([p0, p1], [q0, q1], [r0, r1]) = (p.halves(), q.halves(), r.halves());
        // Rows `i` and `i + 4` together, which leaves four packed rows.
        let (a, b, c) = (p0.merge(q1), p1.merge(r0), q0.merge(r1));
        let s = E::Half::split([a.s, b.s, c.s]);
        let e = E::Half::split([a.c, b.c, c.c]);
        let g = if CERT {
            E::Half::split([a.g, b.g, c.g])
        } else {
            s
        };
        Acc::merge4(s, e, g)
    }
}

impl<const CERT: bool> Acc<f64, CERT> {
    /// The rounded sum and the sum of its errors.
    #[inline(always)]
    pub fn parts(self) -> (f64, f64) {
        (self.s, self.c)
    }
}

#[cfg(test)]
impl<const CERT: bool> Acc<f64, CERT> {
    pub(crate) fn bits(self) -> [u64; 3] {
        [self.s.to_bits(), self.c.to_bits(), self.g.to_bits()]
    }
}

impl<L: Lanes> Acc<L, false> {
    /// Adds the product `(a + a_lo) * (b + b_lo)` of two double-double numbers, without
    /// `a_lo * b_lo`, which is below `u^2` of it.
    #[inline(always)]
    pub(crate) fn add_dd_product(self, (a, a_lo): (L, L), (b, b_lo): (L, L)) -> Self {
        let s = self.s + a * b;
        let z = s - self.s;
        // As in `add_product`, and then the two small products.
        let e = (self.s - (s - z)) + a.fma(b, -z);
        let e = a.fma(b_lo, a_lo.fma(b, e));
        Self {
            s,
            c: self.c + e,
            g: self.g,
        }
    }
}

impl<L: Lanes> Acc<L, true> {
    /// Two numbers and the bound that the certificate of this module gives for the difference
    /// between their sum and the exact sum. `terms` bounds the number of terms in a lane, and
    /// `tiny` is an [`underflow`].
    #[inline(always)]
    pub(crate) fn bounded_parts(self, terms: usize, tiny: f64) -> [L; 3] {
        const U: f64 = f64::EPSILON / 2.0;
        // Four units more than the errors need cover the rounding of `ends`.
        let units = (terms as f64 + 16.0) * (1.0 + 1.0 / 1024.0);
        let bound = L::splat(units * U) * self.g + L::splat(tiny);
        [self.s, self.c, bound]
    }

    /// Both ends of the interval that [`Acc::bounded_parts`] gives, rounded. If they are the same
    /// number and not zero, it is the exact sum, correctly rounded.
    #[inline(always)]
    pub fn ends(self, terms: usize, tiny: f64) -> [L; 2] {
        let [s, c, bound] = self.bounded_parts(terms, tiny);
        [s + (c - bound), s + (c + bound)]
    }
}

impl<E: Eight> Acc<E, true> {
    /// [`Acc::is_zero`] for each lane.
    #[inline(always)]
    pub fn zeros(self) -> [bool; 8] {
        let mut parts = [[0.0; 8]; 3];
        self.s.store(&mut parts[0]);
        self.c.store(&mut parts[1]);
        self.g.store(&mut parts[2]);
        let mut zeros = [true; 8];
        for part in parts {
            for (zero, x) in zeros.iter_mut().zip(part) {
                *zero &= x == 0.0;
            }
        }
        zeros
    }
}
impl Acc<f64, true> {
    /// The exact sum, correctly rounded, unless it is zero or the certificate of this module
    /// fails, see [`Acc::ends`].
    #[inline(always)]
    pub fn rounded(self, terms: usize, tiny: f64) -> Option<f64> {
        let [low, high] = self.ends(terms, tiny);
        (low == high && low != 0.0).then_some(low)
    }

    /// Whether [`value`](Self::value) is the exact sum, correctly rounded, because nothing was
    /// lost in the sum of the errors. `smallest` is the smallest magnitude of all numbers in
    /// the sum but zeros. There must be no products.
    ///
    /// The errors are multiples of the last place of the smallest number. As long as their
    /// magnitudes add up to less than that number, no sum of them needs more than 53 bits.
    #[inline(always)]
    pub fn has_exact_errors(self, smallest: f64) -> bool {
        self.g < smallest
    }

    /// Whether the sum is zero and nothing was rounded away. The exact sum is then zero as
    /// well, unless a product came near the smallest numbers.
    #[inline(always)]
    pub fn is_zero(self) -> bool {
        self.s == 0.0 && self.c == 0.0 && self.g == 0.0
    }
}

/// A bound on what `products` products lose because their errors are no binary64 numbers.
///
/// Next to the smallest numbers each operation is off by up to `2^-1075`. In a product of
/// three, the third factor multiplies the error of the first two, and `third` is at least the
/// magnitude of every third factor. The bound is far above these errors, and so far below
/// ordinary results that it does not matter there. It stays a normal number, because some
/// CPUs are slow when they compute a subnormal one.
#[inline(always)]
pub fn underflow(products: usize, third: f64) -> f64 {
    const SCALE: f64 = f64::from_bits((1023 - 1010) << 52);
    products as f64 * (2.0 + third) * SCALE
}

/// Below this many rows or numbers, a sum can take them one by one.
pub const ONE_BY_ONE: usize = 16;

/// An upper bound of the number of terms in a lane, for `n` rows or numbers.
#[inline(always)]
pub fn per_lane(n: usize) -> usize {
    ONE_BY_ONE + n / 8
}

/// The last eight items, if blocks of eight leave any item out, and how many those are.
#[inline(always)]
pub(crate) fn left_out<T>(items: &[T]) -> Option<(&[T; 8], usize)> {
    match (items.len() % 8, items.last_chunk()) {
        (1.., Some(last)) => Some((last, items.len() % 8)),
        _ => None,
    }
}

/// Sum of eight numbers or more. The blocks of eight go to two running sums in turn.
#[derive(Clone, Copy)]
pub(crate) struct Sum<'a, const CERT: bool>(pub(crate) &'a [f64]);

impl<const CERT: bool> Job for Sum<'_, CERT> {
    type Out = Acc<f64, CERT>;
    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        let (blocks, _) = self.0.as_chunks();
        let tail = left_out(self.0);
        let mut even = Acc::new(E::load(&blocks[0]));
        let mut odd = Acc::new(match (blocks.get(1), tail) {
            (Some(block), _) => E::load(block),
            (None, Some((last, k))) => E::load(last).and(E::last(k)),
            (None, None) => return even.fold8(),
        });
        if blocks.len() > 1 {
            let (pairs, single) = blocks[2..].as_chunks::<2>();
            for [a, b] in pairs {
                even = even.add(E::load(a));
                odd = odd.add(E::load(b));
            }
            if let [a] = single {
                even = even.add(E::load(a));
            }
            if let Some((last, k)) = tail {
                let last = E::load(last).and(E::last(k));
                if single.is_empty() {
                    even = even.add(last);
                } else {
                    odd = odd.add(last);
                }
            }
        }
        even.merge(odd).fold8()
    }
}

/// The sum of `x`. A lane has at most [`per_lane`] terms.
#[inline(always)]
pub(crate) fn sum<const CERT: bool>(x: &[f64]) -> Acc<f64, CERT> {
    if x.len() >= 8 {
        return dispatch(Sum(x));
    }
    let Some((&first, others)) = x.split_first() else {
        return Acc::new(0.0);
    };
    let mut sum = Acc::new(first);
    for &x in others {
        sum = sum.add(x);
    }
    sum
}

/// Dot product of two slices with the same length.
#[derive(Clone, Copy)]
struct Dot<'a>(&'a [f64], &'a [f64]);

impl Job for Dot<'_> {
    type Out = Acc<f64, true>;
    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        let Self(x, y) = self;
        if x.len() < 8 {
            let mut sum = Acc::new(0.0);
            for (&x, &y) in x.iter().zip(y) {
                sum = sum.add_product(x, y);
            }
            return sum;
        }
        let ((xs, _), (ys, _)) = (x.as_chunks::<8>(), y.as_chunks::<8>());
        let ((xs, last_x), (ys, last_y)) = (xs.as_chunks::<2>(), ys.as_chunks::<2>());
        let mut even = Acc::new(E::splat(0.0));
        let mut odd = even;
        for ([x, next_x], [y, next_y]) in xs.iter().zip(ys) {
            even = even.add_product(E::load(x), E::load(y));
            odd = odd.add_product(E::load(next_x), E::load(next_y));
        }
        if let ([x], [y]) = (last_x, last_y) {
            even = even.add_product(E::load(x), E::load(y));
        }
        if let (Some((x, k)), Some((y, _))) = (left_out(x), left_out(y)) {
            odd = odd.add_product(E::load(x).and(E::last(k)), E::load(y));
        }
        even.merge(odd).fold8()
    }
}

/// `x . y` for slices with the same length. A lane has at most [`per_lane`] terms.
#[inline(always)]
pub(crate) fn dot(x: &[f64], y: &[f64]) -> Acc<f64, true> {
    dispatch(Dot(x, y))
}

/// Whether any two factors of a dot product are both no zeros.
#[derive(Clone, Copy)]
struct HasProduct<'a>(&'a [f64], &'a [f64]);

impl Job for HasProduct<'_> {
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(self) -> bool {
        let Self(x, y) = self;
        for (x, y) in x.chunks(64).zip(y.chunks(64)) {
            let mut any = 0;
            for (x, y) in x.iter().zip(y) {
                // Shifts leave out the sign. This does not depend on how the CPU compares
                // subnormal numbers.
                any |= u64::from((x.to_bits() << 1 != 0) & (y.to_bits() << 1 != 0));
            }
            if any != 0 {
                return true;
            }
        }
        false
    }
}

/// Whether `x . y` has a product of two numbers that are not zero. Only then can the exact sum
/// be anything but zero.
#[inline(always)]
pub(crate) fn has_product(x: &[f64], y: &[f64]) -> bool {
    dispatch(HasProduct(x, y))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::packed::testing::{Bits, on_every_isa};
    use crate::repro::ReproAcc;

    /// Eight lanes of products, folded in every way.
    #[derive(Clone, Copy)]
    struct Folds<'a, const CERT: bool> {
        a: &'a [[f64; 8]],
        b: &'a [[f64; 8]],
        c: &'a [[f64; 8]],
    }

    impl<const CERT: bool> Job for Folds<'_, CERT> {
        type Out = [Acc<f64, CERT>; 13];
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let zero = Acc::new(E::splat(0.0));
            let (mut sum, mut two, mut three) = (zero, zero, zero);
            for ((a, b), c) in self.a.iter().zip(self.b).zip(self.c) {
                let (a, b, c) = (E::load(a), E::load(b), E::load(c));
                sum = sum.add(a);
                two = two.add_product(a, b);
                three = three.add_product3(a.two_prod(b), c);
            }
            let [x, y, z, _] = Acc::fold8_rows([sum, two, three]).numbers();
            let [p, q, r, t] = Acc::fold8_each([sum, two, three, zero]).numbers();
            let both = sum.merge(two);
            [
                sum.fold8(),
                two.fold8(),
                three.fold8(),
                both.fold8(),
                x,
                y,
                z,
                p,
                q,
                r,
                t,
                Acc::product(E::splat(1.1), E::splat(1.3)).fold8(),
                Acc::product3(E::splat(1.1).two_prod(E::splat(1.3)), E::splat(1.7)).fold8(),
            ]
        }
    }

    fn exact(terms: impl Iterator<Item = [f64; 3]>) -> f64 {
        let mut acc = ReproAcc::new();
        for [a, b, c] in terms {
            let (hi, lo) = crate::eft::two_prod_fma(a, b);
            acc.add_prod(hi, c);
            acc.add_prod(lo, c);
        }
        acc.finalize()
    }

    fn data(bits: &mut Bits, blocks: usize, spread: u64) -> [alloc::vec::Vec<[f64; 8]>; 3] {
        core::array::from_fn(|_| {
            (0..blocks)
                .map(|_| core::array::from_fn(|_| bits.number(spread)))
                .collect()
        })
    }

    fn same<const CERT: bool>(a: &[Acc<f64, CERT>; 13], b: &[Acc<f64, CERT>; 13]) -> bool {
        a.iter().zip(b).all(|(a, b)| a.bits() == b.bits())
    }

    #[test]
    fn every_isa_returns_the_same_sums_and_errors() {
        let mut bits = Bits(1);
        for blocks in 0..40 {
            for spread in [0, 3, 40, 300] {
                let [a, b, c] = data(&mut bits, blocks, spread);
                let (a, b, c) = (&a[..], &b[..], &c[..]);
                let plain = on_every_isa(Folds::<false> { a, b, c });
                let certified = on_every_isa(Folds::<true> { a, b, c });
                for (isa, sums) in &plain[1..] {
                    assert!(same(sums, &plain[0].1), "{isa}, {blocks} blocks");
                }
                for (isa, sums) in &certified[1..] {
                    assert!(same(sums, &certified[0].1), "{isa}, {blocks} blocks");
                }
            }
        }
    }

    /// Each remainder of sixteen, and a mask for the numbers that one block has counted already.
    #[test]
    fn a_dot_product_has_the_same_bits_on_every_isa() {
        let mut bits = Bits(4);
        for n in (0..70_usize).chain([200, 201, 1023]) {
            for spread in [0, 3, 40, 300] {
                let [x, y, _] = data(&mut bits, n.div_ceil(8), spread);
                let (x, y) = (&x.as_flattened()[..n], &y.as_flattened()[..n]);
                let dots = on_every_isa(Dot(x, y));
                for (isa, dot) in &dots {
                    assert_eq!(dot.bits(), dots[0].1.bits(), "{isa}, {n} products");
                }
                let want = exact(x.iter().zip(y).map(|(&x, &y)| [x, y, 1.0]));
                if let Some(got) = dot(x, y).rounded(per_lane(n), underflow(n, 0.0)) {
                    assert_eq!(got.to_bits(), want.to_bits(), "{n} products");
                }
            }
        }
    }

    #[test]
    fn a_product_of_two_numbers_is_found_at_any_place() {
        let tiny = f64::from_bits(1);
        for n in [0, 1, 7, 8, 9, 63, 64, 65, 130] {
            let (mut x, mut y) = (alloc::vec![0.0; n], alloc::vec![-0.0; n]);
            for i in 0..n {
                (x[i], y[i]) = if i % 2 == 0 { (1.0, -0.0) } else { (0.0, tiny) };
            }
            let on_all = |x: &[f64], y: &[f64], want: bool| {
                assert_eq!(has_product(x, y), want);
                for (isa, got) in on_every_isa(HasProduct(x, y)) {
                    assert_eq!(got, want, "{isa}, {n} products");
                }
            };
            on_all(&x, &y, false);
            for i in 0..n {
                let before = (x[i], y[i]);
                (x[i], y[i]) = (-tiny, tiny);
                on_all(&x, &y, true);
                (x[i], y[i]) = before;
            }
        }
    }

    /// The certificate may refuse a sum, but it must not pass a wrong one. Without heavy
    /// cancellation it refuses little more than exact ties.
    #[test]
    fn a_certified_sum_is_the_exact_sum_rounded_once() {
        let mut bits = Bits(2);
        let (mut passed, mut all) = (0, 0);
        for case in 0..4000 {
            let blocks = 1 + case % 23;
            let [mut a, mut b, mut c] = data(&mut bits, blocks, [0, 2, 30, 330][case % 4]);
            let half = blocks / 2;
            let cancels = case % 3 == 0 && half > 0;
            if cancels {
                // Each product of the second half cancels one of the first, but for the last
                // bit of a factor.
                for i in half..2 * half {
                    (a[i], c[i]) = (a[i - half], c[i - half]);
                    b[i] = b[i - half].map(|x| -x.next_up());
                }
            }
            let flat = |k: usize| (a[k / 8][k % 8], b[k / 8][k % 8], c[k / 8][k % 8]);
            let n = 8 * blocks;
            let sums = on_every_isa(Folds::<true> {
                a: &a,
                b: &b,
                c: &c,
            })[0]
                .1;
            let third: f64 = c.as_flattened().iter().map(|c| c.abs()).sum();
            let want = [
                exact((0..n).map(|k| [flat(k).0, 1.0, 1.0])),
                exact((0..n).map(|k| [flat(k).0, flat(k).1, 1.0])),
                exact((0..n).map(|k| [flat(k).0, flat(k).1, flat(k).2])),
            ];
            let tiny = [0.0, underflow(n, 0.0), underflow(n, third)];
            for k in 0..3 {
                let got = sums[k].rounded(blocks, tiny[k]);
                if let Some(got) = got {
                    assert_eq!(got.to_bits(), want[k].to_bits(), "case {case}, sum {k}");
                }
                if !cancels {
                    all += 1;
                    passed += usize::from(got.is_some());
                }
            }
        }
        assert!(passed > all * 19 / 20, "{passed} of {all}");
    }

    /// Products whose errors are below the smallest number. The certificate must not take the
    /// lost part for zero.
    #[test]
    fn the_certificate_sees_lost_products() {
        let tiny = f64::from_bits((1023 - 540) << 52);
        let (hi, lo) = crate::eft::two_prod_fma(tiny * 1.5, tiny * 1.25);
        assert_eq!((hi, lo), (0.0, 0.0));
        let big = f64::from_bits((1023 + 900) << 52);
        let sum = Acc::<f64, true>::new(0.0).add_product3((hi, lo), big);
        assert!(sum.is_zero());
        assert_eq!(sum.rounded(1, underflow(1, big)), None);
        let one = Acc::<f64, true>::new(1.0).add_product3((hi, lo), big);
        // 1.875 * 2^-180 is far below the last bit of 1.
        assert_eq!(one.rounded(1, underflow(1, big)), Some(1.0));
        let next = Acc::<f64, true>::new(tiny).add_product3((hi, lo), big);
        // Here the lost product is larger than the sum itself.
        assert_eq!(next.rounded(1, underflow(1, big)), None);
    }

    #[test]
    fn a_sum_that_is_not_finite_has_no_certificate() {
        for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let sum = Acc::<f64, true>::new(1.0).add(x).add(2.0);
            assert_eq!(sum.rounded(3, 0.0), None);
            let (got, want) = (sum.parts().0, 1.0 + x + 2.0);
            assert!(got == want || (got.is_nan() && want.is_nan()));
        }
        let over = Acc::<f64, true>::new(f64::MAX).add(f64::MAX).add(-f64::MAX);
        assert_eq!(over.rounded(3, 0.0), None);
    }

    /// In the worst case each product is a little larger than the sum before it.
    #[test]
    fn an_upward_sum_stays_within_two_units() {
        let mut bits = Bits(3);
        for case in 0..20_000 {
            let mut sum = Acc::<f64, false>::new(0.0);
            let mut exact = ReproAcc::new();
            let mut plain = 0.0f64;
            for _ in 0..1 + case % 30 {
                let a = bits.number(1).abs();
                let b = (plain + bits.number(2).abs()) * (1.0 + bits.number(1).abs() / 8.0);
                sum = sum.add_product_upward(a, b);
                exact.add_prod(a, b);
                plain += a * b;
            }
            let want = exact.finalize();
            assert!((sum.value() - want).abs() <= 1.5 * f64::EPSILON * want);
        }
    }
}

// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! `A B` and `C - A B` for small matrices, with a certificate for the rounding of each output.
//!
//! For a few rows and columns, what [`certified`](super::certified) prepares takes longer than its
//! sums. Here a first loop adds up the magnitudes of the products of each output. They give the
//! power of two at which its [`Raised`] sum starts, however far apart the entries are, and nothing
//! else has to be known.
//!
//! If the two ends of a sum differ, the last digits of the entries tell whether it has an error at
//! all. That is how zeros and ties get their certificates. If this does not help, the sum starts
//! again with three parts, and so do all sums after it. What is left after that needs one of the
//! ways for products of any size.

use super::certified::{POWER, inverse_digits};
use super::is_nonzero;
use crate::lanes::Lanes;
use crate::lanes::packed::{Eight, Four, Job, dispatch, fused};
use crate::lanes::raised::{Errors, Raised, Scale};
use core::mem::MaybeUninit;

/// The largest number of rows, of inner indices and of columns.
const MOST: usize = 32;

/// The largest number of products. With more of them, preparations pay.
const MOST_PRODUCTS: usize = 32 * 32 * 32;

/// `2^-400`. The product of two numbers that are not smaller is far above the smallest numbers.
const TINY: f64 = f64::from_bits((1023 - 400) << 52);

/// `A B` with each output correctly rounded. If the matrices are not small, if an entry is not
/// finite, or if an output is not certain, the result is `false`. Then some outputs may have been
/// written, but only if all entries are finite.
pub(crate) fn product((a, b): (&[f64], &[f64]), sizes: [usize; 3], out: &mut [f64]) -> bool {
    is_small(sizes) && dispatch(Small(Terms::new((a, b, None), sizes), out))
}

/// `C - A B` in the same way as [`product`].
pub(super) fn residual(
    (a, b, c): (&[f64], &[f64], &[f64]),
    sizes: [usize; 3],
    out: &mut [f64],
) -> bool {
    is_small(sizes) && dispatch(Small(Terms::new((a, b, Some(c)), sizes), out))
}

fn is_small([m, k, n]: [usize; 3]) -> bool {
    (2..=MOST).contains(&k)
        && (1..=MOST).contains(&m)
        && (1..=MOST).contains(&n)
        && m * k * n <= MOST_PRODUCTS
        // A single row or column of outputs cannot keep the CPU busy for long.
        && k <= 4 * (m + n)
        && fused()
}

/// The outputs are `sign (A B - C)`, for `m` rows, `k` inner indices and `n` columns.
#[derive(Clone, Copy)]
struct Terms<'a> {
    a: &'a [f64],
    b: &'a [f64],
    c: Option<&'a [f64]>,
    sign: f64,
    sizes: [usize; 3],
}

impl<'a> Terms<'a> {
    /// For `A B`, or for `C - A B`.
    fn new((a, b, c): (&'a [f64], &'a [f64], Option<&'a [f64]>), sizes: [usize; 3]) -> Self {
        let sign = if c.is_some() { -1.0 } else { 1.0 };
        Self {
            a,
            b,
            c,
            sign,
            sizes,
        }
    }
}

/// Up to `N` values. The others are never written, which saves time. So does the lack of functions
/// that return some values: they would copy all of the memory.
struct Few<T, const N: usize> {
    values: [MaybeUninit<T>; N],
    len: usize,
}

impl<T: Copy, const N: usize> Few<T, N> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            values: [MaybeUninit::uninit(); N],
            len: 0,
        }
    }

    /// Adds as many of the values as there is room for.
    #[inline(always)]
    fn extend(&mut self, values: impl Iterator<Item = T>) {
        for (to, value) in self.values[self.len..].iter_mut().zip(values) {
            to.write(value);
            self.len += 1;
        }
    }

    #[inline(always)]
    fn push(&mut self, value: T) {
        self.values[self.len].write(value);
        self.len += 1;
    }

    #[inline(always)]
    fn values(&self) -> &[T] {
        // Safety: every value was written before it was counted.
        unsafe { core::slice::from_raw_parts(self.values.as_ptr().cast(), self.len) }
    }
}

/// Copies the operands without the inner indices that meet only zeros, and returns how many are
/// left. If all of them are, there is no copy.
#[inline(never)]
fn copy_live(
    &Terms { a, b, sizes, .. }: &Terms,
    live_a: &mut Few<f64, { MOST * MOST }>,
    live_b: &mut Few<f64, { MOST * MOST }>,
) -> usize {
    let [_, k, n] = sizes;
    let mut live = Few::<usize, MOST>::new();
    for t in 0..k {
        if a[t..].iter().step_by(k).any(|&x| is_nonzero(x))
            && b[t * n..][..n].iter().any(|&y| is_nonzero(y))
        {
            live.push(t);
        }
    }
    let live = live.values();
    if live.len() < k {
        for row in a.chunks_exact(k) {
            live_a.extend(live.iter().map(|&t| row[t]));
        }
        for &t in live {
            live_b.extend(b[t * n..][..n].iter().copied());
        }
    }
    live.len()
}

/// Vectors for `N` neighbours in a row.
trait Columns<const N: usize>: Lanes {
    fn load(from: &[f64; N]) -> Self;
    fn store(self, to: &mut [f64; N]);
    /// See [`Four::agree`].
    fn agree(self, other: Self) -> (Self, bool);
}

impl<F: Four> Columns<4> for F {
    #[inline(always)]
    fn load(from: &[f64; 4]) -> Self {
        Four::load(from)
    }
    #[inline(always)]
    fn store(self, to: &mut [f64; 4]) {
        *to = self.array();
    }
    #[inline(always)]
    fn agree(self, other: Self) -> (Self, bool) {
        Four::agree(self, other)
    }
}

impl<E: Eight> Columns<8> for E {
    #[inline(always)]
    fn load(from: &[f64; 8]) -> Self {
        Eight::load(from)
    }
    #[inline(always)]
    fn store(self, to: &mut [f64; 8]) {
        Eight::store(self, to);
    }
    #[inline(always)]
    fn agree(self, other: Self) -> (Self, bool) {
        Eight::agree(self, other)
    }
}

/// The first `N` numbers. If there are fewer, the first one stands in for the others.
#[inline(always)]
fn start_of<const N: usize>(from: &[f64]) -> [f64; N] {
    if let Some(start) = from.first_chunk() {
        return *start;
    }
    let mut start = [from[0]; N];
    for (j, x) in start.iter_mut().enumerate() {
        if let Some(from) = from.get(j) {
            *x = *from;
        }
    }
    start
}

/// Whether every number is finite and at least [`TINY`], or also a zero if `ZEROS` are allowed.
#[inline(always)]
fn all_within<V: Columns<N>, const N: usize, const ZEROS: bool>(numbers: &[f64]) -> bool {
    let mut all = V::splat_bits(u64::MAX);
    for at in (0..numbers.len()).step_by(N) {
        // The last vector begins earlier if it can.
        let at = at.min(numbers.len().saturating_sub(N));
        let x = V::load(&start_of(&numbers[at..])).abs();
        // The sign bit tells that a number is below `TINY`, and then that it is zero.
        let mut below = x.sub_bits(TINY.to_bits());
        if ZEROS {
            below = below.and_not(x.sub_bits(1));
        }
        all = all.and(x.abs_within(f64::MAX)).and_not(below);
    }
    all.all_negative()
}

/// Computes all outputs, and returns whether they are certain. See [`product`].
struct Small<'a>(Terms<'a>, &'a mut [f64]);

impl Job for Small<'_> {
    type Out = bool;
    #[inline(always)]
    fn run<E: Eight>(self) -> bool {
        // As many rows of sums as there are registers for them.
        if self.0.sizes[2] <= 4 {
            self.compute::<E::Half, 4, 8, 4, 2>()
        } else if E::REGISTERS >= 32 {
            self.compute::<E, 8, 8, 4, 2>()
        } else {
            self.compute::<E, 8, 4, 2, 1>()
        }
    }
}

impl Small<'_> {
    /// Computes the outputs in vectors of `N` neighbours. `PLAIN`, `TWO` and `THREE` are the
    /// numbers of rows that have a sum of magnitudes, or sums of two and of three parts, at the
    /// same time.
    #[inline(always)]
    fn compute<
        V: Columns<N>,
        const N: usize,
        const PLAIN: usize,
        const TWO: usize,
        const THREE: usize,
    >(
        self,
    ) -> bool {
        let Self(terms, out) = self;
        // It can refer to the copies.
        let mut terms = terms;
        if let Some(c) = terms.c
            && !all_within::<V, N, true>(c)
        {
            return false;
        }
        let (mut live_a, mut live_b) = (Few::new(), Few::new());
        if !(all_within::<V, N, false>(terms.a) && all_within::<V, N, false>(terms.b)) {
            if !(all_within::<V, N, true>(terms.a) && all_within::<V, N, true>(terms.b)) {
                return false;
            }
            let live = copy_live(&terms, &mut live_a, &mut live_b);
            if live < terms.sizes[1] {
                (terms.a, terms.b, terms.sizes[1]) = (live_a.values(), live_b.values(), live);
            }
        }
        let Terms { a, b, c, sizes, .. } = terms;
        let [m, k, n] = sizes;
        let mut magnitudes = Few::<_, { MOST * MOST }>::new();
        magnitudes.extend(a.iter().map(|x| x.abs()));

        // The entries of `C` often cancel most of the products, and then two parts are not enough.
        // For a single tile, it does not pay to find out.
        let mut three = c.is_some() && m <= TWO && n <= N;
        // The vectors for the last columns have some lanes in the first columns of the next row.
        // These outputs are computed later, and take the place of what is written here.
        for first in (0..n.div_ceil(N)).rev().map(|strip| N * strip) {
            let mut rows_b = Few::<V, MOST>::new();
            for t in 0..k {
                rows_b.push(V::load(&start_of(&b[t * n + first..])));
            }
            let mut strip = Strip {
                terms,
                magnitudes: magnitudes.values(),
                first,
                rows_b: rows_b.values(),
                tops: Few::new(),
                digits: None,
            };
            let mut row = 0;
            while row < m {
                row += match m - row {
                    left if left >= PLAIN => strip.add_tops::<PLAIN>(row),
                    4.. => strip.add_tops::<4>(row),
                    3 => strip.add_tops::<3>(row),
                    2 => strip.add_tops::<2>(row),
                    _ => strip.add_tops::<1>(row),
                };
            }
            let mut row = 0;
            while row < m {
                let mut done = 0;
                if !three {
                    done = strip.next::<false, TWO>(row, out);
                    three = done == 0;
                }
                if three {
                    done = strip.next::<true, THREE>(row, out);
                }
                if done == 0 {
                    return false;
                }
                row += done;
            }
        }
        true
    }
}

/// `N` neighbouring columns of the outputs.
struct Strip<'a, V, const N: usize> {
    terms: Terms<'a>,
    /// Those of the entries of `A`.
    magnitudes: &'a [f64],
    first: usize,
    /// The entries of `B` in these columns.
    rows_b: &'a [V],
    /// For each row, a power of two that is at least four times the sum of all magnitudes.
    tops: Few<V, MOST>,
    /// One divided by the last digits of the columns of `B`. Nothing until somebody needs them.
    digits: Option<V>,
}

// Every loop over the rows of a tile has a constant number of steps. Only then do the sums stay in
// registers alone.
impl<V: Columns<N>, const N: usize> Strip<'_, V, N> {
    /// The entries of `C`, or zeros without it.
    #[inline(always)]
    fn entries_of_c(&self, row: usize) -> [f64; N] {
        let Some(c) = self.terms.c else {
            return [0.0; N];
        };
        start_of(&c[row * self.terms.sizes[2] + self.first..])
    }

    /// Adds the `tops` of `R` rows. Returns `R`.
    #[inline(always)]
    fn add_tops<const R: usize>(&mut self, row: usize) -> usize {
        let k = self.rows_b.len();
        let mut rows_a = [&self.magnitudes[..0]; R];
        let mut sums = [V::splat(0.0); R];
        for r in 0..R {
            rows_a[r] = &self.magnitudes[(row + r) * k..][..k];
            sums[r] = V::load(&self.entries_of_c(row + r)).abs();
        }
        for t in 0..k {
            let b = self.rows_b[t].abs();
            for r in 0..R {
                sums[r] = V::splat(rows_a[r][t]).fma(b, sums[r]);
            }
        }
        for sum in &sums {
            // This is more than four times the sum, in spite of its rounding errors.
            self.tops
                .push((V::splat(10.0) * *sum).and(V::splat_bits(POWER)));
        }
        R
    }

    /// Writes the outputs in the next rows, at most `R` of them. Returns for how many rows it has
    /// done so, which is zero if one of these outputs has no certificate.
    #[inline(always)]
    fn next<const THREE: bool, const R: usize>(&mut self, row: usize, out: &mut [f64]) -> usize {
        match self.terms.sizes[0] - row {
            left if left >= R => self.tile::<THREE, R>(row, out),
            3 => self.tile::<THREE, 3>(row, out),
            2 => self.tile::<THREE, 2>(row, out),
            _ => self.tile::<THREE, 1>(row, out),
        }
    }

    /// The same for exactly `R` rows.
    #[inline(always)]
    fn tile<const THREE: bool, const R: usize>(&mut self, row: usize, out: &mut [f64]) -> usize {
        let Terms { a, c, sign, .. } = self.terms;
        let (n, k) = (self.terms.sizes[2], self.rows_b.len());
        let errors = Errors::new::<THREE>(k + 1, k + 1, 1);
        let mut rows_a = [&a[..0]; R];
        let mut scales = [Scale::new(V::splat(0.0), errors); R];
        let mut sums = [Raised::<V, THREE>::new(scales[0]); R];
        for r in 0..R {
            rows_a[r] = &a[(row + r) * k..][..k];
            scales[r] = Scale::new(self.tops.values()[row + r], errors);
            sums[r] = Raised::new(scales[r]);
            if c.is_some() {
                let of_c = V::load(&self.entries_of_c(row + r));
                sums[r] = sums[r].add_product(of_c, V::splat(-1.0));
            }
        }
        for t in 0..k {
            let b = self.rows_b[t];
            for r in 0..R {
                sums[r] = sums[r].add_product(V::splat(rows_a[r][t]), b);
            }
        }

        let (sign, zero) = (V::splat(sign), V::splat(0.0));
        let (mut tile, mut open) = ([zero; R], false);
        for r in 0..R {
            let [low, high] = sums[r].ends(scales[r]);
            let (output, differ) = low.fma(sign, zero).agree(high.fma(sign, zero));
            tile[r] = output;
            open |= differ;
        }
        if open {
            open = false;
            let of_b = self.digits();
            for r in 0..R {
                let of_a = inverse_digits(rows_a[r].iter().map(|a| [*a]));
                let of_c = V::load(&inverse_digits([self.entries_of_c(row + r)].into_iter()));
                let inverse = V::splat(of_a[0]).fma(of_b, of_c);
                let [low, high] = sums[r].ends(scales[r].unless_exact(inverse));
                let (output, differ) = low.fma(sign, zero).agree(high.fma(sign, zero));
                tile[r] = output;
                open |= differ;
            }
        }
        if open {
            return 0;
        }
        for r in 0..R {
            let out = &mut out[(row + r) * n + self.first..];
            if let Some(out) = out.first_chunk_mut() {
                tile[r].store(out);
                continue;
            }
            let mut numbers = [0.0; N];
            tile[r].store(&mut numbers);
            for (j, x) in numbers.iter().enumerate() {
                if let Some(out) = out.get_mut(j) {
                    *out = *x;
                }
            }
        }
        R
    }

    /// See [`inverse_digits`].
    #[inline(always)]
    fn digits(&mut self) -> V {
        if let Some(digits) = self.digits {
            return digits;
        }
        let mut rows = [[0.0; N]; MOST];
        for t in 0..self.rows_b.len() {
            self.rows_b[t].store(&mut rows[t]);
        }
        let digits = V::load(&inverse_digits(rows.into_iter().take(self.rows_b.len())));
        self.digits = Some(digits);
        digits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cert::exact_dot_f64;
    use crate::lanes::packed::testing::{Bits, on_every_isa};
    use crate::siam::ldexp_f64;
    use alloc::{vec, vec::Vec};

    /// Bits that no output has.
    const UNTOUCHED: f64 = f64::from_bits(0x7ff8_0000_dead_beef);

    fn is_untouched(out: &[f64]) -> bool {
        out.iter().all(|x| x.to_bits() == UNTOUCHED.to_bits())
    }

    /// All outputs, if they are certain.
    #[derive(Clone, Copy)]
    struct Outputs<'a>(Terms<'a>);

    impl Job for Outputs<'_> {
        type Out = Option<Vec<f64>>;
        #[inline(always)]
        fn run<E: Eight>(self) -> Self::Out {
            let [m, _, n] = self.0.sizes;
            let mut out = vec![UNTOUCHED; m * n];
            Small(self.0, &mut out).run::<E>().then_some(out)
        }
    }

    /// Checks the outputs with every kind of vector, and returns whether all of them are certain.
    fn certain(terms: Terms, want: &[f64], what: &str) -> bool {
        let results = on_every_isa(Outputs(terms));
        for (isa, out) in &results {
            let Some(out) = out else { continue };
            let same = out
                .iter()
                .zip(want)
                .all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(same, "{isa}, {what}: {out:?}, not {want:?}");
        }
        results.iter().all(|(_, out)| out.is_some())
    }

    /// The outputs from big integers.
    fn exact(terms: &Terms) -> Vec<f64> {
        let Terms { a, b, c, sign, .. } = *terms;
        let [_, k, n] = terms.sizes;
        let mut out = Vec::new();
        for (i, row) in a.chunks_exact(k).enumerate() {
            let left = [row, &[c.map_or(0.0, |_| -1.0)]].concat();
            for j in 0..n {
                let column = b[j..].iter().step_by(n).map(|b| sign * b);
                let entry = c.map_or(0.0, |c| sign * c[i * n + j]);
                let right: Vec<f64> = column.chain([entry]).collect();
                out.push(exact_dot_f64(&left, &right));
            }
        }
        out
    }

    const KINDS: usize = 9;

    fn operand(bits: &mut Bits, len: usize, kind: usize) -> Vec<f64> {
        let entry = |_| {
            let zero = bits.next() % 3 == 0;
            match kind {
                // Numbers of similar size, and any others.
                0 => bits.number(2),
                1 => bits.number(200),
                // Integers, whose products often cancel each other.
                2 => (bits.next() % 9) as f64 - 4.0,
                // Zeros of both signs, few or many of them.
                3 if zero => 0.0 * bits.number(1),
                4 if bits.next() % 8 != 0 => 0.0 * bits.number(1),
                3 | 4 => bits.number(5),
                // Numbers with a single digit.
                5 => ldexp_f64(1.0, (bits.next() % 80) as i32 - 40),
                // Some entries are too small.
                6 if zero => 0.0,
                6 => bits.number(4) * ldexp_f64(1.0, -397),
                // Sums that are too large.
                7 => bits.number(3) * ldexp_f64(1.0, 511),
                _ => bits.number(1000),
            }
        };
        (0..len).map(entry).collect()
    }

    #[test]
    fn every_output_is_the_exact_sum_rounded_once() {
        let mut bits = Bits(11);
        // How many products of each kind are left, for `A B` and for `C - A B`, where `C` is the
        // rounded product, or any matrix, or zero.
        let mut left = [[0; KINDS]; 4];
        for case in 0..200 * KINDS {
            let most = if case % 10 == 0 { MOST } else { 10 };
            let mut size = |least: usize| least + bits.next() as usize % (most + 1 - least);
            let (sizes, kind) = ([size(1), size(2), size(1)], case % KINDS);
            let [m, k, n] = sizes;
            let (a, b) = (
                operand(&mut bits, m * k, kind),
                operand(&mut bits, k * n, kind),
            );
            let product = Terms::new((&a, &b, None), sizes);
            let want = exact(&product);
            let what = alloc::format!("{sizes:?}, kind {kind}");
            left[0][kind] += i32::from(!certain(product, &want, &what));

            let some = [want, operand(&mut bits, m * n, kind), vec![-0.0; m * n]];
            for (which, c) in some.iter().enumerate() {
                if c.iter().all(|c| c.is_finite()) {
                    let residual = Terms::new((&a, &b, Some(c)), sizes);
                    let want = exact(&residual);
                    let what = alloc::format!("{what}, less {c:?}");
                    left[which + 1][kind] += i32::from(!certain(residual, &want, &what));
                }
            }
        }
        for left in &left {
            // Nothing is left of numbers of similar size, of integers and of zeros.
            assert_eq!([left[0], left[2], left[3], left[4]], [0; 4], "{left:?}");
            // Three parts are seldom too few. Then the digits near the largest products are a tie,
            // and one that is far away decides.
            assert!(left[1].max(left[5]) < 25, "{left:?}");
        }
        assert!(left[0][7] > 20, "{left:?}");
    }

    #[test]
    fn entries_that_are_not_finite_leave_everything_as_it_is() {
        for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            for (m, n) in [(2, 1), (2, 3), (2, 5), (3, 11), (9, 1), (17, 2)] {
                let (len_a, len_b) = (3 * m, 3 * n);
                for at in 0..len_a + len_b + m * n {
                    // It meets other numbers, or nothing but zeros.
                    for y in [0.0, 1.0] {
                        let mut all = vec![y; len_a + len_b + m * n];
                        all[at] = x;
                        let (a, rest) = all.split_at(len_a);
                        let (b, c) = rest.split_at(len_b);
                        let mut out = vec![UNTOUCHED; m * n];
                        assert!(!residual((a, b, c), [m, 3, n], &mut out));
                        assert!(at >= len_a + len_b || !product((a, b), [m, 3, n], &mut out));
                        assert!(is_untouched(&out));
                    }
                }
            }
        }
    }

    /// A product can be too small for its magnitude to count.
    #[test]
    fn a_product_that_vanishes_is_not_taken_for_zero() {
        let tiny = ldexp_f64(1.0, -600);
        let mut out = [UNTOUCHED; 2];
        for a in [[tiny, 0.0], [tiny, tiny]] {
            assert!(!product((&a, &[tiny, 0.0, 0.0, 0.0]), [1, 2, 2], &mut out));
            assert!(is_untouched(&out));
        }
        // Without such a product, zeros of any sign give a zero.
        let done = product((&[-0.0, 1.0], &[1.0, -1.0, -0.0, 0.0]), [1, 2, 2], &mut out);
        assert!(done == fused() && (!done || out.map(f64::to_bits) == [0; 2]));
    }

    #[test]
    fn larger_matrices_and_single_products_are_left() {
        const MORE: usize = MOST + 1;
        for sizes in [[MORE, 2, 2], [2, MORE, 2], [2, 2, MORE], [2, 1, 2]] {
            let [m, k, n] = sizes;
            let (a, b, c) = (vec![1.0; m * k], vec![1.0; k * n], vec![1.0; m * n]);
            let mut out = vec![UNTOUCHED; m * n];
            assert!(!product((&a, &b), sizes, &mut out));
            assert!(!residual((&a, &b, &c), sizes, &mut out));
            assert!(is_untouched(&out));
        }
    }
}

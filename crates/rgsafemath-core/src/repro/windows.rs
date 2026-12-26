// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Sums in windows.
//!
//! A running sum that starts at `1.5 * 2^E` stays between `2^E` and `2^(E+1)` as long as the
//! numbers in it add up to less than `2^(E-1)`. All of its values are then multiples of
//! `2^(E-52)`, and their differences are exact. So is what the addition of a number `v` rounds
//! away, `v - (next - s)`, which is at most `2^(E-53)`.
//!
//! - [`few`] and [`exact_sums`] put a second window below the first one, for what that rounds
//!   away, and more windows below the second. Either they hold every bit of all numbers, or an
//!   addition to the last window tells that they do not.
//! - [`certified`] and [`few_products`] have one window, and add up what it rounds away in the
//!   usual way. How far this second sum can be off depends on the window alone. If the result is
//!   the same at both ends of that interval, it is the exact sum, rounded once.
//!
//! Another algorithm can also round once at the end, but a number that is some way off the exact
//! sum. Its result is known as well if the interval has room for that error. The bound of it is a
//! share of the sum of all magnitudes, so these sums in one window keep an eye on the magnitudes.
//!
//! Only [`exact_sums`] needs the default environment for all vectors. A thread that takes
//! subnormal numbers for zeros changes the other sums by less than `2^-1021` for each number, and
//! their bounds are far larger. That is not true for a product with a subnormal factor.

use super::field;
use super::vectors::{FIELD, SIGN, Vector};

/// Up to this many numbers are few.
pub(super) const FEW: usize = 64;
const LOG_FEW: u64 = FEW.ilog2() as u64;

/// This many numbers share their windows.
pub(super) const CHUNK: usize = 2048;
const LOG: u64 = CHUNK.ilog2() as u64;

/// The first numbers of a chunk choose its windows. Later ones can be larger by this many binary
/// orders.
const SPARE: u64 = 3;

/// The smallest exponent field that chooses a window. The windows of smaller numbers are those of
/// this one. So the last bit of a second window, and `2^-106` times the start of the first one,
/// are normal numbers.
pub(super) const LEAST: u64 = 128;

/// How far ahead a long sum loads numbers from memory.
const AHEAD: usize = 1024;

/// `2^-106`, the square of the unit roundoff.
const UNIT: f64 = f64::EPSILON * f64::EPSILON / 4.0;

/// `x + y`, rounded once, unless it is a zero, no finite number, or very small.
#[inline(always)]
pub(super) fn pair<V: Vector<1>>(x: f64, y: f64) -> Option<f64> {
    let sum = V::plus(x, y);
    // Next to such a sum, a number that the thread takes for zero does not matter.
    if (60..2047).contains(&field(sum)) {
        Some(sum)
    } else {
        None
    }
}

/// The start of the window for `2^log` numbers, the largest of which has the exponent `largest`.
/// Nothing if that window would not be finite.
#[inline(always)]
fn window(largest: u64, log: u64) -> Option<f64> {
    let field = (largest >> 52) + log + 2;
    if field > 2046 {
        return None;
    }
    Some(f64::from_bits(field << 52 | 1 << 51))
}

/// `d + e`, rounded once, if the exact sum is at most `bound` away from it.
#[inline(always)]
fn rounded<V: Vector<N>, const N: usize>(d: f64, e: f64, bound: f64) -> Option<f64> {
    let low = V::plus(d, V::plus(e, -bound));
    let high = V::plus(d, V::plus(e, bound));
    if low.to_bits() == high.to_bits() && field(low) < 2047 {
        Some(low)
    } else {
        None
    }
}

/// The sum of at most [`FEW`] numbers, rounded once, if it is no zero and two windows can tell it.
///
/// They hold every bit of numbers that are at most `2^38` times smaller than the largest one.
/// Below that, an addition to the second window is off by at most half its last bit.
#[inline(always)]
pub(super) fn few<V: Vector<N>, const N: usize>(x: &[f64]) -> Option<f64> {
    debug_assert!(x.len() <= FEW);
    let largest = V::largest(x);
    window(largest.first(), LOG_FEW)?;
    let start = largest.add_bits((LOG_FEW + 2) << 52 | 1 << 51);
    let lower = start.add_bits(((52 - LOG_FEW) << 52).wrapping_neg());
    let (mut s, mut t, mut lost) = (start, lower, V::no_notes());
    macro_rules! step {
        ($v:expr) => {{
            let v = $v;
            let next = s.add(v);
            let high = next.sub(s);
            let rest = v.sub_too(high);
            s = next;
            let next = t.add(rest);
            let low = next.sub(t);
            t = next;
            // This also notes a subnormal number that the thread takes for zero.
            lost = V::note(lost, high.add_too(low), v);
        }};
    }
    let (blocks, rest) = x.as_chunks::<N>();
    for block in blocks {
        step!(V::load(block));
    }
    if !rest.is_empty() {
        let [v] = V::rest(x);
        step!(v);
    }
    let (d, e) = V::sums(s.sub(start), t.sub(lower));
    if V::has_notes(lost, !SIGN) {
        // With a lower window from `2^F` on, 64 additions are off by at most `2^(F-47)`.
        let bound = f64::from_bits(lower.first() - (46 << 52));
        return rounded::<V, N>(d, e, bound);
    }
    let sum = V::plus(d, e);
    if sum == 0.0 { None } else { Some(sum) }
}

/// A bound of the error of the second sum of [`chunk`], in units of `2^-106 * 2^E`.
///
/// An addition to the window rounds away at most `2^-53 * 2^E`. After `k` numbers in a lane, the
/// second sum is at most `k` times that, so its additions are off by at most `k^2 / 2` units. At
/// most ten additions follow for the sum over the lanes, each off by `count` units or less. The
/// same holds once for the products, whose lower part is rounded, for numbers next to the
/// smallest ones, and for the ends of the interval.
const fn units(count: usize, lanes: usize) -> f64 {
    (count * (count / lanes / 2 + 16)) as f64
}

/// The sum of some numbers or products in a window.
#[derive(Clone, Copy, Default)]
struct Sums {
    /// The exact sum of what the window holds.
    high: f64,
    /// The sum of what it rounds away.
    low: f64,
    /// At least the sum of the magnitudes of all terms, for [`chunk`] with `LIKE`.
    magnitudes: f64,
}

/// The sum of `x`, or `x . y` with `PRODUCTS`, in the window from `start`. Nothing if a number was
/// too large.
///
/// Without `PRODUCTS`, `y` has to be `x`.
#[inline(always)]
fn chunk<
    V: Vector<N>,
    const N: usize,
    const A: usize,
    const PRODUCTS: bool,
    const LIKE: bool,
    const AHEAD: usize,
>(
    x: &[f64],
    y: &[f64],
    start: f64,
) -> Option<Sums> {
    let floor = V::splat_bits(start.to_bits() & FIELD);
    let first = V::splat_bits(start.to_bits());
    let (mut s, mut c) = ([first; A], [V::splat_bits(0); A]);
    let (mut outside, mut magnitudes) = (V::no_notes(), c);
    macro_rules! step {
        ($k:expr, $x:expr, $y:expr) => {{
            let (k, x) = ($k, $x);
            // What the window takes of a product has the other sign.
            let (next, part, rest) = if PRODUCTS {
                let y = $y;
                let next = x.fma(y, s[k]);
                let part = s[k].sub(next);
                (next, part, x.fma(y, part))
            } else {
                let next = x.add_too(s[k]);
                let part = next.sub(s[k]);
                (next, part, x.sub_too(part))
            };
            c[k] = c[k].add(rest);
            if LIKE {
                magnitudes[k] = magnitudes[k].add_magnitude(part);
            } else {
                outside = V::note(outside, next, floor);
            }
            s[k] = next;
        }};
    }
    let ((blocks_x, _), (blocks_y, _)) = (x.as_chunks::<N>(), y.as_chunks::<N>());
    let ((groups_x, _), (groups_y, _)) = (blocks_x.as_chunks::<A>(), blocks_y.as_chunks::<A>());
    for (x, y) in groups_x.iter().zip(groups_y) {
        for k in 0..A {
            if AHEAD > 0 {
                load_ahead(x[k].as_ptr().wrapping_add(AHEAD));
                if PRODUCTS {
                    load_ahead(y[k].as_ptr().wrapping_add(AHEAD));
                }
            }
            step!(k, V::load(&x[k]), V::load(&y[k]));
        }
    }
    if !x.len().is_multiple_of(A * N) {
        let x = V::rest::<A>(x);
        let y = if PRODUCTS { V::rest::<A>(y) } else { x };
        for k in 0..A {
            step!(k, x[k], y[k]);
        }
    }
    let (mut d, mut e) = (s[0].sub(first), c[0]);
    for k in 1..A {
        d = d.add(s[k].sub(first));
        e = e.add(c[k]);
    }
    if V::has_notes(outside, SIGN | FIELD) {
        return None;
    }
    let (high, low) = V::sums(d, e);
    let mut sums = Sums {
        high,
        low,
        magnitudes: 0.0,
    };
    if LIKE {
        // Each part is off by at most `2^-53 * 2^E`.
        let lost = V::times(x.len() as f64, V::times(start, f64::EPSILON));
        sums.magnitudes = V::plus(V::magnitudes(magnitudes, x.len()), lost);
        // As long as the sum of all magnitudes is below `2^(E-2)`, no part of the sum leaves the
        // window. A NaN fails this test.
        if !(sums.magnitudes < V::times(start, 0.125)) {
            return None;
        }
    }
    Some(sums)
}

/// Loads the cache line at `from`, if there is one.
#[inline(always)]
fn load_ahead(from: *const f64) {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // Safety: the instruction does nothing for an address without memory.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(from.cast()) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = from;
}

/// The largest exponent of the terms of a sum, as [`window`] takes it.
#[inline(always)]
fn largest<V: Vector<N>, const N: usize, const PRODUCTS: bool>(x: &[f64], y: &[f64]) -> u64 {
    if PRODUCTS {
        V::largest_product(x, y).first()
    } else {
        V::largest(x).first()
    }
}

/// [`certified`] for at most [`FEW`] numbers or products.
#[inline(always)]
pub(super) fn certified_few<V: Vector<N>, const N: usize, const PRODUCTS: bool>(
    x: &[f64],
    y: &[f64],
    error: f64,
) -> Option<f64> {
    debug_assert!(x.len() <= FEW);
    let start = window(largest::<V, N, PRODUCTS>(x, y), LOG_FEW)?;
    let sums = chunk::<V, N, 1, PRODUCTS, false, 0>(x, y, start)?;
    // All magnitudes together are less than `2^(E-1)`.
    let bound = V::times(start, V::plus(units(FEW, N) * UNIT, 0.5 * error));
    rounded::<V, N>(sums.high, sums.low, bound)
}

/// The sum of the chunks of a long vector.
#[derive(Clone, Copy, Default)]
pub(super) struct Total {
    /// The sum of the first parts, that of the errors of its additions and the second parts, and
    /// that of the magnitudes of all terms.
    sums: Sums,
    /// The sum of the magnitudes of the terms of `sums.low`.
    lows: f64,
    /// The window of the last chunk, and the sum of the starts of all of them.
    start: f64,
    starts: f64,
    chunks: usize,
}

impl Total {
    /// Adds at most [`CHUNK`] numbers of `x`, or as many products of `x` and `y`. Nothing if no
    /// window can hold their sum.
    #[inline(always)]
    pub(super) fn add<
        V: Vector<N>,
        const N: usize,
        const A: usize,
        const PRODUCTS: bool,
        const LIKE: bool,
        const AHEAD: usize,
    >(
        &mut self,
        x: &[f64],
        y: &[f64],
    ) -> Option<()> {
        if self.chunks == 0 {
            // The first numbers mostly tell the size of all others.
            let first = x.len().min(FEW);
            let most = largest::<V, N, PRODUCTS>(&x[..first], &y[..first]);
            self.start = window(most, LOG + SPARE)?;
        }
        let sums = match chunk::<V, N, A, PRODUCTS, LIKE, AHEAD>(x, y, self.start) {
            Some(sums) => sums,
            None => {
                self.start = window(largest::<V, N, PRODUCTS>(x, y), LOG + SPARE)?;
                chunk::<V, N, A, PRODUCTS, LIKE, AHEAD>(x, y, self.start)?
            }
        };
        let (s, d) = (self.sums.high, sums.high);
        let next = V::plus(s, d);
        let z = V::plus(next, -s);
        let error = V::plus(V::plus(s, -V::plus(next, -z)), V::plus(d, -z));
        let low = V::plus(sums.low, error);
        self.sums = Sums {
            high: next,
            low: V::plus(self.sums.low, low),
            magnitudes: V::plus(self.sums.magnitudes, sums.magnitudes),
        };
        self.lows = V::plus(self.lows, low.abs());
        self.starts = V::plus(self.starts, self.start);
        self.chunks += 1;
        Some(())
    }

    /// The sum, rounded once, if neither the errors matter nor `error` times the sum of all
    /// magnitudes. In each window were `lanes` sums.
    #[inline(always)]
    pub(super) fn rounded<V: Vector<N>, const N: usize>(
        &self,
        lanes: usize,
        error: f64,
    ) -> Option<f64> {
        let mut bound = V::times(self.starts, units(CHUNK, lanes) * UNIT);
        if self.chunks > 1 {
            // Each term of the second part was rounded once, and went through at most this many
            // additions.
            let additions = self.chunks as f64 + 8.0;
            let between = V::times(self.lows, V::times(additions, f64::EPSILON * 0.501));
            bound = V::plus(bound, between);
        }
        bound = V::plus(bound, V::times(self.sums.magnitudes, error));
        rounded::<V, N>(self.sums.high, self.sums.low, bound)
    }
}

/// The sum of `x`, or `x . y` with `PRODUCTS`, rounded once, if the error of the computation does
/// not matter. Without `PRODUCTS`, `y` has to be `x`. For products, subnormal numbers must count
/// in this thread.
///
/// With `LIKE`, this is the result of any algorithm that rounds once, if the number that it rounds
/// is at most `error` times the sum of all magnitudes away from the exact sum. Without it, `error`
/// has to be zero.
#[inline(always)]
pub(super) fn certified<
    V: Vector<N>,
    const N: usize,
    const A: usize,
    const PRODUCTS: bool,
    const LIKE: bool,
>(
    x: &[f64],
    y: &[f64],
    error: f64,
) -> Option<f64> {
    let mut total = Total::default();
    if x.len() <= CHUNK {
        total.add::<V, N, A, PRODUCTS, LIKE, 0>(x, y)?;
    } else {
        for (x, y) in x.chunks(CHUNK).zip(y.chunks(CHUNK)) {
            total.add::<V, N, A, PRODUCTS, LIKE, AHEAD>(x, y)?;
        }
    }
    total.rounded::<V, N>(A * N, error)
}

/// Up to four numbers whose exact sum is that of a [`CHUNK`]. Nothing if four windows do not hold
/// every bit. This needs the default environment.
#[inline(always)]
pub(super) fn exact_sums<V: Vector<N>, const N: usize, const A: usize>(
    x: &[f64],
) -> Option<[f64; 4]> {
    // The first numbers mostly tell where the windows have to be.
    for sample in [&x[..x.len().min(FEW)], x] {
        let (mut most, mut least) = (LEAST << 53, u64::MAX);
        for x in sample {
            let size = x.to_bits() << 1;
            most = u64::max(most, size);
            // Zeros do not count, and become the largest integer.
            least = u64::min(least, size.wrapping_sub(1));
        }
        let start = window(most >> 1, LOG + SPARE)?;
        // `W` windows hold every bit of a number that is smaller than the largest one by this many
        // binary orders. More zeros at the end of a number leave more room.
        let held = |windows: u64| (52 - LOG) * (windows - 1) - (LOG + SPARE + 2);
        let orders = (most >> 53).saturating_sub(least >> 53);
        if orders <= held(2) {
            if let Some([a, b]) = windows::<V, N, A, 2>(x, start) {
                return Some([a, b, 0.0, 0.0]);
            }
        } else if orders <= held(4) {
            let sums = windows::<V, N, A, 4>(x, start);
            if sums.is_some() {
                return sums;
            }
        } else {
            return None;
        }
    }
    None
}

/// The sums of a chunk in `W` windows, the first of which starts at `start`. Nothing if a number was
/// too large, or had bits below the last window.
#[inline(always)]
fn windows<V: Vector<N>, const N: usize, const A: usize, const W: usize>(
    x: &[f64],
    start: f64,
) -> Option<[f64; W]> {
    const { assert!(W.is_multiple_of(2)) };
    let floor = V::splat_bits(start.to_bits() & FIELD);
    let mut starts = [floor; W];
    for (w, v) in starts.iter_mut().enumerate() {
        *v = V::splat_bits(start.to_bits() - ((w as u64 * (52 - LOG)) << 52));
    }
    let mut s = [starts; A];
    let (mut outside, mut lost) = (V::no_notes(), V::no_notes());
    macro_rules! step {
        ($k:expr, $v:expr) => {{
            let (s, mut rest) = (&mut s[$k], $v);
            for w in 0..W {
                let next = if w % 2 == 0 {
                    s[w].add(rest)
                } else {
                    rest.add_too(s[w])
                };
                let part = next.sub(s[w]);
                s[w] = next;
                if w == 0 {
                    outside = V::note(outside, next, floor);
                }
                if w + 1 < W {
                    rest = rest.sub_too(part);
                } else {
                    lost = V::note(lost, part, rest);
                }
            }
        }};
    }
    let (blocks, _) = x.as_chunks::<N>();
    let (groups, _) = blocks.as_chunks::<A>();
    for group in groups {
        for k in 0..A {
            load_ahead(group[k].as_ptr().wrapping_add(AHEAD));
            step!(k, V::load(&group[k]));
        }
    }
    if !x.len().is_multiple_of(A * N) {
        let rest = V::rest::<A>(x);
        for k in 0..A {
            step!(k, rest[k]);
        }
    }
    if V::has_notes(outside, SIGN | FIELD) || V::has_notes(lost, !SIGN) {
        return None;
    }
    let mut sums = [0.0; W];
    for (w, sums) in sums.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let (a, b) = (2 * w, 2 * w + 1);
        let (mut d, mut e) = (s[0][a].sub(starts[a]), s[0][b].sub(starts[b]));
        for s in &s[1..] {
            d = d.add(s[a].sub(starts[a]));
            e = e.add(s[b].sub(starts[b]));
        }
        (sums[0], sums[1]) = V::sums(d, e);
    }
    Some(sums)
}

#[cfg(test)]
mod tests {
    use super::super::tests::on_every_vector;
    use super::super::vectors::Work;
    use super::*;
    use crate::cert::exact_sum_f64;
    use crate::eft::two_prod;
    use crate::repro::{repro_dot, repro_sum};
    use alloc::{vec, vec::Vec};

    /// The two parts of a sum, and the bound of their error.
    #[derive(Clone, Copy)]
    struct Parts<'a, const PRODUCTS: bool>(&'a [f64], &'a [f64]);

    impl<const PRODUCTS: bool> Work for Parts<'_, PRODUCTS> {
        type Out = [f64; 3];
        #[inline(always)]
        fn run<V: Vector<8>, S: Vector<1>, const A: usize>(self) -> [f64; 3] {
            let Self(x, y) = self;
            let start = window(V::largest_product(x, y).first(), LOG + SPARE).unwrap();
            let (d, e) = chunk::<V, 8, A, PRODUCTS, 0>(x, y, start).unwrap();
            [d, e, start * units(CHUNK, A * 8) * UNIT]
        }
    }

    /// One, and numbers that the window of a chunk rounds away completely. All additions of the
    /// second sum err to the same side, most of them by nearly half a unit in the last place.
    fn worst(count: usize, low: u64, sign: f64) -> Vec<f64> {
        let field = 1023 + LOG + SPARE + 2 - 54;
        let rest = f64::from_bits(field << 52 | ((1 << 52) - 1) ^ low);
        let mut x = vec![sign * rest; count];
        x[0] = 1.0;
        x
    }

    #[test]
    fn the_error_of_a_chunk_is_below_its_bound() {
        let mut largest = 0.0_f64;
        for low in (0..12).map(|bit| 1 << bit).chain([0, 0x555, 0x2aa, 0x333]) {
            for sign in [1.0, -1.0] {
                let x = worst(CHUNK, low, sign);
                // The lower parts of these products have bits that the second sum loses, too.
                let y: Vec<f64> = (0..CHUNK)
                    .map(|i| 1.0 - (i % 7) as f64 * f64::EPSILON)
                    .collect();
                let ones = vec![1.0; CHUNK];
                let products: Vec<f64> = x
                    .iter()
                    .zip(&y)
                    .flat_map(|(&x, &y)| <[f64; 2]>::from(two_prod(x, y)))
                    .collect();
                let sums = on_every_vector(Parts::<false>(&x, &x))
                    .into_iter()
                    .map(|parts| (parts, &x));
                let ones = on_every_vector(Parts::<true>(&x, &ones))
                    .into_iter()
                    .map(|parts| (parts, &x));
                let dots = on_every_vector(Parts::<true>(&x, &y))
                    .into_iter()
                    .map(|parts| (parts, &products));
                for ((name, [d, e, bound]), terms) in sums.chain(ones).chain(dots) {
                    let mut terms = terms.clone();
                    terms.extend([-d, -e]);
                    let error = exact_sum_f64(&terms).abs();
                    assert!(error <= bound, "{name}: {error:e}, {bound:e}");
                    largest = largest.max(error / bound);
                }
            }
        }
        // So the bound is not much larger than it has to be, and this test would notice less.
        assert!(largest > 0.2, "{largest}");
    }

    #[test]
    fn a_sum_next_to_a_tie_is_rounded_to_the_right_side() {
        for count in [100, CHUNK - 3, CHUNK, 5 * CHUNK, 20 * CHUNK + 77] {
            for (low, sign) in [(0, 1.0), (1 << 5, 1.0), (1 << 5, -1.0), (0x555, -1.0)] {
                // Nearly the exact sum of these numbers as a sum of three.
                let mut x = worst(count, low, sign);
                for _ in 0..3 {
                    x.push(-exact_sum_f64(&x));
                }
                assert_eq!(exact_sum_f64(&x), 0.0);
                // Half way between one and the next number, and next to it.
                for exponent in 50..110 {
                    let rest = f64::from_bits((1023 - exponent) << 52);
                    for rest in [rest, -rest, 0.0] {
                        let mut x = x.clone();
                        x.extend([1.0, f64::EPSILON / 2.0, rest]);
                        let want = if rest > 0.0 { 1.0 + f64::EPSILON } else { 1.0 };
                        assert_eq!(repro_sum(&x), want, "{count}, {low}, {rest:e}");
                        assert_eq!(
                            repro_dot(&x, &vec![1.0; x.len()]),
                            want,
                            "{count}, {low}, {rest:e}"
                        );
                    }
                }
            }
        }
    }
}

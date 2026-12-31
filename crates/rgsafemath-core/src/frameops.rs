// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Reductions, rotation and alignment of frames. A frame is a slice of coordinate rows.
//!
//! # The same bits everywhere
//!
//! Every function does the same IEEE-754 operations in the same order on every CPU and in
//! every build, so its result has the same bits. The order depends on the number of rows
//! alone. Eight rows fill three vectors of eight lanes, each of the three adds to its own
//! running sum, and the lanes meet at the end. Short frames go row by row, because folding
//! the lanes would take longer than they save. If the number of rows is no multiple of
//! eight, the last eight rows form one more block, in which the rows that an earlier block
//! has counted weigh nothing.
//!
//! # Accuracy
//!
//! Sums, means, centroids, covariances and kinetic energies keep what their additions and
//! products round away. The result is about as good as one computed in twice the precision
//! and rounded at the end (Ogita, Rump and Oishi, SIAM J. Sci. Comput. 26, 2005). Where such
//! a sum or a term of it overflows, the exact sum takes its place, so the result is infinite
//! only if that sum is.
//!
//! The functions with `exact` in their name return the exact value, correctly rounded, which
//! does not depend on the order of the rows or on the floating-point environment of the
//! thread. They run the same sums together with a bound of the error that is left. If the
//! bound cannot settle the last bit, [`ReproAcc`] adds the terms without any error. Bits
//! below `2^-1074` do not count.

use core::cell::LazyCell;

use crate::eft::{finish_sum, two_prod_fma};
use crate::environment::in_default;
use crate::lanes::Lanes;
use crate::lanes::packed::{Eight, Four, Job, dispatch};
use crate::lanes::sum::{Acc, ONE_BY_ONE, left_out, per_lane, sum, underflow};
use crate::repro::{ReproAcc, repro_sum};
use crate::siam::{frexp_exp, ldexp_f64, sqrt_f64};
use crate::wide_sum::{exact_sum_of, exact_sum_scaled};

mod align;

pub use align::spectrum::{
    FrameSpectrum, frame_horn_spectrum, frame_quaternion_rotation, frame_symmetric_eigen,
};
pub use align::{FrameAlign, frame_kabsch_rotation, frame_singular_values};

/// One packed coordinate row.
pub type Row = [f64; 3];

/// The length of a slice as a number. It always fits an `i64`, and from there the conversion
/// is one instruction.
#[inline(always)]
fn count(n: usize) -> f64 {
    n as i64 as f64
}

/// `(x0 + x4 + x1 + x5) + (x2 + x6 + x3 + x7)`, from the inside out.
#[inline(always)]
fn add_lanes<E: Eight>(x: E) -> f64 {
    let [low, high] = x.halves();
    let [a, b, c, d] = (low + high).array();
    (a + b) + (c + d)
}

/// Compensated sum.
#[must_use]
pub fn frame_sum(x: &[f64]) -> f64 {
    let (sum, errors) = sum::<false>(x).parts();
    finish_sum(sum, errors, x)
}

/// Mean by a compensated sum. The mean of finite numbers is finite, also where their sum is not.
/// The mean of no numbers is NaN.
#[must_use]
pub fn frame_mean(x: &[f64]) -> f64 {
    mean(sum::<false>(x).value(), x)
}

/// `sum / x.len()` for the sum of `x`.
#[inline(always)]
fn mean(sum: f64, x: &[f64]) -> f64 {
    #[cold]
    #[inline(never)]
    fn scaled(x: &[f64]) -> f64 {
        const DOWN: i32 = -64;
        let sum = exact_sum_scaled(x.iter().map(|&x| [x, 1.0, 1.0]), DOWN);
        ldexp_f64(sum / count(x.len()), -DOWN)
    }
    if sum.is_finite() {
        sum / count(x.len())
    } else {
        scaled(x)
    }
}

/// The exact sum, correctly rounded. This is [`repro_sum`].
#[must_use]
pub fn frame_exact_sum(x: &[f64]) -> f64 {
    repro_sum(x)
}

/// The exact sum, correctly rounded, over the count.
#[must_use]
pub fn frame_exact_mean(x: &[f64]) -> f64 {
    in_default(|| mean(frame_exact_sum(x), x))
}

/// `sum_i w_i r_i`.
#[derive(Clone, Copy)]
struct Centroid<'a, const CERT: bool> {
    r: &'a [Row],
    w: &'a [f64],
}

impl<const CERT: bool> Centroid<'_, CERT> {
    #[inline(always)]
    fn by_row<F: Four>(self) -> Acc<F, CERT> {
        let mut rows = self.r.iter().zip(self.w);
        let Some((r, &w)) = rows.next() else {
            return Acc::new(F::splat(0.0));
        };
        let mut sum = Acc::product(F::row(r), F::splat(w));
        for (r, &w) in rows {
            sum = sum.add_product(F::row(r), F::splat(w));
        }
        sum
    }

    #[inline(always)]
    fn by_block<E: Eight>(self) -> Acc<E::Half, CERT> {
        #[inline(always)]
        fn add<E: Eight, const CERT: bool>(sums: &mut [Acc<E, CERT>; 3], r: &[Row; 8], w: E) {
            let (r, w) = (E::load_rows(r), w.thrice());
            for k in 0..3 {
                sums[k] = sums[k].add_product(r[k], w[k]);
            }
        }
        let ((r, _), (w, _)) = (self.r.as_chunks(), self.w.as_chunks());
        let ([p, q, s], [u, v, t]) = (E::load_rows(&r[0]), E::load(&w[0]).thrice());
        let mut sums = [Acc::product(p, u), Acc::product(q, v), Acc::product(s, t)];
        for (r, w) in r[1..].iter().zip(&w[1..]) {
            add(&mut sums, r, E::load(w));
        }
        if let (Some((r, k)), Some((w, _))) = (left_out(self.r), left_out(self.w)) {
            add(&mut sums, r, E::load(w).and(E::last(k)));
        }
        Acc::fold8_rows(sums)
    }

    /// The sums of the three columns, then one without a meaning.
    #[inline(always)]
    fn sums<E: Eight>(self) -> Acc<E::Half, CERT> {
        if self.r.len() < ONE_BY_ONE {
            self.by_row()
        } else {
            self.by_block::<E>()
        }
    }
}

// A short frame takes less time than it takes to pass the parts of its sums on in memory, so
// the compensated jobs add them up while they are still in vectors.
impl Job for Centroid<'_, false> {
    type Out = Row;
    #[inline(always)]
    fn run<E: Eight>(self) -> Row {
        let [x, y, z, _] = self.sums::<E>().value().array();
        [x, y, z]
    }
}

impl Job for Centroid<'_, true> {
    type Out = [Acc<f64, true>; 3];
    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        let [x, y, z, _] = self.sums::<E>().numbers();
        [x, y, z]
    }
}

/// Weighted centroid `sum_i w_i r_i`, compensated.
///
/// # Panics
/// If the slices differ in length.
#[must_use]
pub fn frame_centroid(r: &[Row], w: &[f64]) -> Row {
    assert_eq!(r.len(), w.len(), "frame_centroid: slice lengths differ");
    let sums = dispatch(Centroid::<false> { r, w });
    finite_or_exact([sums], |_, k| {
        exact_sum_of(r.iter().zip(w).map(|(r, &w)| [w, r[k], 1.0]))
    })[0]
}

/// `sums`, with `exact` of its row and column in place of an entry that is not finite. A term or
/// a running sum may have overflowed on the way, and a row with the weight zero in the last block
/// may have turned an infinity into a NaN.
#[inline(always)]
fn finite_or_exact<const N: usize>(
    sums: [[f64; 3]; N],
    exact: impl Fn(usize, usize) -> f64,
) -> [[f64; 3]; N] {
    #[cold]
    #[inline(never)]
    fn replace<const N: usize>(
        mut sums: [[f64; 3]; N],
        exact: impl Fn(usize, usize) -> f64,
    ) -> [[f64; 3]; N] {
        for (j, row) in sums.iter_mut().enumerate() {
            for (k, sum) in row.iter_mut().enumerate() {
                if !sum.is_finite() {
                    *sum = exact(j, k);
                }
            }
        }
        sums
    }
    // This total may overflow where no entry does. No entry changes then.
    let total = sums
        .iter()
        .fold(0.0, |total, [x, y, z]| total + (x + y + z));
    if total.is_finite() {
        sums
    } else {
        replace(sums, exact)
    }
}

/// The exact centroid `sum_i w_i r_i`, correctly rounded.
///
/// # Panics
/// If the slices differ in length.
#[must_use]
pub fn frame_exact_centroid(r: &[Row], w: &[f64]) -> Row {
    let n = r.len();
    assert_eq!(n, w.len(), "frame_exact_centroid: slice lengths differ");
    in_default(|| {
        let sums = dispatch(Centroid::<true> { r, w });
        let tiny = underflow(n, 0.0);
        let ordinary = LazyCell::new(|| ordinary(&[r.as_flattened(), w]));
        settle(sums, n, tiny, &|| *ordinary, &|d, i| [w[i], r[i][d]])
    })
}

/// `H[j][k] = sum_i w_i a_i[j] b_i[k]`, where the rows are taken relative to the two centers
/// if `CENTERED`.
#[derive(Clone, Copy)]
struct Covariance<'a, const CENTERED: bool, const CERT: bool> {
    a: &'a [Row],
    b: &'a [Row],
    w: &'a [f64],
    centers: [Row; 2],
}

/// The entries `00 01 02 10` and `11 12 20 21` of a matrix in the lanes of two sums, then
/// the entry `22`.
type Entries<F, const CERT: bool> = ([Acc<F, CERT>; 2], Acc<f64, CERT>);

/// The matrix with these entries, in the order of [`Entries`].
#[inline(always)]
fn matrix<T>([a, b, c, d]: [T; 4], [e, f, g, h]: [T; 4], i: T) -> [[T; 3]; 3] {
    [[a, b, c], [d, e, f], [g, h, i]]
}

impl<const CENTERED: bool, const CERT: bool> Covariance<'_, CENTERED, CERT> {
    /// The products of one row, as `(hi + lo) * b` for three vectors. Their lanes are the
    /// entries `00 01 02 10` and `11 12 20 21` of `H`, and `22` is lane 2 of the third one.
    #[inline(always)]
    fn row<F: Four>([ca, cb]: [F; 2], a: &Row, b: &Row, w: f64) -> [((F, F), F); 3] {
        let (mut a, mut b) = (F::row(a), F::row(b));
        if CENTERED {
            (a, b) = (a - ca, b - cb);
        }
        let (hi, lo) = F::splat(w).two_prod(a);
        let ([hi0, hi1, _], [lo0, lo1, _]) = (hi.thrice(), lo.thrice());
        let [b0, b1] = b.cycle();
        [((hi0, lo0), b0), ((hi1, lo1), b1), ((hi, lo), b)]
    }

    #[inline(always)]
    fn by_row<F: Four>(self) -> (Entries<F, CERT>, f64) {
        let mut rows = self.a.iter().zip(self.b).zip(self.w);
        let Some(((a, b), &w)) = rows.next() else {
            return (([Acc::new(F::splat(0.0)); 2], Acc::new(0.0)), 0.0);
        };
        let [ca, cb] = &self.centers;
        let centers = [F::row(ca), F::row(cb)];
        let [(p, x), (q, y), (r, z)] = Self::row(centers, a, b, w);
        let mut sums = (
            Acc::product3(p, x),
            Acc::product3(q, y),
            Acc::product3(r, z),
        );
        let mut third = z.abs();
        for ((a, b), &w) in rows {
            let [(p, x), (q, y), (r, z)] = Self::row(centers, a, b, w);
            sums.0 = sums.0.add_product3(p, x);
            sums.1 = sums.1.add_product3(q, y);
            sums.2 = sums.2.add_product3(r, z);
            if CERT {
                third = third + z.abs();
            }
        }
        let [_, _, last, _] = sums.2.numbers();
        let third = if CERT {
            let [x, y, z, _] = third.array();
            x + y + z
        } else {
            0.0
        };
        (([sums.0, sums.1], last), third)
    }

    /// The columns of eight rows of `a` or `b`.
    #[inline(always)]
    fn columns<E: Eight>(rows: &[Row; 8], center: &Row) -> [E; 3] {
        let [x, y, z] = E::columns(E::load_rows(rows));
        if !CENTERED {
            return [x, y, z];
        }
        let [cx, cy, cz] = *center;
        [x - E::splat(cx), y - E::splat(cy), z - E::splat(cz)]
    }

    #[inline(always)]
    fn by_block<E: Eight>(self) -> (Entries<E::Half, CERT>, f64) {
        /// Adds to `sums`, or replaces them by the products of the `FIRST` block.
        #[inline(always)]
        fn add<E: Eight, const CERT: bool, const FIRST: bool>(
            sums: &mut [[Acc<E, CERT>; 3]; 3],
            third: &mut E,
            a: [E; 3],
            b: [E; 3],
            w: E,
        ) {
            for j in 0..3 {
                let (wa, row) = (w.two_prod(a[j]), &mut sums[j]);
                for k in 0..3 {
                    row[k] = if FIRST {
                        Acc::product3(wa, b[k])
                    } else {
                        row[k].add_product3(wa, b[k])
                    };
                }
            }
            if CERT {
                *third = *third + (b[0].abs() + (b[1].abs() + b[2].abs()));
            }
        }
        let [ca, cb] = &self.centers;
        let ((a, _), (b, _), (w, _)) = (self.a.as_chunks(), self.b.as_chunks(), self.w.as_chunks());
        let zero = E::splat(0.0);
        let mut sums = [[Acc::<E, CERT>::new(zero); 3]; 3];
        let mut third = zero;
        let (a0, b0) = (Self::columns(&a[0], ca), Self::columns(&b[0], cb));
        add::<E, CERT, true>(&mut sums, &mut third, a0, b0, E::load(&w[0]));
        for ((a, b), w) in a[1..].iter().zip(&b[1..]).zip(&w[1..]) {
            let (a, b) = (Self::columns(a, ca), Self::columns(b, cb));
            add::<E, CERT, false>(&mut sums, &mut third, a, b, E::load(w));
        }
        if let (Some((a, k)), Some((b, _)), Some((w, _))) =
            (left_out(self.a), left_out(self.b), left_out(self.w))
        {
            let (a, b) = (Self::columns(a, ca), Self::columns(b, cb));
            let w = E::load(w).and(E::last(k));
            add::<E, CERT, false>(&mut sums, &mut third, a, b, w);
        }
        let [[h00, h01, h02], [h10, h11, h12], [h20, h21, h22]] = sums;
        let first = Acc::fold8_each([h00, h01, h02, h10]);
        let second = Acc::fold8_each([h11, h12, h20, h21]);
        let third = if CERT { add_lanes(third) } else { 0.0 };
        (([first, second], h22.fold8()), third)
    }

    /// The sums, and with `CERT` a number that no factor `b_i[k]` exceeds.
    #[inline(always)]
    fn sums<E: Eight>(self) -> (Entries<E::Half, CERT>, f64) {
        if self.a.len() < ONE_BY_ONE {
            self.by_row()
        } else {
            self.by_block::<E>()
        }
    }
}

impl<const CENTERED: bool> Job for Covariance<'_, CENTERED, false> {
    type Out = [[f64; 3]; 3];
    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        let (([p, q], last), _) = self.sums::<E>();
        matrix(p.value().array(), q.value().array(), last.value())
    }
}

impl<const CENTERED: bool> Job for Covariance<'_, CENTERED, true> {
    type Out = ([[Acc<f64, true>; 3]; 3], f64);
    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        let (([p, q], last), third) = self.sums::<E>();
        (matrix(p.numbers(), q.numbers(), last), third)
    }
}

/// Weighted covariance `H[j][k] = sum_i w_i a_i[j] b_i[k]`, compensated.
///
/// # Panics
/// If the slices differ in length.
#[must_use]
pub fn frame_covariance(a: &[Row], b: &[Row], w: &[f64]) -> [[f64; 3]; 3] {
    let lengths = [b.len(), w.len()];
    assert_eq!(
        [a.len(); 2],
        lengths,
        "frame_covariance: slice lengths differ"
    );
    let centers = [[0.0; 3]; 2];
    let sums = dispatch(Covariance::<false, false> { a, b, w, centers });
    finite_or_exact(sums, |j, k| exact_covariance(a, b, w, [0.0; 2], j, k))
}

/// The exact entry `j k` of the covariance, rounded once, with the entries `j` and `k` of the
/// two centers.
fn exact_covariance(
    a: &[Row],
    b: &[Row],
    w: &[f64],
    [ca, cb]: [f64; 2],
    j: usize,
    k: usize,
) -> f64 {
    let rows = a.iter().zip(b).zip(w);
    exact_sum_of(rows.map(|((a, b), &w)| [w, a[j] - ca, b[k] - cb]))
}

/// Weighted covariance `H[j][k] = sum_i w_i (a_i[j] - ca[j]) (b_i[k] - cb[k])`. The
/// differences are rounded, and the sum of their products is compensated.
///
/// # Panics
/// If the slices differ in length.
#[must_use]
pub fn frame_centered_covariance(
    a: &[Row],
    b: &[Row],
    w: &[f64],
    ca: Row,
    cb: Row,
) -> [[f64; 3]; 3] {
    let lengths = [b.len(), w.len()];
    assert_eq!(
        [a.len(); 2],
        lengths,
        "frame_centered_covariance: slice lengths differ"
    );
    let centers = [ca, cb];
    let sums = dispatch(Covariance::<true, false> { a, b, w, centers });
    finite_or_exact(sums, |j, k| exact_covariance(a, b, w, [ca[j], cb[k]], j, k))
}

/// The exact covariance `H[j][k] = sum_i w_i a_i[j] b_i[k]`, correctly rounded.
///
/// # Panics
/// If the slices differ in length.
#[must_use]
pub fn frame_exact_covariance(a: &[Row], b: &[Row], w: &[f64]) -> [[f64; 3]; 3] {
    let n = a.len();
    let lengths = [b.len(), w.len()];
    assert_eq!(
        [n; 2], lengths,
        "frame_exact_covariance: slice lengths differ"
    );
    let centers = [[0.0; 3]; 2];
    let h = in_default(|| {
        let (sums, third) = dispatch(Covariance::<false, true> { a, b, w, centers });
        let [[h00, h01, h02], [h10, h11, h12], [h20, h21, h22]] = sums;
        let sums = [h00, h01, h02, h10, h11, h12, h20, h21, h22];
        let ordinary = LazyCell::new(|| ordinary(&[a.as_flattened(), b.as_flattened(), w]));
        settle(sums, n, underflow(n, third), &|| *ordinary, &|jk, i| {
            [w[i], a[i][jk / 3], b[i][jk % 3]]
        })
    });
    [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], h[8]]]
}

/// `sum_i m_i |v_i|^2`, or nothing if a mass has its sign bit set.
#[derive(Clone, Copy)]
struct Kinetic<'a> {
    m: &'a [f64],
    v: &'a [Row],
}

/// `m |v|^2` in plain arithmetic.
#[inline(always)]
fn twice_energy<L: Lanes>(m: L, [x, y, z]: [L; 3]) -> L {
    m * ((x * x + y * y) + z * z)
}

impl Job for Kinetic<'_> {
    type Out = Option<f64>;
    #[inline(always)]
    fn run<E: Eight>(self) -> Option<f64> {
        #[inline(always)]
        fn add<E: Eight>(sums: &mut [Acc<E, false>; 3], m: E, v: &[Row; 8]) {
            let (m, v) = (m.thrice(), E::load_rows(v));
            for k in 0..3 {
                sums[k] = sums[k].add_product_upward(m[k], v[k] * v[k]);
            }
        }
        let Self { m, v } = self;
        if let (Ok(m), Ok(v)) = (<&[f64; 8]>::try_from(m), <&[Row; 8]>::try_from(v)) {
            let m = E::load(m);
            let sum = add_lanes(twice_energy(m, E::columns(E::load_rows(v))));
            return if (-m).all_negative() { Some(sum) } else { None };
        }
        if let (Ok(m), Ok(v)) = (<&[f64; 4]>::try_from(m), <&[Row; 4]>::try_from(v)) {
            let (m, (v, _)) = (E::Half::load(m), v.as_flattened().as_chunks());
            let v = [
                E::Half::load(&v[0]),
                E::Half::load(&v[1]),
                E::Half::load(&v[2]),
            ];
            let [a, b, c, d] = twice_energy(m, E::Half::columns(v)).array();
            let sum = (a + b) + (c + d);
            return if (-m).all_negative() { Some(sum) } else { None };
        }
        if m.len() < 8 {
            let mut sum = Acc::<E::Half, false>::new(E::Half::splat(0.0));
            for (&m, v) in m.iter().zip(v) {
                if m.is_sign_negative() {
                    return None;
                }
                let v = E::Half::row(v);
                sum = sum.add_product_upward(E::Half::splat(m), v * v);
            }
            return Some(sum.fold4().value());
        }
        let mut sums = [Acc::new(E::splat(0.0)); 3];
        // The sign bit of a lane stays set while no mass in that lane has one.
        let mut unsigned = E::splat(-0.0);
        for (m, v) in m.as_chunks().0.iter().zip(v.as_chunks().0) {
            let m = E::load(m);
            unsigned = unsigned.and(-m);
            add(&mut sums, m, v);
        }
        if let (Some((m, k)), Some((v, _))) = (left_out(m), left_out(v)) {
            let m = E::load(m).and(E::last(k));
            unsigned = unsigned.and(-m);
            add(&mut sums, m, v);
        }
        let [p, q, r] = sums;
        let sum = p.merge(q).merge(r).fold8().value();
        if unsigned.all_negative() {
            Some(sum)
        } else {
            None
        }
    }
}

/// `sum_i m_i |v_i|^2` for masses of any sign, whose terms may cancel.
#[derive(Clone, Copy)]
struct SignedKinetic<'a, const CERT: bool> {
    m: &'a [f64],
    v: &'a [Row],
}

impl<const CERT: bool> Job for SignedKinetic<'_, CERT> {
    /// The sum, and with `CERT` a number that no mass exceeds.
    type Out = (Acc<f64, CERT>, f64);
    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        #[inline(always)]
        fn add<E: Eight, const CERT: bool>(
            sums: &mut [Acc<E, CERT>; 3],
            third: &mut E,
            m: E,
            v: &[Row; 8],
        ) {
            if CERT {
                *third = *third + m.abs();
            }
            let (m, v) = (m.thrice(), E::load_rows(v));
            for k in 0..3 {
                sums[k] = sums[k].add_product3(v[k].two_prod(v[k]), m[k]);
            }
        }
        let Self { m, v } = self;
        if m.len() < 8 {
            let mut sum = Acc::new(E::Half::splat(0.0));
            let mut third = 0.0;
            for (&m, v) in m.iter().zip(v) {
                let v = E::Half::row(v);
                sum = sum.add_product3(v.two_prod(v), E::Half::splat(m));
                third += m.abs();
            }
            return (sum.fold4(), third);
        }
        let zero = E::splat(0.0);
        let (mut sums, mut third) = ([Acc::new(zero); 3], zero);
        for (m, v) in m.as_chunks().0.iter().zip(v.as_chunks().0) {
            add(&mut sums, &mut third, E::load(m), v);
        }
        if let (Some((m, k)), Some((v, _))) = (left_out(m), left_out(v)) {
            add(&mut sums, &mut third, E::load(m).and(E::last(k)), v);
        }
        let [p, q, r] = sums;
        let third = if CERT { add_lanes(third) } else { 0.0 };
        (p.merge(q).merge(r).fold8(), third)
    }
}

/// Kinetic energy `sum_i 0.5 m_i |v_i|^2`.
///
/// Without a negative mass no terms cancel. The sum then keeps the errors of its additions
/// and of the products with the masses, and is within two units in the last place of the
/// exact value. Four and eight rows go through plain arithmetic, which is as good for so few
/// terms and faster. With a negative mass the errors of the squares count as well.
///
/// # Panics
/// If the slices differ in length.
#[must_use]
pub fn frame_kinetic(m: &[f64], v: &[Row]) -> f64 {
    assert_eq!(m.len(), v.len(), "frame_kinetic: slice lengths differ");
    let twice = match dispatch(Kinetic { m, v }) {
        Some(sum) => sum,
        None => dispatch(SignedKinetic::<false> { m, v }).0.value(),
    };
    if twice.is_finite() {
        0.5 * twice
    } else {
        large_kinetic(m, v)
    }
}

/// [`frame_kinetic`] where twice the energy, or a part of it, overflows.
#[cold]
#[inline(never)]
fn large_kinetic(m: &[f64], v: &[Row]) -> f64 {
    let terms = m.iter().zip(v).map(|(&m, &v)| twice_energy(0.5 * m, v));
    let plain = terms.fold(0.0, |sum, term| sum + term);
    if plain.is_finite() {
        return plain;
    }
    let terms = m.iter().zip(v).flat_map(|(&m, v)| v.map(|v| [m, v, v]));
    exact_sum_scaled(terms, -1)
}

/// The exact kinetic energy `sum_i 0.5 m_i |v_i|^2`, correctly rounded.
///
/// # Panics
/// If the slices differ in length.
#[must_use]
pub fn frame_exact_kinetic(m: &[f64], v: &[Row]) -> f64 {
    // Twice the smallest normal number. From here on, a number can be halved exactly.
    const HALVES: f64 = 2.0 * f64::MIN_POSITIVE;
    let n = m.len();
    assert_eq!(n, v.len(), "frame_exact_kinetic: slice lengths differ");
    in_default(|| {
        let (sum, third) = dispatch(SignedKinetic::<true> { m, v });
        if let Some(twice) = sum.rounded(per_lane(n), underflow(3 * n, third))
            && (HALVES..=f64::MAX).contains(&twice.abs())
        {
            return 0.5 * twice;
        }
        let v = v.as_flattened();
        settle_open(sum, 3 * n, &|| ordinary(&[m, v]), &|i| {
            let (m, v) = (m[i / 3], v[i]);
            // If both are below `HALVES`, no bit of the product counts.
            if m.abs() >= HALVES {
                [v, v, 0.5 * m]
            } else {
                [0.5 * v, v, m]
            }
        })
    })
}

/// `sum_i |a_i - b_i|^2` in plain arithmetic.
#[derive(Clone, Copy)]
struct SquaredDistance<'a> {
    a: &'a [Row],
    b: &'a [Row],
}

/// Eight packed rows `a - b`.
#[inline(always)]
fn differences<E: Eight>(a: &[Row; 8], b: &[Row; 8]) -> [E; 3] {
    let (a, b) = (E::load_rows(a), E::load_rows(b));
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// [`differences`] in the last `k` rows and zeros in the others.
#[inline(always)]
fn last_differences<E: Eight>(a: &[Row; 8], b: &[Row; 8], k: usize) -> [E; 3] {
    let (d, keep) = (differences::<E>(a, b), E::last(k).thrice());
    [d[0].and(keep[0]), d[1].and(keep[1]), d[2].and(keep[2])]
}

impl SquaredDistance<'_> {
    /// Row `i` goes to sum `i mod 4`, except that the last `n mod 4` rows go to the first
    /// sums in order. Needs no vectors.
    #[inline(always)]
    fn by_row(self) -> f64 {
        #[inline(always)]
        fn square([ax, ay, az]: &Row, [bx, by, bz]: &Row) -> f64 {
            let (x, y, z) = (ax - bx, ay - by, az - bz);
            (x * x + y * y) + z * z
        }
        let ((a, a_rest), (b, b_rest)) = (self.a.as_chunks::<4>(), self.b.as_chunks::<4>());
        let mut sums = [0.0; 4];
        for (a, b) in a.iter().zip(b) {
            for (sum, (a, b)) in sums.iter_mut().zip(a.iter().zip(b)) {
                *sum += square(a, b);
            }
        }
        for (sum, (a, b)) in sums.iter_mut().zip(a_rest.iter().zip(b_rest)) {
            *sum += square(a, b);
        }
        (sums[0] + sums[1]) + (sums[2] + sums[3])
    }
}

impl Job for SquaredDistance<'_> {
    type Out = f64;
    #[inline(always)]
    fn run<E: Eight>(self) -> f64 {
        #[inline(always)]
        fn add<E: Eight>(sums: &mut [E; 3], d: [E; 3]) {
            for k in 0..3 {
                sums[k] = sums[k] + d[k] * d[k];
            }
        }
        let Self { a, b } = self;
        let mut sums = [E::splat(0.0); 3];
        for (a, b) in a.as_chunks().0.iter().zip(b.as_chunks().0) {
            add(&mut sums, differences(a, b));
        }
        if let (Some((a, k)), Some((b, _))) = (left_out(a), left_out(b)) {
            add(&mut sums, last_differences(a, b, k));
        }
        add_lanes((sums[0] + sums[1]) + sums[2])
    }
}

/// `sum_i |a_i - b_i|^2` with a certificate, for the rounded differences.
#[derive(Clone, Copy)]
struct ExactSquaredDistance<'a> {
    a: &'a [Row],
    b: &'a [Row],
}

impl Job for ExactSquaredDistance<'_> {
    type Out = Acc<f64, true>;
    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        #[inline(always)]
        fn add<E: Eight>(sums: &mut [Acc<E, true>; 3], d: [E; 3]) {
            for k in 0..3 {
                sums[k] = sums[k].add_product(d[k], d[k]);
            }
        }
        let Self { a, b } = self;
        if a.len() < 8 {
            let mut sum = Acc::new(E::Half::splat(0.0));
            for (a, b) in a.iter().zip(b) {
                let d = E::Half::row(a) - E::Half::row(b);
                sum = sum.add_product(d, d);
            }
            return sum.fold4();
        }
        let mut sums = [Acc::new(E::splat(0.0)); 3];
        for (a, b) in a.as_chunks().0.iter().zip(b.as_chunks().0) {
            add(&mut sums, differences(a, b));
        }
        if let (Some((a, k)), Some((b, _))) = (left_out(a), left_out(b)) {
            add(&mut sums, last_differences(a, b, k));
        }
        let [p, q, r] = sums;
        p.merge(q).merge(r).fold8()
    }
}

/// Root mean square deviation `sqrt(sum_i |a_i - b_i|^2 / n)`, and zero for empty frames.
///
/// The squares are added in plain arithmetic, because none of them is negative. The result
/// does not overflow or vanish with the squares: if they leave the range of binary64, they
/// are computed again from scaled differences.
///
/// # Panics
/// If the slices differ in length.
#[must_use]
pub fn frame_rmsd(a: &[Row], b: &[Row]) -> f64 {
    let n = a.len();
    assert_eq!(n, b.len(), "frame_rmsd: slice lengths differ");
    // Down to here the squares that vanish are too small to matter.
    const SMALLEST: f64 = f64::from_bits((1023 - 900) << 52);
    let job = SquaredDistance { a, b };
    let sum = if n < ONE_BY_ONE {
        job.by_row()
    } else {
        dispatch(job)
    };
    if (SMALLEST..=f64::MAX).contains(&sum) {
        sqrt_f64(sum / count(n))
    } else {
        rmsd_scaled(a.as_flattened(), b.as_flattened(), sum)
    }
}

/// [`frame_rmsd`] from differences that are scaled to a largest magnitude below one.
#[cold]
#[inline(never)]
fn rmsd_scaled(a: &[f64], b: &[f64], sum: f64) -> f64 {
    let mut largest = 0.0f64;
    for (a, b) in a.iter().zip(b) {
        largest = largest.max((a - b).abs());
    }
    if sum.is_nan() || largest == 0.0 || largest.is_infinite() {
        return if sum.is_nan() { sum } else { largest };
    }
    let exponent = frexp_exp(largest);
    let mut sum = 0.0;
    for (a, b) in a.iter().zip(b) {
        let d = ldexp_f64(a - b, -exponent);
        sum += d * d;
    }
    ldexp_f64(sqrt_f64(sum / count(a.len() / 3)), exponent)
}

/// The exact sum `sum_i |a_i - b_i|^2` over the rounded differences, correctly rounded.
///
/// # Panics
/// If the slices differ in length.
#[must_use]
pub fn frame_exact_sqdist(a: &[Row], b: &[Row]) -> f64 {
    let n = a.len();
    assert_eq!(n, b.len(), "frame_exact_sqdist: slice lengths differ");
    in_default(|| {
        let sum = dispatch(ExactSquaredDistance { a, b });
        let (a, b) = (a.as_flattened(), b.as_flattened());
        match sum.rounded(per_lane(n), underflow(3 * n, 0.0)) {
            Some(sum) => sum,
            None => settle_open(sum, 3 * n, &|| a == b, &|i| [a[i] - b[i]; 2]),
        }
    })
}

/// `out_i = (m_i - from) R + to` for eight rows or more.
struct Rotate<'a> {
    m: &'a [Row],
    rot: &'a [[f64; 3]; 3],
    from: Row,
    to: Row,
    out: &'a mut [Row],
}

/// One row, or one in every lane.
#[inline(always)]
fn rotate<L: Lanes>([x, y, z]: [L; 3], rot: &[[f64; 3]; 3], from: Row, to: Row) -> [L; 3] {
    #[inline(always)]
    fn coordinate<L: Lanes>([x, y, z]: [L; 3], rot: &[[f64; 3]; 3], k: usize, to: f64) -> L {
        let [a, b, c] = [rot[0][k], rot[1][k], rot[2][k]];
        ((x * L::splat(a) + y * L::splat(b)) + z * L::splat(c)) + L::splat(to)
    }
    let p = [
        x - L::splat(from[0]),
        y - L::splat(from[1]),
        z - L::splat(from[2]),
    ];
    [
        coordinate(p, rot, 0, to[0]),
        coordinate(p, rot, 1, to[1]),
        coordinate(p, rot, 2, to[2]),
    ]
}

impl Job for Rotate<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        #[inline(always)]
        fn block<E: Eight>(
            m: &[Row; 8],
            rot: &[[f64; 3]; 3],
            from: Row,
            to: Row,
            out: &mut [Row; 8],
        ) {
            let columns = rotate(E::columns(E::load_rows(m)), rot, from, to);
            E::store_rows(E::packed(columns), out);
        }
        let Self {
            m,
            rot,
            from,
            to,
            out,
        } = self;
        for (m, out) in m.as_chunks().0.iter().zip(out.as_chunks_mut().0) {
            block::<E>(m, rot, from, to, out);
        }
        // Some rows of the last whole block come out a second time, with the same bits.
        if let (Some((m, _)), Some(out)) = (left_out(m), out.last_chunk_mut()) {
            block::<E>(m, rot, from, to, out);
        }
    }
}

/// Rotates the rows of `m` about `cm` with a rotation in row form and moves `cm` to `cr`:
/// `out_i = (m_i - cm) R + cr`, in plain arithmetic.
///
/// # Panics
/// If the slices differ in length.
pub fn frame_rotate(m: &[Row], rot: &[[f64; 3]; 3], cm: Row, cr: Row, out: &mut [Row]) {
    assert_eq!(m.len(), out.len(), "frame_rotate: slice lengths differ");
    if m.len() < 8 {
        for (m, out) in m.iter().zip(out) {
            *out = rotate(*m, rot, cm, cr);
        }
        return;
    }
    let (from, to) = (cm, cr);
    dispatch(Rotate {
        m,
        rot,
        from,
        to,
        out,
    });
}

/// The correctly rounded values of `N` exact sums of `n` products each. Product `i` of sum
/// `s` has the factors `term(s, i)`, and `tiny` is an [`underflow`]. For `zero` see
/// [`settle_open`].
#[inline(always)]
fn settle<const N: usize, const F: usize>(
    sums: [Acc<f64, true>; N],
    n: usize,
    tiny: f64,
    zero: &dyn Fn() -> bool,
    term: &dyn Fn(usize, usize) -> [f64; F],
) -> [f64; N] {
    core::array::from_fn(|s| match sums[s].rounded(per_lane(n), tiny) {
        Some(sum) => sum,
        None => settle_open(sums[s], n, zero, &|i| term(s, i)),
    })
}

/// The correctly rounded value of a sum of `n` products with the factors `term(i)` that its
/// certificate leaves open. If `sum` is zero and nothing was rounded away, `is_zero` tells
/// whether all errors were large enough to be seen, so that the exact sum is zero as well.
#[cold]
#[inline(never)]
fn settle_open<const F: usize>(
    sum: Acc<f64, true>,
    n: usize,
    is_zero: &dyn Fn() -> bool,
    term: &dyn Fn(usize) -> [f64; F],
) -> f64 {
    if !(sum.is_zero() && is_zero()) {
        let sum = exact_sum_of_products(n, term);
        if !sum.is_finite() {
            // The parts of a product that overflows are no numbers.
            return exact_sum_of((0..n).map(|i| {
                let factors = term(i);
                core::array::from_fn(|k| factors.get(k).copied().unwrap_or(1.0))
            }));
        }
        if sum != 0.0 {
            return sum;
        }
    }
    zero(n, |i| {
        let signs = term(i).map(f64::is_sign_negative);
        signs.into_iter().fold(false, |a, b| a ^ b)
    })
}

/// The zero that `n` terms add up to. It is negative if all of them are, as in plain
/// arithmetic.
fn zero(n: usize, negative: impl Fn(usize) -> bool) -> f64 {
    if n > 0 && (0..n).all(negative) {
        -0.0
    } else {
        0.0
    }
}

/// Whether each of these numbers is zero or not below `2^-300`. The errors of a product of
/// three of them are multiples of `2^-1056`, so none of them can vanish.
fn ordinary(numbers: &[&[f64]]) -> bool {
    const SMALLEST: f64 = f64::from_bits((1023 - 300) << 52);
    numbers.iter().all(|x| {
        // Without an early end the loop runs on vectors.
        let small = |x: &f64| (*x != 0.0) & (x.abs() < SMALLEST);
        !x.iter().fold(false, |any, x| any | small(x))
    })
}

/// The exact sum of `n` products of two or three factors, correctly rounded.
fn exact_sum_of_products<const F: usize>(n: usize, term: &dyn Fn(usize) -> [f64; F]) -> f64 {
    const BLOCK: usize = 64;
    let mut sum = ReproAcc::new();
    for start in (0..n).step_by(BLOCK) {
        let len = BLOCK.min(n - start);
        let mut factors = [[0.0; BLOCK]; F];
        for k in 0..len {
            for (column, factor) in factors.iter_mut().zip(term(start + k)) {
                column[k] = factor;
            }
        }
        if let [a, b] = &factors[..] {
            sum.add_dot_slice(&a[..len], &b[..len]);
            continue;
        }
        // The parts of all products, without those that are zero.
        let mut parts = [0.0; 4 * BLOCK];
        let mut used = 0;
        let [a, b, c] = [0, 1, 2].map(|f| &factors[f][..len]);
        for ((&a, &b), &c) in a.iter().zip(b).zip(c) {
            for part in split_product([a, b, c]) {
                parts[used] = part;
                used += usize::from(part != 0.0);
            }
        }
        sum.add_slice(&parts[..used]);
    }
    sum.finalize()
}

/// Four numbers whose sum is the exact product of three, down to the smallest number.
fn split_product(factors: [f64; 3]) -> [f64; 4] {
    if factors.iter().any(|x| *x == 0.0 || !x.is_finite()) {
        // Only the signs of the other factors matter, and they cannot overflow or vanish.
        let special = |x: &f64| *x == 0.0 || !x.is_finite();
        let [a, b, c] = factors.map(|x| if special(&x) { x } else { 1f64.copysign(x) });
        return [a * b * c, 0.0, 0.0, 0.0];
    }
    // A product of two factors may leave the range in which the product of all three lies.
    let scale = factors.map(frexp_exp);
    let far = scale.iter().any(|e| !(-300..=300).contains(e));
    let [mut a, mut b, mut c] = factors;
    if far {
        a = ldexp_f64(a, -scale[0]);
        b = ldexp_f64(b, -scale[1]);
        c = ldexp_f64(c, -scale[2]);
    }
    let (hi, lo) = two_prod_fma(a, b);
    let ((p, q), (r, s)) = (two_prod_fma(hi, c), two_prod_fma(lo, c));
    let parts = [p, q, r, s];
    if far {
        return parts.map(|x| ldexp_f64(x, scale.iter().sum()));
    }
    parts
}

/// Certified 3x3 cell geometry summary (exact determinant, singular values, condition number, rank).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellGeometry {
    /// Exact signed cell determinant `det(H) = a . (b x c)` via full-range 3-factor accumulation.
    pub signed_volume: f64,
    /// Exact cell volume `|det(H)|`.
    pub volume: f64,
    /// Descending singular values `[sigma_max, sigma_mid, sigma_min]`.
    pub singular_values: [f64; 3],
    /// Condition number `sigma_max / sigma_min` (`+inf` when singular, `NaN` on invalid inputs).
    pub condition_number: f64,
    /// Certified numerical rank in `0..=3`.
    pub rank: u32,
    /// Zero-padded alignment field for C ABI wire compatibility.
    pub reserved: u32,
}

/// Certified crystallographic triclinic cell matrix and geometry from `(a, b, c, alpha, beta, gamma)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriclinicCell {
    /// Row-major 3x3 cell matrix `[ax, ay, az, bx, by, bz, cx, cy, cz]` with `a` along `+x`
    /// and `b` in the `xy` plane.
    pub h: [f64; 9],
    /// Exact cell volume `|det(H)|`.
    pub volume: f64,
    /// Descending singular values `[sigma_max, sigma_mid, sigma_min]`.
    pub singular_values: [f64; 3],
    /// Condition number `sigma_max / sigma_min` (`+inf` when singular, `NaN` on invalid inputs).
    pub condition_number: f64,
    /// Certified numerical rank in `0..=3`.
    pub rank: u32,
    /// Zero-padded alignment field for C ABI wire compatibility.
    pub reserved: u32,
}

impl TriclinicCell {
    /// Return the 3x3 cell matrix as row vectors `[a_vec, b_vec, c_vec]`.
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> [[f64; 3]; 3] {
        [
            [self.h[0], self.h[1], self.h[2]],
            [self.h[3], self.h[4], self.h[5]],
            [self.h[6], self.h[7], self.h[8]],
        ]
    }
}

/// Compute exact signed determinant, volume, singular values, condition number, and numerical
/// rank of a 3x3 lattice cell matrix `h` (`[a_vec, b_vec, c_vec]`).
///
/// The triple scalar product `det(H)` is accumulated in [`crate::repro::ExactTripleAcc`] so
/// extreme aspect-ratio and near-coplanar cells suffer zero intermediate cancellation or overflow.
/// Pass `tol <= 0.0` for the default relative singular-value rank threshold `8 * eps * sigma_max`.
#[must_use]
pub fn cell_geometry_certified(h: &[[f64; 3]; 3], tol: f64) -> CellGeometry {
    use crate::repro::ExactTripleAcc;

    let all_finite = h.iter().flatten().all(|v| v.is_finite());
    if !all_finite || tol.is_nan() || tol < 0.0 {
        return CellGeometry {
            signed_volume: f64::NAN,
            volume: f64::NAN,
            singular_values: [f64::NAN; 3],
            condition_number: f64::NAN,
            rank: 0,
            reserved: 0,
        };
    }

    let mut det = ExactTripleAcc::new();
    det.add_prod3(h[0][0], h[1][1], h[2][2]);
    det.add_prod3(h[0][1], h[1][2], h[2][0]);
    det.add_prod3(h[0][2], h[1][0], h[2][1]);
    det.add_prod3(-h[0][2], h[1][1], h[2][0]);
    det.add_prod3(-h[0][1], h[1][0], h[2][2]);
    det.add_prod3(-h[0][0], h[1][2], h[2][1]);
    let signed_volume = det.finalize();
    let volume = signed_volume.abs();

    let sv = frame_singular_values(h);
    let condition_number = if sv[0] == 0.0 || sv[2] == 0.0 {
        f64::INFINITY
    } else {
        sv[0] / sv[2]
    };
    let thresh = if tol > 0.0 {
        tol
    } else {
        8.0 * f64::EPSILON * sv[0]
    };
    let rank = if sv[0] == 0.0 {
        0
    } else {
        sv.iter().filter(|&&s| s > thresh).count() as u32
    };

    CellGeometry {
        signed_volume,
        volume,
        singular_values: sv,
        condition_number,
        rank,
        reserved: 0,
    }
}

/// Construct a certified crystallographic triclinic 3x3 cell matrix from lengths `(a, b, c)` and
/// inter-axial angles `(alpha_deg, beta_deg, gamma_deg)` in degrees.
///
/// Uses exact-quadrant double-double degree trigonometry and the factored half-perimeter identity
/// `4 sin(s) sin(s - alpha) sin(s - beta) sin(s - gamma)` for `c_z`, eliminating catastrophic
/// cancellation near flat / near-singular triclinic cells while preserving exact zeros for
/// orthorhombic and hexagonal cells (`90`, `60`, `120` degrees).
#[must_use]
pub fn triclinic_cell_certified(
    a: f64,
    b: f64,
    c: f64,
    alpha_deg: f64,
    beta_deg: f64,
    gamma_deg: f64,
) -> TriclinicCell {
    use crate::special::{dd_add, dd_div, dd_mul, dd_sqrt, sincos_deg_dd};

    let invalid = || TriclinicCell {
        h: [f64::NAN; 9],
        volume: f64::NAN,
        singular_values: [f64::NAN; 3],
        condition_number: f64::NAN,
        rank: 0,
        reserved: 0,
    };

    if !(a >= 0.0 && b >= 0.0 && c >= 0.0 && a.is_finite() && b.is_finite() && c.is_finite()) {
        return invalid();
    }
    if !(alpha_deg > 0.0
        && alpha_deg < 180.0
        && beta_deg > 0.0
        && beta_deg < 180.0
        && gamma_deg > 0.0
        && gamma_deg < 180.0)
    {
        return invalid();
    }

    // Exact single-rounded half-perimeter factors:
    //   s = (alpha + beta + gamma) / 2,  180 - s = (360 - alpha - beta - gamma) / 2,
    //   s - alpha = (beta + gamma - alpha) / 2, etc.
    let s = 0.5 * repro_sum(&[alpha_deg, beta_deg, gamma_deg]);
    let s_comp = 0.5 * repro_sum(&[360.0, -alpha_deg, -beta_deg, -gamma_deg]);
    let s_ma = 0.5 * repro_sum(&[beta_deg, gamma_deg, -alpha_deg]);
    let s_mb = 0.5 * repro_sum(&[alpha_deg, gamma_deg, -beta_deg]);
    let s_mc = 0.5 * repro_sum(&[alpha_deg, beta_deg, -gamma_deg]);
    if !(s > 0.0 && s_comp >= 0.0 && s_ma >= 0.0 && s_mb >= 0.0 && s_mc >= 0.0) {
        return invalid();
    }

    let (_, ca) = sincos_deg_dd(alpha_deg);
    let (_, cb) = sincos_deg_dd(beta_deg);
    let (sg, cg) = sincos_deg_dd(gamma_deg);

    let bx_dd = dd_mul((b, 0.0), cg);
    let by_dd = dd_mul((b, 0.0), sg);
    let cx_dd = dd_mul((c, 0.0), cb);
    let cb_cg = dd_mul(cb, cg);
    let cy_num = dd_add(ca, (-cb_cg.0, -cb_cg.1));
    let cy_dd = dd_div(dd_mul((c, 0.0), cy_num), sg);

    let cz = if alpha_deg == 90.0 && beta_deg == 90.0 {
        c
    } else if s_comp == 0.0 || s_ma == 0.0 || s_mb == 0.0 || s_mc == 0.0 {
        0.0
    } else {
        // sin(s) = sin(180 - s) when s > 90; using s_comp preserves all 53 bits as s -> 180.
        let (sin_s, _) = if s > 90.0 {
            sincos_deg_dd(s_comp)
        } else {
            sincos_deg_dd(s)
        };
        let (sin_ma, _) = sincos_deg_dd(s_ma);
        let (sin_mb, _) = sincos_deg_dd(s_mb);
        let (sin_mc, _) = sincos_deg_dd(s_mc);
        let prod = dd_mul(dd_mul(sin_s, sin_ma), dd_mul(sin_mb, sin_mc));
        let root = dd_sqrt(prod);
        let omega = (2.0 * root.0, 2.0 * root.1);
        let cz_dd = dd_div(dd_mul((c, 0.0), omega), sg);
        let v = cz_dd.0 + cz_dd.1;
        if v < 0.0 { 0.0 } else { v }
    };

    let bx = bx_dd.0 + bx_dd.1;
    let by = by_dd.0 + by_dd.1;
    let cx = cx_dd.0 + cx_dd.1;
    let cy = cy_dd.0 + cy_dd.1;
    let rows = [[a, 0.0, 0.0], [bx, by, 0.0], [cx, cy, cz]];
    let geom = cell_geometry_certified(&rows, 0.0);

    TriclinicCell {
        h: [a, 0.0, 0.0, bx, by, 0.0, cx, cy, cz],
        volume: geom.volume,
        singular_values: geom.singular_values,
        condition_number: geom.condition_number,
        rank: geom.rank,
        reserved: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eft::sum2;
    use crate::lanes::packed::testing::{Bits, on_every_isa};
    use crate::lanes::sum::Sum;
    use alloc::vec;
    use alloc::vec::Vec;

    /// Every remainder of eight on both sides of each change of method.
    const LENGTHS: core::ops::Range<usize> = 0..76;

    struct Frames {
        a: Vec<Row>,
        b: Vec<Row>,
        w: Vec<f64>,
    }

    impl Frames {
        fn new(bits: &mut Bits, n: usize, spread: u64) -> Self {
            let mut rows = || -> Vec<Row> {
                (0..n)
                    .map(|_| core::array::from_fn(|_| bits.number(spread)))
                    .collect()
            };
            let (a, b) = (rows(), rows());
            let w = (0..n).map(|_| bits.number(spread)).collect();
            Self { a, b, w }
        }

        /// The products of the second half cancel those of the first, but for the last bit of
        /// a factor.
        fn cancelling(bits: &mut Bits, n: usize, spread: u64) -> Self {
            let mut frames = Self::new(bits, n, spread);
            for i in 0..n / 2 {
                let j = n / 2 + i;
                frames.a[j] = frames.a[i].map(|x| -x.next_up());
                frames.b[j] = frames.b[i];
                frames.w[j] = frames.w[i];
            }
            frames
        }
    }

    /// The exact sum of products of three factors, one product at a time.
    fn exact(terms: impl IntoIterator<Item = [f64; 3]>) -> f64 {
        let mut sum = ReproAcc::new();
        for [a, b, c] in terms {
            let (hi, lo) = two_prod_fma(a, b);
            sum.add_prod(hi, c);
            sum.add_prod(lo, c);
        }
        sum.finalize()
    }

    fn assert_near(got: f64, want: f64, terms: impl Iterator<Item = f64>, what: &str) {
        let all: f64 = terms.map(f64::abs).sum();
        let bound = f64::EPSILON * want.abs() + 1e-28 * all;
        assert!((got - want).abs() <= bound, "{what}: {got:e} for {want:e}");
    }

    fn two(exponent: i32) -> f64 {
        ldexp_f64(1.0, exponent)
    }

    fn rotation(turns: f64) -> [[f64; 3]; 3] {
        let (s, c) = crate::special::sincospi_certified(2.0 * turns);
        [
            [c, s, 0.0],
            [-0.6 * s, 0.6 * c, 0.8],
            [0.8 * s, -0.8 * c, 0.6],
        ]
    }

    #[derive(Clone, Copy)]
    struct Rotated<'a>(&'a [Row], &'a [[f64; 3]; 3], [Row; 2]);

    impl Job for Rotated<'_> {
        type Out = Vec<Row>;
        #[inline(always)]
        fn run<E: Eight>(self) -> Vec<Row> {
            let Self(m, rot, [from, to]) = self;
            let mut rows = vec![[0.0; 3]; m.len()];
            let out = &mut rows[..];
            Rotate {
                m,
                rot,
                from,
                to,
                out,
            }
            .run::<E>();
            rows
        }
    }

    #[test]
    fn every_isa_returns_the_same_bits() {
        fn check<J: Job + Copy>(job: J, bits: impl Fn(J::Out) -> Vec<u64>, what: &str, n: usize) {
            let mut all = on_every_isa(job)
                .into_iter()
                .map(|(isa, out)| (isa, bits(out)));
            let (_, first) = all.next().unwrap();
            for (isa, out) in all {
                assert_eq!(out, first, "{what} of {n} rows with {isa}");
            }
        }
        fn sums<const CERT: bool>(s: &[Acc<f64, CERT>]) -> Vec<u64> {
            s.iter().flat_map(|s| s.bits()).collect()
        }
        fn numbers(x: &[f64]) -> Vec<u64> {
            x.iter().map(|x| x.to_bits()).collect()
        }
        fn check_sums<const CERT: bool>(frames: &Frames) {
            let (a, w, n) = (&frames.a[..], &frames.w[..], frames.w.len());
            let flat = a.as_flattened();
            if flat.len() >= 8 {
                check(Sum::<CERT>(flat), |s| sums(&[s]), "sum", n);
            }
            let job = SignedKinetic::<CERT> { m: w, v: a };
            check(job, |(s, _)| sums(&[s]), "signed kinetic energy", n);
        }
        fn check_matrices<const CENTERED: bool>(frames: &Frames) {
            let (a, b, w, n) = (&frames.a[..], &frames.b[..], &frames.w[..], frames.w.len());
            let centers = [[0.1, -0.2, 0.3], [1.1, 0.7, -0.4]];
            let job = Covariance::<CENTERED, false> { a, b, w, centers };
            check(job, |h| numbers(h.as_flattened()), "covariance", n);
            let job = Covariance::<CENTERED, true> { a, b, w, centers };
            let bits = |(h, third): ([[_; 3]; 3], f64)| {
                let mut bits = sums(h.as_flattened());
                bits.push(third.to_bits());
                bits
            };
            check(job, bits, "certified covariance", n);
        }
        let mut bits = Bits(1);
        for n in LENGTHS.chain([130, 517]) {
            for spread in [0, 4, 60] {
                for frames in [
                    Frames::new(&mut bits, n, spread),
                    Frames::cancelling(&mut bits, n, spread),
                ] {
                    check_sums::<false>(&frames);
                    check_sums::<true>(&frames);
                    check_matrices::<false>(&frames);
                    check_matrices::<true>(&frames);
                    let (a, b, w) = (&frames.a[..], &frames.b[..], &frames.w[..]);
                    let job = Centroid::<false> { r: a, w };
                    check(job, |s| numbers(&s), "centroid", n);
                    let job = Centroid::<true> { r: a, w };
                    check(job, |s| sums(&s), "certified centroid", n);
                    let m: Vec<f64> = frames.w.iter().map(|w| w.abs()).collect();
                    let job = Kinetic { m: &m, v: a };
                    check(job, |s| vec![s.unwrap().to_bits()], "kinetic energy", n);
                    check(
                        SquaredDistance { a, b },
                        |s| vec![s.to_bits()],
                        "distance",
                        n,
                    );
                    check(ExactSquaredDistance { a, b }, |s| sums(&[s]), "distance", n);
                    let job = Rotated(
                        a,
                        &rotation(0.1),
                        [b, a].map(|r| r.first().copied().unwrap_or([0.0; 3])),
                    );
                    if n >= 8 {
                        check(job, |r| numbers(r.as_flattened()), "rotation", n);
                    }
                }
            }
        }
    }

    /// The block at the end of a frame repeats some rows, which must not count twice.
    #[test]
    fn every_row_counts_once() {
        for n in LENGTHS {
            for i in 0..n {
                let mut a = vec![[0.0; 3]; n];
                let (mut b, mut w) = (a.clone(), vec![1.0; n]);
                a[i] = [1.0, 2.0, 4.0];
                b[i] = [8.0, 64.0, 512.0];
                w[i] = 3.0;
                let h = [
                    [24.0, 192.0, 1536.0],
                    [48.0, 384.0, 3072.0],
                    [96.0, 768.0, 6144.0],
                ];
                let zero = [0.0; 3];
                assert_eq!(frame_sum(&w), n as f64 + 2.0);
                assert_eq!(frame_exact_sum(&w), n as f64 + 2.0);
                assert_eq!(frame_mean(&w), (n as f64 + 2.0) / n as f64);
                assert_eq!(frame_exact_mean(&w), (n as f64 + 2.0) / n as f64);
                assert_eq!(frame_centroid(&a, &w), [3.0, 6.0, 12.0]);
                assert_eq!(frame_exact_centroid(&a, &w), [3.0, 6.0, 12.0]);
                assert_eq!(frame_covariance(&a, &b, &w), h);
                assert_eq!(frame_centered_covariance(&a, &b, &w, zero, zero), h);
                assert_eq!(frame_exact_covariance(&a, &b, &w), h);
                assert_eq!(frame_kinetic(&w, &a), 31.5);
                assert_eq!(frame_exact_kinetic(&w, &a), 31.5);
                w[i] = -3.0;
                assert_eq!(frame_kinetic(&w, &a), -31.5);
                assert_eq!(frame_exact_kinetic(&w, &a), -31.5);
                assert_eq!(frame_exact_sqdist(&a, &vec![zero; n]), 21.0);
                let rmsd = sqrt_f64(21.0 / n as f64);
                assert_eq!(frame_rmsd(&a, &vec![zero; n]), rmsd);
            }
        }
    }

    #[test]
    fn compensated_kernels_are_as_good_as_twice_the_precision() {
        let mut bits = Bits(2);
        for n in LENGTHS {
            for spread in [0, 1, 20] {
                for Frames { a, b, w } in [
                    Frames::new(&mut bits, n, spread),
                    Frames::cancelling(&mut bits, n, spread),
                ] {
                    let flat = a.as_flattened();
                    let want = exact(flat.iter().map(|&x| [x, 1.0, 1.0]));
                    assert_near(frame_sum(flat), want, flat.iter().copied(), "sum");
                    let c = frame_centroid(&a, &w);
                    let h = frame_covariance(&a, &b, &w);
                    for j in 0..3 {
                        let terms = || (0..n).map(|i| [w[i], a[i][j], 1.0]);
                        let plain = terms().map(|[a, b, _]| a * b);
                        assert_near(c[j], exact(terms()), plain, "centroid");
                        for k in 0..3 {
                            let terms = || (0..n).map(|i| [w[i], a[i][j], b[i][k]]);
                            let plain = terms().map(|[a, b, c]| a * b * c);
                            assert_near(h[j][k], exact(terms()), plain, "covariance");
                        }
                    }
                    let terms = || (0..3 * n).map(|i| [flat[i], flat[i], 0.5 * w[i / 3]]);
                    let plain = terms().map(|[a, b, c]| a * b * c);
                    if w.iter().any(|w| *w < 0.0) {
                        assert_near(
                            frame_kinetic(&w, &a),
                            exact(terms()),
                            plain,
                            "kinetic energy",
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn centering_subtracts_the_centers_from_each_row() {
        let mut bits = Bits(3);
        let (ca, cb) = ([0.5, -1.25, 0.1], [3.7, 0.2, -0.9]);
        for n in LENGTHS {
            let Frames { a, b, w } = Frames::new(&mut bits, n, 2);
            let less = |r: &[Row], c: Row| -> Vec<Row> {
                r.iter()
                    .map(|r| [r[0] - c[0], r[1] - c[1], r[2] - c[2]])
                    .collect()
            };
            assert_eq!(
                frame_centered_covariance(&a, &b, &w, ca, cb),
                frame_covariance(&less(&a, ca), &less(&b, cb), &w),
            );
        }
    }

    #[test]
    fn exact_kernels_round_the_exact_value_once() {
        let mut bits = Bits(4);
        for n in LENGTHS.chain([200, 1000]) {
            for spread in [0, 3, 100, 300] {
                for Frames { a, b, w } in [
                    Frames::new(&mut bits, n, spread),
                    Frames::cancelling(&mut bits, n, spread),
                ] {
                    let flat = a.as_flattened();
                    assert_eq!(frame_exact_sum(flat).to_bits(), repro_sum(flat).to_bits());
                    let c = frame_exact_centroid(&a, &w);
                    let h = frame_exact_covariance(&a, &b, &w);
                    for j in 0..3 {
                        assert_eq!(c[j], exact((0..n).map(|i| [w[i], a[i][j], 1.0])));
                        for k in 0..3 {
                            assert_eq!(h[j][k], exact((0..n).map(|i| [w[i], a[i][j], b[i][k]])));
                        }
                    }
                    let half = |i: usize| [flat[i], flat[i], 0.5 * w[i / 3]];
                    assert_eq!(frame_exact_kinetic(&w, &a), exact((0..3 * n).map(half)));
                    let d = |i: usize| flat[i] - b.as_flattened()[i];
                    let squares = (0..3 * n).map(|i| [d(i), d(i), 1.0]);
                    assert_eq!(frame_exact_sqdist(&a, &b), exact(squares));
                }
            }
        }
    }

    #[test]
    fn an_exact_sum_half_way_between_two_numbers_is_the_even_one() {
        let big = two(53);
        assert_eq!(frame_exact_sum(&[big, 1.0]), big);
        assert_eq!(frame_exact_sum(&[big + 2.0, 1.0]), big + 4.0);
        assert_eq!(frame_exact_sum(&[-big, -1.0]), -big);
        // A tiny number settles it.
        assert_eq!(frame_exact_sum(&[big, 1.0, two(-1000)]), big + 2.0);
        assert_eq!(frame_exact_sum(&[big, 1.0, -two(-1000)]), big);
        assert_eq!(
            frame_exact_sum(&[big, 1.0, -big, -1.0]).to_bits(),
            0.0f64.to_bits()
        );
        // Numbers of the same size hit many such cases.
        let mut bits = Bits(3);
        for n in LENGTHS {
            for _ in 0..100 {
                let x: Vec<f64> = (0..n).map(|_| bits.number(0)).collect();
                assert_eq!(frame_exact_sum(&x).to_bits(), repro_sum(&x).to_bits());
            }
        }
    }

    #[test]
    fn exact_kernels_do_not_depend_on_the_order_of_the_rows() {
        let mut bits = Bits(5);
        for n in LENGTHS {
            let Frames {
                mut a,
                mut b,
                mut w,
            } = Frames::cancelling(&mut bits, n, 40);
            let mut all = || {
                let (c, h) = (
                    frame_exact_centroid(&a, &w),
                    frame_exact_covariance(&a, &b, &w),
                );
                let (e, d) = (frame_exact_kinetic(&w, &a), frame_exact_sqdist(&a, &b));
                a.reverse();
                b.reverse();
                w.reverse();
                (c, h, e, d)
            };
            assert_eq!(all(), all());
        }
    }

    /// A planar frame has many sums of zeros. As in plain arithmetic, such a sum is negative
    /// only if all of its terms are.
    #[test]
    fn exact_zeros_keep_the_sign_of_plain_arithmetic() {
        for n in 1..40 {
            let a = vec![[-0.0, 0.0, 1.5]; n];
            let b = vec![[2.0, -2.0, -0.0]; n];
            let w = vec![0.25; n];
            let zeros = [-0.0, 0.0];
            let c = frame_exact_centroid(&a, &w);
            assert_eq!([c[0], c[1]].map(f64::to_bits), zeros.map(f64::to_bits));
            let h = frame_exact_covariance(&a, &b, &w);
            assert_eq!(
                [h[0][0], h[0][1]].map(f64::to_bits),
                zeros.map(f64::to_bits)
            );
            assert_eq!(
                [h[1][1], h[1][0]].map(f64::to_bits),
                zeros.map(f64::to_bits)
            );
            assert_eq!(
                frame_exact_sum(&vec![-0.0; n]).to_bits(),
                (-0.0f64).to_bits()
            );
            assert_eq!(frame_exact_sqdist(&a, &a).to_bits(), 0);
            let still = vec![[0.0; 3]; n];
            assert_eq!(frame_exact_kinetic(&w, &still).to_bits(), 0);
            // 1 - 1
            let mut w = vec![0.0; n + 1];
            (w[0], w[n]) = (1.0, -1.0);
            assert_eq!(frame_exact_centroid(&vec![[1.0; 3]; n + 1], &w), [0.0; 3]);
        }
        assert_eq!(frame_exact_centroid(&[], &[]).map(f64::to_bits), [0; 3]);
        assert_eq!(frame_exact_sum(&[]).to_bits(), 0);
    }

    /// The product of two factors vanishes, or overflows, but that of all three does not.
    #[test]
    fn exact_products_survive_factors_far_from_one() {
        for n in [1, 5, 8, 17, 40] {
            let mut a = vec![[0.0; 3]; n];
            let (mut b, mut w) = (a.clone(), vec![0.0; n]);
            for (x, y, z) in [(-700, -600, 1000), (-1074, -500, 1020), (800, 700, -900)] {
                (w[n / 2], a[n / 2][1], b[n / 2][2]) = (two(x), 1.5 * two(y), two(z));
                let h = frame_exact_covariance(&a, &b, &w);
                assert_eq!(h[1][2], 1.5 * two(x + y + z), "n = {n}");
            }
            (w[n / 2], a[n / 2]) = (two(-900), [3.0 * two(700), 0.0, 0.0]);
            assert_eq!(frame_exact_kinetic(&w, &a), 4.5 * two(500), "n = {n}");
        }
    }

    #[test]
    fn kinetic_energy_keeps_the_ends_of_the_range() {
        for n in [1, 4, 5, 8, 9, 16, 20] {
            for i in [0, n / 2, n - 1] {
                let (mut m, mut v) = (vec![1.0; n], vec![[0.0; 3]; n]);
                let mut check = |mass: f64, speed: Row, want: f64| {
                    (m[i], v[i]) = (mass, speed);
                    assert_eq!(frame_kinetic(&m, &v), want, "row {i} of {n}");
                    assert_eq!(frame_exact_kinetic(&m, &v), want, "row {i} of {n}");
                };
                // Half of the smallest mass is no binary64 number.
                check(two(-1074), [two(500), 0.0, 0.0], two(-75));
                // Twice the energy is none either.
                check(2.0, [two(511), two(511), 0.0], two(1023));
                check(-2.0, [two(511), two(511), 0.0], -two(1023));
                check(1.0, [two(600), 0.0, 0.0], f64::INFINITY);
                check(1.0, [0.0, f64::INFINITY, 0.0], f64::INFINITY);
                check(f64::INFINITY, [1.0; 3], f64::INFINITY);
                v[i] = [0.0, f64::NAN, 0.0];
                assert!(frame_kinetic(&m, &v).is_nan() && frame_exact_kinetic(&m, &v).is_nan());
            }
        }
    }

    /// Every row, also one that two blocks load, with an infinity and with a product that
    /// overflows.
    #[test]
    fn a_centroid_and_a_covariance_that_are_not_finite_are_those_of_plain_arithmetic() {
        let inf = f64::INFINITY;
        let same = |x: f64, y: f64| x == y || (x.is_nan() && y.is_nan());
        for n in 1..40 {
            let ones = vec![[1.0; 3]; n];
            for i in 0..n {
                for (value, weight) in [(inf, 1.0), (-inf, 2.0), (f64::MAX, 4.0), (inf, 0.0)] {
                    let (mut r, mut w) = (ones.clone(), vec![1.0; n]);
                    (r[i][1], w[i]) = (value, weight);
                    let want = value * weight;
                    let c = frame_centroid(&r, &w);
                    let finite = (n - 1) as f64 + weight;
                    assert_eq!([c[0], c[2]], [finite; 2], "row {i} of {n}");
                    assert!(same(c[1], want), "row {i} of {n}");
                    let zero = [0.0; 3];
                    for h in [
                        frame_covariance(&r, &ones, &w),
                        frame_centered_covariance(&r, &ones, &w, zero, zero),
                    ] {
                        assert_eq!([h[0], h[2]], [[finite; 3]; 2], "row {i} of {n}");
                        assert!(h[1].iter().all(|&h| same(h, want)), "row {i} of {n}");
                    }
                }
            }
        }
    }

    fn ulps_apart(a: f64, b: f64) -> u64 {
        a.to_bits().abs_diff(b.to_bits())
    }

    /// `1 + y^2 + y^2` rounds to 1 in every row when `y^2` is just under half an ulp of 1. A
    /// kernel that adds the squares of a row first and drops that error loses about `2^-52`
    /// of the total.
    #[test]
    fn kinetic_energy_keeps_the_rounding_of_the_squared_speed() {
        let y = sqrt_f64(two(-53)) * (1.0 - 1e-6);
        let n = 62;
        let m = vec![1.0; n];
        let v = vec![[1.0, y, y]; n];
        let (got, want) = (frame_kinetic(&m, &v), frame_exact_kinetic(&m, &v));
        assert!(ulps_apart(got, want) <= 1, "got {got:e} want {want:e}");
    }

    #[test]
    fn kinetic_energy_of_16_rows_is_within_one_ulp() {
        let mut worst = 0;
        for seed in 1..3000 {
            let v = cloud(16, seed);
            let m: Vec<f64> = (0..16).map(|i| 1.0 + (i % 5) as f64 * 0.3).collect();
            worst = worst.max(ulps_apart(
                frame_kinetic(&m, &v),
                frame_exact_kinetic(&m, &v),
            ));
        }
        assert!(worst <= 1, "{worst} ulps");
    }

    /// `(1 + 2^-27)^2 = 1 + 2^-26 + 2^-54`, and the last term is the error of the square.
    #[test]
    fn a_negative_mass_brings_out_the_errors_of_the_squares() {
        let x = 1.0 + two(-27);
        for n in 2..40 {
            let (mut m, mut v) = (vec![0.0; n], vec![[0.0; 3]; n]);
            (m[0], v[0]) = (2.0, [x, 0.0, 0.0]);
            (m[1], v[1]) = (-2.0, [1.0, 0.0, 0.0]);
            let want = two(-26) + two(-54);
            assert_eq!(frame_exact_kinetic(&m, &v), want);
            assert!((frame_kinetic(&m, &v) - want).abs() <= 4.0 * f64::EPSILON * want);
            let (m, v) = (vec![2.0; n], vec![[x; 3]; n]);
            let want = frame_exact_kinetic(&m, &v);
            assert!((frame_kinetic(&m, &v) - want).abs() <= 2.0 * f64::EPSILON * want);
        }
    }

    fn cloud(n: usize, seed: u64) -> Vec<Row> {
        let mut s = seed;
        let mut r = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 * 10.0 - 5.0
        };
        (0..n).map(|_| [r(), r(), r()]).collect()
    }

    #[test]
    fn frame_mean_keeps_a_cancelled_term_and_an_infinity() {
        for n in 3..120 {
            let mut x = vec![0.0; n];
            x[0] = 1e16;
            x[1] = 1.0;
            x[n - 1] = -1e16;
            assert_eq!(frame_sum(&x), 1.0, "n={n}");
            assert_eq!(frame_mean(&x), 1.0 / n as f64, "n={n}");
            x[n / 2] = f64::INFINITY;
            assert_eq!(frame_mean(&x), f64::INFINITY, "n={n}");
        }
        assert!(frame_mean(&[]).is_nan());
        assert_eq!(frame_sum(&[]), 0.0);
    }

    #[test]
    fn frame_mean_keeps_low_bits_at_twelve_and_twenty_four() {
        for n in [12, 24] {
            let mut x = vec![0.0; n];
            x[0] = 1.0;
            x[1] = 1.0 + f64::EPSILON;
            x[2] = two(-40);
            x[3] = two(-59);
            let want = if n == 12 {
                0.166_666_666_666_742_49
            } else {
                0.083_333_333_333_371_24
            };
            assert_eq!(frame_mean(&x), want, "n={n}");
            assert_eq!(frame_sum(&x), 2.0 + 2.0 * f64::EPSILON + two(-40), "n={n}");
        }
    }

    #[test]
    fn frame_sum_keeps_the_cancelled_low_bits() {
        let x = [1e16, 1.0, 1.0, -1e16, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(frame_sum(&x), 2.0);
        let y = [1e16, 1.0, 1.0, 0.0];
        assert_eq!(frame_sum(&y), 1e16 + 2.0);
    }

    #[test]
    fn sums_of_special_values_are_those_of_sum2() {
        for n in 1..40 {
            for lane in 0..n {
                let mut x = vec![1.0; n];
                x[lane] = f64::NAN;
                assert!(frame_sum(&x).is_nan(), "n={n} lane={lane}");
                assert!(frame_mean(&x).is_nan(), "n={n} lane={lane}");
                x[lane] = f64::INFINITY;
                assert_eq!(frame_sum(&x), f64::INFINITY, "n={n} lane={lane}");
                assert_eq!(sum2(&x), f64::INFINITY, "n={n} lane={lane}");
            }
            let zeros = vec![-0.0; n];
            assert_eq!(frame_sum(&zeros).to_bits(), sum2(&zeros).to_bits());
            let small = vec![1e-315; n];
            assert!((frame_mean(&small) - 1e-315).abs() <= 1e-322);
        }
    }

    #[test]
    fn covariance_keeps_cancelled_terms_at_every_length() {
        for n in 3..76 {
            let mut a = vec![[0.0; 3]; n];
            a[0] = [1e17; 3];
            a[n / 2] = [-1e17; 3];
            a[n - 1] = [1.0, 2.0, 3.0];
            let h = frame_covariance(&a, &vec![[1.0; 3]; n], &vec![1.0; n]);
            for (j, row) in h.iter().enumerate() {
                assert_eq!(*row, [(j + 1) as f64; 3], "n = {n}");
            }
        }
    }

    #[test]
    fn rmsd_is_the_root_of_the_mean_square() {
        for n in LENGTHS.skip(1).chain([130, 517]) {
            let (a, b) = (cloud(n, 7 + n as u64), cloud(n, 70 + n as u64));
            let want = sqrt_f64(frame_exact_sqdist(&a, &b) / n as f64);
            let got = frame_rmsd(&a, &b);
            // At most one addition per block and row, and half of their errors after the root.
            let bound = (n as f64 / 8.0 + 8.0) * f64::EPSILON / 2.0 * want;
            assert!((got - want).abs() <= bound, "n = {n}: {got:e} for {want:e}");
            assert_eq!(frame_rmsd(&a, &a), 0.0);
        }
        assert_eq!(frame_rmsd(&[], &[]), 0.0);
    }

    /// The squares leave the range of binary64 long before the result does.
    #[test]
    fn rmsd_does_not_depend_on_the_scale() {
        for n in [1, 7, 15, 16, 33] {
            let mut a = vec![[3.0, 0.0, 4.0]; n];
            let zero = vec![[0.0; 3]; n];
            assert_eq!(frame_rmsd(&a, &zero), 5.0);
            for exponent in [-1074, -1000, -600, -500, -440, 500, 600, 1020] {
                let scale = |x: f64| ldexp_f64(x, exponent);
                let scaled: Vec<Row> = a.iter().map(|r| r.map(scale)).collect();
                assert_eq!(frame_rmsd(&scaled, &zero), scale(5.0), "2^{exponent}");
            }
            a[n / 2][1] = f64::INFINITY;
            assert_eq!(frame_rmsd(&a, &zero), f64::INFINITY);
            assert!(frame_rmsd(&a, &a).is_nan());
            a[n / 2][1] = f64::NAN;
            assert!(frame_rmsd(&a, &zero).is_nan());
        }
    }

    #[test]
    fn every_row_of_a_rotated_frame_has_the_bits_of_that_row_alone() {
        let mut bits = Bits(6);
        let (from, to) = ([0.3, -0.1, 7.0], [1.5, 0.0, -2.5]);
        for n in LENGTHS {
            let (rot, a) = (rotation(0.37), Frames::new(&mut bits, n, 3).a);
            let mut out = vec![[f64::NAN; 3]; n];
            frame_rotate(&a, &rot, from, to, &mut out);
            for (row, out) in a.iter().zip(&out) {
                let mut alone = [[0.0; 3]];
                frame_rotate(&[*row], &rot, from, to, &mut alone);
                assert_eq!(alone, [*out], "{n} rows");
            }
        }
    }

    // wasm32-wasip1 aborts. catch_unwind cannot see the length check there.
    #[cfg(all(feature = "std", panic = "unwind"))]
    #[test]
    fn frames_of_different_length_are_refused() {
        fn refuses(f: impl FnOnce() + core::panic::UnwindSafe) -> bool {
            std::panic::catch_unwind(f).is_err()
        }
        let (r, w) = ([[1.0; 3]; 9], [1.0; 9]);
        let zero = [0.0; 3];
        assert!(refuses(|| _ = frame_centroid(&r, &w[1..])));
        assert!(refuses(|| _ = frame_exact_centroid(&r[1..], &w)));
        assert!(refuses(|| _ = frame_covariance(&r, &r[1..], &w)));
        assert!(refuses(|| _ = frame_covariance(&r, &r, &w[1..])));
        assert!(refuses(
            || _ = frame_centered_covariance(&r[1..], &r, &w, zero, zero)
        ));
        assert!(refuses(|| _ = frame_exact_covariance(&r, &r, &w[1..])));
        assert!(refuses(|| _ = frame_kinetic(&w, &r[1..])));
        assert!(refuses(|| _ = frame_exact_kinetic(&w[1..], &r)));
        assert!(refuses(|| _ = frame_rmsd(&r, &r[1..])));
        assert!(refuses(|| _ = frame_exact_sqdist(&r[1..], &r)));
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(refuses(move || {
            let mut out = [[0.0; 3]; 8];
            frame_rotate(&r, &identity, zero, zero, &mut out);
        }));
    }

    #[test]
    fn deg_trig_exact_quadrants_and_crystallographic_angles() {
        use crate::special::{cos_deg_certified, sin_deg_certified, sincos_deg_certified};

        assert_eq!(sin_deg_certified(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(sin_deg_certified(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(cos_deg_certified(0.0), 1.0);
        assert_eq!(sin_deg_certified(30.0), 0.5);
        assert_eq!(sin_deg_certified(-30.0), -0.5);
        assert_eq!(cos_deg_certified(60.0), 0.5);
        assert_eq!(sin_deg_certified(90.0), 1.0);
        assert_eq!(cos_deg_certified(90.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(cos_deg_certified(120.0), -0.5);
        assert_eq!(sin_deg_certified(150.0), 0.5);
        assert_eq!(sin_deg_certified(180.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(cos_deg_certified(180.0), -1.0);
        assert_eq!(cos_deg_certified(240.0), -0.5);
        assert_eq!(sin_deg_certified(270.0), -1.0);
        assert_eq!(cos_deg_certified(270.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(cos_deg_certified(300.0), 0.5);
        assert_eq!(sin_deg_certified(360.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(cos_deg_certified(360.0), 1.0);
        assert_eq!(sincos_deg_certified(120.0).1, -0.5);
        assert!(sin_deg_certified(f64::INFINITY).is_nan());
        assert!(cos_deg_certified(f64::NAN).is_nan());

        // Huge degree multiple of 360: 360 * 2^60 must reduce exactly to 0 deg.
        let huge = ldexp_f64(360.0, 60);
        assert_eq!(sin_deg_certified(huge), 0.0);
        assert_eq!(cos_deg_certified(huge), 1.0);
    }

    #[test]
    fn triclinic_cell_and_geometry_certified_exact_and_near_flat() {
        // Orthorhombic cell: exact diagonal matrix and volume.
        let ortho = triclinic_cell_certified(3.0, 4.0, 5.0, 90.0, 90.0, 90.0);
        assert_eq!(
            ortho.rows(),
            [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]]
        );
        assert_eq!(ortho.volume, 60.0);
        assert_eq!(ortho.rank, 3);
        assert!((ortho.singular_values[0] - 5.0).abs() <= 1e-14);
        assert!((ortho.singular_values[2] - 3.0).abs() <= 1e-14);

        // Hexagonal cell (90, 90, 120): exact bx = -a/2, cx = cy = 0, cz = c.
        let hex = triclinic_cell_certified(4.0, 4.0, 6.0, 90.0, 90.0, 120.0);
        assert_eq!(hex.h[3], -2.0);
        assert_eq!(hex.h[6], 0.0);
        assert_eq!(hex.h[7], 0.0);
        assert_eq!(hex.h[8], 6.0);
        assert_eq!(hex.rank, 3);
        let expected_v = 4.0 * 4.0 * 6.0 * sqrt_f64(0.75);
        assert!((hex.volume - expected_v).abs() <= 1e-13);

        // Near-flat triclinic cell: alpha = beta = gamma = 120 - 1e-8 deg.
        // Naive 1 - 3 cos^2 + 2 cos^3 loses > 8 digits; factored half-perimeter stays full precision.
        let eps = 1e-8;
        let flat = triclinic_cell_certified(1.0, 1.0, 1.0, 120.0 - eps, 120.0 - eps, 120.0 - eps);
        assert!(flat.h[8] > 0.0 && flat.h[8].is_finite());
        assert!(flat.volume > 0.0 && flat.volume.is_finite());
        // Asymptotic volume for alpha=beta=gamma=120-eps: sqrt(3*pi*eps/180) * (3/2)^0.5 ...
        // Specifically 2*sqrt(sin(1.5*eps_rad) * sin(60 deg)^3) ~= 2 * sqrt(1.5*eps_rad * (3*sqrt(3)/8)).
        let eps_rad = eps * (core::f64::consts::PI / 180.0);
        let asymp = 2.0 * sqrt_f64(1.5 * eps_rad * 0.75 * sqrt_f64(0.75));
        assert!((flat.volume - asymp).abs() / asymp < 1e-6);

        // ExactTripleAcc det(H) handles extreme cancellation: [[1e8, 1, 0], [1e8, 1+1e-8, 0], [0, 0, 1]].
        let cancel_h = [[1e8, 1.0, 0.0], [1e8, 1.0 + 1e-8, 0.0], [0.0, 0.0, 1.0]];
        let cg = cell_geometry_certified(&cancel_h, 0.0);
        assert!((cg.signed_volume - 1.0).abs() <= 1e-7);
        assert_eq!(cg.rank, 2); // sigma_min / sigma_max ~ 1e-16 < 8*eps

        // Impossible angles (sum > 360) -> NaN and rank 0.
        let bad = triclinic_cell_certified(1.0, 1.0, 1.0, 130.0, 130.0, 130.0);
        assert!(bad.volume.is_nan());
        assert_eq!(bad.rank, 0);
    }
}

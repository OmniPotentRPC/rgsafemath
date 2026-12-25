// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Matrix products of Ozaki Scheme II with error bounds, and exact Gram matrices of `u16` tables.
//!
//! # The scheme
//!
//! Scheme II (Ozaki, Uchino and Imamura, arXiv:2504.08009, 2025) divides each row of `A` and
//! each column of `B` by a power of two, rounds what it gets to multiples of `2^-53`, and
//! multiplies these exactly, as integers. [`ozaki2_gemm`] and [`ozaki2_dot`] round each of these
//! integer products once. Rounding the entries costs about `2^-52 k` times both powers of two,
//! and the bounds of [`OzakiMode::Certified`] cover this and all other errors.
//!
//! The authors compute the integers modulo several primes. The result does not depend on the way
//! to the integers, so the certified product of [`exact_gemm_dispatch_into`] computes them here.
//! It needs a third of the operations of six residues.
//!
//! On `A` and `B` themselves, that function rounds the exact product, and it is faster than the
//! scheme. The scheme is for results that must agree with it.
//!
//! # Special cases
//!
//! A row or a column with an entry that is not finite cannot be scaled, and a scaled result can
//! overflow where the product does not. Such outputs come from [`repro_dot`], which rounds the
//! exact sum. The bound is then half a unit in the last place, infinity or NaN.

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use crate::centered_crt::{ExactGemmSelect, exact_gemm_dispatch_into};
use crate::eft::{two_sum, unit_roundoff};
use crate::environment::in_default;
use crate::exact::largest;
use crate::lanes::Lanes;
use crate::lanes::packed::{Eight, Job, dispatch, fused};
use crate::lanes::sum::{Acc, left_out, per_lane};
use crate::repro::repro_dot;
use crate::shared::for_rows;

/// Accurate reconstructs the binary64 product. Certified additionally attaches
/// an entrywise outward-rounded absolute forward-error bound.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OzakiMode {
    /// Reconstruct the binary64 product only.
    Accurate = 0,
    /// Reconstruct the product and compute entrywise absolute forward-error bounds.
    Certified = 1,
}

/// Output of a general binary64 Ozaki Scheme II matrix product `C = A * B`.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OzakiGemm {
    /// Row-major `m x n` reconstructed binary64 product.
    pub value: Vec<f64>,
    /// Row-major `m x n` entrywise absolute error bound (when [`OzakiMode::Certified`]).
    pub abs_bound: Option<Vec<f64>>,
    /// Number of rows `m`.
    pub m: usize,
    /// Number of columns `n`.
    pub n: usize,
    /// How many primes below `2^21` cover the integers of a chunk: six, or zero if there are none.
    pub moduli: usize,
    /// Significand bits retained per scaled entry (`53`).
    pub sigma: u32,
}

/// Binary64 significand width, including the implicit leading bit.
const SIGMA: u32 = 53;

/// Largest inner dimension of a chunk.
///
/// The products of so many pairs of integers up to `2^53` add up to at most `2^121`. A larger
/// inner dimension is split, and the result is the compensated sum of its chunks.
pub const MAX_CRT_CHUNK: usize = 32_768;

/// So many of the largest primes below `2^21` cover the integers of a chunk with both signs. Five
/// of them are not enough for a single product.
const MODULI: usize = 6;

/// An entry becomes an integer when it is multiplied by this number and divided by its scale.
const TOP: f64 = (1_u64 << SIGMA) as f64;

/// One divided by [`TOP`] twice.
const UNIT: f64 = 1.0 / (TOP * TOP);

const U: f64 = unit_roundoff();

/// The scale of a row or a column whose largest magnitude is `x`.
///
/// It is the smallest power of two that is not below `x`, but at least `2^-970`, so that [`TOP`]
/// can be divided by it, and at most `2^1023`. It is one for a zero, and NaN if `x` is not finite.
fn pow2_ceil_scale(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    if !x.is_finite() {
        return f64::NAN;
    }
    let field = (x.to_bits() >> 52) + u64::from(x.to_bits() << 12 != 0);
    f64::from_bits(field.clamp(u64::from(SIGMA), 2046) << 52)
}

/// The integer next to `x`, and the even one of two that are equally near. `|x|` must be at most
/// `2^54`.
#[inline(always)]
fn nearest_integer<L: Lanes>(x: L) -> L {
    // The numbers around the first constant are multiples of `2^27`, and those around the second
    // one are integers.
    const MANY: f64 = 1.5 * (1_u128 << 79) as f64;
    const ONES: f64 = 1.5 * (1_u64 << 52) as f64;
    let high = (x + L::splat(MANY)) - L::splat(MANY);
    let low = x - high;
    high + ((low + L::splat(ONES)) - L::splat(ONES))
}

/// An entry as an integer. `factor` is [`TOP`] divided by the scale, and if that is NaN, the
/// integer is zero.
#[inline(always)]
fn to_integer(x: f64, factor: f64) -> f64 {
    if factor.is_nan() {
        0.0
    } else {
        nearest_integer(x * factor)
    }
}

/// Rounds rows of entries to integers.
struct ToIntegers<'a> {
    from: &'a [f64],
    /// One for all entries, or one for each column.
    factors: &'a [f64],
    to: &'a mut [f64],
}

impl Job for ToIntegers<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        let Self { from, factors, to } = self;
        if let [factor] = *factors {
            for (to, &x) in to.iter_mut().zip(from) {
                *to = to_integer(x, factor);
            }
            return;
        }
        let n = factors.len();
        for (to, from) in to.chunks_exact_mut(n).zip(from.chunks_exact(n)) {
            for ((to, &x), &factor) in to.iter_mut().zip(from).zip(factors) {
                *to = to_integer(x, factor);
            }
        }
    }
}

/// The output for a sum of products of integers, which is rounded already.
#[inline(always)]
fn to_output(x: f64, row: f64, column: f64) -> f64 {
    // The last addition turns a negative zero into a positive one.
    ((x * UNIT) * row) * column + 0.0
}

/// Turns a row of integers into outputs.
struct ToOutputs<'a> {
    row: f64,
    columns: &'a [f64],
    out: &'a mut [f64],
}

impl Job for ToOutputs<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        for (x, &column) in self.out.iter_mut().zip(self.columns) {
            *x = to_output(*x, self.row, column);
        }
    }
}

/// More than what rounding the entries changes in `k` products, for scales of one.
fn rounding(k: usize) -> f64 {
    const EACH: f64 = ((2.0 * U).next_up() + (U * U).next_up()).next_up();
    (k as f64 * EACH).next_up()
}

/// `before` and the error bound of a chunk with the output `x` and this [`rounding`]. Each operation
/// is rounded up.
#[inline(always)]
fn add_error(before: f64, x: f64, rounding: f64, row: f64, column: f64) -> f64 {
    const THREE: f64 = (3.0 * U).next_up();
    let entries = (rounding * (row * column).next_up()).next_up();
    let output = (THREE * (x.abs() + entries).next_up()).next_up();
    (before + (entries + output).next_up()).next_up()
}

/// `before` and the error bound for the sum `x` of `chunks` chunks.
#[inline(always)]
fn add_sum_error(before: f64, x: f64, chunks: usize) -> f64 {
    let rounded = ((U * x.abs()).next_up() * chunks as f64).next_up();
    (before + rounded).next_up()
}

/// The error bound of an exact sum that is rounded to `x`.
fn error_once(x: f64) -> f64 {
    (U * x.abs()).next_up()
}

/// Adds the error bounds of a chunk to those of a row of outputs.
struct AddErrors<'a> {
    /// The outputs of the chunk.
    x: &'a [f64],
    rounding: f64,
    row: f64,
    columns: &'a [f64],
    bounds: &'a mut [f64],
}

impl Job for AddErrors<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        for ((bound, &x), &column) in self.bounds.iter_mut().zip(self.x).zip(self.columns) {
            *bound = add_error(*bound, x, self.rounding, self.row, column);
        }
    }
}

/// The outputs for sizes from one on, and their error bounds.
fn multiply(
    (a, b): (&[f64], &[f64]),
    [m, k, n]: [usize; 3],
    out: &mut [f64],
    mut bounds: Option<&mut [f64]>,
) {
    /// Expected nanoseconds for an entry or an output.
    const NS: f64 = 0.3;
    /// Rows of `B` that a thread takes together.
    const ROWS: usize = 64;
    /// With scales up to this one, no output comes near an overflow.
    const LARGE: f64 = f64::from_bits((1023 + 480) << 52);

    let scales = |most: Vec<f64>| most.into_iter().map(pow2_ceil_scale).collect::<Vec<_>>();
    let rows = scales(largest(a, k, true));
    // A single column is a row.
    let columns = scales(if n == 1 {
        largest(b, k, true)
    } else {
        largest(b, n, false)
    });
    let factors: Vec<f64> = columns.iter().map(|scale| TOP / scale).collect();
    if let Some(bounds) = &mut bounds {
        bounds.fill(0.0);
    }

    // The outputs of the chunks after the first one, and what their sums have lost.
    let (mut more, mut lost) = (Vec::new(), Vec::new());
    for start in (0..k).step_by(MAX_CRT_CHUNK) {
        let inner = start..k.min(start + MAX_CRT_CHUNK);
        let depth = inner.len();
        let (mut of_a, mut of_b) = (vec![0.0; m * depth], vec![0.0; depth * n]);
        let ns = [of_a.len(), of_b.len(), out.len()].map(|numbers| NS * numbers as f64);
        for_rows(
            &mut of_a,
            depth,
            ns[0],
            || (),
            |(), i, to| {
                let (from, factor) = (&a[i * k..][inner.clone()], TOP / rows[i]);
                dispatch(ToIntegers {
                    from,
                    factors: &[factor],
                    to,
                });
            },
        );
        let b = &b[start * n..inner.end * n];
        for_rows(
            &mut of_b,
            ROWS * n,
            ns[1],
            || (),
            |(), i, to| {
                dispatch(ToIntegers {
                    from: &b[i * ROWS * n..][..to.len()],
                    factors: &factors,
                    to,
                });
            },
        );

        let x = if start == 0 {
            &mut *out
        } else {
            more.resize(m * n, 0.0);
            &mut more[..]
        };
        let done = exact_gemm_dispatch_into(&of_a, &of_b, m, depth, n, ExactGemmSelect::Auto, x);
        done.expect("integers are finite");
        for_rows(
            x,
            n,
            ns[2],
            || (),
            |(), i, out| {
                dispatch(ToOutputs {
                    row: rows[i],
                    columns: &columns,
                    out,
                });
            },
        );
        if let Some(bounds) = &mut bounds {
            let (x, rounding) = (&*x, rounding(depth));
            for_rows(
                bounds,
                n,
                2.0 * ns[2],
                || (),
                |(), i, bounds| {
                    dispatch(AddErrors {
                        x: &x[i * n..][..n],
                        rounding,
                        row: rows[i],
                        columns: &columns,
                        bounds,
                    });
                },
            );
        }
        if start > 0 {
            lost.resize(m * n, 0.0);
            for ((sum, lost), &x) in out.iter_mut().zip(&mut lost).zip(&more) {
                let (s, e) = two_sum(*sum, x);
                (*sum, *lost) = (s, *lost + e);
            }
        }
    }
    // With a single chunk, nothing is lost.
    for (at, lost) in lost.iter().enumerate() {
        out[at] += lost;
        if let Some(bounds) = &mut bounds {
            bounds[at] = add_sum_error(bounds[at], out[at], k.div_ceil(MAX_CRT_CHUNK));
        }
    }

    // The scale NaN fails the comparison.
    if rows.iter().chain(&columns).all(|scale| *scale <= LARGE) {
        return;
    }
    let mut column = Vec::with_capacity(k);
    for (at, x) in out.iter_mut().enumerate().filter(|(_, x)| !x.is_finite()) {
        column.clear();
        column.extend(b[at % n..].iter().step_by(n));
        *x = repro_dot(&a[at / n * k..][..k], &column);
        if let Some(bounds) = &mut bounds {
            bounds[at] = error_once(*x);
        }
    }
}

/// Ozaki Scheme II general binary64 matrix product `C = A * B`, writing
/// directly into caller-provided output slices.
///
/// `a` is row-major `m x k`, `b` is row-major `k x n`, and `out_val` is
/// row-major `m x n`. When `mode` is [`OzakiMode::Certified`] and `out_bound`
/// is `Some(buf)`, writes entrywise outward-rounded absolute error bounds into
/// `buf`. Returns how many primes below `2^21` cover the integers of a chunk.
///
/// # Panics
/// If the length of a slice does not match the sizes.
#[allow(clippy::too_many_arguments)]
pub fn ozaki2_gemm_into(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    mode: OzakiMode,
    out_val: &mut [f64],
    out_bound: Option<&mut [f64]>,
) -> usize {
    assert_eq!(a.len(), m * k, "ozaki2_gemm_into: a.len() != m * k");
    assert_eq!(b.len(), k * n, "ozaki2_gemm_into: b.len() != k * n");
    assert_eq!(
        out_val.len(),
        m * n,
        "ozaki2_gemm_into: out_val.len() != m * n"
    );
    if let Some(ref ob) = out_bound {
        assert_eq!(
            ob.len(),
            m * n,
            "ozaki2_gemm_into: out_bound.len() != m * n"
        );
    }
    let bounds = out_bound.filter(|_| mode == OzakiMode::Certified);
    if m == 0 || n == 0 || k == 0 {
        out_val.fill(0.0);
        if let Some(bounds) = bounds {
            bounds.fill(0.0);
        }
        return 0;
    }
    in_default(|| multiply((a, b), [m, k, n], out_val, bounds));
    MODULI
}

/// Ozaki Scheme II general binary64 matrix product `C = A * B` for
/// column-major `A` (`m x k`), `B` (`k x n`), and `out_val` (`m x n`).
///
/// Exploits the zero-copy transpose identity `(A * B)^T = B^T * A^T` so
/// column-major inputs (e.g. Eigen, LAPACK, Fortran) never allocate or copy
/// into row-major temporaries.
#[allow(clippy::too_many_arguments)]
pub fn ozaki2_gemm_into_colmajor(
    a_cm: &[f64],
    b_cm: &[f64],
    m: usize,
    k: usize,
    n: usize,
    mode: OzakiMode,
    out_val_cm: &mut [f64],
    out_bound_cm: Option<&mut [f64]>,
) -> usize {
    assert_eq!(
        a_cm.len(),
        m * k,
        "ozaki2_gemm_into_colmajor: a_cm.len() != m * k"
    );
    assert_eq!(
        b_cm.len(),
        k * n,
        "ozaki2_gemm_into_colmajor: b_cm.len() != k * n"
    );
    assert_eq!(
        out_val_cm.len(),
        m * n,
        "ozaki2_gemm_into_colmajor: out_val_cm.len() != m * n"
    );
    if let Some(ref ob) = out_bound_cm {
        assert_eq!(
            ob.len(),
            m * n,
            "ozaki2_gemm_into_colmajor: out_bound_cm.len() != m * n"
        );
    }
    ozaki2_gemm_into(b_cm, a_cm, n, k, m, mode, out_val_cm, out_bound_cm)
}

/// Ozaki Scheme II general binary64 matrix product `C = A * B` on
/// column-major inputs `a_cm` (`m x k`) and `b_cm` (`k x n`), returning
/// column-major `value` (and optional `abs_bound`) of shape `m x n`.
pub fn ozaki2_gemm_colmajor(
    a_cm: &[f64],
    b_cm: &[f64],
    m: usize,
    k: usize,
    n: usize,
    mode: OzakiMode,
) -> OzakiGemm {
    let mut value = vec![0.0_f64; m * n];
    let mut abs_bound = matches!(mode, OzakiMode::Certified).then(|| vec![0.0_f64; m * n]);
    let moduli = ozaki2_gemm_into_colmajor(
        a_cm,
        b_cm,
        m,
        k,
        n,
        mode,
        &mut value,
        abs_bound.as_deref_mut(),
    );
    OzakiGemm {
        value,
        abs_bound,
        m,
        n,
        moduli,
        sigma: SIGMA,
    }
}

/// Ozaki Scheme II general binary64 matrix product `C = A * B`.
///
/// `a` is row-major `m x k`, `b` is row-major `k x n`.
pub fn ozaki2_gemm(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    mode: OzakiMode,
) -> OzakiGemm {
    let mut value = vec![0.0_f64; m * n];
    let mut abs_bound = matches!(mode, OzakiMode::Certified).then(|| vec![0.0_f64; m * n]);
    let moduli = ozaki2_gemm_into(a, b, m, k, n, mode, &mut value, abs_bound.as_deref_mut());
    OzakiGemm {
        value,
        abs_bound,
        m,
        n,
        moduli,
        sigma: SIGMA,
    }
}

/// The largest magnitude in each of two slices. As bit patterns, infinities and NaN are above all
/// numbers.
struct Largest<'a>([&'a [f64]; 2]);

impl Job for Largest<'_> {
    type Out = [f64; 2];
    #[inline(always)]
    fn run<E: Eight>(self) -> [f64; 2] {
        let mut most = [0; 2];
        for (most, x) in most.iter_mut().zip(self.0) {
            for x in x {
                *most = u64::max(*most, x.to_bits() & (u64::MAX >> 1));
            }
        }
        [f64::from_bits(most[0]), f64::from_bits(most[1])]
    }
}

/// The inner product of the entries of a chunk as integers.
#[derive(Clone, Copy)]
struct IntegerDot<'a> {
    x: &'a [f64],
    y: &'a [f64],
    factors: [f64; 2],
}

impl Job for IntegerDot<'_> {
    /// A lane has at most [`per_lane`] terms.
    type Out = Acc<f64, true>;
    #[inline(always)]
    fn run<E: Eight>(self) -> Self::Out {
        /// Adds the product of the integers for `x` and `y`.
        #[inline(always)]
        fn add<L: Lanes>(sum: Acc<L, true>, x: L, y: L, factors: [f64; 2]) -> Acc<L, true> {
            let x = nearest_integer(x * L::splat(factors[0]));
            sum.add_product(x, nearest_integer(y * L::splat(factors[1])))
        }

        let Self { x, y, factors } = self;
        if x.len() < 8 {
            let mut sum = Acc::new(0.0);
            for (&x, &y) in x.iter().zip(y) {
                sum = add(sum, x, y, factors);
            }
            return sum;
        }
        let ((xs, last_x), (ys, last_y)) = (
            x.as_chunks::<8>().0.as_chunks::<2>(),
            y.as_chunks::<8>().0.as_chunks::<2>(),
        );
        let mut even = Acc::new(E::splat(0.0));
        let mut odd = even;
        for ([x, next_x], [y, next_y]) in xs.iter().zip(ys) {
            even = add(even, E::load(x), E::load(y), factors);
            odd = add(odd, E::load(next_x), E::load(next_y), factors);
        }
        if let ([x], [y]) = (last_x, last_y) {
            even = add(even, E::load(x), E::load(y), factors);
        }
        if let (Some((x, k)), Some((y, _))) = (left_out(x), left_out(y)) {
            odd = add(odd, E::load(x).and(E::last(k)), E::load(y), factors);
        }
        even.merge(odd).fold8()
    }
}

/// The sum of products for a chunk of finite entries as integers, rounded once.
fn integer_dot(x: &[f64], y: &[f64], factors: [f64; 2]) -> f64 {
    // Without the instruction, a fused operation takes longer than integers do.
    if fused() {
        let sum = dispatch(IntegerDot { x, y, factors });
        if let Some(sum) = sum.rounded(per_lane(x.len()), 0.0) {
            return sum;
        }
    }
    let mut sum = 0;
    for (&x, &y) in x.iter().zip(y) {
        let integers = [to_integer(x, factors[0]), to_integer(y, factors[1])];
        sum += i128::from(integers[0] as i64) * i128::from(integers[1] as i64);
    }
    sum as f64
}

/// Ozaki Scheme II inner product of two binary64 slices.
///
/// Returns `(value, optional_abs_bound, num_moduli)`.
///
/// The result has the bits of [`ozaki2_gemm`] for shape `1 x n x 1`, including the certified
/// bound and the modulus count. If either slice is entirely zero and the other one is finite, the
/// product is exact: `(0.0, Some(0.0), 0)` in certified mode (a tighter certificate than the GEMM's
/// chunk bound).
///
/// # Panics
/// If the slices differ in length.
pub fn ozaki2_dot(x: &[f64], y: &[f64], mode: OzakiMode) -> (f64, Option<f64>, usize) {
    assert_eq!(x.len(), y.len(), "ozaki2_dot: slice lengths differ");
    let (value, bound, moduli) = in_default(|| inner_product(x, y));
    let bound = (mode == OzakiMode::Certified).then_some(bound);
    (value, bound, moduli)
}

/// [`ozaki2_dot`] with its bound.
fn inner_product(x: &[f64], y: &[f64]) -> (f64, f64, usize) {
    let [most_x, most_y] = dispatch(Largest([x, y]));
    let mut sum = f64::NAN;
    if most_x.is_finite() && most_y.is_finite() {
        if most_x == 0.0 || most_y == 0.0 {
            return (0.0, 0.0, 0);
        }
        let (row, column) = (pow2_ceil_scale(most_x), pow2_ceil_scale(most_y));
        let (mut bound, mut lost) = (0.0, 0.0);
        sum = 0.0;
        for (x, y) in x.chunks(MAX_CRT_CHUNK).zip(y.chunks(MAX_CRT_CHUNK)) {
            let integer = integer_dot(x, y, [TOP / row, TOP / column]);
            let product = to_output(integer, row, column);
            bound = add_error(bound, product, rounding(x.len()), row, column);
            let (s, e) = two_sum(sum, product);
            (sum, lost) = (s, lost + e);
        }
        if x.len() > MAX_CRT_CHUNK {
            sum += lost;
            bound = add_sum_error(bound, sum, x.len().div_ceil(MAX_CRT_CHUNK));
        }
        if sum.is_finite() {
            return (sum, bound, MODULI);
        }
    }
    sum = repro_dot(x, y);
    (sum, error_once(sum), MODULI)
}

fn mod_inv_i128(a: i128, m: i128) -> i128 {
    let (mut t, mut new_t) = (0i128, 1i128);
    let (mut r, mut new_r) = (m, a.rem_euclid(m));
    while new_r != 0 {
        let q = r / new_r;
        (t, new_t) = (new_t, t - q * new_t);
        (r, new_r) = (new_r, r - q * new_r);
    }
    assert_eq!(r, 1, "mod_inv_i128: modulus not coprime");
    t.rem_euclid(m)
}

// ============================================================================
// Exact Integer & INT8 Ozaki-II Gram Kernels (for u16 data matrices X^T X)
// ============================================================================

/// Pairwise-coprime INT8-range moduli from Ozaki, Uchino & Imamura (arXiv:2504.08009).
pub const OZAKI_II_INT8_MODULI: [u32; 16] = [
    256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191,
];

/// Largest integer `2^53` such that every non-negative integer `<= 2^53` is exact in `f64`.
pub const F64_EXACT_INTEGER_MAX: u64 = 1_u64 << 53;

/// Error returned when an integer Gram product cannot be formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OzakiError {
    /// Input slice length is not a multiple of the column count.
    Shape,
    /// The product of the INT8 moduli does not cover the maximum possible entry.
    Range,
}

impl core::fmt::Display for OzakiError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => write!(f, "input matrix length is not a multiple of n"),
            Self::Range => write!(
                f,
                "Ozaki-II INT8 moduli cannot cover the integer Gram range"
            ),
        }
    }
}

impl core::error::Error for OzakiError {}

/// Returns `true` when every `u64` value converts to `f64` with zero rounding.
#[inline]
pub fn u64_values_fit_f64(values: &[u64]) -> bool {
    values.iter().all(|&v| v <= F64_EXACT_INTEGER_MAX)
}

/// Direct exact `u64` upper-triangular Gram `G = X^T X` and column sums for `u16` rows.
pub fn gram_upper_u64(rows: &[u16], cols: usize) -> (Vec<u64>, Vec<u64>) {
    let mut gram = vec![0_u64; cols * cols];
    let mut mean = vec![0_u64; cols];
    if cols == 0 {
        return (gram, mean);
    }
    for row in rows.chunks(cols) {
        for (i, &di) in row.iter().enumerate() {
            let xi = u64::from(di);
            mean[i] += xi;
            let base = i * cols;
            for (j, &dj) in row.iter().enumerate().skip(i) {
                gram[base + j] += xi * u64::from(dj);
            }
        }
    }
    (gram, mean)
}

/// Scalar `f64` upper-triangular rank-1 Gram.
pub fn gram_upper_f64(rows: &[u16], cols: usize) -> (Vec<f64>, Vec<f64>) {
    let mut gram = vec![0.0_f64; cols * cols];
    let mut mean = vec![0.0_f64; cols];
    if cols == 0 {
        return (gram, mean);
    }
    for row in rows.chunks(cols) {
        for (i, &di) in row.iter().enumerate() {
            let xi = f64::from(di);
            mean[i] += xi;
            let base = i * cols;
            for (j, &dj) in row.iter().enumerate().skip(i) {
                gram[base + j] += xi * f64::from(dj);
            }
        }
    }
    (gram, mean)
}

/// Scalar `f32` upper-triangular rank-1 Gram (mixed-precision reference).
pub fn gram_upper_f32(rows: &[u16], cols: usize) -> (Vec<f32>, Vec<f32>) {
    let mut gram = vec![0.0_f32; cols * cols];
    let mut mean = vec![0.0_f32; cols];
    if cols == 0 {
        return (gram, mean);
    }
    for row in rows.chunks(cols) {
        for (i, &di) in row.iter().enumerate() {
            let xi = f32::from(di);
            mean[i] += xi;
            let base = i * cols;
            for (j, &dj) in row.iter().enumerate().skip(i) {
                gram[base + j] += xi * f32::from(dj);
            }
        }
    }
    (gram, mean)
}

/// SIMD-accelerated `f64` upper-triangular Gram (AVX-512F -> AVX2+FMA -> scalar).
pub fn gram_upper_f64_simd(rows: &[u16], cols: usize) -> (Vec<f64>, Vec<f64>) {
    if cols == 0 {
        return (Vec::new(), Vec::new());
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            return unsafe { gram_upper_f64_avx512(rows, cols) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { gram_upper_f64_avx2(rows, cols) };
        }
    }
    gram_upper_f64(rows, cols)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn gram_upper_f64_avx512(rows: &[u16], cols: usize) -> (Vec<f64>, Vec<f64>) {
    use core::arch::x86_64::{_mm512_fmadd_pd, _mm512_loadu_pd, _mm512_set1_pd, _mm512_storeu_pd};
    let mut gram = vec![0.0_f64; cols * cols];
    let mut mean = vec![0.0_f64; cols];
    let mut row_f = vec![0.0_f64; cols];
    for row in rows.chunks(cols) {
        row_f.fill(0.0);
        for (slot, &d) in row_f.iter_mut().zip(row) {
            *slot = f64::from(d);
        }
        for (m, &v) in mean.iter_mut().zip(&row_f) {
            *m += v;
        }
        for i in 0..cols {
            let xi = row_f[i];
            let bcast = _mm512_set1_pd(xi);
            let base = i * cols;
            let mut j = i;
            while j + 8 <= cols {
                unsafe {
                    let acc = _mm512_loadu_pd(gram.as_ptr().add(base + j));
                    let rhs = _mm512_loadu_pd(row_f.as_ptr().add(j));
                    _mm512_storeu_pd(
                        gram.as_mut_ptr().add(base + j),
                        _mm512_fmadd_pd(bcast, rhs, acc),
                    );
                }
                j += 8;
            }
            while j < cols {
                gram[base + j] = xi.mul_add(row_f[j], gram[base + j]);
                j += 1;
            }
        }
    }
    (gram, mean)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn gram_upper_f64_avx2(rows: &[u16], cols: usize) -> (Vec<f64>, Vec<f64>) {
    use core::arch::x86_64::{_mm256_fmadd_pd, _mm256_loadu_pd, _mm256_set1_pd, _mm256_storeu_pd};
    let mut gram = vec![0.0_f64; cols * cols];
    let mut mean = vec![0.0_f64; cols];
    let mut row_f = vec![0.0_f64; cols];
    for row in rows.chunks(cols) {
        row_f.fill(0.0);
        for (slot, &d) in row_f.iter_mut().zip(row) {
            *slot = f64::from(d);
        }
        for (m, &v) in mean.iter_mut().zip(&row_f) {
            *m += v;
        }
        for i in 0..cols {
            let xi = row_f[i];
            let bcast = _mm256_set1_pd(xi);
            let base = i * cols;
            let mut j = i;
            while j + 4 <= cols {
                unsafe {
                    let acc = _mm256_loadu_pd(gram.as_ptr().add(base + j));
                    let rhs = _mm256_loadu_pd(row_f.as_ptr().add(j));
                    _mm256_storeu_pd(
                        gram.as_mut_ptr().add(base + j),
                        _mm256_fmadd_pd(bcast, rhs, acc),
                    );
                }
                j += 4;
            }
            while j < cols {
                gram[base + j] = xi.mul_add(row_f[j], gram[base + j]);
                j += 1;
            }
        }
    }
    (gram, mean)
}

/// Exact Ozaki Scheme II INT8-modulus CRT upper-triangular Gram `G = X^T X`.
pub fn gram_upper_ozaki_ii(rows: &[u16], cols: usize) -> Result<(Vec<u64>, Vec<u64>), OzakiError> {
    if cols == 0 {
        return if rows.is_empty() {
            Ok((Vec::new(), Vec::new()))
        } else {
            Err(OzakiError::Shape)
        };
    }
    if !rows.len().is_multiple_of(cols) {
        return Err(OzakiError::Shape);
    }
    let n_rows = rows.len() / cols;
    let max_val = rows.iter().copied().max().unwrap_or(0) as u128;
    let bound = (n_rows as u128) * max_val * max_val;

    // Select minimal prefix of pairwise-coprime INT8 moduli covering `bound + 1`.
    let mut mod_prod: u128 = 1;
    let mut k_mod = 0usize;
    for &m in &OZAKI_II_INT8_MODULI {
        if let Some(next) = mod_prod.checked_mul(u128::from(m)) {
            mod_prod = next;
            k_mod += 1;
            if mod_prod > bound {
                break;
            }
        } else {
            break;
        }
    }
    if mod_prod <= bound {
        return Err(OzakiError::Range);
    }

    let mods = &OZAKI_II_INT8_MODULI[..k_mod];
    let mut res_gram = vec![0_u32; k_mod * cols * cols];
    let mut mean = vec![0_u64; cols];

    // Accumulate column sums once. x^2 >= x for u16, so a wrapping
    // mean implies the diagonal Gram entry does not fit in u64 either.
    for row in rows.chunks_exact(cols) {
        for (i, &d) in row.iter().enumerate() {
            mean[i] = mean[i].checked_add(u64::from(d)).ok_or(OzakiError::Range)?;
        }
    }

    // Per-modulus INT8 residue accumulation. Each addend is < 2^16, and
    // n_rows * (m - 1)^2 < 2^80, so u128 stays exact where u64 would wrap
    // and CRT would return Ok of the low 64 bits.
    let mut row_mod = vec![0_u32; cols];
    let mut acc_u128 = vec![0_u128; cols * cols];
    for (r, &m) in mods.iter().enumerate() {
        acc_u128.fill(0);
        for row in rows.chunks_exact(cols) {
            for (dst, &d) in row_mod.iter_mut().zip(row) {
                *dst = u32::from(d) % m;
            }
            for i in 0..cols {
                let xi = u128::from(row_mod[i]);
                let base = i * cols;
                for j in i..cols {
                    acc_u128[base + j] += xi * u128::from(row_mod[j]);
                }
            }
        }
        let dst_block = &mut res_gram[r * cols * cols..(r + 1) * cols * cols];
        let mu = u128::from(m);
        for i in 0..cols {
            let base = i * cols;
            for j in i..cols {
                dst_block[base + j] = (acc_u128[base + j] % mu) as u32;
            }
        }
    }

    // Precompute CRT weights for `mods`.
    let mut weights = Vec::with_capacity(k_mod);
    for &m in mods {
        let mi = mod_prod / u128::from(m);
        let inv = mod_inv_i128((mi % u128::from(m)) as i128, i128::from(m)) as u128;
        weights.push((mi, inv, u128::from(m)));
    }

    let mut gram = vec![0_u64; cols * cols];
    for i in 0..cols {
        let base = i * cols;
        for j in i..cols {
            let mut sum: u128 = 0;
            for (r, &(mi, inv, mu)) in weights.iter().enumerate() {
                let rem = u128::from(res_gram[r * cols * cols + base + j]);
                let coeff = (rem * inv) % mu;
                sum = (sum + coeff * mi) % mod_prod;
            }
            gram[base + j] = u64::try_from(sum).map_err(|_| OzakiError::Range)?;
        }
    }

    Ok((gram, mean))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cert::exact_dot_f64;
    use crate::lanes::packed::testing::{Bits, on_every_isa};

    /// The scheme as its authors compute it, with the residues of the integers modulo six primes.
    mod residues {
        use super::super::*;

        /// The largest primes below `2^21`. Their product is between `2^125` and `2^126`.
        pub(super) const PRIMES_21: [u64; 6] = [
            2_097_143, 2_097_133, 2_097_131, 2_097_097, 2_097_091, 2_097_083,
        ];

        /// `weights[r] = (M / p_r, inv(M / p_r, p_r))` for the product `M` of the first primes.
        pub(super) struct CrtPrefix {
            pub(super) mod_prod: i128,
            pub(super) weights: [(i128, u64); 6],
        }

        const fn crt_prefix(n: usize) -> CrtPrefix {
            let mut prod: i128 = 1;
            let mut i = 0usize;
            while i < n {
                prod *= PRIMES_21[i] as i128;
                i += 1;
            }
            let mut weights = [(0i128, 0u64); 6];
            i = 0;
            while i < n {
                let p = PRIMES_21[i] as i128;
                let mi = prod / p;
                let inv = mod_inv_i128_const(mi.rem_euclid(p), p) as u64;
                weights[i] = (mi, inv);
                i += 1;
            }
            CrtPrefix {
                mod_prod: prod,
                weights,
            }
        }

        const fn mod_inv_i128_const(a: i128, m: i128) -> i128 {
            let mut t = 0i128;
            let mut new_t = 1i128;
            let mut r = m;
            let mut new_r = a.rem_euclid(m);
            while new_r != 0 {
                let q = r / new_r;
                let next_t = t - q * new_t;
                t = new_t;
                new_t = next_t;
                let next_r = r - q * new_r;
                r = new_r;
                new_r = next_r;
            }
            t.rem_euclid(m)
        }

        pub(super) const CRT_PREFIX: [CrtPrefix; 6] = [
            crt_prefix(1),
            crt_prefix(2),
            crt_prefix(3),
            crt_prefix(4),
            crt_prefix(5),
            crt_prefix(6),
        ];

        /// `x` as an integer, half way cases to even.
        fn round(x: f64) -> i64 {
            const TWO52: f64 = 4_503_599_627_370_496.0;
            if x.abs() >= TWO52 {
                x as i64
            } else {
                ((x.abs() + TWO52) - TWO52).copysign(x) as i64
            }
        }

        /// The sum of products of the integers for a chunk.
        fn chunk(x: &[f64], y: &[f64], [row, column]: [f64; 2]) -> i128 {
            let CrtPrefix { mod_prod, weights } = &CRT_PREFIX[5];
            let mut sum = 0;
            for (&p, &(mi, inv)) in PRIMES_21.iter().zip(weights) {
                let residue =
                    |x: f64, scale: f64| round(x * (TOP / scale)).rem_euclid(p as i64) as u64;
                let products = x.iter().zip(y);
                let products = products.map(|(&x, &y)| residue(x, row) * residue(y, column));
                let coefficient = products.fold(0, |sum, x| (sum + x) % p) * inv % p;
                sum = (sum + i128::from(coefficient) * mi) % mod_prod;
            }
            if sum > mod_prod / 2 {
                sum - mod_prod
            } else {
                sum
            }
        }

        /// Nearest binary64 value of `n / 2^shift`, ties to even.
        fn div_pow2_nearest(n: i128, shift: u32) -> f64 {
            let mag = n.unsigned_abs();
            if mag == 0 {
                return 0.0;
            }
            let drop = 75_u32.saturating_sub(mag.leading_zeros());
            let mut kept = mag >> drop;
            let rest = mag - (kept << drop);
            let half = (1_u128 << drop) >> 1;
            if rest > half || (rest == half && drop > 0 && kept & 1 == 1) {
                kept += 1;
            }
            // Both steps are exact, because the result is no smaller than `2^-shift`.
            let unit = f64::from_bits(u64::from(1023 + drop - shift) << 52);
            let value = kept as u64 as f64 * unit;
            if n < 0 { -value } else { value }
        }

        /// The output for two slices of finite entries, and its bound.
        pub(super) fn dot(x: &[f64], y: &[f64]) -> [f64; 2] {
            let u = unit_roundoff();
            let scale = |x: &[f64]| {
                let most = x.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
                pow2_ceil_scale(most)
            };
            let [row, column] = [scale(x), scale(y)];
            let (mut value, mut comp, mut bound) = (0.0, 0.0, 0.0_f64);
            let per_term = ((2.0 * u).next_up() + (u * u).next_up()).next_up();
            let num_chunks = x.len().div_ceil(MAX_CRT_CHUNK);
            for (x, y) in x.chunks(MAX_CRT_CHUNK).zip(y.chunks(MAX_CRT_CHUNK)) {
                let unit = div_pow2_nearest(chunk(x, y, [row, column]), 2 * SIGMA);
                let prod = (unit * row) * column;
                let (s, e) = two_sum(value, prod);
                value = s;
                comp += e;
                let conv = (x.len() as f64 * per_term).next_up();
                let outer = (row * column).next_up();
                let abs_conv = (conv * outer).next_up();
                let round = (((3.0 * u).next_up()) * ((prod.abs() + abs_conv).next_up())).next_up();
                let chunk_b = (abs_conv + round).next_up();
                bound = (bound + chunk_b).next_up();
            }
            if num_chunks > 1 {
                value += comp;
                let sum_round = ((u * value.abs()).next_up() * (num_chunks as f64)).next_up();
                bound = (bound + sum_round).next_up();
            }
            [value, bound]
        }
    }

    /// `m x n` numbers with exponents from `-spread` to `spread`, and some zeros.
    fn entries(bits: &mut Bits, m: usize, n: usize, spread: u64) -> Vec<f64> {
        let mut number = || match bits.next() % 9 {
            0 => 0.0,
            _ => bits.number(spread),
        };
        (0..m * n).map(|_| number()).collect()
    }

    fn column(b: &[f64], n: usize, j: usize) -> Vec<f64> {
        b[j..].iter().step_by(n).copied().collect()
    }

    /// The product and the dot products against the residues, bit by bit.
    fn assert_scheme(a: &[f64], b: &[f64], [m, k, n]: [usize; 3], what: &str) {
        let product = ozaki2_gemm(a, b, m, k, n, OzakiMode::Certified);
        let plain = ozaki2_gemm(a, b, m, k, n, OzakiMode::Accurate);
        assert_eq!((product.moduli, plain.moduli), (6, 6));
        let bounds = product.abs_bound.unwrap();
        for (at, (&value, &bound)) in product.value.iter().zip(&bounds).enumerate() {
            let (x, y) = (&a[at / n * k..][..k], column(b, n, at % n));
            let [want, want_bound] = residues::dot(x, &y);
            let what = alloc::format!("{what}, sizes {m} {k} {n}, output {at}");
            assert_eq!(value.to_bits(), want.to_bits(), "{what}");
            assert_eq!(plain.value[at].to_bits(), want.to_bits(), "{what}");
            assert_eq!(bound.to_bits(), want_bound.to_bits(), "bound, {what}");
            let (dot, dot_bound, _) = ozaki2_dot(x, &y, OzakiMode::Certified);
            assert_eq!(dot.to_bits(), want.to_bits(), "dot, {what}");
            let zeros = |x: &[f64]| x.iter().all(|x| *x == 0.0);
            if zeros(x) || zeros(&y) {
                assert_eq!(dot_bound, Some(0.0), "{what}");
            } else {
                assert_eq!(dot_bound.unwrap().to_bits(), want_bound.to_bits(), "{what}");
            }
        }
    }

    #[test]
    fn products_have_the_bits_of_six_residues() {
        let mut bits = Bits(1);
        for case in 0..400 {
            let size = |bits: &mut Bits, most| 1 + (bits.next() % most) as usize;
            let (m, n) = (size(&mut bits, 11), size(&mut bits, 19));
            let k = size(&mut bits, [3, 40, 300][case % 3]);
            let spread = [0, 1, 30, 60, 250][case % 5];
            let mut a = entries(&mut bits, m, k, spread);
            let mut b = entries(&mut bits, k, n, spread);
            if case % 4 == 0 {
                // Half of the products cancel the others, but for a few digits.
                b.copy_within(..k / 2 * n, k / 2 * n);
                for row in a.chunks_exact_mut(k) {
                    let (first, last) = row.split_at_mut(k / 2);
                    for (x, y) in first.iter().zip(last) {
                        *y = -x * (1.0 + (bits.next() % 3) as f64 * f64::EPSILON);
                    }
                }
            }
            assert_scheme(&a, &b, [m, k, n], "random");
        }
    }

    /// Scales at both ends of the exponents, entries above the largest scale, and a second chunk.
    #[test]
    fn products_have_the_bits_of_six_residues_at_the_edges() {
        let mut bits = Bits(2);
        let power = |e: i32| f64::from_bits(((1023 + e) as u64) << 52);
        for (row, column) in [(1000, -1000), (1015, -960), (-1020, 3), (-1020, 1000)] {
            let (m, k, n) = (3, 17, 9);
            let mut a = entries(&mut bits, m, k, 1);
            let mut b = entries(&mut bits, k, n, 1);
            a.iter_mut().for_each(|x| *x *= 0.25 * power(row));
            b.iter_mut().for_each(|x| *x *= power(column));
            assert_scheme(&a, &b, [m, k, n], "far exponents");
        }
        let above = [1.75 * power(1023), -1.25 * power(1023), power(1022)];
        let small = [power(-900), 1.5 * power(-901), power(-902)];
        assert_scheme(&above, &small, [1, 3, 1], "above the largest scale");

        for k in [MAX_CRT_CHUNK, MAX_CRT_CHUNK + 1, 2 * MAX_CRT_CHUNK + 33] {
            let (m, n) = (2, 3);
            let a = entries(&mut bits, m, k, 20);
            let b = entries(&mut bits, k, n, 20);
            assert_scheme(&a, &b, [m, k, n], "chunks");
        }
    }

    /// Outputs that the scheme cannot scale are exact sums, and all others keep their bits.
    #[test]
    fn outputs_beyond_the_scales_are_exact() {
        let mut bits = Bits(3);
        let (m, k, n) = (5, 12, 10);
        let a = entries(&mut bits, m, k, 3);
        let b = entries(&mut bits, k, n, 3);
        let plain = ozaki2_gemm(&a, &b, m, k, n, OzakiMode::Certified);
        let plain_bounds = plain.abs_bound.unwrap();
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let (mut a, mut b) = (a.clone(), b.clone());
            (a[2 * k + 7], b[3 * n + 4]) = (bad, bad);
            let product = ozaki2_gemm(&a, &b, m, k, n, OzakiMode::Certified);
            let accurate = ozaki2_gemm(&a, &b, m, k, n, OzakiMode::Accurate);
            let bounds = product.abs_bound.unwrap();
            for at in 0..m * n {
                let (value, bound) = (product.value[at], bounds[at]);
                assert_eq!(value.to_bits(), accurate.value[at].to_bits());
                if at / n != 2 && at % n != 4 {
                    assert_eq!(value.to_bits(), plain.value[at].to_bits());
                    assert_eq!(bound.to_bits(), plain_bounds[at].to_bits());
                    continue;
                }
                let want = repro_dot(&a[at / n * k..][..k], &column(&b, n, at % n));
                assert!(value == want || (value.is_nan() && want.is_nan()));
                assert_eq!(bound.is_nan(), want.is_nan());
                assert!(want.is_nan() || bound == f64::INFINITY);
            }
        }
        // The scaled sum is above the largest number, and the product is not.
        let (x, y) = ([1.5e308; 4], [1e-300; 4]);
        let (value, bound, _) = ozaki2_dot(&x, &y, OzakiMode::Certified);
        assert_eq!(value, exact_dot_f64(&x, &y));
        assert!(bound.unwrap() <= value * f64::EPSILON);
        assert_dot_bits(&x, &y, OzakiMode::Certified);
        // So is the first of two chunks, and the second one cancels most of it.
        let mut x = vec![5e303; MAX_CRT_CHUNK + 4];
        x[MAX_CRT_CHUNK..].fill(-4e307);
        let y = vec![1.5; x.len()];
        assert_dot_bits(&x, &y, OzakiMode::Certified);
        let (value, bound, _) = ozaki2_dot(&x, &y, OzakiMode::Certified);
        assert!((value - exact_dot_f64(&x, &y)).abs() <= bound.unwrap());
        // A true overflow.
        let (value, bound, _) = ozaki2_dot(&[1e200; 3], &[-1e200; 3], OzakiMode::Certified);
        assert_eq!((value, bound), (f64::NEG_INFINITY, Some(f64::INFINITY)));
    }

    /// Rows of entries on every kind of vector: as integers, as outputs, and their bounds.
    #[derive(Clone, Copy)]
    struct Steps<'a> {
        x: &'a [f64],
        factors: &'a [f64],
    }

    impl Job for Steps<'_> {
        type Out = Vec<u64>;
        #[inline(always)]
        fn run<E: Eight>(self) -> Vec<u64> {
            let Self { x, factors } = self;
            let mut integers = vec![0.0; x.len()];
            let to = &mut integers[..];
            ToIntegers {
                from: x,
                factors,
                to,
            }
            .run::<E>();
            let mut out = integers.clone();
            ToOutputs {
                row: 0.5,
                columns: x,
                out: &mut out,
            }
            .run::<E>();
            let mut bounds = vec![0.0; x.len()];
            AddErrors {
                x: &out,
                rounding: rounding(7),
                row: 3.0,
                columns: x,
                bounds: &mut bounds,
            }
            .run::<E>();
            let all = [integers, out, bounds].concat();
            all.into_iter().map(f64::to_bits).collect()
        }
    }

    #[test]
    fn every_isa_rounds_and_scales_in_the_same_way() {
        let mut bits = Bits(4);
        for n in (1..30).chain([200, 1023]) {
            let x: Vec<f64> = (0..3 * n)
                .map(|i| match i % 5 {
                    // Half way between two integers.
                    0 => (bits.next() >> (12 + bits.next() % 50)) as f64 + 0.5,
                    1 => bits.number(0) * TOP,
                    _ => bits.number(60).clamp(-2.0 * TOP, 2.0 * TOP),
                })
                .collect();
            let mut factors = vec![1.0; n];
            factors[n / 2] = f64::NAN;
            for factors in [&factors[..], &[0.5], &[f64::NAN]] {
                let all = on_every_isa(Steps { x: &x, factors });
                for (isa, other) in &all[1..] {
                    assert_eq!(other, &all[0].1, "{isa}, {n} columns");
                }
                for (at, x) in x.iter().enumerate() {
                    let factor = factors[at % factors.len()];
                    let got = f64::from_bits(all[0].1[at]);
                    let scaled = if factor.is_nan() { 0.0 } else { x * factor };
                    let below = scaled as i64;
                    let distance = |i: i64| ((scaled - i as f64).abs(), i & 1);
                    let nearest = [below - 1, below, below + 1]
                        .into_iter()
                        .min_by(|&i, &j| distance(i).partial_cmp(&distance(j)).unwrap());
                    assert_eq!(Some(got as i64), nearest, "{scaled}");
                }
            }
        }
    }

    #[test]
    fn integer_sums_have_the_same_bits_on_every_isa() {
        let mut bits = Bits(5);
        for n in (0..40).chain([200, 1000]) {
            for spread in [0, 20, 60] {
                let mut x = entries(&mut bits, 1, n, spread);
                let mut y = entries(&mut bits, 1, n, spread);
                let factors = [TOP, TOP].map(|top| top / (1_u128 << (spread + 1)) as f64);
                for cancels in [false, true] {
                    if cancels {
                        x.copy_within(..n / 2, n / 2);
                        for i in 0..n / 2 {
                            y[n / 2 + i] = -y[i] * (1.0 + (i % 3) as f64 * f64::EPSILON);
                        }
                    }
                    let job = IntegerDot {
                        x: &x,
                        y: &y,
                        factors,
                    };
                    let all = on_every_isa(job);
                    for (isa, sum) in &all {
                        assert_eq!(sum.bits(), all[0].1.bits(), "{isa}, {n} products");
                    }
                    let integers = |x: &[f64], factor| -> Vec<f64> {
                        x.iter().map(|&x| to_integer(x, factor)).collect()
                    };
                    let want = exact_dot_f64(&integers(&x, factors[0]), &integers(&y, factors[1]));
                    assert_eq!(integer_dot(&x, &y, factors), want, "{n} products");
                    if let Some(sum) = all[0].1.rounded(per_lane(n), 0.0) {
                        assert_eq!(sum, want, "{n} products");
                    }
                }
            }
        }
    }

    /// More terms than one chunk holds, and chunks whose sum leaves the range of binary64.
    #[test]
    fn a_product_of_several_chunks_that_overflows_is_infinite() {
        let k = 3 * MAX_CRT_CHUNK;
        let x = vec![1e152; k];
        let y = vec![4e151; k];
        assert_eq!(crate::eft::dot_plain(&x, &y), f64::INFINITY);
        let (value, bound, _) = ozaki2_dot(&x, &y, OzakiMode::Certified);
        assert_eq!((value, bound), (f64::INFINITY, Some(f64::INFINITY)));
        let product = ozaki2_gemm(&x, &y, 1, k, 1, OzakiMode::Accurate);
        assert_eq!(product.value, [f64::INFINITY]);
    }

    #[test]
    fn ozaki2_gemm_matches_exact_oracle_and_certifies_bound() {
        let m = 9;
        let k = 17;
        let n = 7;
        let mut a = vec![0.0; m * k];
        let mut b = vec![0.0; k * n];
        for i in 0..m {
            for t in 0..k {
                a[i * k + t] = ((i * 13 + t * 7) as f64 - 40.0) * 0.137;
            }
        }
        for t in 0..k {
            for j in 0..n {
                b[t * n + j] = ((t as isize * 11 - j as isize * 5) as f64) * 0.211;
            }
        }
        let g = ozaki2_gemm(&a, &b, m, k, n, OzakiMode::Certified);
        let bounds = g.abs_bound.as_ref().unwrap();
        for i in 0..m {
            let arow = &a[i * k..(i + 1) * k];
            for j in 0..n {
                let bcol: Vec<f64> = (0..k).map(|t| b[t * n + j]).collect();
                let exact = exact_dot_f64(arow, &bcol);
                let got = g.value[i * n + j];
                let bnd = bounds[i * n + j];
                assert!(
                    (got - exact).abs() <= bnd,
                    "({i},{j}): |{got} - {exact}| = {} > {bnd}",
                    (got - exact).abs()
                );
            }
        }
    }

    #[test]
    fn ozaki2_dot_survives_cancellation() {
        // Exact power-of-two scaling eliminates division error; condition ~1e8
        // is recovered within the certified bound and exact when within 2^52 grid.
        let x = [1.0e8, 1.0, -1.0e8];
        let y = [1.0e8, 2.5, 1.0e8];
        let (val, bnd, _) = ozaki2_dot(&x, &y, OzakiMode::Certified);
        let bound = bnd.unwrap();
        assert!(bound.is_finite());
        assert!((val - 2.5).abs() <= bound, "|{val} - 2.5| > {bound}");
        // Power-of-two magnitudes: 2^26 * 2^26 = 2^52 cancels identically!
        let xp = [(1u64 << 26) as f64, 1.0, -((1u64 << 26) as f64)];
        let yp = [(1u64 << 26) as f64, 2.5, (1u64 << 26) as f64];
        let (vp, bp, _) = ozaki2_dot(&xp, &yp, OzakiMode::Certified);
        assert_eq!(vp, 2.5);
        assert!((vp - 2.5).abs() <= bp.unwrap());
    }

    #[test]
    fn gram_upper_ozaki_ii_matches_exact_u64() {
        let cols = 12;
        let rows: Vec<u16> = (0..(50 * cols))
            .map(|i| ((i * 37 + 11) % 251) as u16)
            .collect();
        let (g_u64, m_u64) = gram_upper_u64(&rows, cols);
        let (g_oz, m_oz) = gram_upper_ozaki_ii(&rows, cols).unwrap();
        let (g_simd, m_simd) = gram_upper_f64_simd(&rows, cols);
        assert_eq!(g_oz, g_u64);
        assert_eq!(m_oz, m_u64);
        for (a, b) in g_simd.iter().zip(&g_u64) {
            assert_eq!(*a, *b as f64);
        }
        for (a, b) in m_simd.iter().zip(&m_u64) {
            assert_eq!(*a, *b as f64);
        }
    }

    fn assert_dot_bits(x: &[f64], y: &[f64], mode: OzakiMode) {
        let (val, bnd, mods) = ozaki2_dot(x, y, mode);
        let g = ozaki2_gemm(x, y, 1, x.len(), 1, mode);
        assert_eq!(
            val.to_bits(),
            g.value[0].to_bits(),
            "value n={} mode={mode:?}",
            x.len()
        );
        assert_eq!(
            bnd.map(f64::to_bits),
            g.abs_bound.as_ref().map(|b| b[0].to_bits()),
            "bound n={} mode={mode:?}",
            x.len()
        );
        assert_eq!(mods, g.moduli, "moduli n={} mode={mode:?}", x.len());
    }

    /// Nonempty all-zero inputs take the exact-zero fast path: value matches
    /// GEMM, the certificate is 0 (tighter than GEMM's chunk bound), moduli is 0.
    fn assert_zero_fast_path(x: &[f64], y: &[f64]) {
        for mode in [OzakiMode::Accurate, OzakiMode::Certified] {
            let (val, bnd, mods) = ozaki2_dot(x, y, mode);
            assert_eq!(val.to_bits(), 0.0_f64.to_bits());
            assert_eq!(mods, 0);
            let g = ozaki2_gemm(x, y, 1, x.len(), 1, mode);
            assert_eq!(g.value[0].to_bits(), 0.0_f64.to_bits());
            match mode {
                OzakiMode::Accurate => assert_eq!(bnd, None),
                OzakiMode::Certified => {
                    let dot_b = bnd.unwrap();
                    let gemm_b = g.abs_bound.unwrap()[0];
                    assert_eq!(dot_b.to_bits(), 0.0_f64.to_bits());
                    assert!(dot_b <= gemm_b);
                }
            }
        }
    }

    #[test]
    fn crt_prefix_inverses_are_modular_identities() {
        for n in 1..=6 {
            let table = &residues::CRT_PREFIX[n - 1];
            let primes = &residues::PRIMES_21[..n];
            let mut prod = 1i128;
            for &prime in primes {
                prod *= i128::from(prime);
            }
            assert_eq!(table.mod_prod, prod);
            assert!(prod < (1_i128 << 126));
            for (i, &prime) in primes.iter().enumerate() {
                let p = i128::from(prime);
                let (mi, inv) = table.weights[i];
                assert_eq!(mi, prod / p);
                assert_eq!((mi.rem_euclid(p) * i128::from(inv)).rem_euclid(p), 1);
            }
            for slot in &table.weights[n..] {
                assert_eq!(*slot, (0i128, 0u64));
            }
        }
    }

    #[test]
    fn ozaki2_dot_matches_gemm_shapes_edges() {
        let lengths = [0usize, 1, 7, 14, 64, 500, MAX_CRT_CHUNK, MAX_CRT_CHUNK + 1];
        let scales = [
            (1.0, 1.0),
            (0.01, 0.02),
            (1.0e6, 1.0e-4),
            (0.01, 1.0),
            (1.0e-310, 2.0),
        ];
        for &n in &lengths {
            if n == 0 {
                assert_dot_bits(&[], &[], OzakiMode::Certified);
                assert_dot_bits(&[], &[], OzakiMode::Accurate);
                continue;
            }
            let used = if n > 500 { &scales[..1] } else { &scales };
            for &(sx, sy) in used {
                let x: Vec<f64> = (0..n).map(|i| ((i * 3) as f64 - 8.0) * sx).collect();
                let y: Vec<f64> = (0..n).map(|i| ((i * 5) as f64 - 11.0) * sy).collect();
                assert_dot_bits(&x, &y, OzakiMode::Certified);
                assert_dot_bits(&x, &y, OzakiMode::Accurate);
            }
            let zeros = vec![0.0; n];
            let ones = vec![1.0; n];
            if n <= 500 {
                let neg_zeros = vec![-0.0; n];
                assert_zero_fast_path(&zeros, &ones);
                assert_zero_fast_path(&ones, &zeros);
                assert_zero_fast_path(&zeros, &zeros);
                assert_zero_fast_path(&neg_zeros, &ones);
            } else {
                let (val, bnd, mods) = ozaki2_dot(&zeros, &ones, OzakiMode::Certified);
                assert_eq!(val.to_bits(), 0.0_f64.to_bits());
                assert_eq!(bnd, Some(0.0));
                assert_eq!(mods, 0);
            }
        }

        for &n in &[1usize, 7, 14] {
            for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                for on_x in [true, false] {
                    let mut x = vec![0.5; n];
                    let mut y = vec![-1.25; n];
                    if on_x {
                        x[n / 2] = bad;
                    } else {
                        y[n / 2] = bad;
                    }
                    assert_dot_bits(&x, &y, OzakiMode::Certified);
                    assert_dot_bits(&x, &y, OzakiMode::Accurate);
                }
            }
        }
        // inf * 0 is a NaN in the direct dot; must not take the all-zero fast path.
        assert_dot_bits(&[f64::INFINITY, 1.0], &[0.0, 2.0], OzakiMode::Certified);
        assert_dot_bits(&[0.0, f64::NAN], &[0.0, 0.0], OzakiMode::Certified);
    }

    fn assert_certified_dot(x: &[f64], y: &[f64]) {
        let (v_xy, b_xy, m_xy) = ozaki2_dot(x, y, OzakiMode::Certified);
        let (v_yx, b_yx, m_yx) = ozaki2_dot(y, x, OzakiMode::Certified);
        assert!(v_xy.is_finite() && v_yx.is_finite(), "non-finite value");
        let bound_xy = b_xy.expect("certified bound");
        let bound_yx = b_yx.expect("certified bound");
        assert!(
            bound_xy.is_finite() && !bound_xy.is_nan(),
            "bound {bound_xy}"
        );
        assert!(
            bound_yx.is_finite() && !bound_yx.is_nan(),
            "bound {bound_yx}"
        );
        assert_eq!(v_xy.to_bits(), v_yx.to_bits(), "ozaki2_dot symmetry");
        assert_eq!(bound_xy.to_bits(), bound_yx.to_bits(), "bound symmetry");
        assert_eq!(m_xy, m_yx, "moduli symmetry");
        let exact = exact_dot_f64(x, y);
        assert!(
            (v_xy - exact).abs() <= bound_xy,
            "|{v_xy} - {exact}| > {bound_xy}"
        );
        assert_dot_bits(x, y, OzakiMode::Certified);
        let g = ozaki2_gemm(x, y, 1, x.len(), 1, OzakiMode::Certified);
        assert_eq!(v_xy.to_bits(), g.value[0].to_bits());
        assert_eq!(bound_xy.to_bits(), g.abs_bound.unwrap()[0].to_bits());
    }

    #[test]
    fn ozaki2_dot_symmetric_on_tiny_and_mixed_scales() {
        let tiny_x = [1.0e-8, -2.0e-8, 0.5e-8, 3.0e-8];
        let tiny_y = [4.0e-8, 1.0e-8, -1.5e-8, 2.0e-8];
        assert_certified_dot(&tiny_x, &tiny_y);

        let mixed_x = [1.0e-8, -2.0e-8, 3.0e-8];
        let mixed_y = [1.0e8, -0.5e8, 2.0e8];
        assert_certified_dot(&mixed_x, &mixed_y);
    }

    #[test]
    fn ozaki2_subnormal_inputs_stay_finite() {
        let sub = [1.0e-310, -1.0e-310, 2.0e-310];
        let also_sub = [1.0e-310, 3.0e-310, -1.0e-310];
        assert_certified_dot(&sub, &also_sub);

        // A subnormal times a normal is representable. The old 2^-1022 scale
        // made 2^SIGMA / scale overflow, so the product collapsed to 0 and
        // fell outside the certificate.
        let ones = [1.0, -1.0, 1.0];
        assert_certified_dot(&sub, &ones);

        let floor = f64::from_bits((SIGMA as u64) << 52);
        assert_eq!(pow2_ceil_scale(1.0e-310).to_bits(), floor.to_bits());
        assert!(pow2_ceil_scale(1.0e-310) >= 1.0e-310);
        let scale = (1u128 << SIGMA) as f64;
        assert!((scale / floor).is_finite());
        let one_binade_below = f64::from_bits(((SIGMA as u64) - 1) << 52);
        assert!(!(scale / one_binade_below).is_finite());
        // Normals at or above 2^-970, including 1e-8, keep their natural ceiling.
        assert_eq!(pow2_ceil_scale(floor).to_bits(), floor.to_bits());
        assert_eq!(pow2_ceil_scale(1.0).to_bits(), 1.0_f64.to_bits());
        let two_m26 = f64::from_bits((1023u64 - 26) << 52);
        assert_eq!(pow2_ceil_scale(1.0e-8).to_bits(), two_m26.to_bits());
    }

    #[test]
    fn ozaki2_gemm_colmajor_matches_rowmajor() {
        let (m, k, n) = (5usize, 9usize, 4usize);
        let mut a_rm = vec![0.0; m * k];
        let mut b_rm = vec![0.0; k * n];
        for i in 0..m {
            for t in 0..k {
                a_rm[i * k + t] = ((i * 11 + t * 7 + 1) as f64).sin() * 1.5;
            }
        }
        for t in 0..k {
            for j in 0..n {
                b_rm[t * n + j] = ((t * 5 + j * 13 + 2) as f64).cos() * 0.75;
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
        for mode in [OzakiMode::Accurate, OzakiMode::Certified] {
            let rm = ozaki2_gemm(&a_rm, &b_rm, m, k, n, mode);
            let cm = ozaki2_gemm_colmajor(&a_cm, &b_cm, m, k, n, mode);
            for i in 0..m {
                for j in 0..n {
                    assert_eq!(
                        cm.value[j * m + i].to_bits(),
                        rm.value[i * n + j].to_bits(),
                        "ozaki2_gemm_colmajor value mismatch at ({i},{j}) {mode:?}"
                    );
                    if let (Some(cb), Some(rb)) = (&cm.abs_bound, &rm.abs_bound) {
                        assert_eq!(
                            cb[j * m + i].to_bits(),
                            rb[i * n + j].to_bits(),
                            "ozaki2_gemm_colmajor bound mismatch at ({i},{j}) {mode:?}"
                        );
                    }
                }
            }
        }
    }
}

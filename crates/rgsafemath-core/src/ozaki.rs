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
use crate::cert::decode_f64;
use crate::eft::{two_sum, unit_roundoff};
use crate::environment::in_default;
use crate::exact::largest;
use crate::lanes::Lanes;
use crate::lanes::packed::{Eight, Job, dispatch, fused};
use crate::lanes::sum::{Acc, left_out, per_lane};
use crate::repro::{ReproAcc, repro_dot};
use crate::shared::for_rows;
use crate::siam::{ldexp_f64, sqrt_f64};

mod gram;

pub use gram::{
    F64_EXACT_INTEGER_MAX, OZAKI_II_INT8_MODULI, OzakiError, gram_upper_f32, gram_upper_f64,
    gram_upper_f64_simd, gram_upper_ozaki_ii, gram_upper_u64, u64_values_fit_f64,
};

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
    let mut fallback = false;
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
        if exact_gemm_dispatch_into(&of_a, &of_b, m, depth, n, ExactGemmSelect::Auto, x).is_err() {
            x.fill(f64::NAN);
            fallback = true;
        }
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
    if !fallback && rows.iter().chain(&columns).all(|scale| *scale <= LARGE) {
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

/// Twenty pairwise-coprime INT8-range moduli (`prod ~= 2^153.4`, `sqrt(P/2) ~= 2^76.2`),
/// extending [`OZAKI_II_INT8_MODULI`] for certified Grade-B binary64 products at large `k`.
pub const OZAKI_II_INT8_MODULI_20: [u32; 20] = [
    256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191, 181, 179, 173,
    167,
];

/// Row/column quantization scaling policy for adaptive Ozaki Scheme II products.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OzakiScalePolicy {
    /// Classic Scheme II infinity-norm ceiling power-of-two scaling.
    InfinityNorm = 0,
    /// Scale-invariant Cauchy-Schwarz L2 shift `alpha_i` guaranteeing
    /// `2^{alpha_i} ||x_i||_2 + 0.5 sqrt(k) < sqrt(P_N / 2)` with outward rounding.
    CauchySchwarzL2 = 1,
}

/// Deterministic Grade-B modulus count plan for Ozaki Scheme II.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OzakiAccuracyPlan {
    /// Minimum number of leading moduli `N*` from the supplied pool.
    pub moduli: usize,
    /// Rigorous outward lower bound on `sqrt(P_{N*} / 2)`.
    pub sqrt_half_p_lo: f64,
    /// Rigorous outward upper bound on `2 eps + eps^2` where
    /// `eps = sqrt(k) / (sqrt(P_{N*} / 2) - 0.5 sqrt(k))`.
    pub rel_bound_factor: f64,
    /// Whether `rel_bound_factor <= target_rel_tol` and `sqrt(P_{N*} / 2) > 0.5 sqrt(k)` hold.
    pub feasible: bool,
}

/// Certified scale-invariant L2 shift and factored norm upper bound of a finite slice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OzakiCsShift {
    /// Power-of-two shift `alpha = a_base - e_max` applied before integer rounding.
    pub shift: i32,
    /// Base shift `a_base` of the unit-exponent normalized vector (independent of `2^m` scaling).
    pub base_shift: i32,
    /// Exact normalized binary exponent `e_max` of `max_t |x_t|` (`0` for an all-zero slice).
    pub max_exp: i32,
    /// Outward upper bound on `||x||_2 * 2^{-max_exp}` (`0.0` for an all-zero slice).
    pub norm_scaled_up: f64,
}

#[inline(always)]
fn add_up_pos(a: f64, b: f64) -> f64 {
    if a == 0.0 {
        b
    } else if b == 0.0 {
        a
    } else {
        (a + b).next_up()
    }
}

#[inline(always)]
fn mul_up_pos(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        0.0
    } else {
        (a * b).next_up()
    }
}

/// Exact integer `floor(log2(x))` for positive finite `x`.
#[inline(always)]
fn floor_log2_pos(x: f64) -> i32 {
    let (_, sig, exp) = decode_f64(x);
    exp + (63 - sig.leading_zeros() as i32)
}

/// Nearest integer to `y` (ties to even), exact for `|y| >= 2^52`.
#[inline(always)]
fn round_to_integer_f64(y: f64) -> f64 {
    const TWO52: f64 = (1_u64 << 52) as f64;
    let ay = y.abs();
    if ay >= TWO52 {
        y
    } else {
        let r = (ay + TWO52) - TWO52;
        if y.is_sign_negative() && r != 0.0 {
            -r
        } else {
            r
        }
    }
}

/// Rigorous outward lower bound on `sqrt(prod(moduli) / 2)` without intermediate overflow.
///
/// Returns `None` if `moduli` is empty, contains any entry `< 2`, or if `sqrt(P / 2)` overflows
/// `f64::MAX`.
#[must_use]
pub fn ozaki2_sqrt_half_product_lo(moduli: &[u32]) -> Option<f64> {
    if moduli.is_empty() {
        return None;
    }
    let mut mant = 1.0_f64;
    let mut exp: i32 = 0;
    for &m in moduli {
        if m < 2 {
            return None;
        }
        mant = (mant * f64::from(m)).next_down();
        while mant >= 2.0 {
            mant *= 0.5;
            exp = exp.checked_add(1)?;
        }
    }
    // P >= mant * 2^exp => P / 2 >= mant * 2^(exp - 1).
    let half_exp = exp.checked_sub(1)?;
    let (radicand, root_exp) = if half_exp.rem_euclid(2) == 0 {
        (mant, half_exp / 2)
    } else {
        (2.0 * mant, (half_exp - 1) / 2)
    };
    let root_mant = sqrt_f64(radicand).next_down();
    let res = ldexp_f64(root_mant, root_exp);
    if res.is_finite() && res > 0.0 {
        Some(res)
    } else {
        None
    }
}

/// Deterministic Grade-B modulus count planner `N*(target_rel_tol, k)`.
///
/// Selects the smallest prefix `moduli_pool[..N*]` whose rigorous Cauchy-Schwarz quantization
/// forward-error factor satisfies
/// `2 eps + eps^2 <= target_rel_tol` where `eps = sqrt(k) / (sqrt(P_N / 2) - 0.5 sqrt(k))`,
/// guaranteeing both zero modular wrap and certified forward accuracy
/// `|(C_hat - A B)_ij| <= target_rel_tol * ||a_i||_2 ||b_j||_2 + u |C_hat_ij|`.
#[must_use]
pub fn plan_ozaki2_moduli(target_rel_tol: f64, k: usize, moduli_pool: &[u32]) -> OzakiAccuracyPlan {
    if moduli_pool.is_empty() || !(target_rel_tol.is_finite() && target_rel_tol > 0.0) {
        return OzakiAccuracyPlan {
            moduli: 0,
            sqrt_half_p_lo: 0.0,
            rel_bound_factor: f64::INFINITY,
            feasible: false,
        };
    }
    let sqrt_k_up = if k == 0 {
        0.0
    } else {
        sqrt_f64(k as f64).next_up()
    };
    let slack_up = if sqrt_k_up == 0.0 {
        0.0
    } else {
        (0.5 * sqrt_k_up).next_up()
    };

    let mut last = OzakiAccuracyPlan {
        moduli: moduli_pool.len(),
        sqrt_half_p_lo: 0.0,
        rel_bound_factor: f64::INFINITY,
        feasible: false,
    };

    for n in 1..=moduli_pool.len() {
        let Some(bhp_lo) = ozaki2_sqrt_half_product_lo(&moduli_pool[..n]) else {
            break;
        };
        if bhp_lo <= slack_up {
            last = OzakiAccuracyPlan {
                moduli: n,
                sqrt_half_p_lo: bhp_lo,
                rel_bound_factor: f64::INFINITY,
                feasible: false,
            };
            continue;
        }
        let denom_lo = (bhp_lo - slack_up).next_down();
        if !(denom_lo > 0.0 && denom_lo.is_finite()) {
            continue;
        }
        let eps_up = if sqrt_k_up == 0.0 {
            0.0
        } else {
            (sqrt_k_up / denom_lo).next_up()
        };
        let factor_up = add_up_pos(mul_up_pos(2.0, eps_up), mul_up_pos(eps_up, eps_up));
        let feasible = factor_up.is_finite() && factor_up <= target_rel_tol;
        last = OzakiAccuracyPlan {
            moduli: n,
            sqrt_half_p_lo: bhp_lo,
            rel_bound_factor: factor_up,
            feasible,
        };
        if feasible {
            return last;
        }
    }
    last
}

/// Plan Ozaki Scheme II INT8 CRT moduli for a caller [`crate::precision::ErrorBudget`].
///
/// Maps `budget.effective_rel_tol()` into [`plan_ozaki2_moduli`] over [`OZAKI_II_INT8_MODULI_20`].
#[must_use]
pub fn ozaki_moduli_for_error(
    inner_k: usize,
    budget: &crate::precision::ErrorBudget,
) -> OzakiAccuracyPlan {
    plan_ozaki2_moduli(
        budget.effective_rel_tol(),
        inner_k,
        &OZAKI_II_INT8_MODULI_20,
    )
}

/// Modulus plan for an error relative to each entry of the product.
///
/// [`plan_ozaki2_moduli`] limits the error relative to `||a_i||_2 ||b_j||_2`. An entry whose
/// magnitude is `condition` times smaller than that product has a relative error `condition`
/// times larger. This plan divides the tolerance of `budget` by `condition` after it sets aside
/// the final rounding to binary64. `condition` below 1 counts as 1.
///
/// The plan is infeasible when the tolerance leaves no room beyond that rounding, when
/// `condition` is not finite, or when twenty moduli do not suffice.
#[must_use]
pub fn ozaki_moduli_for_condition(
    inner_k: usize,
    budget: &crate::precision::ErrorBudget,
    condition: f64,
) -> OzakiAccuracyPlan {
    let tol = budget.effective_rel_tol();
    // The bound of `ozaki2_gemm_adaptive` adds `u |c|` and a few outward roundings.
    let room = (tol - 2.0 * U).next_down();
    let target = if room > 0.0 && condition.is_finite() && condition >= 0.0 {
        (room / condition.max(1.0)).next_down()
    } else {
        0.0
    };
    // The integer scale is a power of two, which can cost one bit on each operand.
    plan_ozaki2_moduli(0.25 * target, inner_k, &OZAKI_II_INT8_MODULI_20)
}

/// Computes the exact scale-invariant Cauchy-Schwarz shift `alpha` for slice `x` against a lower
/// bound `sqrt_half_p_lo <= sqrt(P / 2)`.
///
/// For every finite nonzero vector `x` and exact power of two `2^m` keeping entries normal,
/// `shift(2^m x) == shift(x) - m` bit for bit, and the rounded integer vector
/// `q_t = round(2^shift x_t)` satisfies `||q||_2 < sqrt(P / 2)`.
///
/// Returns `None` if `x` contains a non-finite entry or if `sqrt_half_p_lo <= 0.5 sqrt(x.len())`.
#[must_use]
pub fn ozaki2_certified_cs_shift(x: &[f64], sqrt_half_p_lo: f64) -> Option<OzakiCsShift> {
    if !(sqrt_half_p_lo.is_finite() && sqrt_half_p_lo > 0.0) {
        return None;
    }
    let k = x.len();
    let sqrt_k_up = if k == 0 {
        0.0
    } else {
        sqrt_f64(k as f64).next_up()
    };
    let round_slack_up = if sqrt_k_up == 0.0 {
        0.0
    } else {
        (0.5 * sqrt_k_up).next_up()
    };
    if sqrt_half_p_lo <= round_slack_up {
        return None;
    }

    let mut max_abs = 0.0_f64;
    for &v in x {
        if !v.is_finite() {
            return None;
        }
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    if max_abs == 0.0 {
        return Some(OzakiCsShift {
            shift: 0,
            base_shift: 0,
            max_exp: 0,
            norm_scaled_up: 0.0,
        });
    }

    let max_exp = floor_log2_pos(max_abs);
    let eta = f64::from_bits(1);
    let mut sumsq_up = 0.0_f64;
    for &v in x {
        if v == 0.0 {
            continue;
        }
        let s = ldexp_f64(v.abs(), -max_exp);
        let sq = if s == 0.0 { eta } else { mul_up_pos(s, s) };
        sumsq_up = add_up_pos(sumsq_up, sq);
    }
    let norm_scaled_up = sqrt_f64(sumsq_up).next_up();
    if !(norm_scaled_up.is_finite() && norm_scaled_up > 0.0) {
        return None;
    }

    let target_lo = (sqrt_half_p_lo - round_slack_up).next_down();
    if !(target_lo > 0.0 && target_lo.is_finite()) {
        return None;
    }
    let mut base_shift = floor_log2_pos(target_lo) - floor_log2_pos(norm_scaled_up);
    let fits = |ab: i32| -> bool {
        let scaled = ldexp_f64(norm_scaled_up, ab);
        if !scaled.is_finite() {
            return false;
        }
        add_up_pos(scaled, round_slack_up) < sqrt_half_p_lo
    };
    while !fits(base_shift) {
        base_shift = base_shift.checked_sub(1)?;
    }
    while base_shift < 1020 && fits(base_shift + 1) {
        base_shift += 1;
    }
    let shift = base_shift.checked_sub(max_exp)?;
    Some(OzakiCsShift {
        shift,
        base_shift,
        max_exp,
        norm_scaled_up,
    })
}

/// Adaptive Ozaki Scheme II matrix product `C = A * B` using either classic infinity-norm scaling
/// or Theorem 1.1/1.2 scale-invariant Cauchy-Schwarz L2 scaling with a deterministic modulus plan.
///
/// When `policy == OzakiScalePolicy::InfinityNorm`, delegates directly to [`ozaki2_gemm`].
/// When `policy == OzakiScalePolicy::CauchySchwarzL2`, quantizes every row of `A` and column of
/// `B` to integers satisfying `||q||_2 < sqrt(P_{N*} / 2)` for `plan`, computes the exact integer
/// product rounded once, rescales by `2^{-(alpha_i + beta_j)}`, and attaches rigorous entrywise
/// outward forward-error bounds when `mode == OzakiMode::Certified`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn ozaki2_gemm_adaptive(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    mode: OzakiMode,
    policy: OzakiScalePolicy,
    plan: OzakiAccuracyPlan,
) -> OzakiGemm {
    assert_eq!(a.len(), m * k, "ozaki2_gemm_adaptive: a.len() != m * k");
    assert_eq!(b.len(), k * n, "ozaki2_gemm_adaptive: b.len() != k * n");
    if policy == OzakiScalePolicy::InfinityNorm {
        return ozaki2_gemm(a, b, m, k, n, mode);
    }
    if m == 0 || n == 0 || k == 0 {
        let abs_bound = (mode == OzakiMode::Certified).then(|| vec![0.0; m * n]);
        return OzakiGemm {
            value: vec![0.0; m * n],
            abs_bound,
            m,
            n,
            moduli: 0,
            sigma: SIGMA,
        };
    }

    in_default(|| {
        let mut value = vec![0.0_f64; m * n];
        let mut abs_bound = (mode == OzakiMode::Certified).then(|| vec![0.0_f64; m * n]);

        let sqrt_k_up = sqrt_f64(k as f64).next_up();
        let round_slack_up = (0.5 * sqrt_k_up).next_up();
        let bhp_lo = plan.sqrt_half_p_lo;

        let row_shifts: Vec<Option<OzakiCsShift>> = (0..m)
            .map(|i| ozaki2_certified_cs_shift(&a[i * k..(i + 1) * k], bhp_lo))
            .collect();
        let mut col_buf = vec![0.0_f64; k];
        let col_shifts: Vec<Option<OzakiCsShift>> = (0..n)
            .map(|j| {
                for (t, slot) in col_buf.iter_mut().enumerate() {
                    *slot = b[t * n + j];
                }
                ozaki2_certified_cs_shift(&col_buf, bhp_lo)
            })
            .collect();

        let mut qa = vec![0.0_f64; m * k];
        for (i, rs) in row_shifts.iter().enumerate() {
            if let Some(s) = rs
                && s.norm_scaled_up > 0.0
            {
                let src = &a[i * k..(i + 1) * k];
                let dst = &mut qa[i * k..(i + 1) * k];
                for (d, &x) in dst.iter_mut().zip(src) {
                    *d = round_to_integer_f64(ldexp_f64(x, s.shift));
                }
            }
        }
        let mut qb = vec![0.0_f64; k * n];
        for (j, cs) in col_shifts.iter().enumerate() {
            if let Some(s) = cs
                && s.norm_scaled_up > 0.0
            {
                for (t, row) in qb.chunks_exact_mut(n).enumerate() {
                    row[j] = round_to_integer_f64(ldexp_f64(b[t * n + j], s.shift));
                }
            }
        }

        let dispatch_ok =
            exact_gemm_dispatch_into(&qa, &qb, m, k, n, ExactGemmSelect::Auto, &mut value).is_ok();
        let eta = f64::from_bits(1);

        for (i, rs) in row_shifts.iter().enumerate() {
            for (j, cs) in col_shifts.iter().enumerate() {
                let idx = i * n + j;
                if dispatch_ok && let (Some(r), Some(c)) = (rs, cs) {
                    if r.norm_scaled_up == 0.0 || c.norm_scaled_up == 0.0 {
                        value[idx] = 0.0;
                        if let Some(ref mut bounds) = abs_bound {
                            bounds[idx] = 0.0;
                        }
                        continue;
                    }
                    let total_shift = r.shift.saturating_add(c.shift);
                    let rescaled = ldexp_f64(value[idx], -total_shift) + 0.0;
                    if rescaled.is_finite() {
                        value[idx] = rescaled;
                        if let Some(ref mut bounds) = abs_bound {
                            let da_scaled = ldexp_f64(round_slack_up, -r.base_shift).next_up();
                            let db_scaled = ldexp_f64(round_slack_up, -c.base_shift).next_up();
                            let q_scaled = add_up_pos(
                                add_up_pos(
                                    mul_up_pos(da_scaled, c.norm_scaled_up),
                                    mul_up_pos(db_scaled, r.norm_scaled_up),
                                ),
                                mul_up_pos(da_scaled, db_scaled),
                            );
                            let q_err = ldexp_f64(q_scaled, r.max_exp + c.max_exp).next_up();
                            let out_err = add_up_pos(mul_up_pos(U, rescaled.abs()), eta);
                            bounds[idx] = add_up_pos(q_err, out_err);
                        }
                        continue;
                    }
                }
                // Non-finite input, infeasible modulus plan, or overflow: fall back to exact dot.
                for (t, slot) in col_buf.iter_mut().enumerate() {
                    *slot = b[t * n + j];
                }
                let exact = repro_dot(&a[i * k..(i + 1) * k], &col_buf);
                value[idx] = exact;
                if let Some(ref mut bounds) = abs_bound {
                    bounds[idx] = error_once(exact);
                }
            }
        }

        OzakiGemm {
            value,
            abs_bound,
            m,
            n,
            moduli: plan.moduli,
            sigma: SIGMA,
        }
    })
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
    if most_x.is_finite() && most_y.is_finite() {
        if most_x == 0.0 || most_y == 0.0 {
            return (0.0, 0.0, 0);
        }
        let (row, column) = (pow2_ceil_scale(most_x), pow2_ceil_scale(most_y));
        let (mut sum, mut bound, mut lost) = (0.0, 0.0, 0.0);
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
    let sum = repro_dot(x, y);
    (sum, error_once(sum), MODULI)
}

/// Eleven pairwise-coprime OCP FP8 E4M3-exact moduli (`prod = 144_403_552_893_600 ~= 2^47.04`).
///
/// Every centered residue modulo `m_r` lies in `[-16, +15]`, which is represented
/// losslessly in OCP FP8 E4M3FN (`1` sign bit, `4` exponent bits, `3` mantissa bits).
pub const OZAKI_II_FP8_E4M3_MODULI: [u32; 11] = [32, 31, 29, 27, 25, 23, 19, 17, 13, 11, 7];

/// Decode an OCP FP8 E4M3FN byte (`1` sign, `4` exponent bias `7`, `3` mantissa,
/// no infinities, `0x7F`/`0xFF` = NaN) to exact `f64`.
#[must_use]
pub fn fp8_e4m3_to_f64(bits: u8) -> f64 {
    let neg = (bits & 0x80) != 0;
    let exp = ((bits >> 3) & 0x0f) as i32;
    let mant = (bits & 0x07) as u64;
    if exp == 15 && mant == 7 {
        return f64::NAN;
    }
    let mag = if exp == 0 {
        ldexp_f64(mant as f64, -9)
    } else {
        ldexp_f64((8 + mant) as f64, exp - 10)
    };
    if neg { -mag } else { mag }
}

/// Encode `x` to OCP FP8 E4M3FN with IEEE round-to-nearest-even.
///
/// `NaN` and `+/-inf` map to E4M3FN NaN (`0x7F` / `0xFF`). Finite values with
/// `|x| >= 448.0` saturate to `+/-448.0` (`0x7E` / `0xFE`).
#[must_use]
pub fn f64_to_fp8_e4m3(x: f64) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    if !x.is_finite() {
        return sign | 0x7f;
    }
    let ax = x.abs();
    if ax == 0.0 {
        return sign;
    }
    if ax >= 448.0 {
        return sign | 0x7e;
    }
    let (_, sig, lsb_exp) = decode_f64(ax);
    let msb = 63 - sig.leading_zeros() as i32;
    let bexp = lsb_exp + msb;
    let norm_sig = sig << (52 - msb); // 53-bit significand with bit 52 set
    let (mut exp_out, mut mant_out): (i32, u8);
    if bexp < -6 {
        let sh = (43 - bexp) as u32;
        if sh > 54 {
            return sign;
        }
        let q = (norm_sig >> sh) as u8;
        let rem = norm_sig & ((1u64 << sh) - 1);
        let half = 1u64 << (sh - 1);
        let r = q + u8::from(rem > half || (rem == half && (q & 1) == 1));
        if r >= 8 {
            exp_out = 1;
            mant_out = 0;
        } else {
            exp_out = 0;
            mant_out = r;
        }
    } else {
        let q = (norm_sig >> 49) as u8; // in 8..=15
        let rem = norm_sig & ((1u64 << 49) - 1);
        let half = 1u64 << 48;
        let r = q + u8::from(rem > half || (rem == half && (q & 1) == 1));
        if r >= 16 {
            exp_out = bexp + 8;
            mant_out = 0;
        } else {
            exp_out = bexp + 7;
            mant_out = r - 8;
        }
        if exp_out > 15 || (exp_out == 15 && mant_out >= 7) {
            exp_out = 15;
            mant_out = 6;
        }
    }
    sign | ((exp_out as u8) << 3) | mant_out
}

/// Decode an IEEE / OCP FP8 E5M2 byte (`1` sign, `5` exponent bias `15`, `2` mantissa)
/// to exact `f64`.
#[must_use]
pub fn fp8_e5m2_to_f64(bits: u8) -> f64 {
    let neg = (bits & 0x80) != 0;
    let exp = ((bits >> 2) & 0x1f) as i32;
    let mant = (bits & 0x03) as u64;
    if exp == 31 {
        return if mant == 0 {
            if neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        } else {
            f64::NAN
        };
    }
    let mag = if exp == 0 {
        ldexp_f64(mant as f64, -16)
    } else {
        ldexp_f64((4 + mant) as f64, exp - 17)
    };
    if neg { -mag } else { mag }
}

/// Encode `x` to IEEE / OCP FP8 E5M2 with round-to-nearest-even.
#[must_use]
pub fn f64_to_fp8_e5m2(x: f64) -> u8 {
    if x.is_nan() {
        return 0x7e;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    if !x.is_finite() {
        return sign | 0x7c;
    }
    let ax = x.abs();
    if ax == 0.0 {
        return sign;
    }
    // 57344 + 4096 = 61440 is the tie midpoint to overflow toward infinity.
    if ax >= 61_440.0 {
        return sign | 0x7c;
    }
    let (_, sig, lsb_exp) = decode_f64(ax);
    let msb = 63 - sig.leading_zeros() as i32;
    let bexp = lsb_exp + msb;
    let norm_sig = sig << (52 - msb);
    let (mut exp_out, mut mant_out): (i32, u8);
    if bexp < -14 {
        let sh = (36 - bexp) as u32;
        if sh > 54 {
            return sign;
        }
        let q = (norm_sig >> sh) as u8;
        let rem = norm_sig & ((1u64 << sh) - 1);
        let half = 1u64 << (sh - 1);
        let r = q + u8::from(rem > half || (rem == half && (q & 1) == 1));
        if r >= 4 {
            exp_out = 1;
            mant_out = 0;
        } else {
            exp_out = 0;
            mant_out = r;
        }
    } else {
        let q = (norm_sig >> 50) as u8; // in 4..=7
        let rem = norm_sig & ((1u64 << 50) - 1);
        let half = 1u64 << 49;
        let r = q + u8::from(rem > half || (rem == half && (q & 1) == 1));
        if r >= 8 {
            exp_out = bexp + 16;
            mant_out = 0;
        } else {
            exp_out = bexp + 15;
            mant_out = r - 4;
        }
        if exp_out >= 31 {
            exp_out = 31;
            mant_out = 0;
        }
    }
    sign | ((exp_out as u8) << 2) | mant_out
}

/// Minimum exact FP8 slice count `S` guaranteeing relative quantization error
/// `<= target_rel_tol` across inner dimension `k`.
///
/// Round-to-nearest-even into FP8 shrinks `|rem| <= 1` by at least `5` bits per
/// slice for E4M3 (`1..=14`, residual `<= 2^-70`) and `4` bits per slice for
/// E5M2 (`1..=18`, residual `<= 2^-72`). At `S = 14` (E4M3) or `S = 18` (E5M2),
/// every binary64 significand within 17+ bits of the row/column maximum has
/// zero truncation residual.
#[must_use]
pub fn plan_ozaki_fp8_slices(target_rel_tol: f64, k: usize, e5m2: bool) -> usize {
    let bits_per_slice: u32 = if e5m2 { 4 } else { 5 };
    let max_slices: usize = if e5m2 { 18 } else { 14 };
    if !(target_rel_tol.is_finite() && target_rel_tol > 0.0) {
        return max_slices;
    }
    let k_scale = (k.max(1) as f64) * 2.0;
    for s in 1..=max_slices {
        // Each slice reduces the residual by at least 2^(-bits_per_slice).
        let bound = ldexp_f64(k_scale, -((bits_per_slice * s as u32) as i32));
        if bound <= target_rel_tol {
            return s;
        }
    }
    max_slices
}

/// Internal exact FP8-sliced Ozaki GEMM kernel for E4M3 (`e5m2 = false`) or
/// E5M2 (`e5m2 = true`).
#[allow(clippy::too_many_arguments)]
fn ozaki_fp8_gemm_impl(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    slices: usize,
    mode: OzakiMode,
    e5m2: bool,
) -> OzakiGemm {
    assert_eq!(a.len(), m * k, "ozaki_fp8_gemm: a.len() != m * k");
    assert_eq!(b.len(), k * n, "ozaki_fp8_gemm: b.len() != k * n");
    let bits_per_slice: u32 = if e5m2 { 4 } else { 5 };
    let max_slices: usize = if e5m2 { 18 } else { 14 };
    let s_count = slices.clamp(1, max_slices);
    let encode: fn(f64) -> u8 = if e5m2 {
        f64_to_fp8_e5m2
    } else {
        f64_to_fp8_e4m3
    };
    let decode: fn(u8) -> f64 = if e5m2 {
        fp8_e5m2_to_f64
    } else {
        fp8_e4m3_to_f64
    };

    let mut value = vec![0.0_f64; m * n];
    let mut abs_bound = matches!(mode, OzakiMode::Certified).then(|| vec![0.0_f64; m * n]);
    if m == 0 || n == 0 || k == 0 {
        return OzakiGemm {
            value,
            abs_bound,
            m,
            n,
            moduli: s_count,
            sigma: (bits_per_slice * s_count as u32).min(53),
        };
    }

    in_default(|| {
        // Compute exact power-of-two row/col equilibration exponents.
        let mut row_exp = vec![0i32; m];
        let mut row_zero = vec![true; m];
        let mut row_special = vec![false; m];
        for i in 0..m {
            let mut max_abs = 0.0_f64;
            for &v in &a[i * k..(i + 1) * k] {
                if !v.is_finite() {
                    row_special[i] = true;
                    row_zero[i] = false;
                    break;
                }
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            if !row_special[i] && max_abs > 0.0 {
                row_zero[i] = false;
                row_exp[i] = floor_log2_pos(max_abs) + 1;
            }
        }

        let mut col_exp = vec![0i32; n];
        let mut col_zero = vec![true; n];
        let mut col_special = vec![false; n];
        for j in 0..n {
            let mut max_abs = 0.0_f64;
            for p in 0..k {
                let v = b[p * n + j];
                if !v.is_finite() {
                    col_special[j] = true;
                    col_zero[j] = false;
                    break;
                }
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            if !col_special[j] && max_abs > 0.0 {
                col_zero[j] = false;
                col_exp[j] = floor_log2_pos(max_abs) + 1;
            }
        }

        // Exact Sterbenz-safe FP8 slicing for A (`s_count x m x k`) and B (`s_count x k x n`),
        // tracking exact per-slice L2 upper bounds and exact truncation residuals.
        let mut a_slices = vec![0.0_f64; s_count * m * k];
        let mut a_slice_l2 = vec![0.0_f64; s_count * m];
        let mut a_trunc_l2 = vec![0.0_f64; m];
        let mut a_rem_l2 = vec![0.0_f64; m];
        for i in 0..m {
            if row_zero[i] || row_special[i] {
                continue;
            }
            let e = row_exp[i];
            let mut rem_sumsq = 0.0_f64;
            let mut trunc_sumsq = 0.0_f64;
            for p in 0..k {
                let mut rem = ldexp_f64(a[i * k + p], -e); // |rem| < 1.0
                let mut acc_trunc = 0.0_f64;
                for s in 0..s_count {
                    let sh = (bits_per_slice * s as u32) as i32;
                    let q_fp8 = encode(ldexp_f64(rem, sh));
                    let q_val = ldexp_f64(decode(q_fp8), -sh);
                    a_slices[(s * m + i) * k + p] = q_val;
                    a_slice_l2[s * m + i] =
                        add_up_pos(a_slice_l2[s * m + i], mul_up_pos(q_val.abs(), q_val.abs()));
                    rem -= q_val;
                    acc_trunc += q_val;
                }
                rem_sumsq = add_up_pos(rem_sumsq, mul_up_pos(rem.abs(), rem.abs()));
                trunc_sumsq = add_up_pos(trunc_sumsq, mul_up_pos(acc_trunc.abs(), acc_trunc.abs()));
            }
            a_rem_l2[i] = if rem_sumsq == 0.0 {
                0.0
            } else {
                sqrt_f64(rem_sumsq).next_up()
            };
            a_trunc_l2[i] = if trunc_sumsq == 0.0 {
                0.0
            } else {
                sqrt_f64(trunc_sumsq).next_up()
            };
            for s in 0..s_count {
                let sq = a_slice_l2[s * m + i];
                a_slice_l2[s * m + i] = if sq == 0.0 {
                    0.0
                } else {
                    sqrt_f64(sq).next_up()
                };
            }
        }

        let mut b_slices = vec![0.0_f64; s_count * n * k]; // column-major [s][j][p]
        let mut b_slice_l2 = vec![0.0_f64; s_count * n];
        let mut b_full_l2 = vec![0.0_f64; n];
        let mut b_rem_l2 = vec![0.0_f64; n];
        for j in 0..n {
            if col_zero[j] || col_special[j] {
                continue;
            }
            let e = col_exp[j];
            let mut rem_sumsq = 0.0_f64;
            let mut full_sumsq = 0.0_f64;
            for p in 0..k {
                let orig = ldexp_f64(b[p * n + j], -e);
                full_sumsq = add_up_pos(full_sumsq, mul_up_pos(orig.abs(), orig.abs()));
                let mut rem = orig;
                for s in 0..s_count {
                    let sh = (bits_per_slice * s as u32) as i32;
                    let q_fp8 = encode(ldexp_f64(rem, sh));
                    let q_val = ldexp_f64(decode(q_fp8), -sh);
                    b_slices[(s * n + j) * k + p] = q_val;
                    b_slice_l2[s * n + j] =
                        add_up_pos(b_slice_l2[s * n + j], mul_up_pos(q_val.abs(), q_val.abs()));
                    rem -= q_val;
                }
                rem_sumsq = add_up_pos(rem_sumsq, mul_up_pos(rem.abs(), rem.abs()));
            }
            b_rem_l2[j] = if rem_sumsq == 0.0 {
                0.0
            } else {
                sqrt_f64(rem_sumsq).next_up()
            };
            b_full_l2[j] = if full_sumsq == 0.0 {
                0.0
            } else {
                sqrt_f64(full_sumsq).next_up()
            };
            for s in 0..s_count {
                let sq = b_slice_l2[s * n + j];
                b_slice_l2[s * n + j] = if sq == 0.0 {
                    0.0
                } else {
                    sqrt_f64(sq).next_up()
                };
            }
        }

        // Triangular pair cutoff: include all slice pairs at full binary64 precision,
        // or `p + q <= s_count - 1` for truncated lower-precision targets.
        let s_cut = if s_count == max_slices {
            2 * (s_count - 1)
        } else {
            s_count - 1
        };

        let mut col_buf = Vec::new();
        for i in 0..m {
            for j in 0..n {
                let idx = i * n + j;
                if row_special[i] || col_special[j] {
                    col_buf.clear();
                    col_buf.extend((0..k).map(|p| b[p * n + j]));
                    let exact = repro_dot(&a[i * k..(i + 1) * k], &col_buf);
                    value[idx] = exact;
                    if let Some(bounds) = abs_bound.as_mut() {
                        bounds[idx] = error_once(exact);
                    }
                    continue;
                }
                if row_zero[i] || col_zero[j] {
                    value[idx] = 0.0;
                    if let Some(bounds) = abs_bound.as_mut() {
                        bounds[idx] = 0.0;
                    }
                    continue;
                }

                // Exact single-rounding accumulation over all included FP8 slice pairs.
                let mut acc = ReproAcc::new();
                for sa in 0..s_count {
                    let a_row = &a_slices[(sa * m + i) * k..(sa * m + i + 1) * k];
                    let sb_end = (s_cut + 1).saturating_sub(sa).min(s_count);
                    for sb in 0..sb_end {
                        let b_col = &b_slices[(sb * n + j) * k..(sb * n + j + 1) * k];
                        for p in 0..k {
                            acc.add_prod(a_row[p], b_col[p]);
                        }
                    }
                }
                let scaled_sum = acc.finalize();
                let exp_sum = row_exp[i] + col_exp[j];
                let res = ldexp_f64(scaled_sum, exp_sum);
                if !res.is_finite() {
                    col_buf.clear();
                    col_buf.extend((0..k).map(|p| b[p * n + j]));
                    let exact = repro_dot(&a[i * k..(i + 1) * k], &col_buf);
                    value[idx] = exact;
                    if let Some(bounds) = abs_bound.as_mut() {
                        bounds[idx] = error_once(exact);
                    }
                    continue;
                }
                value[idx] = res;

                if let Some(bounds) = abs_bound.as_mut() {
                    // Certified outward bound in scaled units:
                    //   dropped slice pairs (sa + sb > s_cut)
                    // + ||R_A[i]||_2 * ||B_scaled[j]||_2
                    // + ||A_trunc[i]||_2 * ||R_B[j]||_2
                    let mut err_scaled = 0.0_f64;
                    for sa in 0..s_count {
                        let na = a_slice_l2[sa * m + i];
                        if na == 0.0 {
                            continue;
                        }
                        let sb_start = (s_cut + 1).saturating_sub(sa);
                        for sb in sb_start..s_count {
                            let nb = b_slice_l2[sb * n + j];
                            if nb != 0.0 {
                                err_scaled = add_up_pos(err_scaled, mul_up_pos(na, nb));
                            }
                        }
                    }
                    err_scaled = add_up_pos(err_scaled, mul_up_pos(a_rem_l2[i], b_full_l2[j]));
                    err_scaled = add_up_pos(err_scaled, mul_up_pos(a_trunc_l2[i], b_rem_l2[j]));
                    let err_unscaled = if err_scaled == 0.0 {
                        0.0
                    } else {
                        let s = ldexp_f64(err_scaled, exp_sum);
                        if s == 0.0 {
                            f64::from_bits(1)
                        } else {
                            s.next_up()
                        }
                    };
                    let round_err = add_up_pos(mul_up_pos(2.0 * U, res.abs()), f64::from_bits(1));
                    bounds[idx] = add_up_pos(err_unscaled, round_err);
                }
            }
        }
    });

    OzakiGemm {
        value,
        abs_bound,
        m,
        n,
        moduli: s_count,
        sigma: (bits_per_slice * s_count as u32).min(53),
    }
}

/// Adaptive OCP FP8 E4M3-sliced Ozaki GEMM `C = A * B` (`slices in 1..=14`).
///
/// Every quantized slice entry is an exact OCP FP8 E4M3FN value. At
/// `slices = 14`, the product achieves full binary64 accuracy (`<= 1 ULP`
/// relative to condition number). When `mode == OzakiMode::Certified`,
/// attaches rigorous outward-rounded entrywise absolute forward-error bounds.
#[must_use]
pub fn ozaki_fp8_e4m3_gemm(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    slices: usize,
    mode: OzakiMode,
) -> OzakiGemm {
    ozaki_fp8_gemm_impl(a, b, m, k, n, slices, mode, false)
}

/// Adaptive IEEE / OCP FP8 E5M2-sliced Ozaki GEMM `C = A * B` (`slices in 1..=18`).
///
/// Every quantized slice entry is an exact FP8 E5M2 value. At `slices = 18`,
/// the product achieves full binary64 accuracy. When `mode == OzakiMode::Certified`,
/// attaches rigorous outward-rounded entrywise absolute forward-error bounds.
#[must_use]
pub fn ozaki_fp8_e5m2_gemm(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    slices: usize,
    mode: OzakiMode,
) -> OzakiGemm {
    ozaki_fp8_gemm_impl(a, b, m, k, n, slices, mode, true)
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
        let (x, y) = ([1.5e308; 4], [1e-290; 4]);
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

    #[cfg(feature = "std")]
    #[test]
    fn ozaki2_gemm_narrow_fits_default_thread_stack() {
        fn check() {
            for &(m, k, n) in &[(2, 2, 2), (8, 4, 1), (8, 4, 2), (8, 64, 3), (16, 64, 4)] {
                let a: Vec<f64> = (0..m * k).map(|i| ((i + 1) as f64).sin()).collect();
                let b: Vec<f64> = (0..k * n).map(|i| ((i + 2) as f64).cos()).collect();
                let res = ozaki2_gemm(&a, &b, m, k, n, OzakiMode::Certified);
                assert_eq!(res.value.len(), m * n);
                assert!(res.value.iter().all(|v| v.is_finite()));
                assert!(
                    res.abs_bound
                        .as_ref()
                        .unwrap()
                        .iter()
                        .all(|e| e.is_finite() && *e >= 0.0)
                );
            }
        }

        // The single-thread Emscripten module cannot spawn. Exercise the same
        // shapes there and measure the 2 MiB stack on the pthread build too.
        if cfg!(all(target_arch = "wasm32", not(target_feature = "atomics"))) {
            check();
        } else {
            std::thread::Builder::new()
                .stack_size(2 * 1024 * 1024)
                .spawn(check)
                .expect("spawn 2 MiB stack thread")
                .join()
                .expect("narrow ozaki2_gemm overflowed 2 MiB stack");
        }
    }

    #[test]
    fn int8_moduli_20_are_pairwise_coprime_and_sqrt_bound_is_sound() {
        fn gcd(mut a: u32, mut b: u32) -> u32 {
            while b != 0 {
                let r = a % b;
                a = b;
                b = r;
            }
            a
        }
        for (i, &mi) in OZAKI_II_INT8_MODULI_20.iter().enumerate() {
            assert!(mi >= 2);
            for &mj in &OZAKI_II_INT8_MODULI_20[(i + 1)..] {
                assert_eq!(gcd(mi, mj), 1, "moduli {mi} and {mj} not coprime");
            }
        }
        // Check sqrt_half_p_lo^2 <= P_N / 2 against exact u128 products for N = 1..=16.
        let mut prod: u128 = 1;
        for (idx, &m) in OZAKI_II_INT8_MODULI_20[..16].iter().enumerate() {
            prod *= u128::from(m);
            let lo = ozaki2_sqrt_half_product_lo(&OZAKI_II_INT8_MODULI_20[..=idx]).unwrap();
            let half_p = (prod / 2) as f64;
            assert!(lo > 0.0 && lo * lo <= half_p, "N = {}", idx + 1);
            // Tight within a few ULPs.
            assert!(lo >= half_p.sqrt() * (1.0 - 1e-13), "N = {}", idx + 1);
        }
        assert_eq!(ozaki2_sqrt_half_product_lo(&[]), None);
        assert_eq!(ozaki2_sqrt_half_product_lo(&[1, 255]), None);
    }

    #[test]
    fn grade_b_moduli_planner_selects_exact_minimum_count() {
        for &k in &[16usize, 256, 1024, 16_384] {
            let p_fp32 = plan_ozaki2_moduli(1e-6, k, &OZAKI_II_INT8_MODULI_20);
            let p_mid = plan_ozaki2_moduli(1e-12, k, &OZAKI_II_INT8_MODULI_20);
            let p_fp64 = plan_ozaki2_moduli(U, k, &OZAKI_II_INT8_MODULI_20);
            assert!(p_fp32.feasible && p_fp32.rel_bound_factor <= 1e-6);
            assert!(p_mid.feasible && p_mid.rel_bound_factor <= 1e-12);
            assert!(p_fp64.feasible && p_fp64.rel_bound_factor <= U);
            assert!(p_fp32.moduli < p_mid.moduli && p_mid.moduli < p_fp64.moduli);
            // Prefix N* - 1 must not satisfy target_rel_tol.
            let prev = plan_ozaki2_moduli(U, k, &OZAKI_II_INT8_MODULI_20[..p_fp64.moduli - 1]);
            assert!(
                !prev.feasible,
                "N* = {} was not minimal for k = {k}",
                p_fp64.moduli
            );
        }
        assert!(!plan_ozaki2_moduli(0.0, 64, &OZAKI_II_INT8_MODULI_20).feasible);
        assert!(!plan_ozaki2_moduli(f64::NAN, 64, &OZAKI_II_INT8_MODULI_20).feasible);
    }

    #[test]
    fn cauchy_schwarz_shift_is_scale_invariant_and_never_wraps() {
        let mut bits = Bits(77);
        let plan = plan_ozaki2_moduli(1e-12, 128, &OZAKI_II_INT8_MODULI_20);
        assert!(plan.feasible);
        let bhp = plan.sqrt_half_p_lo;

        for kind in 0..4 {
            let x: Vec<f64> = (0..128)
                .map(|t| match kind {
                    0 => 1.0,
                    1 if t == 17 => 1.0,
                    1 => 1e-8 * bits.number(4),
                    2 => bits.number(12) * ldexp_f64(1.0, -(t % 20)),
                    _ => {
                        if t % 2 == 0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                })
                .collect();
            let base = ozaki2_certified_cs_shift(&x, bhp).expect("valid shift");
            // Exact zero-wrap check on the quantized integer vector: ||q||_2 < sqrt(P/2).
            let q_norm_sq: f64 = x
                .iter()
                .map(|&v| {
                    let q = round_to_integer_f64(ldexp_f64(v, base.shift));
                    q * q
                })
                .sum();
            assert!(
                sqrt_f64(q_norm_sq) < bhp,
                "quantized norm wrapped for kind {kind}"
            );

            // Theorem 1.1: exact power-of-two scale invariance across extreme normal exponents.
            for &m in &[-300i32, -53, -1, 1, 53, 300] {
                let scaled: Vec<f64> = x.iter().map(|&v| ldexp_f64(v, m)).collect();
                let got = ozaki2_certified_cs_shift(&scaled, bhp).expect("scaled shift");
                assert_eq!(got.base_shift, base.base_shift, "kind {kind}, m = {m}");
                assert_eq!(got.shift, base.shift - m, "kind {kind}, m = {m}");
            }
        }
        assert_eq!(ozaki2_certified_cs_shift(&[1.0, f64::NAN], bhp), None);
        assert_eq!(ozaki2_certified_cs_shift(&[1.0; 16], 1.5), None);
    }

    #[test]
    fn adaptive_ozaki2_gemm_certifies_forward_error_and_preserves_scaling() {
        let mut bits = Bits(99);
        let (m, k, n) = (9, 96, 7);
        let mut a = entries(&mut bits, m, k, 14);
        let b = entries(&mut bits, k, n, 14);
        // Inject a localized heavy spike in row 0 so Cauchy-Schwarz L2 beats InfinityNorm.
        for v in &mut a[1..k] {
            *v *= 1e-6;
        }
        a[0] = 100.0;

        for &tol in &[1e-6, 1e-12, U] {
            let plan = plan_ozaki2_moduli(tol, k, &OZAKI_II_INT8_MODULI_20);
            assert!(plan.feasible);
            let res = ozaki2_gemm_adaptive(
                &a,
                &b,
                m,
                k,
                n,
                OzakiMode::Certified,
                OzakiScalePolicy::CauchySchwarzL2,
                plan,
            );
            let bounds = res.abs_bound.as_ref().unwrap();
            for i in 0..m {
                for j in 0..n {
                    let col = column(&b, n, j);
                    let exact = exact_dot_f64(&a[i * k..(i + 1) * k], &col);
                    let err = (res.value[i * n + j] - exact).abs();
                    assert!(
                        err <= bounds[i * n + j],
                        "tol={tol:e} ({i},{j}): err {err:e} > bound {:e}",
                        bounds[i * n + j]
                    );
                }
            }

            // Exact power-of-two scaling invariance of adaptive output.
            let a_scaled: Vec<f64> = a.iter().map(|&v| ldexp_f64(v, 37)).collect();
            let b_scaled: Vec<f64> = b.iter().map(|&v| ldexp_f64(v, -61)).collect();
            let res_s = ozaki2_gemm_adaptive(
                &a_scaled,
                &b_scaled,
                m,
                k,
                n,
                OzakiMode::Accurate,
                OzakiScalePolicy::CauchySchwarzL2,
                plan,
            );
            for (v, vs) in res.value.iter().zip(&res_s.value) {
                assert_eq!(
                    vs.to_bits(),
                    ldexp_f64(*v, 37 - 61).to_bits(),
                    "adaptive output broke exact power-of-two scaling at tol={tol:e}"
                );
            }
        }
    }

    #[test]
    fn fp8_e4m3_and_e5m2_roundtrip_and_ozaki_fp8_gemm_certifies_bounds() {
        // Exhaustive 256-pattern roundtrip for both OCP FP8 formats.
        for b in 0u8..=255 {
            let v4 = fp8_e4m3_to_f64(b);
            if !v4.is_nan() {
                assert_eq!(f64_to_fp8_e4m3(v4), b, "E4M3 roundtrip failed at 0x{b:02x}");
            }
            let v5 = fp8_e5m2_to_f64(b);
            if !v5.is_nan() {
                assert_eq!(f64_to_fp8_e5m2(v5), b, "E5M2 roundtrip failed at 0x{b:02x}");
            }
        }
        // All centered residues for OZAKI_II_FP8_E4M3_MODULI (in [-16, 15]) are lossless in E4M3.
        for r in -16i32..=15 {
            let rf = f64::from(r);
            assert_eq!(fp8_e4m3_to_f64(f64_to_fp8_e4m3(rf)), rf);
        }
        // Pairwise coprimality of OZAKI_II_FP8_E4M3_MODULI.
        let gcd = |mut a: u32, mut b: u32| -> u32 {
            while b != 0 {
                let t = a % b;
                a = b;
                b = t;
            }
            a
        };
        for (i, &mi) in OZAKI_II_FP8_E4M3_MODULI.iter().enumerate() {
            for &mj in &OZAKI_II_FP8_E4M3_MODULI[(i + 1)..] {
                assert_eq!(gcd(mi, mj), 1);
            }
        }

        let mut bits = Bits(123);
        let (m, k, n) = (5, 24, 4);
        let a = entries(&mut bits, m, k, 12);
        let b = entries(&mut bits, k, n, 12);

        // Adaptive slice planner scales monotonically with target tolerance.
        let s_lo = plan_ozaki_fp8_slices(1e-3, k, false);
        let s_hi = plan_ozaki_fp8_slices(1e-14, k, false);
        assert!(s_lo < s_hi && s_hi <= 14);

        for &slices in &[3usize, 7, 14] {
            let res = ozaki_fp8_e4m3_gemm(&a, &b, m, k, n, slices, OzakiMode::Certified);
            let bounds = res.abs_bound.as_ref().unwrap();
            for i in 0..m {
                for j in 0..n {
                    let col = column(&b, n, j);
                    let exact = exact_dot_f64(&a[i * k..(i + 1) * k], &col);
                    let err = (res.value[i * n + j] - exact).abs();
                    assert!(
                        err <= bounds[i * n + j],
                        "E4M3 slices={slices} ({i},{j}): err {err:e} > bound {:e}",
                        bounds[i * n + j]
                    );
                    if slices == 14 {
                        assert!(err <= 4.0 * U * exact.abs() + 1e-300);
                    }
                }
            }
        }

        for &slices in &[4usize, 10, 18] {
            let res = ozaki_fp8_e5m2_gemm(&a, &b, m, k, n, slices, OzakiMode::Certified);
            let bounds = res.abs_bound.as_ref().unwrap();
            for i in 0..m {
                for j in 0..n {
                    let col = column(&b, n, j);
                    let exact = exact_dot_f64(&a[i * k..(i + 1) * k], &col);
                    let err = (res.value[i * n + j] - exact).abs();
                    assert!(
                        err <= bounds[i * n + j],
                        "E5M2 slices={slices} ({i},{j}): err {err:e} > bound {:e}",
                        bounds[i * n + j]
                    );
                    if slices == 18 {
                        assert!(err <= 4.0 * U * exact.abs() + 1e-300);
                    }
                }
            }
        }
    }

    #[test]
    fn ozaki_moduli_for_error_is_monotone_and_matches_plan_ozaki2_moduli() {
        use crate::precision::{ErrorBudget, PrecisionTier};

        let loose = ErrorBudget {
            max_rel_err: 1e-6,
            ..ErrorBudget::ieee64()
        };
        let medium = ErrorBudget {
            max_rel_err: 1e-12,
            ..ErrorBudget::ieee64()
        };
        let tight = ErrorBudget {
            max_rel_err: 1e-15,
            max_ulp: 0.5,
            ..ErrorBudget::compensated()
        };
        let unconstrained = ErrorBudget {
            max_rel_err: f64::NAN,
            max_abs_err: f64::NAN,
            max_ulp: f64::NAN,
            min_tier: PrecisionTier::F64,
            max_tier: PrecisionTier::OzakiII,
            max_rungs: 1,
            flags: crate::precision::FLAG_ALLOW_EMULATION,
        };

        for &k in &[16usize, 128, 2048] {
            let p_loose = ozaki_moduli_for_error(k, &loose);
            let p_med = ozaki_moduli_for_error(k, &medium);
            let p_tight = ozaki_moduli_for_error(k, &tight);
            let p_unc = ozaki_moduli_for_error(k, &unconstrained);

            assert_eq!(
                p_loose,
                plan_ozaki2_moduli(loose.effective_rel_tol(), k, &OZAKI_II_INT8_MODULI_20)
            );
            assert_eq!(
                p_med,
                plan_ozaki2_moduli(medium.effective_rel_tol(), k, &OZAKI_II_INT8_MODULI_20)
            );
            assert_eq!(
                p_tight,
                plan_ozaki2_moduli(tight.effective_rel_tol(), k, &OZAKI_II_INT8_MODULI_20)
            );
            assert_eq!(
                p_unc,
                plan_ozaki2_moduli(
                    PrecisionTier::F64.nominal_unit_roundoff(),
                    k,
                    &OZAKI_II_INT8_MODULI_20
                )
            );
            assert!(p_loose.moduli <= p_med.moduli);
            assert!(p_med.moduli <= p_tight.moduli);
        }

        // Monotonicity in inner dimension k for fixed budget.
        let k_small = ozaki_moduli_for_error(8, &medium);
        let k_large = ozaki_moduli_for_error(65_536, &medium);
        assert!(k_small.moduli <= k_large.moduli);
    }
}

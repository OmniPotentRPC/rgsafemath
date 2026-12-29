// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The plain triangular solve with many right-hand sides.
//!
//! Every case of side, triangle, operation and diagonal is the solve `Y T = W` for a
//! triangular `T` of order `t` and a `W` of `r` rows, each of which is a system of its own.
//! On the right side `W` is `B` and `T` is `op(A)`. On the left side the transposed
//! equation `X^T op(A)^T = alpha B^T` has that form, with the transpose of `B` as `W` and
//! the transpose of `op(A)` as `T`. Neither moves a number: a transpose is the same memory
//! with its two steps exchanged.
//!
//! With an upper triangular `T` column `j` of `Y` is
//! `(W[:, j] - sum over p < j of Y[:, p] T[p, j]) / T[j, j]`, so the columns are solved
//! from the first on. With a lower triangular `T` the sum runs over `p > j`, and the
//! columns are solved from the last on.
//!
//! The columns are halved until a block has few of them. The half that is solved first
//! then leaves the other half through a matrix product, which is where a large solve
//! spends its time. A block of few columns goes to the AVX-512 kernels, or is solved one
//! number at a time without them.
//!
//! A sum of an entry is a tree of rounded additions over its products and its number of
//! `W`, whatever the path. A tree with `t` leaves puts at most `t - 1` additions between a
//! leaf and its root, and a product that is not fused rounds once more, so no number passes
//! through more than `t` roundings before the diagonal entry divides the sum. That is the
//! bound that [`trsm`] documents.

use super::{GemmTuning, Op, Uplo, View, extent, gemm_raw_with, scale};

/// The side of the unknown on which the triangular matrix stands.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Side {
    /// `op(A) * X = alpha * B`.
    Left,
    /// `X * op(A) = alpha * B`.
    Right,
}

/// Whether a triangular matrix has its stored diagonal or a diagonal of ones.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Diag {
    /// The diagonal is the stored one.
    NonUnit,
    /// Every diagonal entry is 1, and the stored diagonal is not read.
    Unit,
}

/// Block sizes of [`trsm`].
///
/// For tests and tuning sweeps. The fields and their meaning change between releases.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TrsmTuning {
    /// Columns of the triangular matrix that one block solves without a matrix product.
    pub leaf: usize,
    /// Systems below which each is solved by itself. A right-hand side is a system on the
    /// left side, and a row of `B` is one on the right side.
    pub few: usize,
    /// Columns that such a system solves between two products with the solved ones.
    pub row_block: usize,
    /// The tuning of the matrix products between the blocks.
    pub gemm: GemmTuning,
}

impl TrsmTuning {
    /// Block sizes for a core with 1 MiB of second-level cache.
    pub const DEFAULT: Self = Self {
        leaf: 128,
        few: 4,
        row_block: 16,
        gemm: GemmTuning::DEFAULT,
    };

    /// The largest `leaf` that [`Self::normalized`] keeps.
    pub const LEAF_LIMIT: usize = 256;

    /// The largest `row_block` that [`Self::normalized`] keeps.
    pub const ROW_LIMIT: usize = 32;

    /// The same tuning with block sizes that the kernels accept: `leaf` and `row_block`
    /// each at least 1 and at most its limit.
    #[must_use]
    pub fn normalized(self) -> Self {
        Self {
            leaf: self.leaf.clamp(1, Self::LEAF_LIMIT),
            few: self.few,
            row_block: self.row_block.clamp(1, Self::ROW_LIMIT),
            gemm: self.gemm,
        }
    }

    /// The tuning of this process.
    ///
    /// The matrix products take [`GemmTuning::current`]. The variable `RGSAFEMATH_TRSM`
    /// replaces the other fields, as in `leaf=96,few=2,row_block=8`. It is read once.
    #[cfg(feature = "std")]
    pub fn current() -> Self {
        static TUNING: std::sync::OnceLock<TrsmTuning> = std::sync::OnceLock::new();
        *TUNING.get_or_init(|| {
            let mut tuning = Self {
                gemm: GemmTuning::current(),
                ..Self::DEFAULT
            };
            if let Ok(text) = std::env::var("RGSAFEMATH_TRSM") {
                for field in text.split(',') {
                    let Some((name, value)) = field.split_once('=') else {
                        continue;
                    };
                    let Ok(value) = value.trim().parse::<usize>() else {
                        continue;
                    };
                    match name.trim() {
                        "leaf" => tuning.leaf = value,
                        "few" => tuning.few = value,
                        "row_block" => tuning.row_block = value,
                        _ => {}
                    }
                }
            }
            tuning.normalized()
        })
    }

    /// The tuning of this process.
    #[cfg(not(feature = "std"))]
    pub fn current() -> Self {
        Self::DEFAULT
    }
}

/// How a block treats the diagonal of `T`.
#[derive(Clone, Copy)]
enum Diagonal<'a> {
    /// Every entry is 1, and none is read.
    Unit,
    /// A sum is multiplied by the reciprocal of its entry, by the place of the entry in
    /// the block.
    Reciprocal(&'a [f64]),
    /// A sum is divided by its entry.
    Divide,
}

/// Writes the reciprocals of the first `out.len()` diagonal entries of `t` to `out`, and
/// returns whether every entry and every reciprocal is a normal number.
///
/// A block multiplies by the reciprocals when that holds, and divides otherwise. A normal
/// reciprocal carries one rounding. A subnormal one may keep no digit of the entry, and
/// the reciprocal of a subnormal entry may overflow where the quotient does not.
///
/// # Safety
///
/// The first `out.len()` diagonal entries of `t` are readable.
pub(super) unsafe fn reciprocals(t: View, out: &mut [f64]) -> bool {
    for (j, slot) in out.iter_mut().enumerate() {
        // SAFETY: the caller makes this diagonal entry readable.
        let entry = unsafe { *t.at(j, j) };
        let reciprocal = 1.0 / entry;
        if !(entry.is_normal() && reciprocal.is_normal()) {
            return false;
        }
        *slot = reciprocal;
    }
    true
}

/// `init` less the sum of the products of `x` and `y`, with the products in four partial
/// sums and the last ones in a fifth.
fn less_products(init: f64, x: &[f64], y: &[f64]) -> f64 {
    let mut partial = [0.0_f64; 4];
    let mut xs = x.chunks_exact(4);
    let mut ys = y.chunks_exact(4);
    for (xq, yq) in xs.by_ref().zip(ys.by_ref()) {
        for ((sum, &xv), &yv) in partial.iter_mut().zip(xq).zip(yq) {
            *sum += xv * yv;
        }
    }
    let mut last = 0.0;
    for (&xv, &yv) in xs.remainder().iter().zip(ys.remainder()) {
        last += xv * yv;
    }
    init - ((partial[0] + partial[1]) + (partial[2] + partial[3]) + last)
}

/// Solves `Y T = W` for a block where it lies, one number at a time.
///
/// `T` has the order `len` and is upper triangular when `upper`. `W` has `rows` rows, and
/// its entry `(i, j)` is at `w + i * rs + j * cs`. The products of an entry are subtracted
/// in the order of the solve, except where the columns of `T` are contiguous and the rows
/// of `W` are too: there they are added in five partial sums.
///
/// # Safety
///
/// The triangle of `t` is readable, without its diagonal for [`Diagonal::Unit`] and for
/// [`Diagonal::Reciprocal`], which holds `len` numbers. The `rows` by `len` matrix at `w`
/// is writable and overlaps no number of that triangle. `rs` or `cs` is 1, and so is a
/// step of `t`.
unsafe fn scalar(
    upper: bool,
    diagonal: Diagonal<'_>,
    rows: usize,
    len: usize,
    t: View,
    w: *mut f64,
    rs: isize,
    cs: isize,
) {
    // The solved number of column `j` from its sum.
    let finish = |sum: f64, j: usize| match diagonal {
        Diagonal::Unit => sum,
        Diagonal::Reciprocal(reciprocal) => sum * reciprocal[j],
        // SAFETY: the caller makes the diagonal readable for this treatment.
        Diagonal::Divide => sum / unsafe { *t.at(j, j) },
    };
    // The column of step `step` of the solve: from the first on for an upper `T`.
    let place = |step: usize| if upper { step } else { len - 1 - step };
    if rs == 1 {
        // The columns of `W` are contiguous: a column takes the solved ones in turn.
        for step in 0..len {
            let j = place(step);
            // SAFETY: column `j` of `W` holds `rows` writable numbers.
            let column = unsafe {
                core::slice::from_raw_parts_mut(w.wrapping_offset(j as isize * cs), rows)
            };
            for earlier in 0..step {
                let p = place(earlier);
                // SAFETY: entry `(p, j)` lies in the triangle, and column `p` of `W` is
                // another column than `j`, which the leading dimension keeps apart.
                let (factor, solved) = unsafe {
                    (
                        *t.at(p, j),
                        core::slice::from_raw_parts(
                            w.wrapping_offset(p as isize * cs).cast_const(),
                            rows,
                        ),
                    )
                };
                for (entry, &known) in column.iter_mut().zip(solved) {
                    *entry -= known * factor;
                }
            }
            for entry in column.iter_mut() {
                *entry = finish(*entry, j);
            }
        }
        return;
    }
    debug_assert_eq!(cs, 1);
    for i in 0..rows {
        // SAFETY: row `i` of `W` holds `len` adjacent writable numbers.
        let row =
            unsafe { core::slice::from_raw_parts_mut(w.wrapping_offset(i as isize * rs), len) };
        if t.cs == 1 {
            // The rows of `T` are contiguous: a solved number leaves the ones that follow.
            for step in 0..len {
                let p = place(step);
                let known = finish(row[p], p);
                row[p] = known;
                // The columns that are solved after `p`.
                let (first, count) = if upper { (p + 1, len - p - 1) } else { (0, p) };
                // SAFETY: the entries `(p, first .. first + count)` lie in the triangle and
                // are adjacent.
                let factors = unsafe { core::slice::from_raw_parts(t.at(p, first), count) };
                for (entry, &factor) in row[first..first + count].iter_mut().zip(factors) {
                    *entry -= known * factor;
                }
            }
        } else {
            debug_assert_eq!(t.rs, 1);
            // The columns of `T` are contiguous: a number takes the solved ones at once.
            for step in 0..len {
                let j = place(step);
                // The columns that are solved before `j`.
                let (first, count) = if upper { (0, j) } else { (j + 1, len - j - 1) };
                // SAFETY: the entries `(first .. first + count, j)` lie in the triangle and
                // are adjacent.
                let factors = unsafe { core::slice::from_raw_parts(t.at(first, j), count) };
                let sum = less_products(row[j], &row[first..first + count], factors);
                row[j] = finish(sum, j);
            }
        }
    }
}

/// The solve `Y T = W` of one call, and the stored matrices that hold it.
struct System {
    side: Side,
    op: Op,
    /// Whether `T` is upper triangular, so that the columns are solved from the first on.
    upper: bool,
    unit: bool,
    /// Rows of `W`.
    rows: usize,
    t: View,
    lda: usize,
    /// Entry `(i, j)` of `W` is at `w + i * rs + j * cs`.
    w: *mut f64,
    rs: isize,
    cs: isize,
    ldb: usize,
}

impl System {
    /// `W[:, R] <- W[:, R] - Y[:, K] T[K, R]` for the solved columns `K = k0 .. k0 + kn`
    /// and the columns `R = r0 .. r0 + rn`, as a matrix product of the stored matrices.
    ///
    /// The block `T[K, R]` starts at `t.at(k0, r0)` in the stored `A`, as `kn` by `rn`
    /// numbers when `T` is the stored matrix and as `rn` by `kn` when it is the transpose.
    ///
    /// # Safety
    ///
    /// As for [`trsm_raw`], with both ranges inside the order of `T` and `K` solved.
    unsafe fn update(&self, tuning: &GemmTuning, k0: usize, kn: usize, r0: usize, rn: usize) {
        let solved = self.w.wrapping_offset(k0 as isize * self.cs).cast_const();
        let rest = self.w.wrapping_offset(r0 as isize * self.cs);
        let factors = self.t.at(k0, r0);
        // SAFETY: the three blocks lie in `A` and in `B`, the block of `A` inside the
        // triangle, and the columns `R` share no number with the columns `K`.
        unsafe {
            match self.side {
                Side::Right => gemm_raw_with(
                    tuning,
                    Op::NoTrans,
                    self.op,
                    self.rows,
                    rn,
                    kn,
                    -1.0,
                    solved,
                    self.ldb,
                    factors,
                    self.lda,
                    1.0,
                    rest,
                    self.ldb,
                ),
                Side::Left => gemm_raw_with(
                    tuning,
                    self.op,
                    Op::NoTrans,
                    rn,
                    self.rows,
                    kn,
                    -1.0,
                    factors,
                    self.lda,
                    solved,
                    self.ldb,
                    1.0,
                    rest,
                    self.ldb,
                ),
            }
        }
    }

    /// Solves the `len` columns from `k0` on without a matrix product. Every column that
    /// is solved before them has left them.
    ///
    /// # Safety
    ///
    /// As for [`trsm_raw`], with the columns inside the order of `T` and `len` at most
    /// [`TrsmTuning::LEAF_LIMIT`].
    unsafe fn base(&self, tuning: &TrsmTuning, k0: usize, len: usize) {
        let t = View {
            ptr: self.t.at(k0, k0),
            ..self.t
        };
        let w = self.w.wrapping_offset(k0 as isize * self.cs);
        let mut reciprocal = [0.0_f64; TrsmTuning::LEAF_LIMIT];
        // SAFETY: the diagonal of the block is readable when it is not taken as 1.
        let exact = self.unit || unsafe { reciprocals(t, &mut reciprocal[..len]) };
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        {
            if exact && std::is_x86_feature_detected!("avx512f") {
                // SAFETY: the CPU has AVX-512F, the block lies in the system, and
                // `reciprocal` holds the reciprocals of its diagonal unless the diagonal
                // is taken as 1.
                unsafe {
                    super::avx512::triangular::base(
                        self.upper,
                        self.unit,
                        self.rows,
                        len,
                        t,
                        reciprocal.as_ptr(),
                        w,
                        self.rs,
                        self.cs,
                        tuning.gemm.asm,
                    );
                }
                return;
            }
        }
        let _ = tuning;
        let diagonal = if self.unit {
            Diagonal::Unit
        } else if exact {
            Diagonal::Reciprocal(&reciprocal[..len])
        } else {
            Diagonal::Divide
        };
        // SAFETY: the block lies in the system, whose steps are those of a column-major
        // matrix or of its transpose.
        unsafe { scalar(self.upper, diagonal, self.rows, len, t, w, self.rs, self.cs) };
    }

    /// Solves the `len` columns from `k0` on. Every column that is solved before them has
    /// left them.
    ///
    /// # Safety
    ///
    /// As for [`trsm_raw`], with the columns inside the order of `T` and a normalized
    /// `tuning`.
    unsafe fn solve(&self, tuning: &TrsmTuning, k0: usize, len: usize) {
        if len <= tuning.leaf {
            // SAFETY: the caller upholds the contract of the block.
            unsafe { self.base(tuning, k0, len) };
            return;
        }
        // Two halves, the first of whole groups of eight columns when it holds one.
        let half = len / 2;
        let first = if half >= 8 { half / 8 * 8 } else { half };
        let second = len - first;
        // SAFETY: both halves lie inside the columns of the caller, and the half that is
        // solved first leaves the other one before that one is solved.
        unsafe {
            if self.upper {
                self.solve(tuning, k0, first);
                self.update(&tuning.gemm, k0, first, k0 + first, second);
                self.solve(tuning, k0 + first, second);
            } else {
                self.solve(tuning, k0 + first, second);
                self.update(&tuning.gemm, k0 + first, second, k0, first);
                self.solve(tuning, k0, first);
            }
        }
    }
}

/// Solves `op(A) * X = alpha * B` or `X * op(A) = alpha * B` by address, with a given
/// tuning.
///
/// For tests and tuning sweeps. Every tuning is valid: the block sizes go through
/// [`TrsmTuning::normalized`].
///
/// # Safety
///
/// As for [`trsm_raw`].
#[doc(hidden)]
pub unsafe fn trsm_raw_with(
    tuning: &TrsmTuning,
    side: Side,
    uplo: Uplo,
    op: Op,
    diag: Diag,
    m: usize,
    n: usize,
    alpha: f64,
    a: *const f64,
    lda: usize,
    b: *mut f64,
    ldb: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    // SAFETY: the caller gives a writable `B`.
    unsafe { scale(m, n, alpha, b, ldb) };
    if alpha == 0.0 {
        return;
    }
    let tuning = tuning.normalized();
    // The solve `Y T = W`: the rows of `W`, the order of `T`, the operation that gives
    // `T` from the stored matrix, and the steps of `W`.
    let (rows, order, top, rs, cs) = match side {
        Side::Right => (m, n, op, 1, ldb as isize),
        Side::Left => (
            n,
            m,
            match op {
                Op::NoTrans => Op::Trans,
                Op::Trans => Op::NoTrans,
            },
            ldb as isize,
            1,
        ),
    };
    let system = System {
        side,
        op,
        upper: (uplo == Uplo::Upper) == (top == Op::NoTrans),
        unit: diag == Diag::Unit,
        rows,
        t: View::of(top, a, lda),
        lda,
        w: b,
        rs,
        cs,
        ldb,
    };
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if rows < tuning.few && std::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has AVX-512F, the caller upholds the contract of `trsm_raw`,
            // and the tuning is normalized.
            unsafe {
                super::avx512::triangular::by_rows(
                    system.upper,
                    system.unit,
                    rows,
                    order,
                    system.t,
                    top,
                    lda,
                    b,
                    rs,
                    cs,
                    tuning.row_block,
                );
            }
            return;
        }
    }
    // SAFETY: the caller upholds the contract of `trsm_raw`, and the tuning is normalized.
    unsafe { system.solve(&tuning, 0, order) };
}

/// Solves `op(A) * X = alpha * B` or `X * op(A) = alpha * B` by address, with `X` in place
/// of `B`.
///
/// `A` is triangular and column-major, of order `m` on the left side and of order `n` on
/// the right side, and `B` is `m` by `n`. The routine reads the triangle of `A` that
/// `uplo` names, without the diagonal for [`Diag::Unit`], and no other number of `A`.
/// With `alpha == 0` every number of the result is zero, and neither `A` nor the old `B`
/// is read. With `m == 0` or `n == 0` nothing is read or written.
///
/// # Safety
///
/// `a` and `b` address column-major matrices of the stated shapes with the stated leading
/// dimensions, each at least the row count of its matrix and at least 1. The numbers of
/// `A` that the routine reads are readable, `B` is writable and overlaps none of them.
/// Every index fits `isize`.
pub unsafe fn trsm_raw(
    side: Side,
    uplo: Uplo,
    op: Op,
    diag: Diag,
    m: usize,
    n: usize,
    alpha: f64,
    a: *const f64,
    lda: usize,
    b: *mut f64,
    ldb: usize,
) {
    // SAFETY: the caller upholds the same contract.
    unsafe {
        trsm_raw_with(
            &TrsmTuning::current(),
            side,
            uplo,
            op,
            diag,
            m,
            n,
            alpha,
            a,
            lda,
            b,
            ldb,
        );
    }
}

/// Solves `op(A) * X = alpha * B` or `X * op(A) = alpha * B` for `X`, which replaces `B`.
///
/// `A` is triangular and column-major, of order `m` for [`Side::Left`] and of order `n`
/// for [`Side::Right`], and `B` is `m` by `n`. The routine reads the triangle of `A` that
/// `uplo` names, without the diagonal for [`Diag::Unit`], so the other numbers of `A` may
/// hold anything, a NaN included. With `alpha == 0` the result is zero and neither `A`
/// nor the old `B` is read.
///
/// Each number of `B` is multiplied by `alpha` first. The solve then subtracts the
/// products of the solved numbers in an order that the shapes fix, and a finished sum is
/// divided by its diagonal entry or multiplied by the rounded reciprocal of that entry.
/// Let `u = 2^-53`, `t` the order of `A`, `g = (t + 1) u / (1 - (t + 1) u)` and
/// `R = op(A) * X - alpha * B` on the left side, `R = X * op(A) - alpha * B` on the right
/// side. Entry by entry,
///
/// ```text
/// |R| <= g * (|op(A)| * |X| + |alpha| * |B|)   on the left side,
/// |R| <= g * (|X| * |op(A)| + |alpha| * |B|)   on the right side,
/// ```
///
/// while no product, no quotient and no partial sum overflows or falls below the normal
/// numbers.
///
/// Every product is formed. The reference DTRSM skips the products of a number that is
/// zero, so it keeps a number of `X` where this routine stores a NaN for a zero times an
/// infinity. The routine does not test `A` for a zero on the diagonal: the quotient by it
/// is an infinity or a NaN, as in the reference.
///
/// # Example
///
/// ```
/// use rgsafemath_core::dense::{Diag, Op, Side, Uplo, trsm};
///
/// // [2 0]   [1]   [2]
/// // [1 4] * [2] = [9]
/// let a = [2.0, 1.0, 0.0, 4.0];
/// let mut b = [2.0, 9.0];
/// trsm(
///     Side::Left,
///     Uplo::Lower,
///     Op::NoTrans,
///     Diag::NonUnit,
///     2,
///     1,
///     1.0,
///     &a,
///     2,
///     &mut b,
///     2,
/// );
/// assert_eq!(b, [1.0, 2.0]);
/// ```
///
/// # Panics
///
/// When a leading dimension is below the row count of its matrix or below 1, or a slice is
/// shorter than its matrix.
pub fn trsm(
    side: Side,
    uplo: Uplo,
    op: Op,
    diag: Diag,
    m: usize,
    n: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &mut [f64],
    ldb: usize,
) {
    let order = match side {
        Side::Left => m,
        Side::Right => n,
    };
    let a_len = extent("dense::trsm", "A", order, order, lda);
    let b_len = extent("dense::trsm", "B", m, n, ldb);
    assert!(
        a.len() >= a_len,
        "dense::trsm: A holds {} numbers, below {a_len}",
        a.len()
    );
    assert!(
        b.len() >= b_len,
        "dense::trsm: B holds {} numbers, below {b_len}",
        b.len()
    );
    // SAFETY: the slices cover both matrices, and `b` is a unique borrow.
    unsafe {
        trsm_raw(
            side,
            uplo,
            op,
            diag,
            m,
            n,
            alpha,
            a.as_ptr(),
            lda,
            b.as_mut_ptr(),
            ldb,
        );
    }
}

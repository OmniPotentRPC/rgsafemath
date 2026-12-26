// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! AVX-512 kernels of the plain matrix-vector product.
//!
//! `A * x` multiplies each number of `x` by `alpha` before the products, as the reference
//! BLAS does, and has two forms. A matrix of few rows keeps `y` in registers while the
//! columns go by: a strip of up to 64 rows in up to eight registers, with so many sets of
//! them that at least eight chains of multiply-adds run side by side. A taller matrix adds
//! up to eight columns to `y` at a time, 16 rows in each step, so one load of `y` serves
//! eight multiply-adds.
//!
//! `A^T * x` keeps one register of partial sums for each of up to eight columns. The
//! registers are added across at the end of the columns, and `alpha` multiplies each
//! finished sum.
//!
//! Every multiply-add takes eight numbers of `A` as its memory operand, so a core that
//! loads two registers in a cycle runs close to two multiply-adds in a cycle.
//!
//! No register multiplies a number that the operands do not hold by a number that they do.
//! With eight or more rows, the register of the last rows is moved back so that it ends at
//! the last row. It then shares rows with the register before it, both hold the same sum
//! for each of those rows, and such a row is stored twice with the same number. With fewer
//! than eight rows the loads and the stores are masked, and the factors hold zero in the
//! same places. A product in a place past the rows is then `0 * 0`, which raises no
//! floating-point exception whether or not the compiler masks the instruction.

// The kernel macros expand literal indices, such as `0 * lda`.
#![allow(clippy::identity_op, clippy::erasing_op)]

use core::arch::x86_64::{
    __m512d, __mmask8, _mm512_add_pd, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_mask_storeu_pd,
    _mm512_maskz_loadu_pd, _mm512_maskz_mov_pd, _mm512_mul_pd, _mm512_set1_pd, _mm512_setzero_pd,
    _mm512_shuffle_f64x2, _mm512_storeu_pd, _mm512_unpackhi_pd, _mm512_unpacklo_pd,
};

use core::mem::MaybeUninit;

use super::avx512::{Update, first_row};
use super::level2::GemvTuning;

/// Rows of one strip: eight registers of `y`.
const STRIP: usize = 64;

/// The most columns of one pass over the strips. A pass keeps this many scaled numbers of
/// `x` on the stack.
const PASS: usize = 256;

/// The mask of the first `live` of eight numbers. `live` is at most 8.
#[inline(always)]
fn head(live: usize) -> __mmask8 {
    debug_assert!(live <= 8);
    ((1u16 << live) - 1) as u8
}

/// A strip kernel: the rows of `y` that stay in registers while the columns go by.
///
/// The arguments are the row count, the column count, the address `a` of the first row in
/// the first column, the leading dimension of `A`, the address `x` of the scaled numbers,
/// `beta`, the address `y` and the update. The kernel sets
/// `y[i] <- update(sum over j < cols of a[i + j * lda] * x[j])` for `i < rows`. A kernel
/// with `S` sets of registers adds column `j` into set `j mod S`, each term with one
/// rounding, and then adds the sets in a fixed tree.
///
/// # Safety
///
/// The CPU has AVX-512F. `cols >= 1`. For a kernel with `V` registers of rows, `rows` is
/// above `8 * (V - 1)` and at most `8 * V`. The `rows` rows of the `cols` columns at `a` and
/// the `cols` numbers at `x` are readable. The `rows` numbers at `y` are writable and
/// overlap neither.
type Strip = unsafe fn(usize, usize, *const f64, isize, *const f64, f64, *mut f64, Update);

/// What a strip knows about its rows: the first row of each register for a `wide` strip of
/// two to eight registers, and the mask of the rows for a `narrow` strip of one.
macro_rules! strip_edge {
    (wide, $rows:expr, $nv:literal, [$($v:literal)+]) => {
        [$(first_row($rows, $v, $nv)),+]
    };
    (narrow, $rows:expr, $nv:literal, $all:tt) => {
        head($rows)
    };
}

/// One column of a strip into the set `$u` of registers.
///
/// A `narrow` strip has zero past its rows in the column and in the factor, so a product
/// there is `0 * 0` whatever the factor is.
macro_rules! strip_step {
    (wide, $acc:ident, $u:literal, $col:expr, $factor:expr, $edge:ident,
     [$($v:literal)+]) => {{
        let col = $col;
        let factor = _mm512_set1_pd($factor);
        $(
            $acc[$u][$v] = _mm512_fmadd_pd(
                _mm512_loadu_pd(col.wrapping_add($edge[$v])),
                factor,
                $acc[$u][$v],
            );
        )+
    }};
    (narrow, $acc:ident, $u:literal, $col:expr, $factor:expr, $edge:ident, $all:tt) => {{
        let factor = _mm512_maskz_mov_pd($edge, _mm512_set1_pd($factor));
        $acc[$u][0] = _mm512_fmadd_pd(_mm512_maskz_loadu_pd($edge, $col), factor, $acc[$u][0]);
    }};
}

/// Adds the set `$from` of registers to the set `$into`.
macro_rules! strip_fold {
    ($acc:ident, $into:literal, $from:literal, [$($v:literal)+]) => {
        $( $acc[$into][$v] = _mm512_add_pd($acc[$into][$v], $acc[$from][$v]); )+
    };
}

/// Combines the first set of registers with `y`.
///
/// A `wide` strip reads every register of `y` before it writes one, because its last
/// register shares rows with the one before it.
macro_rules! strip_finish {
    (wide, $acc:ident, $y:ident, $edge:ident, $beta:ident, $update:ident,
     [$($v:literal)+]) => {{
        match $update {
            Update::Store => {
                $( _mm512_storeu_pd($y.add($edge[$v]), $acc[0][$v]); )+
            }
            Update::Add => {
                let sum = [$(
                    _mm512_add_pd(_mm512_loadu_pd($y.add($edge[$v])), $acc[0][$v])
                ),+];
                $( _mm512_storeu_pd($y.add($edge[$v]), sum[$v]); )+
            }
            Update::Scale => {
                let vb = _mm512_set1_pd($beta);
                let sum = [$(
                    _mm512_fmadd_pd(vb, _mm512_loadu_pd($y.add($edge[$v])), $acc[0][$v])
                ),+];
                $( _mm512_storeu_pd($y.add($edge[$v]), sum[$v]); )+
            }
        }
    }};
    (narrow, $acc:ident, $y:ident, $edge:ident, $beta:ident, $update:ident, $all:tt) => {{
        match $update {
            Update::Store => {
                _mm512_mask_storeu_pd($y, $edge, $acc[0][0]);
            }
            Update::Add => {
                let old = _mm512_maskz_loadu_pd($edge, $y);
                _mm512_mask_storeu_pd($y, $edge, _mm512_add_pd(old, $acc[0][0]));
            }
            Update::Scale => {
                let vb = _mm512_maskz_mov_pd($edge, _mm512_set1_pd($beta));
                let old = _mm512_maskz_loadu_pd($edge, $y);
                _mm512_mask_storeu_pd($y, $edge, _mm512_fmadd_pd(vb, old, $acc[0][0]));
            }
        }
    }};
}

/// A strip kernel with `$nv` registers of rows and `$ns` sets of registers.
///
/// `$kind` is `wide` for two or more registers and `narrow` for one. `$all` holds the
/// indices below `$nv`. The bracket after `$ns` holds the indices below `$ns`, and the last
/// bracket the pairs `(into from)` of the tree that adds the sets.
macro_rules! strip {
    ($kind:ident, $name:ident, $nv:literal, $all:tt, $ns:literal, [$($u:literal)+],
     [$(($into:literal $from:literal))*]) => {
        #[target_feature(enable = "avx512f")]
        unsafe fn $name(
            rows: usize,
            cols: usize,
            a: *const f64,
            lda: isize,
            x: *const f64,
            beta: f64,
            y: *mut f64,
            update: Update,
        ) {
            debug_assert!(rows > 8 * ($nv - 1) && rows <= 8 * $nv && cols >= 1);
            // SAFETY: the caller upholds the contract of `Strip`, so every load and store
            // below stays on the rows of the strip or is masked to them.
            unsafe {
                let edge = strip_edge!($kind, rows, $nv, $all);
                let mut acc = [[_mm512_setzero_pd(); $nv]; $ns];
                let mut col = a;
                let mut xp = x;
                let mut left = cols;
                while left >= $ns {
                    $(
                        strip_step!(
                            $kind,
                            acc,
                            $u,
                            col.wrapping_offset($u * lda),
                            *xp.add($u),
                            edge,
                            $all
                        );
                    )+
                    col = col.wrapping_offset($ns * lda);
                    xp = xp.add($ns);
                    left -= $ns;
                }
                $(
                    if left > $u {
                        strip_step!(
                            $kind,
                            acc,
                            $u,
                            col.wrapping_offset($u * lda),
                            *xp.add($u),
                            edge,
                            $all
                        );
                    }
                )+
                $( strip_fold!(acc, $into, $from, $all); )*
                strip_finish!($kind, acc, y, edge, beta, update, $all);
            }
        }
    };
}

strip!(
    narrow,
    strip_1,
    1,
    [0],
    8,
    [0 1 2 3 4 5 6 7],
    [(0 1) (2 3) (4 5) (6 7) (0 2) (4 6) (0 4)]
);
strip!(wide, strip_2, 2, [0 1], 4, [0 1 2 3], [(0 1) (2 3) (0 2)]);
strip!(wide, strip_3, 3, [0 1 2], 3, [0 1 2], [(0 1) (0 2)]);
strip!(wide, strip_4, 4, [0 1 2 3], 2, [0 1], [(0 1)]);
strip!(wide, strip_5, 5, [0 1 2 3 4], 2, [0 1], [(0 1)]);
strip!(wide, strip_6, 6, [0 1 2 3 4 5], 2, [0 1], [(0 1)]);
strip!(wide, strip_7, 7, [0 1 2 3 4 5 6], 2, [0 1], [(0 1)]);
strip!(wide, strip_8, 8, [0 1 2 3 4 5 6 7], 1, [0], []);

/// The strip kernels by registers of rows.
static STRIPS: [Strip; 8] = [
    strip_1, strip_2, strip_3, strip_4, strip_5, strip_6, strip_7, strip_8,
];

/// `y <- alpha * A * x + beta * y` through strips of at most 64 rows, with at most `pass`
/// columns between two writes of `y`. The first pass applies `beta` and the later ones add
/// to its result.
///
/// # Safety
///
/// As for [`gemv_n`], with `pass` at least 1 and at most [`PASS`].
#[target_feature(enable = "avx512f")]
unsafe fn strips(
    m: usize,
    n: usize,
    alpha: f64,
    a: *const f64,
    lda: isize,
    x: *const f64,
    incx: isize,
    beta: f64,
    y: *mut f64,
    pass: usize,
) {
    debug_assert!((1..=PASS).contains(&pass));
    // Each pass writes its numbers before a strip reads them, so the buffer starts
    // without a pass over it.
    let mut buffer = MaybeUninit::<[f64; PASS]>::uninit();
    let scaled = buffer.as_mut_ptr().cast::<f64>();
    let mut update = Update::of(beta);
    let mut beta = beta;
    let mut j = 0;
    while j < n {
        let cols = (n - j).min(pass);
        // SAFETY: the caller makes the `n` numbers of `x`, the `m` rows of the `n` columns
        // of `A` and the `m` numbers of `y` valid, and each strip stays on its own rows.
        // `cols` is at most `PASS`, so the scaled numbers fit the buffer, and a strip
        // reads the first `cols` of them, which this pass wrote.
        unsafe {
            if incx == 1 {
                for t in 0..cols {
                    scaled.add(t).write(alpha * *x.add(j + t));
                }
            } else {
                for t in 0..cols {
                    scaled
                        .add(t)
                        .write(alpha * *x.wrapping_offset((j + t) as isize * incx));
                }
            }
            let block = a.wrapping_offset(j as isize * lda);
            let mut i = 0;
            while i < m {
                let rows = (m - i).min(STRIP);
                STRIPS[rows.div_ceil(8) - 1](
                    rows,
                    cols,
                    block.wrapping_add(i),
                    lda,
                    scaled.cast_const(),
                    beta,
                    y.add(i),
                    update,
                );
                i += rows;
            }
        }
        update = Update::Add;
        beta = 1.0;
        j += cols;
    }
}

/// `y[i] <- y[i] + sum over j of a[i + j * lda] * (alpha * x[j * incx])` for `i < m` and the
/// columns `j` of the kernel. The terms of a row are added in the order of `j`, each with
/// one rounding.
macro_rules! axpyf {
    ($name:ident, [$($j:literal)+]) => {
        #[target_feature(enable = "avx512f")]
        unsafe fn $name(
            m: usize,
            a: *const f64,
            lda: isize,
            x: *const f64,
            incx: isize,
            alpha: f64,
            y: *mut f64,
        ) {
            // SAFETY: the caller makes the `m` rows of the columns and of `y` and the
            // numbers of `x` valid, and every load and store below stays on them or is
            // masked to them.
            unsafe {
                let scaled = [$(_mm512_set1_pd(alpha * *x.wrapping_offset($j * incx))),+];
                let column = [$(a.wrapping_offset($j * lda)),+];
                if m < 8 {
                    // Zero past the rows in `y`, in the columns and in the factors: a
                    // product there is `0 * 0` whatever the factor is.
                    let mask = head(m);
                    let mut low = _mm512_maskz_loadu_pd(mask, y);
                    $(
                        low = _mm512_fmadd_pd(
                            _mm512_maskz_loadu_pd(mask, column[$j]),
                            _mm512_maskz_mov_pd(mask, scaled[$j]),
                            low,
                        );
                    )+
                    _mm512_mask_storeu_pd(y, mask, low);
                    return;
                }
                // The last eight rows where `m` is not a multiple of 8, from `y` as it is
                // on entry. The steps below reach some of these rows and give them the
                // same sums, and the store at the end writes all eight.
                let end = m - 8;
                let ragged = !m.is_multiple_of(8);
                let mut last = _mm512_setzero_pd();
                if ragged {
                    last = _mm512_loadu_pd(y.add(end));
                    $(
                        last = _mm512_fmadd_pd(
                            _mm512_loadu_pd(column[$j].add(end)),
                            scaled[$j],
                            last,
                        );
                    )+
                }
                let mut i = 0;
                while i + 16 <= m {
                    let mut low = _mm512_loadu_pd(y.add(i));
                    let mut high = _mm512_loadu_pd(y.add(i + 8));
                    $(
                        low = _mm512_fmadd_pd(_mm512_loadu_pd(column[$j].add(i)), scaled[$j], low);
                        high = _mm512_fmadd_pd(
                            _mm512_loadu_pd(column[$j].add(i + 8)),
                            scaled[$j],
                            high,
                        );
                    )+
                    _mm512_storeu_pd(y.add(i), low);
                    _mm512_storeu_pd(y.add(i + 8), high);
                    i += 16;
                }
                if i + 8 <= m {
                    let mut low = _mm512_loadu_pd(y.add(i));
                    $(
                        low = _mm512_fmadd_pd(_mm512_loadu_pd(column[$j].add(i)), scaled[$j], low);
                    )+
                    _mm512_storeu_pd(y.add(i), low);
                }
                if ragged {
                    _mm512_storeu_pd(y.add(end), last);
                }
            }
        }
    };
}

axpyf!(axpyf8, [0 1 2 3 4 5 6 7]);
axpyf!(axpyf4, [0 1 2 3]);
axpyf!(axpyf2, [0 1]);
axpyf!(axpyf1, [0]);

/// `y[i] <- beta * y[i]` for `i < m`.
///
/// # Safety
///
/// The CPU has AVX-512F, and `y` holds `m` writable numbers.
#[target_feature(enable = "avx512f")]
unsafe fn scale(m: usize, beta: f64, y: *mut f64) {
    // SAFETY: every load and store stays inside the `m` numbers or is masked to them.
    unsafe {
        let factor = _mm512_set1_pd(beta);
        if m < 8 {
            // Zero past the rows in `y` and in the factor: a product there is `0 * 0`.
            let mask = head(m);
            let scaled = _mm512_mul_pd(
                _mm512_maskz_mov_pd(mask, factor),
                _mm512_maskz_loadu_pd(mask, y),
            );
            _mm512_mask_storeu_pd(y, mask, scaled);
            return;
        }
        // The last eight numbers where `m` is not a multiple of 8, from `y` as it is on
        // entry. The loop scales some of them, and the store at the end writes all eight
        // with the same products.
        let end = m - 8;
        let ragged = !m.is_multiple_of(8);
        let mut last = _mm512_setzero_pd();
        if ragged {
            last = _mm512_mul_pd(factor, _mm512_loadu_pd(y.add(end)));
        }
        let mut i = 0;
        while i + 8 <= m {
            _mm512_storeu_pd(y.add(i), _mm512_mul_pd(factor, _mm512_loadu_pd(y.add(i))));
            i += 8;
        }
        if ragged {
            _mm512_storeu_pd(y.add(end), last);
        }
    }
}

/// `y <- alpha * A * x + beta * y` for a column-major `m` by `n` matrix `A`.
///
/// # Safety
///
/// The CPU has AVX-512F. `m` and `n` are at least 1. The matrix at `a` with leading
/// dimension `lda` and the `n` numbers of `x` at a step of `incx` are readable. The `m`
/// numbers at `y` are writable and overlap neither.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn gemv_n(
    tuning: &GemvTuning,
    m: usize,
    n: usize,
    alpha: f64,
    a: *const f64,
    lda: isize,
    x: *const f64,
    incx: isize,
    beta: f64,
    y: *mut f64,
) {
    // SAFETY: the caller upholds the contract above, which covers every kernel below.
    unsafe {
        if m <= tuning.strip_rows {
            let pass = tuning.block_cols.clamp(1, PASS);
            strips(m, n, alpha, a, lda, x, incx, beta, y, pass);
            return;
        }
        if beta == 0.0 {
            core::ptr::write_bytes(y, 0, m);
        } else if beta != 1.0 {
            scale(m, beta, y);
        }
        // Column `j` of `A` and element `j` of `x`.
        let column = |j: usize| a.wrapping_offset(j as isize * lda);
        let factor = |j: usize| x.wrapping_offset(j as isize * incx);
        let mut j = 0;
        while j + 8 <= n {
            axpyf8(m, column(j), lda, factor(j), incx, alpha, y);
            j += 8;
        }
        if j + 4 <= n {
            axpyf4(m, column(j), lda, factor(j), incx, alpha, y);
            j += 4;
        }
        if j + 2 <= n {
            axpyf2(m, column(j), lda, factor(j), incx, alpha, y);
            j += 2;
        }
        if j < n {
            axpyf1(m, column(j), lda, factor(j), incx, alpha, y);
        }
    }
}

/// The sum of the eight numbers of each of eight registers, as one register. Each sum is
/// `((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7))`.
#[target_feature(enable = "avx512f")]
#[inline]
fn across8(v: [__m512d; 8]) -> __m512d {
    let p01 = _mm512_add_pd(
        _mm512_unpacklo_pd(v[0], v[1]),
        _mm512_unpackhi_pd(v[0], v[1]),
    );
    let p23 = _mm512_add_pd(
        _mm512_unpacklo_pd(v[2], v[3]),
        _mm512_unpackhi_pd(v[2], v[3]),
    );
    let p45 = _mm512_add_pd(
        _mm512_unpacklo_pd(v[4], v[5]),
        _mm512_unpackhi_pd(v[4], v[5]),
    );
    let p67 = _mm512_add_pd(
        _mm512_unpacklo_pd(v[6], v[7]),
        _mm512_unpackhi_pd(v[6], v[7]),
    );
    let q03 = _mm512_add_pd(
        _mm512_shuffle_f64x2::<0x88>(p01, p23),
        _mm512_shuffle_f64x2::<0xdd>(p01, p23),
    );
    let q47 = _mm512_add_pd(
        _mm512_shuffle_f64x2::<0x88>(p45, p67),
        _mm512_shuffle_f64x2::<0xdd>(p45, p67),
    );
    _mm512_add_pd(
        _mm512_shuffle_f64x2::<0x88>(q03, q47),
        _mm512_shuffle_f64x2::<0xdd>(q03, q47),
    )
}

macro_rules! dotxf_columns {
    ($a:ident, $lda:ident, [$($j:literal)+]) => {
        [$($a.wrapping_offset($j * $lda)),+]
    };
}

/// Eight rows of every column into the set `$u` of registers.
macro_rules! dotxf_step {
    ($acc:ident, $u:literal, $column:ident, $x:ident, $at:expr, [$($j:literal)+]) => {{
        let at = $at;
        let rows = _mm512_loadu_pd($x.add(at));
        $(
            $acc[$u][$j] =
                _mm512_fmadd_pd(_mm512_loadu_pd($column[$j].add(at)), rows, $acc[$u][$j]);
        )+
    }};
}

/// The rows of `$mask` of every column into the first set of registers. Both factors of a
/// product are loaded with the mask, so a product past the rows is `0 * 0`.
macro_rules! dotxf_tail {
    ($acc:ident, $column:ident, $x:ident, $at:expr, $mask:expr, [$($j:literal)+]) => {{
        let at = $at;
        let mask = $mask;
        let rows = _mm512_maskz_loadu_pd(mask, $x.add(at));
        $(
            $acc[0][$j] = _mm512_fmadd_pd(
                _mm512_maskz_loadu_pd(mask, $column[$j].add(at)),
                rows,
                $acc[0][$j],
            );
        )+
    }};
}

/// Adds the set `$f` of registers to the first set.
macro_rules! dotxf_fold {
    ($acc:ident, $f:literal, [$($j:literal)+]) => {
        $( $acc[0][$j] = _mm512_add_pd($acc[0][$j], $acc[$f][$j]); )+
    };
}

macro_rules! dotxf_spread {
    ($full:ident, $acc:ident, [$($j:literal)+]) => {
        $( $full[$j] = $acc[0][$j]; )+
    };
}

/// A kernel for `$nf` columns with `$ns` sets of registers: the sums over `i < m` of
/// `a[i + j * lda] * x[i]` for the columns `j`, as the first numbers of one register, with
/// zero for the rest.
///
/// `$cols` holds the indices below `$nf`, the first bracket after `$ns` those below `$ns`
/// and the last bracket those from 1 below `$ns`.
macro_rules! dotxf {
    ($name:ident, $nf:literal, $cols:tt, $ns:literal, [$($u:literal)+], [$($f:literal)*]) => {
        #[target_feature(enable = "avx512f")]
        unsafe fn $name(m: usize, a: *const f64, lda: isize, x: *const f64) -> __m512d {
            // SAFETY: the caller makes the `m` rows of the columns and of `x` readable, and
            // every load below stays on them or is masked to them.
            unsafe {
                let zero = _mm512_setzero_pd();
                let column = dotxf_columns!(a, lda, $cols);
                let mut acc = [[zero; $nf]; $ns];
                let mut i = 0;
                while i + 8 * $ns <= m {
                    $( dotxf_step!(acc, $u, column, x, i + 8 * $u, $cols); )+
                    i += 8 * $ns;
                }
                while i + 8 <= m {
                    dotxf_step!(acc, 0, column, x, i, $cols);
                    i += 8;
                }
                if i < m {
                    dotxf_tail!(acc, column, x, i, head(m - i), $cols);
                }
                $( dotxf_fold!(acc, $f, $cols); )*
                let mut full = [zero; 8];
                dotxf_spread!(full, acc, $cols);
                across8(full)
            }
        }
    };
}

dotxf!(dotxf8, 8, [0 1 2 3 4 5 6 7], 1, [0], []);
dotxf!(dotxf4, 4, [0 1 2 3], 2, [0 1], [1]);
dotxf!(dotxf2, 2, [0 1], 4, [0 1 2 3], [1 2 3]);
dotxf!(dotxf1, 1, [0], 8, [0 1 2 3 4 5 6 7], [1 2 3 4 5 6 7]);

/// `y <- alpha * A^T * x + beta * y` for a column-major `m` by `n` matrix `A`.
///
/// With `beta == 0` a sum that is exactly zero gives `+0` for every `alpha`.
///
/// # Safety
///
/// The CPU has AVX-512F. `m` and `n` are at least 1. The matrix at `a` with leading
/// dimension `lda` and the `m` numbers at `x` are readable. The `n` numbers of `y` at a
/// step of `incy` are writable and overlap neither.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn gemv_t(
    m: usize,
    n: usize,
    alpha: f64,
    a: *const f64,
    lda: isize,
    x: *const f64,
    beta: f64,
    y: *mut f64,
    incy: isize,
) {
    // SAFETY: the caller upholds the contract above, which covers every kernel below.
    unsafe {
        let zero = _mm512_setzero_pd();
        let va = _mm512_set1_pd(alpha);
        let vb = _mm512_set1_pd(beta);
        let mut j = 0;
        while j < n {
            let column = a.wrapping_offset(j as isize * lda);
            let left = n - j;
            let (width, sums) = if left >= 8 {
                (8, dotxf8(m, column, lda, x))
            } else if left >= 4 {
                (4, dotxf4(m, column, lda, x))
            } else if left >= 2 {
                (2, dotxf2(m, column, lda, x))
            } else {
                (1, dotxf1(m, column, lda, x))
            };
            if incy == 1 {
                // The sums past the columns of the kernel are zero, and so are `alpha`,
                // `beta` and the old numbers of `y` there: a product there is `0 * 0`.
                let mask = head(width);
                let live = _mm512_maskz_mov_pd(mask, va);
                let out = y.add(j);
                let value = if beta == 0.0 {
                    _mm512_fmadd_pd(live, sums, zero)
                } else if beta == 1.0 {
                    _mm512_fmadd_pd(live, sums, _mm512_maskz_loadu_pd(mask, out))
                } else {
                    let part = _mm512_mul_pd(live, sums);
                    _mm512_fmadd_pd(
                        _mm512_maskz_mov_pd(mask, vb),
                        _mm512_maskz_loadu_pd(mask, out),
                        part,
                    )
                };
                _mm512_mask_storeu_pd(out, mask, value);
            } else {
                let mut dense = [0.0_f64; 8];
                _mm512_storeu_pd(dense.as_mut_ptr(), sums);
                for (t, &sum) in dense.iter().enumerate().take(width) {
                    let out = y.wrapping_offset((j + t) as isize * incy);
                    *out = if beta == 0.0 {
                        alpha.mul_add(sum, 0.0)
                    } else if beta == 1.0 {
                        alpha.mul_add(sum, *out)
                    } else {
                        beta.mul_add(*out, alpha * sum)
                    };
                }
            }
            j += width;
        }
    }
}

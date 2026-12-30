// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! AVX-512 kernels of the plain triangular solve `Y T = W`.
//!
//! The rows of `W` are systems of their own, and 24 of them go through a block of `T`
//! together as a strip. Eight columns of the strip are solved at a time. The tiles of the
//! matrix product first subtract the products of the columns that are solved already.
//! A solve kernel then holds the eight columns in registers, three for each, and solves
//! them against the triangle of `T` on the diagonal: a column leaves the ones after it
//! through one multiply-add each, and the reciprocal of its diagonal entry multiplies it.
//!
//! One column waits for the one before it through a multiply-add and a multiplication,
//! which is eight cycles on a core where each has a latency of four. Eight columns take 64
//! cycles, in which two multiply-add units issue the 108 operations of three registers,
//! so the units stay busy without a second strip beside the first.
//!
//! A strip reaches the kernels in one of three ways. On the right side the columns of `B`
//! are the columns of `W`, and the kernels solve them where they lie. With more than eight
//! columns the tiles read the solved columns from a copy that the solve kernel writes, 24
//! numbers a column, so that they are adjacent whatever the leading dimension of `B` is.
//! On the left side the rows of `W` are the columns of `B`: 24 of them are transposed into
//! a strip, solved there and transposed back.
//!
//! No register multiplies a number that the operands do not hold by a number that they
//! do, as in the tiles of the product: a strip of 9 to 23 rows moves its last register
//! back, and a strip of fewer than eight rows masks its loads and its stores and puts zero
//! in the same places of every factor.
//!
//! With fewer than a handful of systems a register would hold mostly places without a
//! system. Each system is then solved by itself: a matrix-vector product subtracts the
//! solved numbers from the next few, which fused scalar operations solve.

use core::arch::x86_64::{
    _mm512_fnmadd_pd, _mm512_loadu_pd, _mm512_mask_storeu_pd, _mm512_maskz_loadu_pd,
    _mm512_maskz_mov_pd, _mm512_mul_pd, _mm512_set1_pd, _mm512_setzero_pd, _mm512_shuffle_f64x2,
    _mm512_storeu_pd, _mm512_unpackhi_pd, _mm512_unpacklo_pd,
};

use super::super::buffers::with_buffers;
use super::super::triangular::{TrsmTuning, reciprocals};
use super::super::{Op, View, gemv_raw};
use super::{Update, first_row, pack_a, pick, row_mask, widest};

/// Rows of `W` in one strip, and the numbers of a column of a strip that is copied.
const STRIP: usize = 24;

/// Subtracts column `$p` times its number of `T` from column `$j`.
macro_rules! solve_minus {
    ($c:ident, $factor:ident, $p:literal, $j:literal, [$($v:literal)+]) => {
        $( $c[$j][$v] = _mm512_fnmadd_pd($c[$p][$v], $factor, $c[$j][$v]); )+
    };
}

/// Multiplies column `$j` by the reciprocal of its diagonal entry.
macro_rules! solve_times {
    ($c:ident, $factor:ident, $j:literal, [$($v:literal)+]) => {
        $( $c[$j][$v] = _mm512_mul_pd($c[$j][$v], $factor); )+
    };
}

/// Solves column `$j` from the columns `$p` that are solved before it, in their order.
macro_rules! solve_column {
    ($kind:ident, $c:ident, $edge:ident, $t:ident, $t_row:ident, $t_col:ident, $recip:ident,
     $unit:ident, $list:tt, $j:literal, [$($p:literal)*]) => {{
        $(
            let factor =
                tile_factor!($kind, $edge, *$t.wrapping_offset($p * $t_row + $j * $t_col));
            solve_minus!($c, factor, $p, $j, $list);
        )*
        if !$unit {
            let factor = tile_factor!($kind, $edge, *$recip.wrapping_add($j));
            solve_times!($c, factor, $j, $list);
        }
    }};
}

/// Loads column `$j` when more than `$after` columns are live.
macro_rules! solve_load {
    ($kind:ident, $c:ident, $w:ident, $w_step:ident, $edge:ident, $list:tt, $cols:ident,
     $after:literal, $j:literal) => {
        if $cols > $after {
            let column = $w.wrapping_offset($j * $w_step).cast_const();
            $c[$j] = tile_load!($kind, column, $edge, $list);
        }
    };
}

/// Stores column `$j` when more than `$after` columns are live, and a second time to the
/// copy when there is one.
///
/// The registers of a `wide` column share rows and hold the same number for each of them,
/// so the order of the stores does not matter.
macro_rules! solve_store {
    (wide, $c:ident, $w:ident, $w_step:ident, $copy:ident, $edge:ident, [$($v:literal)+],
     $cols:ident, $after:literal, $j:literal) => {
        if $cols > $after {
            let column = $w.wrapping_offset($j * $w_step);
            $( _mm512_storeu_pd(column.wrapping_add($edge[$v]), $c[$j][$v]); )+
            if !$copy.is_null() {
                let column = $copy.wrapping_add($j * STRIP);
                $( _mm512_storeu_pd(column.wrapping_add($edge[$v]), $c[$j][$v]); )+
            }
        }
    };
    (narrow, $c:ident, $w:ident, $w_step:ident, $copy:ident, $edge:ident, $list:tt,
     $cols:ident, $after:literal, $j:literal) => {
        if $cols > $after {
            _mm512_mask_storeu_pd($w.wrapping_offset($j * $w_step), $edge, $c[$j][0]);
            if !$copy.is_null() {
                _mm512_mask_storeu_pd($copy.wrapping_add($j * STRIP), $edge, $c[$j][0]);
            }
        }
    };
}

/// A solve kernel with `$nv` registers of rows, which solves its eight columns in the
/// order of the last bracket.
///
/// `$kind` is `wide` for two or three registers and `narrow` for one, and `$list` holds
/// the indices below `$nv`. The kernel solves the first `cols` columns of its order and
/// neither reads nor writes the others. It reads `T` on one side of the diagonal: above it
/// for the order from column 0 on, below it for the order from column 7 on.
macro_rules! solve_kernel {
    ($name:ident, $kind:ident, $nv:literal, $list:tt,
     [$s0:literal $s1:literal $s2:literal $s3:literal $s4:literal $s5:literal $s6:literal
      $s7:literal]) => {
        #[target_feature(enable = "avx512f")]
        unsafe fn $name(
            rows: usize,
            cols: usize,
            w: *mut f64,
            w_step: isize,
            copy: *mut f64,
            t: *const f64,
            t_row: isize,
            t_col: isize,
            recip: *const f64,
            unit: bool,
        ) {
            debug_assert!((1..=8).contains(&cols));
            // SAFETY: the caller upholds the contract of `Solve`, so every load and store
            // below stays on the live columns of the strip, on the numbers of `T` between
            // them and on their reciprocals, or is masked to the rows.
            unsafe {
                let edge = tile_edge!($kind, rows, $nv, $list);
                let mut c = [[_mm512_setzero_pd(); $nv]; 8];
                solve_load!($kind, c, w, w_step, edge, $list, cols, 0, $s0);
                solve_load!($kind, c, w, w_step, edge, $list, cols, 1, $s1);
                solve_load!($kind, c, w, w_step, edge, $list, cols, 2, $s2);
                solve_load!($kind, c, w, w_step, edge, $list, cols, 3, $s3);
                solve_load!($kind, c, w, w_step, edge, $list, cols, 4, $s4);
                solve_load!($kind, c, w, w_step, edge, $list, cols, 5, $s5);
                solve_load!($kind, c, w, w_step, edge, $list, cols, 6, $s6);
                solve_load!($kind, c, w, w_step, edge, $list, cols, 7, $s7);
                'solved: {
                    solve_column!($kind, c, edge, t, t_row, t_col, recip, unit, $list, $s0, []);
                    if cols == 1 {
                        break 'solved;
                    }
                    solve_column!(
                        $kind, c, edge, t, t_row, t_col, recip, unit, $list, $s1, [$s0]
                    );
                    if cols == 2 {
                        break 'solved;
                    }
                    solve_column!(
                        $kind, c, edge, t, t_row, t_col, recip, unit, $list, $s2, [$s0 $s1]
                    );
                    if cols == 3 {
                        break 'solved;
                    }
                    solve_column!(
                        $kind, c, edge, t, t_row, t_col, recip, unit, $list, $s3, [$s0 $s1 $s2]
                    );
                    if cols == 4 {
                        break 'solved;
                    }
                    solve_column!(
                        $kind, c, edge, t, t_row, t_col, recip, unit, $list, $s4,
                        [$s0 $s1 $s2 $s3]
                    );
                    if cols == 5 {
                        break 'solved;
                    }
                    solve_column!(
                        $kind, c, edge, t, t_row, t_col, recip, unit, $list, $s5,
                        [$s0 $s1 $s2 $s3 $s4]
                    );
                    if cols == 6 {
                        break 'solved;
                    }
                    solve_column!(
                        $kind, c, edge, t, t_row, t_col, recip, unit, $list, $s6,
                        [$s0 $s1 $s2 $s3 $s4 $s5]
                    );
                    if cols == 7 {
                        break 'solved;
                    }
                    solve_column!(
                        $kind, c, edge, t, t_row, t_col, recip, unit, $list, $s7,
                        [$s0 $s1 $s2 $s3 $s4 $s5 $s6]
                    );
                }
                solve_store!($kind, c, w, w_step, copy, edge, $list, cols, 0, $s0);
                solve_store!($kind, c, w, w_step, copy, edge, $list, cols, 1, $s1);
                solve_store!($kind, c, w, w_step, copy, edge, $list, cols, 2, $s2);
                solve_store!($kind, c, w, w_step, copy, edge, $list, cols, 3, $s3);
                solve_store!($kind, c, w, w_step, copy, edge, $list, cols, 4, $s4);
                solve_store!($kind, c, w, w_step, copy, edge, $list, cols, 5, $s5);
                solve_store!($kind, c, w, w_step, copy, edge, $list, cols, 6, $s6);
                solve_store!($kind, c, w, w_step, copy, edge, $list, cols, 7, $s7);
            }
        }
    };
}

solve_kernel!(forward_1, narrow, 1, [0], [0 1 2 3 4 5 6 7]);
solve_kernel!(forward_2, wide, 2, [0 1], [0 1 2 3 4 5 6 7]);
solve_kernel!(forward_3, wide, 3, [0 1 2], [0 1 2 3 4 5 6 7]);
solve_kernel!(backward_1, narrow, 1, [0], [7 6 5 4 3 2 1 0]);
solve_kernel!(backward_2, wide, 2, [0 1], [7 6 5 4 3 2 1 0]);
solve_kernel!(backward_3, wide, 3, [0 1 2], [7 6 5 4 3 2 1 0]);

/// A solve kernel.
///
/// The arguments are the row count, the count of live columns, the address `w` and the
/// column step of the strip, the address `copy` of a second place for the solved columns
/// or null, the address `t`, the row step and the column step of `T`, the address `recip`
/// of the reciprocals, and whether the diagonal of `T` is taken as 1. The kernel works on
/// eight columns that it counts from 0. Entry `(i, j)` of the strip is at
/// `w + i + j * w_step`, entry `(p, j)` of `T` at `t + p * t_row + j * t_col`, the
/// reciprocal of entry `(j, j)` at `recip + j`, and entry `(i, j)` of the copy at
/// `copy + i + 24 * j`. A kernel of [`FORWARD`] solves the columns `0 .. cols` for an upper
/// triangular `T`, and a kernel of [`BACKWARD`] the columns `8 - cols .. 8` for a lower
/// triangular one. Those are the live columns.
///
/// # Safety
///
/// The CPU has AVX-512F. `cols` is at least 1 and at most 8. For a kernel with `V`
/// registers of rows, `rows` is above `8 * (V - 1)` and at most `8 * V`. The `rows`
/// numbers of each live column of the strip are writable, and so are those of the copy
/// unless `copy` is null. The entries of `T` between two live columns on the side of the
/// diagonal that the kernel reads are readable, and so are the reciprocals of the live
/// columns unless the diagonal is taken as 1. The strip overlaps neither `T` nor the
/// reciprocals nor the copy.
type Solve =
    unsafe fn(usize, usize, *mut f64, isize, *mut f64, *const f64, isize, isize, *const f64, bool);

/// The kernels for an upper triangular `T`, by registers of rows.
static FORWARD: [Solve; 3] = [forward_1, forward_2, forward_3];

/// The kernels for a lower triangular `T`, by registers of rows.
static BACKWARD: [Solve; 3] = [backward_1, backward_2, backward_3];

/// `W[:, J] <- W[:, J] - Y[:, S] T[S, J]` on one strip, for the `cols` columns `J` at
/// `block` and the `k` solved columns `S`.
///
/// Entry `(i, p)` of the solved columns is at `solved + i + p * solved_step`, entry
/// `(p, j)` of the block of `T` at `factors + p * t.rs + j * t.cs`, and entry `(i, j)` of
/// the columns `J` at `block + i + j * w_step`.
///
/// # Safety
///
/// The CPU has AVX-512F. `k >= 1`, `cols` is at most 8 and `rows` at most 24, and each is
/// at least 1. The three blocks are readable, the columns `J` are writable and overlap
/// neither of the other two.
#[target_feature(enable = "avx512f")]
unsafe fn reduce(
    rows: usize,
    cols: usize,
    k: usize,
    solved: *const f64,
    solved_step: isize,
    factors: *const f64,
    t: View,
    block: *mut f64,
    w_step: isize,
    asm: bool,
) {
    let mut done = 0;
    while done < cols {
        let (width, slot) = widest(cols - done);
        // SAFETY: the tile covers the columns `done .. done + width` of `J`, which lie in
        // the three blocks of the caller.
        unsafe {
            pick(rows, slot, asm)(
                k,
                solved,
                solved_step,
                factors.wrapping_offset(done as isize * t.cs),
                t.cs,
                t.rs,
                block.wrapping_offset(done as isize * w_step),
                w_step,
                rows,
                -1.0,
                1.0,
                Update::Add,
            );
        }
        done += width;
    }
}

/// Solves `Y T = W` for one strip of at most 24 rows.
///
/// `T` has the order `len` and is upper triangular when `upper`. Entry `(i, j)` of the
/// strip is at `w + i + j * w_step`, and `recip` holds the reciprocals of the diagonal of
/// `T`. With a `copy` that is not null the solved columns are also written there, 24
/// numbers a column, and the tiles read them from there.
///
/// # Safety
///
/// The CPU has AVX-512F. `rows` is at least 1 and at most 24, and `len` is at least 1.
/// The triangle of `t` is readable, without its diagonal when `unit`, and otherwise
/// `recip` holds `len` readable numbers. The strip is writable and overlaps neither. A
/// `copy` that is not null has room for `24 * len` numbers and overlaps none of the three.
#[target_feature(enable = "avx512f")]
unsafe fn strip(
    upper: bool,
    unit: bool,
    rows: usize,
    len: usize,
    t: View,
    recip: *const f64,
    w: *mut f64,
    w_step: isize,
    copy: *mut f64,
    asm: bool,
) {
    debug_assert!((1..=STRIP).contains(&rows) && len >= 1);
    let registers = rows.div_ceil(8) - 1;
    // Where the tiles read the solved columns, and the step from one to the next.
    let (solved, solved_step) = if copy.is_null() {
        (w.cast_const(), w_step)
    } else {
        (copy.cast_const(), STRIP as isize)
    };
    if upper {
        let solve = FORWARD[registers];
        let mut j0 = 0;
        while j0 < len {
            let cols = (len - j0).min(8);
            let block = w.wrapping_offset(j0 as isize * w_step);
            let mirror = if copy.is_null() {
                copy
            } else {
                copy.wrapping_add(j0 * STRIP)
            };
            // SAFETY: the columns `j0 .. j0 + cols` lie in the strip, the columns before
            // them are solved, and the entries of `T` above the diagonal are readable.
            unsafe {
                if j0 > 0 {
                    reduce(
                        rows,
                        cols,
                        j0,
                        solved,
                        solved_step,
                        t.at(0, j0),
                        t,
                        block,
                        w_step,
                        asm,
                    );
                }
                solve(
                    rows,
                    cols,
                    block,
                    w_step,
                    mirror,
                    t.at(j0, j0),
                    t.rs,
                    t.cs,
                    recip.wrapping_add(j0),
                    unit,
                );
            }
            j0 += cols;
        }
    } else {
        let solve = BACKWARD[registers];
        let mut end = len;
        while end > 0 {
            let cols = end.min(8);
            let j0 = end - cols;
            // The kernel counts eight columns and solves the last `cols` of them, so its
            // column 0 lies `8 - cols` columns before the block. It reads and writes the
            // live ones, which are the block. A copy starts at a multiple of 4096 above
            // zero, so the address of its column 0 is not null either.
            let first = j0 as isize - (8 - cols) as isize;
            let mirror = if copy.is_null() {
                copy
            } else {
                copy.wrapping_offset(first * STRIP as isize)
            };
            // SAFETY: the columns `j0 .. end` lie in the strip, the columns after them are
            // solved, and the entries of `T` below the diagonal are readable.
            unsafe {
                if end < len {
                    reduce(
                        rows,
                        cols,
                        len - end,
                        solved.wrapping_offset(end as isize * solved_step),
                        solved_step,
                        t.at(end, j0),
                        t,
                        w.wrapping_offset(j0 as isize * w_step),
                        w_step,
                        asm,
                    );
                }
                solve(
                    rows,
                    cols,
                    w.wrapping_offset(first * w_step),
                    w_step,
                    mirror,
                    t.ptr.wrapping_offset(first * (t.rs + t.cs)),
                    t.rs,
                    t.cs,
                    recip.wrapping_offset(first),
                    unit,
                );
            }
            end = j0;
        }
    }
}

/// Writes `dst[r * dst_step + q] = src[q * 24 + r]` for `r < live` and `q < nq`: eight
/// rows of a strip of 24 numbers a column, back to the runs that they come from.
///
/// # Safety
///
/// The CPU has AVX-512F. `live` is at most 8. The 8 numbers at each of the `nq` places of
/// `src` are readable, and the `nq` numbers of each of the first `live` runs of `dst` are
/// writable.
#[target_feature(enable = "avx512f")]
unsafe fn unpack8(src: *const f64, live: usize, nq: usize, dst: *mut f64, dst_step: isize) {
    // SAFETY: the loads read whole columns of the strip, and the stores are masked to the
    // `nq` numbers of a live run.
    unsafe {
        let zero = _mm512_setzero_pd();
        let mut q = 0;
        while q < nq {
            let width = (nq - q).min(8);
            let run = row_mask(width, 0);
            let mut columns = [zero; 8];
            for (x, column) in columns.iter_mut().enumerate().take(width) {
                *column = _mm512_loadu_pd(src.add((q + x) * STRIP));
            }
            let rows = transpose_registers!(columns);
            for (r, row) in rows.iter().enumerate().take(live) {
                _mm512_mask_storeu_pd(
                    dst.wrapping_offset(r as isize * dst_step).wrapping_add(q),
                    run,
                    *row,
                );
            }
            q += width;
        }
    }
}

/// Solves `Y T = W` for a block of at most a few hundred columns.
///
/// `T` has the order `len` and is upper triangular when `upper`. `W` has `rows` rows, and
/// its entry `(i, j)` is at `w + i * rs + j * cs`. `recip` holds the reciprocals of the
/// diagonal of `T`.
///
/// # Safety
///
/// The CPU has AVX-512F. `rows` and `len` are at least 1. The triangle of `t` is readable,
/// without its diagonal when `unit`, and otherwise `recip` holds `len` readable numbers.
/// The `rows` by `len` matrix at `w` is writable and overlaps neither. `rs` or `cs` is 1,
/// as in every view of a column-major matrix or of its transpose.
#[target_feature(enable = "avx512f")]
pub(in crate::dense) unsafe fn base(
    upper: bool,
    unit: bool,
    rows: usize,
    len: usize,
    t: View,
    recip: *const f64,
    w: *mut f64,
    rs: isize,
    cs: isize,
    asm: bool,
) {
    // SAFETY: the caller upholds the contract above, which covers every strip, and a
    // buffer of the thread has room for one strip of `len` columns.
    unsafe {
        if rs != 1 {
            debug_assert_eq!(cs, 1);
            // The rows of `W` are contiguous: 24 at a time are transposed into a strip,
            // solved there and transposed back.
            with_buffers(|buffers| {
                let (packed, _) = buffers.ensure(STRIP * len, 0);
                let mut i0 = 0;
                while i0 < rows {
                    let count = (rows - i0).min(STRIP);
                    let first = w.wrapping_offset(i0 as isize * rs);
                    let runs = View {
                        ptr: first.cast_const(),
                        rs,
                        cs: 1,
                    };
                    pack_a(runs, 0, count, 0, len, packed);
                    strip(
                        upper,
                        unit,
                        count,
                        len,
                        t,
                        recip,
                        packed,
                        STRIP as isize,
                        core::ptr::null_mut(),
                        asm,
                    );
                    for v in 0..count.div_ceil(8) {
                        unpack8(
                            packed.add(8 * v),
                            (count - 8 * v).min(8),
                            len,
                            first.wrapping_offset((8 * v) as isize * rs),
                            rs,
                        );
                    }
                    i0 += count;
                }
            });
        } else if len > 8 {
            // The columns of `W` are contiguous, and tiles read the solved ones: the
            // solve kernel copies them to a strip of adjacent columns.
            with_buffers(|buffers| {
                let (copy, _) = buffers.ensure(STRIP * len, 0);
                let mut i0 = 0;
                while i0 < rows {
                    let count = (rows - i0).min(STRIP);
                    strip(
                        upper,
                        unit,
                        count,
                        len,
                        t,
                        recip,
                        w.wrapping_add(i0),
                        cs,
                        copy,
                        asm,
                    );
                    i0 += count;
                }
            });
        } else {
            // One solve kernel covers the columns, and no tile reads a solved one.
            let mut i0 = 0;
            while i0 < rows {
                let count = (rows - i0).min(STRIP);
                strip(
                    upper,
                    unit,
                    count,
                    len,
                    t,
                    recip,
                    w.wrapping_add(i0),
                    cs,
                    core::ptr::null_mut(),
                    asm,
                );
                i0 += count;
            }
        }
    }
}

/// Solves the `cols` numbers of one system that meet a block on the diagonal of `T`, with
/// one fused operation for each product.
///
/// Number `j` is at `y + j * inc`. With `exact` a sum is multiplied by the reciprocal of
/// its diagonal entry, and otherwise it is divided by the entry.
///
/// # Safety
///
/// The CPU has AVX-512F. The triangle of `t` of order `cols` is readable, without its
/// diagonal when `unit` or `exact`, and with `exact` `reciprocal` holds `cols` numbers.
/// The `cols` numbers at `y` are writable.
#[target_feature(enable = "avx512f")]
unsafe fn solve_system(
    upper: bool,
    unit: bool,
    exact: bool,
    cols: usize,
    t: View,
    reciprocal: &[f64],
    y: *mut f64,
    inc: isize,
) {
    let at = |j: usize| y.wrapping_offset(j as isize * inc);
    // SAFETY: the caller makes the numbers of the system writable and the entries of the
    // triangle readable.
    unsafe {
        for step in 0..cols {
            let j = if upper { step } else { cols - 1 - step };
            let mut sum = *at(j);
            for earlier in 0..step {
                let p = if upper { earlier } else { cols - 1 - earlier };
                sum = (-*at(p)).mul_add(*t.at(p, j), sum);
            }
            *at(j) = if unit {
                sum
            } else if exact {
                sum * reciprocal[j]
            } else {
                sum / *t.at(j, j)
            };
        }
    }
}

/// Solves `Y T = W` for each row of `W` by itself, `block` columns at a time.
///
/// `T` has the order `order`, is upper triangular when `upper` and is the operation `top`
/// of the stored matrix with leading dimension `lda`. `W` has `rows` rows, and its entry
/// `(i, j)` is at `w + i * rs + j * cs`.
///
/// # Safety
///
/// The CPU has AVX-512F. `rows` and `order` are at least 1, and `block` is at least 1 and
/// at most [`TrsmTuning::ROW_LIMIT`]. The triangle of `t` is readable, without its diagonal
/// when `unit`. The `rows` by `order` matrix at `w` is writable and overlaps no number of
/// that triangle. `rs` or `cs` is 1.
#[target_feature(enable = "avx512f")]
pub(in crate::dense) unsafe fn by_rows(
    upper: bool,
    unit: bool,
    rows: usize,
    order: usize,
    t: View,
    top: Op,
    lda: usize,
    w: *mut f64,
    rs: isize,
    cs: isize,
    block: usize,
) {
    debug_assert!((1..=TrsmTuning::ROW_LIMIT).contains(&block));
    let mut reciprocal = [0.0_f64; TrsmTuning::ROW_LIMIT];
    // Columns that are not solved yet.
    let mut left = order;
    while left > 0 {
        let cols = left.min(block);
        // The first column of the block, the first of the `k` solved columns that it
        // depends on, and `k`: the columns before it for an upper `T`, after it for a
        // lower one.
        let (j0, s0, k) = if upper {
            (order - left, 0, order - left)
        } else {
            (left - cols, left, order - left)
        };
        let diagonal = View {
            ptr: t.at(j0, j0),
            ..t
        };
        // SAFETY: the diagonal of the block is readable when it is not taken as 1.
        let exact = unit || unsafe { reciprocals(diagonal, &mut reciprocal[..cols]) };
        for i in 0..rows {
            let row = w.wrapping_offset(i as isize * rs);
            let unsolved = row.wrapping_offset(j0 as isize * cs);
            // SAFETY: the block of `T` between the solved columns and these lies in the
            // triangle, as `k` by `cols` numbers of the stored matrix or as `cols` by `k`
            // numbers of its transpose. The solved numbers and these are different
            // numbers of the row.
            unsafe {
                if k > 0 {
                    let solved = row.wrapping_offset(s0 as isize * cs).cast_const();
                    let factors = t.at(s0, j0);
                    match top {
                        Op::NoTrans => gemv_raw(
                            Op::Trans,
                            k,
                            cols,
                            -1.0,
                            factors,
                            lda,
                            solved,
                            cs,
                            1.0,
                            unsolved,
                            cs,
                        ),
                        Op::Trans => gemv_raw(
                            Op::NoTrans,
                            cols,
                            k,
                            -1.0,
                            factors,
                            lda,
                            solved,
                            cs,
                            1.0,
                            unsolved,
                            cs,
                        ),
                    }
                }
                solve_system(
                    upper,
                    unit,
                    exact,
                    cols,
                    diagonal,
                    &reciprocal[..cols],
                    unsolved,
                    cs,
                );
            }
        }
        left -= cols;
    }
}

// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! AVX-512 kernels of the plain matrix product.
//!
//! A product is cut into tiles of at most 24 rows and 8 columns of `C`. A tile keeps its
//! entries in registers for the whole sum over `k`: one register of eight rows for each
//! third of a column, so a full tile runs 24 chains of fused multiply-adds side by side.
//! Each step over `k` loads three registers of `A`, broadcasts eight numbers of `B` and
//! issues 24 multiply-adds, which is 12 cycles on a core with two multiply-add units.
//!
//! A core with two such units of latency four needs eight chains to keep both busy. The
//! tiles with fewer than eight registers of `C` reach that count by dealing the steps over
//! `k` between several sets of registers, which are added at the end.
//!
//! Operands above a size bound are first copied into panels: `A` in panels of 24 rows and
//! `B` in panels of 8 columns, each stored in the order in which the tiles read them. The
//! same tile kernels read packed and unpacked operands, because they take the strides of
//! `A` and `B` as arguments.
//!
//! `alpha` multiplies the finished sum of an entry. A tile does that at its end, which
//! serves every product that one pass over the columns of `A` covers. The packed product
//! takes several passes for more columns than one block holds, and then `alpha` multiplies
//! what the passes leave, as the driver states.
//!
//! A symmetric rank-k update is the product of a matrix and its transpose on one triangle of
//! `C`. The same drivers run it and leave out the tiles of the other triangle. A tile on the
//! diagonal covers a square of at most 8 rows and columns, of which one triangle belongs to
//! the result: it runs on a copy of that square, and its triangle goes back to `C`. The
//! copy holds the triangle on both sides of its diagonal, so the tile computes an entry of
//! the other side from the numbers of its mirror image, in the same order.
//!
//! No register multiplies a number that the operands do not hold by a number that they do.
//! A tile of 9 to 23 rows moves its last register back so that it ends at the last row. The
//! register then shares rows with the one before it, both hold the same sum for each of
//! those rows, and such a row is stored twice with the same number. A tile of fewer than
//! eight rows masks its loads and its stores, and it puts zero in the same places of every
//! number of `B`, of `alpha` and of `beta`. A product in a place past the rows is then
//! `0 * 0`, which raises no floating-point exception whether or not the compiler masks the
//! instruction.

// The tile macros expand literal indices, such as `8 * 0` and `0 * a_step`.
#![allow(clippy::identity_op, clippy::erasing_op)]

use core::arch::asm;
use core::arch::x86_64::{
    __m512d, __mmask8, _MM_HINT_T0, _mm_prefetch, _mm512_add_pd, _mm512_fmadd_pd, _mm512_loadu_pd,
    _mm512_mask_storeu_pd, _mm512_maskz_loadu_pd, _mm512_maskz_mov_pd, _mm512_mul_pd,
    _mm512_set1_pd, _mm512_setzero_pd, _mm512_shuffle_f64x2, _mm512_storeu_pd, _mm512_unpackhi_pd,
    _mm512_unpacklo_pd,
};

use super::buffers::{Buffers, with_buffers};
use super::{GemmTuning, View};

/// How a tile combines its sum of products `P` with the entries of `C`.
#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum Update {
    /// `C <- alpha * P + 0`. The old entries of `C` are not read, and a sum that is exactly
    /// zero gives `+0` for every `alpha`.
    Store,
    /// `C <- C + alpha * P`.
    Add,
    /// `C <- beta * C + alpha * P`.
    Scale,
}

impl Update {
    /// The update that `beta` asks for.
    pub(super) fn of(beta: f64) -> Self {
        if beta == 0.0 {
            Self::Store
        } else if beta == 1.0 {
            Self::Add
        } else {
            Self::Scale
        }
    }
}

/// The entries of `C` that a product writes.
#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum Part {
    /// Every entry.
    All,
    /// The entries on and below the diagonal of a square `C`.
    Lower,
    /// The entries on and above the diagonal of a square `C`.
    Upper,
}

impl Part {
    /// The rows of column `j` of a matrix of `m` rows that lie in the part.
    #[inline(always)]
    fn rows(self, m: usize, j: usize) -> core::ops::Range<usize> {
        match self {
            Self::All => 0..m,
            Self::Lower => j..m,
            Self::Upper => 0..j + 1,
        }
    }
}

/// Numbers in the buffer that holds the sums of some columns of `C` before `alpha`
/// multiplies them.
const SLAB: usize = 1 << 21;

/// A tile kernel.
///
/// The arguments are `k`, the address `a` and the column step of `A`, the address `b`, the
/// column step and the row step of `B`, the address `c` and the leading dimension of `C`,
/// the row count, `alpha`, `beta` and the update. Entry `(i, p)` of `A` is at
/// `a + i + p * a_step`, entry `(p, j)` of `B` at `b + p * b_step + j * b_col` and entry
/// `(i, j)` of `C` at `c + i + j * ldc`. The kernel sets
/// `C[i, j] <- update(sum over p < k of A[i, p] * B[p, j])` for `i < rows` and for the
/// columns `j` of its width.
///
/// # Safety
///
/// The CPU has AVX-512F. `k >= 1`. For a kernel with `V` registers of rows, `rows` is above
/// `8 * (V - 1)` and at most `8 * V`. Every entry named above is readable, the entries of
/// `C` are writable, and `C` overlaps neither `A` nor `B`.
type Tile = unsafe fn(
    usize,
    *const f64,
    isize,
    *const f64,
    isize,
    isize,
    *mut f64,
    isize,
    usize,
    f64,
    f64,
    Update,
);

/// The mask of the rows of register `v` among the first `rows` rows.
#[inline(always)]
fn row_mask(rows: usize, v: usize) -> __mmask8 {
    let live = rows.saturating_sub(8 * v).min(8);
    ((1u16 << live) - 1) as u8
}

/// The first row of register `v` among `count` registers that hold `rows` rows, for
/// `count >= 2`.
///
/// The registers lie eight rows apart, and the last one is moved back so that it ends at
/// the last row. It shares `8 * count - rows` rows with the register before it. Both go
/// through the same operations on the same numbers for a shared row, so both hold the same
/// result for it, and no register reaches past the rows.
#[inline(always)]
pub(super) fn first_row(rows: usize, v: usize, count: usize) -> usize {
    debug_assert!(count >= 2 && rows > 8 * (count - 1) && rows <= 8 * count);
    if v + 1 == count { rows - 8 } else { 8 * v }
}

/// What a tile knows about its rows: the first row of each register for a `wide` tile of
/// two or three registers, and the mask of the rows for a `narrow` tile of one.
macro_rules! tile_edge {
    (wide, $rows:expr, $nv:literal, [$($v:literal)+]) => {
        [$(first_row($rows, $v, $nv)),+]
    };
    (narrow, $rows:expr, $nv:literal, $list:tt) => {
        row_mask($rows, 0)
    };
}

macro_rules! tile_prefetch_column {
    ($cj:expr, $rows:expr, [$($v:literal)+]) => {{
        let cj = $cj.cast::<i8>();
        $( _mm_prefetch::<_MM_HINT_T0>(cj.wrapping_add(64 * $v)); )+
        _mm_prefetch::<_MM_HINT_T0>(cj.wrapping_add(8 * $rows - 1));
    }};
}

macro_rules! tile_prefetch {
    ($c:ident, $ldc:ident, $rows:expr, $list:tt, [$($j:literal)+]) => {
        $( tile_prefetch_column!($c.wrapping_offset($j * $ldc), $rows, $list); )+
    };
}

/// The rows of one column of `A`, one register for each index.
macro_rules! tile_load {
    (wide, $ap:ident, $edge:ident, [$($v:literal)+]) => {
        [$(_mm512_loadu_pd($ap.wrapping_add($edge[$v]))),+]
    };
    (narrow, $ap:ident, $edge:ident, $list:tt) => {
        [_mm512_maskz_loadu_pd($edge, $ap)]
    };
}

/// A number in every place of a register that holds rows of the tile. A `narrow` tile has
/// zero in the other places, where its loads leave zero too, so a product there is `0 * 0`
/// whatever the number is.
macro_rules! tile_factor {
    (wide, $edge:ident, $value:expr) => {
        _mm512_set1_pd($value)
    };
    (narrow, $edge:ident, $value:expr) => {
        _mm512_maskz_mov_pd($edge, _mm512_set1_pd($value))
    };
}

macro_rules! tile_column {
    ($acc:ident, $u:literal, $av:ident, $bj:expr, $j:literal, [$($v:literal)+]) => {{
        let bj = $bj;
        $(
            $acc[$u][$j][$v] = _mm512_fmadd_pd($av[$v], bj, $acc[$u][$j][$v]);
        )+
    }};
}

/// One step over `k` into the set `$u` of registers.
macro_rules! tile_step {
    ($kind:ident, $acc:ident, $u:literal, $ap:expr, $bp:expr, $b_col:ident, $edge:ident,
     $list:tt, [$($j:literal)+]) => {{
        let ap = $ap;
        let bp = $bp;
        let av = tile_load!($kind, ap, $edge, $list);
        $(
            tile_column!(
                $acc,
                $u,
                av,
                tile_factor!($kind, $edge, *bp.wrapping_offset($j * $b_col)),
                $j,
                $list
            );
        )+
    }};
}

macro_rules! tile_fold_column {
    ($acc:ident, $f:literal, $j:literal, [$($v:literal)+]) => {
        $( $acc[0][$j][$v] = _mm512_add_pd($acc[0][$j][$v], $acc[$f][$j][$v]); )+
    };
}

/// Adds the set `$f` of registers to the first set.
macro_rules! tile_fold {
    ($acc:ident, $f:literal, $list:tt, [$($j:literal)+]) => {
        $( tile_fold_column!($acc, $f, $j, $list); )+
    };
}

/// One column of `C` from the first set of registers. `$va` and `$vb` hold `alpha` and
/// `beta` as `tile_factor!` gives them.
///
/// A `wide` tile reads every register of the column before it writes one, because its last
/// register shares rows with the one before it.
macro_rules! tile_out_column {
    (wide, store, $acc:ident, $cj:expr, $edge:ident, $va:ident, $vb:ident, $j:literal,
     [$($v:literal)+]) => {{
        let cj = $cj;
        $(
            _mm512_storeu_pd(
                cj.wrapping_add($edge[$v]),
                _mm512_fmadd_pd($va, $acc[0][$j][$v], _mm512_setzero_pd()),
            );
        )+
    }};
    (wide, add, $acc:ident, $cj:expr, $edge:ident, $va:ident, $vb:ident, $j:literal,
     [$($v:literal)+]) => {{
        let cj = $cj;
        let sum = [$(
            _mm512_fmadd_pd(
                $va,
                $acc[0][$j][$v],
                _mm512_loadu_pd(cj.wrapping_add($edge[$v])),
            )
        ),+];
        $( _mm512_storeu_pd(cj.wrapping_add($edge[$v]), sum[$v]); )+
    }};
    (wide, scale, $acc:ident, $cj:expr, $edge:ident, $va:ident, $vb:ident, $j:literal,
     [$($v:literal)+]) => {{
        let cj = $cj;
        let sum = [$(
            _mm512_fmadd_pd(
                $vb,
                _mm512_loadu_pd(cj.wrapping_add($edge[$v])),
                _mm512_mul_pd($va, $acc[0][$j][$v]),
            )
        ),+];
        $( _mm512_storeu_pd(cj.wrapping_add($edge[$v]), sum[$v]); )+
    }};
    (narrow, store, $acc:ident, $cj:expr, $edge:ident, $va:ident, $vb:ident, $j:literal,
     $list:tt) => {{
        let cj = $cj;
        _mm512_mask_storeu_pd(
            cj,
            $edge,
            _mm512_fmadd_pd($va, $acc[0][$j][0], _mm512_setzero_pd()),
        );
    }};
    (narrow, add, $acc:ident, $cj:expr, $edge:ident, $va:ident, $vb:ident, $j:literal,
     $list:tt) => {{
        let cj = $cj;
        let old = _mm512_maskz_loadu_pd($edge, cj);
        _mm512_mask_storeu_pd(cj, $edge, _mm512_fmadd_pd($va, $acc[0][$j][0], old));
    }};
    (narrow, scale, $acc:ident, $cj:expr, $edge:ident, $va:ident, $vb:ident, $j:literal,
     $list:tt) => {{
        let cj = $cj;
        let old = _mm512_maskz_loadu_pd($edge, cj);
        let part = _mm512_mul_pd($va, $acc[0][$j][0]);
        _mm512_mask_storeu_pd(cj, $edge, _mm512_fmadd_pd($vb, old, part));
    }};
}

macro_rules! tile_out {
    ($kind:ident, $mode:ident, $acc:ident, $c:ident, $ldc:ident, $edge:ident, $va:ident,
     $vb:ident, $list:tt, [$($j:literal)+]) => {
        $(
            tile_out_column!(
                $kind,
                $mode,
                $acc,
                $c.wrapping_offset($j * $ldc),
                $edge,
                $va,
                $vb,
                $j,
                $list
            );
        )+
    };
}

/// Combines the first set of registers with `C`.
macro_rules! tile_finish {
    ($kind:ident, $acc:ident, $c:ident, $ldc:ident, $edge:ident, $alpha:ident, $beta:ident,
     $update:ident, $list:tt, $cols:tt) => {{
        let va = tile_factor!($kind, $edge, $alpha);
        let vb = tile_factor!($kind, $edge, $beta);
        match $update {
            Update::Store => {
                tile_out!($kind, store, $acc, $c, $ldc, $edge, va, vb, $list, $cols);
            }
            Update::Add => {
                tile_out!($kind, add, $acc, $c, $ldc, $edge, va, vb, $list, $cols);
            }
            Update::Scale => {
                tile_out!($kind, scale, $acc, $c, $ldc, $edge, va, vb, $list, $cols);
            }
        }
    }};
}

/// A tile kernel with `$nv` registers of rows, `$nn` columns and `$ns` sets of registers.
///
/// `$kind` is `wide` for two or three registers and `narrow` for one. `$list` holds the
/// indices below `$nv`, `$cols` those below `$nn`, the first bracket after `$ns` those
/// below `$ns` and the last bracket those from 1 below `$ns`.
macro_rules! tile {
    ($kind:ident, $name:ident, $nv:literal, $list:tt, $nn:literal, $cols:tt, $ns:literal,
     [$($u:literal)+], [$($f:literal)*]) => {
        #[target_feature(enable = "avx512f")]
        unsafe fn $name(
            k: usize,
            a: *const f64,
            a_step: isize,
            b: *const f64,
            b_col: isize,
            b_step: isize,
            c: *mut f64,
            ldc: isize,
            rows: usize,
            alpha: f64,
            beta: f64,
            update: Update,
        ) {
            // SAFETY: the caller upholds the contract of `Tile`, so every load and store
            // below stays on entries of the three matrices or is masked to them.
            unsafe {
                let edge = tile_edge!($kind, rows, $nv, $list);
                tile_prefetch!(c, ldc, rows, $list, $cols);
                let mut acc = [[[_mm512_setzero_pd(); $nv]; $nn]; $ns];
                let mut ap = a;
                let mut bp = b;
                let mut left = k;
                while left >= $ns {
                    $(
                        tile_step!(
                            $kind,
                            acc,
                            $u,
                            ap.wrapping_offset($u * a_step),
                            bp.wrapping_offset($u * b_step),
                            b_col,
                            edge,
                            $list,
                            $cols
                        );
                    )+
                    ap = ap.wrapping_offset($ns * a_step);
                    bp = bp.wrapping_offset($ns * b_step);
                    left -= $ns;
                }
                while left > 0 {
                    tile_step!($kind, acc, 0, ap, bp, b_col, edge, $list, $cols);
                    ap = ap.wrapping_offset(a_step);
                    bp = bp.wrapping_offset(b_step);
                    left -= 1;
                }
                $( tile_fold!(acc, $f, $list, $cols); )*
                tile_finish!($kind, acc, c, ldc, edge, alpha, beta, update, $list, $cols);
            }
        }
    };
}

tile!(wide, tile_3x8, 3, [0 1 2], 8, [0 1 2 3 4 5 6 7], 1, [0], []);
tile!(wide, tile_2x8, 2, [0 1], 8, [0 1 2 3 4 5 6 7], 1, [0], []);
tile!(narrow, tile_1x8, 1, [0], 8, [0 1 2 3 4 5 6 7], 1, [0], []);
tile!(wide, tile_3x4, 3, [0 1 2], 4, [0 1 2 3], 1, [0], []);
tile!(wide, tile_2x4, 2, [0 1], 4, [0 1 2 3], 1, [0], []);
tile!(narrow, tile_1x4, 1, [0], 4, [0 1 2 3], 2, [0 1], [1]);
tile!(wide, tile_3x2, 3, [0 1 2], 2, [0 1], 2, [0 1], [1]);
tile!(wide, tile_2x2, 2, [0 1], 2, [0 1], 2, [0 1], [1]);
tile!(narrow, tile_1x2, 1, [0], 2, [0 1], 4, [0 1 2 3], [1 2 3]);
tile!(wide, tile_3x1, 3, [0 1 2], 1, [0], 4, [0 1 2 3], [1 2 3]);
tile!(wide, tile_2x1, 2, [0 1], 1, [0], 4, [0 1 2 3], [1 2 3]);
tile!(narrow, tile_1x1, 1, [0], 1, [0], 8, [0 1 2 3 4 5 6 7], [1 2 3 4 5 6 7]);

/// The tile of 24 rows and 8 columns with the sum over `k` in assembly.
///
/// The registers `zmm8` to `zmm31` hold `C`, three for each column. `zmm0` to `zmm2` hold
/// the column of `A` and `zmm3` the number of `B`, so no multiply-add reads memory and a
/// step over `k` issues 11 loads for 24 multiply-adds.
///
/// The strides are scaled to bytes with wrapping arithmetic: a stride that no step takes,
/// such as the leading dimension of a matrix of one column, may be any number.
///
/// # Safety
///
/// As for [`Tile`], with `rows == 24`.
#[target_feature(enable = "avx512f")]
unsafe fn tile_3x8_asm(
    k: usize,
    a: *const f64,
    a_step: isize,
    b: *const f64,
    b_col: isize,
    b_step: isize,
    c: *mut f64,
    ldc: isize,
    rows: usize,
    alpha: f64,
    beta: f64,
    update: Update,
) {
    debug_assert!(rows == 24 && k >= 1);
    // SAFETY: the caller upholds the contract of `Tile` with 24 rows. The assembly reads
    // the 24 rows of `k` columns of `A` and the 8 columns of `k` rows of `B`, and writes
    // registers only.
    unsafe {
        let edge = [0_usize, 8, 16];
        tile_prefetch!(c, ldc, rows, [0 1 2], [0 1 2 3 4 5 6 7]);
        let (c00, c01, c02, c10, c11, c12, c20, c21, c22, c30, c31, c32): (
            __m512d,
            __m512d,
            __m512d,
            __m512d,
            __m512d,
            __m512d,
            __m512d,
            __m512d,
            __m512d,
            __m512d,
            __m512d,
            __m512d,
        );
        let (c40, c41, c42, c50, c51, c52, c60, c61, c62, c70, c71, c72): (
            __m512d,
            __m512d,
            __m512d,
            __m512d,
            __m512d,
            __m512d,
            __m512d,
            __m512d,
            __m512d,
            __m512d,
            __m512d,
            __m512d,
        );
        asm!(
            "vpxorq zmm8, zmm8, zmm8",
            "vpxorq zmm9, zmm9, zmm9",
            "vpxorq zmm10, zmm10, zmm10",
            "vpxorq zmm11, zmm11, zmm11",
            "vpxorq zmm12, zmm12, zmm12",
            "vpxorq zmm13, zmm13, zmm13",
            "vpxorq zmm14, zmm14, zmm14",
            "vpxorq zmm15, zmm15, zmm15",
            "vpxorq zmm16, zmm16, zmm16",
            "vpxorq zmm17, zmm17, zmm17",
            "vpxorq zmm18, zmm18, zmm18",
            "vpxorq zmm19, zmm19, zmm19",
            "vpxorq zmm20, zmm20, zmm20",
            "vpxorq zmm21, zmm21, zmm21",
            "vpxorq zmm22, zmm22, zmm22",
            "vpxorq zmm23, zmm23, zmm23",
            "vpxorq zmm24, zmm24, zmm24",
            "vpxorq zmm25, zmm25, zmm25",
            "vpxorq zmm26, zmm26, zmm26",
            "vpxorq zmm27, zmm27, zmm27",
            "vpxorq zmm28, zmm28, zmm28",
            "vpxorq zmm29, zmm29, zmm29",
            "vpxorq zmm30, zmm30, zmm30",
            "vpxorq zmm31, zmm31, zmm31",
            "2:",
            "vmovupd zmm0, zmmword ptr [{a}]",
            "vmovupd zmm1, zmmword ptr [{a} + 64]",
            "vmovupd zmm2, zmmword ptr [{a} + 128]",
            "vbroadcastsd zmm3, qword ptr [{b}]",
            "vfmadd231pd zmm8, zmm0, zmm3",
            "vfmadd231pd zmm9, zmm1, zmm3",
            "vfmadd231pd zmm10, zmm2, zmm3",
            "vbroadcastsd zmm3, qword ptr [{b} + {bs}]",
            "vfmadd231pd zmm11, zmm0, zmm3",
            "vfmadd231pd zmm12, zmm1, zmm3",
            "vfmadd231pd zmm13, zmm2, zmm3",
            "vbroadcastsd zmm3, qword ptr [{b} + 2*{bs}]",
            "vfmadd231pd zmm14, zmm0, zmm3",
            "vfmadd231pd zmm15, zmm1, zmm3",
            "vfmadd231pd zmm16, zmm2, zmm3",
            "vbroadcastsd zmm3, qword ptr [{b} + {bs3}]",
            "vfmadd231pd zmm17, zmm0, zmm3",
            "vfmadd231pd zmm18, zmm1, zmm3",
            "vfmadd231pd zmm19, zmm2, zmm3",
            "vbroadcastsd zmm3, qword ptr [{b} + 4*{bs}]",
            "vfmadd231pd zmm20, zmm0, zmm3",
            "vfmadd231pd zmm21, zmm1, zmm3",
            "vfmadd231pd zmm22, zmm2, zmm3",
            "vbroadcastsd zmm3, qword ptr [{b} + {bs5}]",
            "vfmadd231pd zmm23, zmm0, zmm3",
            "vfmadd231pd zmm24, zmm1, zmm3",
            "vfmadd231pd zmm25, zmm2, zmm3",
            "vbroadcastsd zmm3, qword ptr [{b} + 2*{bs3}]",
            "vfmadd231pd zmm26, zmm0, zmm3",
            "vfmadd231pd zmm27, zmm1, zmm3",
            "vfmadd231pd zmm28, zmm2, zmm3",
            "vbroadcastsd zmm3, qword ptr [{b} + {bs7}]",
            "vfmadd231pd zmm29, zmm0, zmm3",
            "vfmadd231pd zmm30, zmm1, zmm3",
            "vfmadd231pd zmm31, zmm2, zmm3",
            "add {a}, {a_step}",
            "add {b}, {b_step}",
            "dec {k}",
            "jnz 2b",
            a = inout(reg) a => _,
            b = inout(reg) b => _,
            k = inout(reg) k => _,
            a_step = in(reg) a_step.wrapping_mul(8),
            b_step = in(reg) b_step.wrapping_mul(8),
            bs = in(reg) b_col.wrapping_mul(8),
            bs3 = in(reg) b_col.wrapping_mul(24),
            bs5 = in(reg) b_col.wrapping_mul(40),
            bs7 = in(reg) b_col.wrapping_mul(56),
            out("zmm0") _,
            out("zmm1") _,
            out("zmm2") _,
            out("zmm3") _,
            out("zmm8") c00,
            out("zmm9") c01,
            out("zmm10") c02,
            out("zmm11") c10,
            out("zmm12") c11,
            out("zmm13") c12,
            out("zmm14") c20,
            out("zmm15") c21,
            out("zmm16") c22,
            out("zmm17") c30,
            out("zmm18") c31,
            out("zmm19") c32,
            out("zmm20") c40,
            out("zmm21") c41,
            out("zmm22") c42,
            out("zmm23") c50,
            out("zmm24") c51,
            out("zmm25") c52,
            out("zmm26") c60,
            out("zmm27") c61,
            out("zmm28") c62,
            out("zmm29") c70,
            out("zmm30") c71,
            out("zmm31") c72,
            options(nostack, readonly),
        );
        let acc = [[
            [c00, c01, c02],
            [c10, c11, c12],
            [c20, c21, c22],
            [c30, c31, c32],
            [c40, c41, c42],
            [c50, c51, c52],
            [c60, c61, c62],
            [c70, c71, c72],
        ]];
        tile_finish!(
            wide,
            acc,
            c,
            ldc,
            edge,
            alpha,
            beta,
            update,
            [0 1 2],
            [0 1 2 3 4 5 6 7]
        );
    }
}

/// The kernels by registers of rows, then by columns 1, 2, 4 and 8.
static TILES: [[Tile; 4]; 3] = [
    [tile_1x1, tile_1x2, tile_1x4, tile_1x8],
    [tile_2x1, tile_2x2, tile_2x4, tile_2x8],
    [tile_3x1, tile_3x2, tile_3x4, tile_3x8],
];

/// The width of the widest tile within `left` columns, and its place in a row of `TILES`.
#[inline(always)]
fn widest(left: usize) -> (usize, usize) {
    if left >= 8 {
        (8, 3)
    } else if left >= 4 {
        (4, 2)
    } else if left >= 2 {
        (2, 1)
    } else {
        (1, 0)
    }
}

/// The kernel for a tile of `rows` rows and the width of place `slot`.
#[inline(always)]
fn pick(rows: usize, slot: usize, asm: bool) -> Tile {
    if asm && rows == 24 && slot == 3 {
        tile_3x8_asm
    } else {
        TILES[rows.div_ceil(8) - 1][slot]
    }
}

/// The square of `width` rows and columns on the diagonal of a triangle of `C`.
///
/// A tile writes every entry of its rows and columns, and one triangle of this square does
/// not belong to the result. The tile therefore runs on a copy of the square, and the
/// entries of the triangle go back to `C`.
///
/// The copy holds each old entry of the triangle twice, at its place and at the mirror
/// image of its place. The operands are a matrix and its transpose, so the products of
/// entry `(i, j)` are those of entry `(j, i)` with their factors exchanged. An entry on the
/// other side of the diagonal therefore repeats the arithmetic of an entry of the
/// triangle, number for number, and raises no floating-point exception of its own.
///
/// The arguments are those of a [`Tile`] of `width` rows, with `c` at the entry on the
/// diagonal, and `slot` is the place of the width in a row of `TILES`.
///
/// # Safety
///
/// As for [`Tile`] with `width` rows, where `width` is 1, 2, 4 or 8, except that only the
/// triangle of the square at `c` is read and written. Entry `(p, j)` of `B` equals entry
/// `(j, p)` of `A`.
#[target_feature(enable = "avx512f")]
unsafe fn corner(
    lower: bool,
    width: usize,
    slot: usize,
    k: usize,
    a: *const f64,
    a_step: isize,
    b: *const f64,
    b_col: isize,
    b_step: isize,
    c: *mut f64,
    ldc: isize,
    alpha: f64,
    beta: f64,
    update: Update,
) {
    debug_assert!(width <= 8 && width == [1, 2, 4, 8][slot]);
    let mut square = [0.0_f64; 64];
    // The rows of column `j` of the square that lie in the triangle.
    let rows = |j: usize| if lower { j..width } else { 0..j + 1 };
    // SAFETY: the caller makes the triangle of the square at `c` readable and writable and
    // upholds the contract of the tile, which writes the 8 by 8 copy.
    unsafe {
        if update != Update::Store {
            for j in 0..width {
                for i in rows(j) {
                    let old = *c.wrapping_offset(i as isize + j as isize * ldc);
                    square[i + 8 * j] = old;
                    square[j + 8 * i] = old;
                }
            }
        }
        TILES[0][slot](
            k,
            a,
            a_step,
            b,
            b_col,
            b_step,
            square.as_mut_ptr(),
            8,
            width,
            alpha,
            beta,
            update,
        );
        for j in 0..width {
            for i in rows(j) {
                *c.wrapping_offset(i as isize + j as isize * ldc) = square[i + 8 * j];
            }
        }
    }
}

/// The transpose of eight registers of eight numbers each: place `r` of register `x` of
/// the result holds place `x` of register `r` of `$rows`.
macro_rules! transpose_registers {
    ($rows:ident) => {{
        let t0 = _mm512_unpacklo_pd($rows[0], $rows[1]);
        let t1 = _mm512_unpackhi_pd($rows[0], $rows[1]);
        let t2 = _mm512_unpacklo_pd($rows[2], $rows[3]);
        let t3 = _mm512_unpackhi_pd($rows[2], $rows[3]);
        let t4 = _mm512_unpacklo_pd($rows[4], $rows[5]);
        let t5 = _mm512_unpackhi_pd($rows[4], $rows[5]);
        let t6 = _mm512_unpacklo_pd($rows[6], $rows[7]);
        let t7 = _mm512_unpackhi_pd($rows[6], $rows[7]);
        let u0 = _mm512_shuffle_f64x2::<0x88>(t0, t2);
        let u1 = _mm512_shuffle_f64x2::<0xdd>(t0, t2);
        let u2 = _mm512_shuffle_f64x2::<0x88>(t1, t3);
        let u3 = _mm512_shuffle_f64x2::<0xdd>(t1, t3);
        let u4 = _mm512_shuffle_f64x2::<0x88>(t4, t6);
        let u5 = _mm512_shuffle_f64x2::<0xdd>(t4, t6);
        let u6 = _mm512_shuffle_f64x2::<0x88>(t5, t7);
        let u7 = _mm512_shuffle_f64x2::<0xdd>(t5, t7);
        [
            _mm512_shuffle_f64x2::<0x88>(u0, u4),
            _mm512_shuffle_f64x2::<0x88>(u2, u6),
            _mm512_shuffle_f64x2::<0x88>(u1, u5),
            _mm512_shuffle_f64x2::<0x88>(u3, u7),
            _mm512_shuffle_f64x2::<0xdd>(u0, u4),
            _mm512_shuffle_f64x2::<0xdd>(u2, u6),
            _mm512_shuffle_f64x2::<0xdd>(u1, u5),
            _mm512_shuffle_f64x2::<0xdd>(u3, u7),
        ]
    }};
}

/// Writes `dst[q * dst_step + r] = src[r * src_step + q]` for `r < 8` and `q < nq`, with
/// zero in place of the rows `r >= live`.
///
/// The eight runs of `src` are transposed eight columns at a time.
///
/// # Safety
///
/// The CPU has AVX-512F. The `nq` numbers of each of the first `live` runs are readable,
/// and the 8 numbers at each of the `nq` places of `dst` are writable.
#[target_feature(enable = "avx512f")]
unsafe fn transpose8(
    src: *const f64,
    src_step: isize,
    live: usize,
    nq: usize,
    dst: *mut f64,
    dst_step: usize,
) {
    // SAFETY: the loads are masked to the `nq` numbers of a live run, and the stores go to
    // the places of `dst` that the caller names.
    unsafe {
        let zero = _mm512_setzero_pd();
        let mut q = 0;
        while q < nq {
            let width = (nq - q).min(8);
            let run = row_mask(width, 0);
            let mut rows = [zero; 8];
            for (r, row) in rows.iter_mut().enumerate().take(live) {
                let at = src.wrapping_offset(r as isize * src_step).wrapping_add(q);
                *row = _mm512_maskz_loadu_pd(run, at);
            }
            let columns = transpose_registers!(rows);
            for (x, column) in columns.iter().enumerate().take(width) {
                _mm512_storeu_pd(dst.add((q + x) * dst_step), *column);
            }
            q += width;
        }
    }
}

/// Copies the rows `i0 .. i0 + mc` and the columns `p0 .. p0 + kc` of `a` to `dst` in
/// panels of 24 rows.
///
/// Panel `r` keeps entry `(24 r + i, p)` of the block at `r * 24 * kc + p * 24 + i`, and
/// zero for the rows past the block.
///
/// # Safety
///
/// The CPU has AVX-512F. The block of `a` is readable, and `dst` has room for
/// `mc.div_ceil(24) * 24 * kc` numbers. The columns or the rows of `a` are contiguous, as
/// in every view of a column-major matrix or of its transpose.
#[target_feature(enable = "avx512f")]
unsafe fn pack_a(a: View, i0: usize, mc: usize, p0: usize, kc: usize, dst: *mut f64) {
    let panels = mc.div_ceil(24);
    // SAFETY: every load is masked to the rows of the block, and every store is inside the
    // `panels * 24 * kc` numbers of `dst`.
    unsafe {
        if a.rs == 1 {
            // The columns are contiguous: one pass down each column.
            for p in 0..kc {
                let src = a.at(i0, p0 + p);
                let mut i = 0;
                for r in 0..panels {
                    let out = dst.add(r * 24 * kc + p * 24);
                    let rows = (mc - i).min(24);
                    if rows == 24 {
                        _mm512_storeu_pd(out, _mm512_loadu_pd(src.wrapping_add(i)));
                        _mm512_storeu_pd(out.add(8), _mm512_loadu_pd(src.wrapping_add(i + 8)));
                        _mm512_storeu_pd(out.add(16), _mm512_loadu_pd(src.wrapping_add(i + 16)));
                    } else {
                        for v in 0..3 {
                            let part = _mm512_maskz_loadu_pd(
                                row_mask(rows, v),
                                src.wrapping_add(i + 8 * v),
                            );
                            _mm512_storeu_pd(out.add(8 * v), part);
                        }
                    }
                    i += rows;
                }
            }
        } else {
            debug_assert_eq!(a.cs, 1);
            // The rows are contiguous: eight rows at a time are transposed.
            for r in 0..panels {
                for v in 0..3 {
                    let row = 24 * r + 8 * v;
                    let live = mc.saturating_sub(row).min(8);
                    transpose8(
                        a.at(i0 + row, p0),
                        a.rs,
                        live,
                        kc,
                        dst.add(r * 24 * kc + 8 * v),
                        24,
                    );
                }
            }
        }
    }
}

/// Copies the rows `p0 .. p0 + kc` and the columns `j0 .. j0 + nc` of `b` to `dst` in
/// panels of 8 columns.
///
/// Panel `g` keeps entry `(p, 8 g + j)` of the block at `g * kc * 8 + p * 8 + j`, and zero
/// for the columns past the block.
///
/// # Safety
///
/// The CPU has AVX-512F. The block of `b` is readable, and `dst` has room for
/// `nc.div_ceil(8) * 8 * kc` numbers. The columns or the rows of `b` are contiguous, as
/// in every view of a column-major matrix or of its transpose.
#[target_feature(enable = "avx512f")]
unsafe fn pack_b(b: View, p0: usize, kc: usize, j0: usize, nc: usize, dst: *mut f64) {
    let panels = nc.div_ceil(8);
    // SAFETY: every load is masked to the columns of the block, and every store is inside
    // the `panels * 8 * kc` numbers of `dst`.
    unsafe {
        if b.rs == 1 {
            // The columns are contiguous: eight columns at a time are transposed.
            for g in 0..panels {
                let live = (nc - 8 * g).min(8);
                transpose8(b.at(p0, j0 + 8 * g), b.cs, live, kc, dst.add(g * kc * 8), 8);
            }
        } else {
            debug_assert_eq!(b.cs, 1);
            // The rows are contiguous: one pass along each row.
            for p in 0..kc {
                let src = b.at(p0 + p, j0);
                for g in 0..panels {
                    let live = (nc - 8 * g).min(8);
                    let part = _mm512_maskz_loadu_pd(row_mask(live, 0), src.wrapping_add(8 * g));
                    _mm512_storeu_pd(dst.add(g * kc * 8 + p * 8), part);
                }
            }
        }
    }
}

/// The product of operands where they lie, on one part of `C`. The columns of `a` are
/// contiguous.
///
/// # Safety
///
/// As for [`gemm`], with `a.rs == 1`. For a triangle `m == n`, and only that triangle of `C`
/// is writable.
#[target_feature(enable = "avx512f")]
unsafe fn unpacked(
    part: Part,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: View,
    b: View,
    beta: f64,
    c: *mut f64,
    ldc: isize,
    update: Update,
    asm: bool,
) {
    debug_assert!(part == Part::All || m == n);
    let mut j = 0;
    while j < n {
        let (width, slot) = widest(n - j);
        let bj = b.at(0, j);
        let cj = c.wrapping_offset(j as isize * ldc);
        // The rows of these columns that tiles write in place. In a triangle the rows
        // `j .. j + width` are the square on the diagonal.
        let (first, last) = match part {
            Part::All => (0, m),
            Part::Lower => (j + width, m),
            Part::Upper => (0, j),
        };
        if part != Part::All {
            // SAFETY: the square of the rows and columns `j .. j + width` lies on the
            // diagonal of `C`, and its rows of `A` and columns of `B` lie in the operands.
            unsafe {
                corner(
                    part == Part::Lower,
                    width,
                    slot,
                    k,
                    a.at(j, 0),
                    a.cs,
                    bj,
                    b.cs,
                    b.rs,
                    cj.wrapping_add(j),
                    ldc,
                    alpha,
                    beta,
                    update,
                );
            }
        }
        let mut i = first;
        while i < last {
            let rows = (last - i).min(24);
            // SAFETY: the tile covers rows `i .. i + rows` and columns `j .. j + width`,
            // which lie inside the three matrices and inside the part of `C`.
            unsafe {
                pick(rows, slot, asm)(
                    k,
                    a.at(i, 0),
                    a.cs,
                    bj,
                    b.cs,
                    b.rs,
                    cj.wrapping_add(i),
                    ldc,
                    rows,
                    alpha,
                    beta,
                    update,
                );
            }
            i += rows;
        }
        j += width;
    }
}

/// The product of a packed block of `A` with `mc` rows and a packed block of `B` with `nc`
/// columns, both with `kc` columns of `A`, on one part of `C`.
///
/// The block starts at row `row0` and column `col0` of `C` as a whole, which decides the
/// entries of a triangle.
///
/// # Safety
///
/// The CPU has AVX-512F. `kc >= 1`. `ap` and `bp` hold the panels that [`pack_a`] and
/// [`pack_b`] write for these sizes, and the entries of the part in the `mc` by `nc` matrix
/// at `c` are writable. For a triangle `row0` is a multiple of 24 and `col0` one of 8, and
/// a block that ends before the last row of `C` has a multiple of 24 rows.
#[target_feature(enable = "avx512f")]
unsafe fn macro_kernel(
    part: Part,
    row0: usize,
    col0: usize,
    mc: usize,
    nc: usize,
    kc: usize,
    alpha: f64,
    ap: *const f64,
    bp: *const f64,
    beta: f64,
    c: *mut f64,
    ldc: isize,
    update: Update,
    asm: bool,
) {
    debug_assert!(kc >= 1);
    debug_assert!(part == Part::All || (row0.is_multiple_of(24) && col0.is_multiple_of(8)));
    let mut jr = 0;
    while jr < nc {
        let cols = (nc - jr).min(8);
        // SAFETY: panel `jr / 8` of `B` lies inside the packed block.
        let panel_b = unsafe { bp.add(jr / 8 * kc * 8) };
        let mut j0 = 0;
        while j0 < cols {
            let (width, slot) = widest(cols - j0);
            let cj = c.wrapping_offset((jr + j0) as isize * ldc);
            // The first column of the tiles in `C` as a whole, and the rows of the block
            // that tiles write in place: all of them, those below the square on the
            // diagonal, or those above it.
            let col = col0 + jr + j0;
            let (first, last) = match part {
                Part::All => (0, mc),
                Part::Lower => ((col + width).saturating_sub(row0).min(mc), mc),
                Part::Upper => (0, col.saturating_sub(row0).min(mc)),
            };
            if part != Part::All && col >= row0 && col < row0 + mc {
                // The square on the diagonal starts at row `at` of the block. Its rows lie
                // in one group of eight, so they lie in one panel of `A` and in the block.
                let at = col - row0;
                debug_assert!(at % 24 + width <= 24 && at + width <= mc);
                // SAFETY: the rows `at .. at + width` lie inside one panel of the packed
                // block, and the square lies on the diagonal of `C`.
                unsafe {
                    corner(
                        part == Part::Lower,
                        width,
                        slot,
                        kc,
                        ap.add(at / 24 * kc * 24 + at % 24),
                        24,
                        panel_b.add(j0),
                        1,
                        8,
                        cj.wrapping_add(at),
                        ldc,
                        alpha,
                        beta,
                        update,
                    );
                }
            }
            let mut ir = first;
            while ir < last {
                // A tile stays inside one panel of 24 rows.
                let rows = (last - ir).min(24 - ir % 24);
                // SAFETY: the rows `ir .. ir + rows` lie inside panel `ir / 24` of the
                // packed block, and the tile covers these rows and the columns
                // `jr + j0 .. jr + j0 + width`, which lie in the part of `C`.
                unsafe {
                    pick(rows, slot, asm)(
                        kc,
                        ap.add(ir / 24 * kc * 24 + ir % 24),
                        24,
                        panel_b.add(j0),
                        1,
                        8,
                        cj.wrapping_add(ir),
                        ldc,
                        rows,
                        alpha,
                        beta,
                        update,
                    );
                }
                ir += rows;
            }
            j0 += width;
        }
        jr += 8;
    }
}

/// The common length of the fewest blocks of at most `cap` that cover `len`, rounded up to
/// a multiple of `unit`. `cap` is a multiple of `unit`.
fn balanced(len: usize, cap: usize, unit: usize) -> usize {
    let blocks = len.div_ceil(cap);
    (len.div_ceil(blocks).div_ceil(unit) * unit).min(cap)
}

/// The product through packed blocks, on one part of `C`, with `alpha` on the finished
/// sum of every entry.
///
/// One pass over the columns of `A` multiplies its finished sum by `alpha`. Several passes
/// each add `alpha` times the sum of their own products. That equals `alpha` times the
/// finished sum for an `alpha` of 1 or -1, where no product with `alpha` rounds or
/// overflows, and for no other `alpha`: an infinite `alpha` times a pass whose sum is zero
/// is a NaN where the finished sum is not zero. For another `alpha` the passes therefore
/// run with an `alpha` of 1, and `alpha` multiplies what they leave. With `beta == 0` they
/// leave it in `C`. Otherwise they leave the sums of some columns at a time in a buffer of
/// about [`SLAB`] numbers.
///
/// # Safety
///
/// As for [`gemm`]. For a triangle `m == n`, and only that triangle of `C` is writable.
#[target_feature(enable = "avx512f")]
unsafe fn packed(
    part: Part,
    tuning: &GemmTuning,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: View,
    b: View,
    beta: f64,
    c: *mut f64,
    ldc: isize,
    update: Update,
    buffers: &mut Buffers,
) {
    if k <= tuning.kc || alpha == 1.0 || alpha == -1.0 {
        // SAFETY: the caller upholds the contract of the passes.
        unsafe {
            passes(
                part, tuning, m, n, k, alpha, a, b, beta, c, ldc, update, buffers,
            )
        };
        return;
    }
    if update == Update::Store {
        // SAFETY: the caller upholds the contract of the passes, and every entry of the
        // part holds its sum when they end.
        unsafe {
            passes(
                part,
                tuning,
                m,
                n,
                k,
                1.0,
                a,
                b,
                0.0,
                c,
                ldc,
                Update::Store,
                buffers,
            );
            for j in 0..n {
                for i in part.rows(m, j) {
                    let at = c.wrapping_offset(i as isize + j as isize * ldc);
                    *at = alpha.mul_add(*at, 0.0);
                }
            }
        }
        return;
    }
    // Whole groups of eight columns, so that the tiles of a slab are those of the columns
    // in one product.
    let width = (SLAB / m / 8 * 8).max(8);
    let mut sums = alloc::vec![0.0_f64; m * width.min(n)];
    let mut j0 = 0;
    while j0 < n {
        let w = (n - j0).min(width);
        // The rows of these columns that hold an entry of the part.
        let (r0, r1) = match part {
            Part::All => (0, m),
            Part::Lower => (j0, m),
            Part::Upper => (0, j0 + w),
        };
        let rows = r1 - r0;
        // SAFETY: the rows `r0 .. r1` of `a` and the columns `j0 .. j0 + w` of `b` lie in
        // the operands, `sums` holds `rows * w` numbers, and the entries of the part in
        // these columns lie in the rows `r0 .. r1`.
        unsafe {
            passes(
                Part::All,
                tuning,
                rows,
                w,
                k,
                1.0,
                View {
                    ptr: a.at(r0, 0),
                    ..a
                },
                View {
                    ptr: b.at(0, j0),
                    ..b
                },
                0.0,
                sums.as_mut_ptr(),
                rows as isize,
                Update::Store,
                buffers,
            );
            for j in 0..w {
                for i in part.rows(m, j0 + j) {
                    let sum = sums[i - r0 + j * rows];
                    let at = c.wrapping_offset(i as isize + (j0 + j) as isize * ldc);
                    *at = if update == Update::Add {
                        alpha.mul_add(sum, *at)
                    } else {
                        beta.mul_add(*at, alpha * sum)
                    };
                }
            }
        }
        j0 += w;
    }
}

/// The passes of the product through packed blocks, on one part of `C`. Each pass over at
/// most `tuning.kc` columns of `A` adds `alpha` times the sum of its products.
///
/// # Safety
///
/// As for [`gemm`]. For a triangle `m == n`, and only that triangle of `C` is writable.
#[target_feature(enable = "avx512f")]
unsafe fn passes(
    part: Part,
    tuning: &GemmTuning,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: View,
    b: View,
    beta: f64,
    c: *mut f64,
    ldc: isize,
    update: Update,
    buffers: &mut Buffers,
) {
    debug_assert!(tuning.kc >= 1 && tuning.mc >= 24 && tuning.nc >= 8);
    debug_assert!(tuning.mc.is_multiple_of(24) && tuning.nc.is_multiple_of(8));
    let kb = balanced(k, tuning.kc, 1);
    let mb = balanced(m, tuning.mc, 24);
    let nb = balanced(n, tuning.nc, 8);
    let (ap, bp) = buffers.ensure(mb * kb, nb * kb);
    let mut jc = 0;
    while jc < n {
        let nc = (n - jc).min(nb);
        let mut pc = 0;
        while pc < k {
            let kc = (k - pc).min(kb);
            // The first pass over `k` applies `beta`. The later ones add to its result.
            let (pass_update, pass_beta) = if pc == 0 {
                (update, beta)
            } else {
                (Update::Add, 1.0)
            };
            // SAFETY: the block of `b` lies inside the matrix, and `bp` has room for
            // `nb * kb` numbers, where `nb` is a multiple of 8.
            unsafe { pack_b(b, pc, kc, jc, nc, bp) };
            let mut ic = 0;
            while ic < m {
                let mc = (m - ic).min(mb);
                // Whether the block holds an entry of the part: a row at or below one of
                // its columns for the lower triangle, at or above one for the upper.
                let wanted = match part {
                    Part::All => true,
                    Part::Lower => ic + mc > jc,
                    Part::Upper => ic < jc + nc,
                };
                if !wanted {
                    ic += mc;
                    continue;
                }
                // SAFETY: the block of `a` lies inside the matrix, `ap` has room for
                // `mb * kb` numbers, where `mb` is a multiple of 24, and the block of `c`
                // lies inside the matrix. `ic` is a multiple of `mb` and `jc` one of `nb`,
                // which is a multiple of 8.
                unsafe {
                    pack_a(a, ic, mc, pc, kc, ap);
                    macro_kernel(
                        part,
                        ic,
                        jc,
                        mc,
                        nc,
                        kc,
                        alpha,
                        ap,
                        bp,
                        pass_beta,
                        c.wrapping_offset(ic as isize + jc as isize * ldc),
                        ldc,
                        pass_update,
                        tuning.asm,
                    );
                }
                ic += mc;
            }
            pc += kc;
        }
        jc += nc;
    }
}

/// `C <- alpha * A * B + beta * C` with AVX-512.
///
/// # Safety
///
/// The CPU has AVX-512F. `m`, `n` and `k` are at least 1. The `m` by `k` view `a` and the
/// `k` by `n` view `b` are readable. The `m` by `n` matrix at `c` with leading dimension
/// `ldc` is writable and overlaps neither. `tuning` is normalized.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn gemm(
    tuning: &GemmTuning,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: View,
    b: View,
    beta: f64,
    c: *mut f64,
    ldc: isize,
) {
    let update = Update::of(beta);
    let small = a.rs == 1
        && m.saturating_mul(k) <= tuning.unpacked
        && k.saturating_mul(n) <= tuning.unpacked;
    // SAFETY: the caller upholds the contract above, which is that of both paths.
    unsafe {
        if small {
            unpacked(
                Part::All,
                m,
                n,
                k,
                alpha,
                a,
                b,
                beta,
                c,
                ldc,
                update,
                tuning.asm,
            );
        } else {
            with_buffers(|buffers| {
                packed(
                    Part::All,
                    tuning,
                    m,
                    n,
                    k,
                    alpha,
                    a,
                    b,
                    beta,
                    c,
                    ldc,
                    update,
                    buffers,
                );
            });
        }
    }
}

/// `C <- alpha * A * A^T + beta * C` on one triangle of the square `C` of order `n` with
/// AVX-512, where `a` is the `n` by `k` view of `A` and `b` the `k` by `n` view of its
/// transpose.
///
/// # Safety
///
/// The CPU has AVX-512F. `n` and `k` are at least 1. Both views are readable. The triangle
/// of the order `n` matrix at `c` with leading dimension `ldc` is writable and overlaps
/// neither view, and the other triangle is neither read nor written. `tuning` is
/// normalized.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn syrk(
    tuning: &GemmTuning,
    lower: bool,
    n: usize,
    k: usize,
    alpha: f64,
    a: View,
    b: View,
    beta: f64,
    c: *mut f64,
    ldc: isize,
) {
    let update = Update::of(beta);
    let part = if lower { Part::Lower } else { Part::Upper };
    let small = a.rs == 1 && n.saturating_mul(k) <= tuning.unpacked;
    // SAFETY: the caller upholds the contract above, which is that of both paths.
    unsafe {
        if small {
            unpacked(part, n, n, k, alpha, a, b, beta, c, ldc, update, tuning.asm);
        } else {
            with_buffers(|buffers| {
                packed(
                    part, tuning, n, n, k, alpha, a, b, beta, c, ldc, update, buffers,
                );
            });
        }
    }
}

// The kernels of the triangular solve read the tiles and the macros above.
pub(super) mod triangular;

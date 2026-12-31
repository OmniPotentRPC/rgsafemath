// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Products of `u8` matrices modulo a number up to 256, on AVX-512 VNNI and AVX2.
//!
//! B is packed once per block of [`BLOCK`] rows, in vectors that hold a few rows of each column.
//! A word of A then meets one such vector in one instruction, and a tile sums several rows of A
//! against several vectors at once. Every sum is an exact integer, so the order does not matter.

use crate::shared::{for_rows, threads};
use alloc::{vec, vec::Vec};
use core::arch::x86_64::*;

/// Rows of B in one block, a multiple of 4. One output grows by less than `2^28` in it.
const BLOCK: usize = 4096;

/// Blocks between two reductions. Eight of them and a reduced value stay under `2^32`.
const LAZY: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Isa {
    Vnni,
    Avx2,
}

/// The instruction set for these products, if the CPU has one.
pub(crate) fn isa() -> Option<Isa> {
    if std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vnni")
    {
        return Some(Isa::Vnni);
    }
    std::is_x86_feature_detected!("avx2").then_some(Isa::Avx2)
}

/// One product. `out` starts as zeros, and tasks write disjoint rectangles of it.
struct Product<'a> {
    a: &'a [u8],
    b: &'a [u8],
    k: usize,
    n: usize,
    modulus: u32,
    out: *mut u32,
}

// Safety: tasks share `out` only through disjoint rectangles.
unsafe impl Sync for Product<'_> {}

/// `x mod p` for each value, with `p` from 2 to 256.
#[inline(always)]
fn reduce(xs: &mut [u32], p: u32) {
    // The quotient from this reciprocal is exact or one too small.
    let inverse = (1u64 << 32) / u64::from(p);
    for x in xs {
        let q = ((u64::from(*x) * inverse) >> 32) as u32;
        let r = x.wrapping_sub(q.wrapping_mul(p));
        *x = r.min(r.wrapping_sub(p));
    }
}

/// The rectangle and the tile of one instruction set.
///
/// `$group` bytes of A make one 32-bit word. `$pack` writes `$group` rows of `$lanes` columns
/// into one vector. A tile has up to `$high` rows and `$wide` vectors.
macro_rules! kernel {
    (
        $rectangle:ident, $tile:ident, $feature:literal, $vec:ty, $lanes:literal, $group:literal,
        $high:literal, $wide:literal, $word:expr, $pack:ident, $load:ident, $store:ident,
        $set1:ident, $zero:ident, $bias:literal, $add:expr, [$(($r:literal, $c:literal)),*]
    ) => {
        /// Rows `i0..i0 + rows` and columns `j0..j0 + cols` of the product.
        ///
        /// # Safety
        ///
        /// The CPU has the named features, and no other task writes this rectangle.
        #[target_feature(enable = $feature)]
        unsafe fn $rectangle(
            product: &Product<'_>, i0: usize, rows: usize, j0: usize, cols: usize,
        ) {
            const BYTES: usize = size_of::<$vec>();
            let Product { a, b, k, n, modulus, out } = *product;
            let most = k.min(BLOCK).div_ceil($group);
            let mut words = vec![0u32; rows * most];
            let mut sums = vec![0u32; rows];
            let mut panel = vec![0u8; most * BYTES * cols.div_ceil($lanes).min($wide)];
            for (block, t0) in (0..k).step_by(BLOCK).enumerate() {
                let len = (k - t0).min(BLOCK);
                let groups = len.div_ceil($group);
                for (i, (words, sum)) in words.chunks_exact_mut(groups).zip(&mut sums).enumerate() {
                    let row = &a[(i0 + i) * k + t0..][..len];
                    *sum = row.iter().map(|&x| u32::from(x)).sum();
                    let (whole, tail) = row.as_chunks::<$group>();
                    for (word, x) in words.iter_mut().zip(whole) {
                        *word = $word(x);
                    }
                    if !tail.is_empty() {
                        let mut last = [0; $group];
                        last[..tail.len()].copy_from_slice(tail);
                        words[groups - 1] = $word(&last);
                    }
                }
                for j in (j0..j0 + cols).step_by($lanes * $wide) {
                    let width = (j0 + cols - j).min($lanes * $wide);
                    let vectors = width.div_ceil($lanes);
                    for (g, group) in panel[..groups * vectors * BYTES]
                        .chunks_exact_mut(vectors * BYTES)
                        .enumerate()
                    {
                        for (v, to) in group.as_chunks_mut::<BYTES>().0.iter_mut().enumerate() {
                            let mut from = [[0u8; $lanes]; $group];
                            for (r, from) in from.iter_mut().enumerate() {
                                let t = g * $group + r;
                                if t < len {
                                    let row = &b[(t0 + t) * n + j + v * $lanes..];
                                    if width - v * $lanes >= $lanes {
                                        from.copy_from_slice(&row[..$lanes]);
                                    } else {
                                        let part = width - v * $lanes;
                                        from[..part].copy_from_slice(&row[..part]);
                                    }
                                }
                            }
                            $pack(&from, to);
                        }
                    }
                    for i in (0..rows).step_by($high) {
                        let high = (rows - i).min($high);
                        let (words, sums) = (&words[i * groups..], &sums[i..]);
                        // Safety: the rectangle lies in `out`.
                        unsafe {
                            let out = out.add((i0 + i) * n + j);
                            match (high, vectors) {
                                $(($r, $c) => $tile::<$r, $c>(
                                    words, groups, &panel, sums, out, n, width,
                                ),)*
                                _ => unreachable!(),
                            }
                        }
                    }
                }
                if block % LAZY == LAZY - 1 || t0 + len == k {
                    for i in i0..i0 + rows {
                        // Safety: one row of the rectangle.
                        let row = unsafe { core::slice::from_raw_parts_mut(out.add(i * n + j0), cols) };
                        reduce(row, modulus);
                    }
                }
            }
        }

        /// Add `R` rows of words against `C` vectors per group to `width` columns of `out`.
        ///
        /// # Safety
        ///
        /// The CPU has the named features. `words` holds `R` rows of `groups`, `panel` holds
        /// `groups * C` vectors, and `out` holds `R` rows of `width` at stride `ldc`.
        #[target_feature(enable = $feature)]
        unsafe fn $tile<const R: usize, const C: usize>(
            words: &[u32], groups: usize, panel: &[u8], sums: &[u32], out: *mut u32, ldc: usize,
            width: usize,
        ) {
            assert!(words.len() >= R * groups && panel.len() >= groups * C * size_of::<$vec>());
            let (words, panel) = (words.as_ptr(), panel.as_ptr().cast::<$vec>());
            let mut acc = [[$zero(); C]; R];
            for g in 0..groups {
                let mut b = [$zero(); C];
                for (v, b) in b.iter_mut().enumerate() {
                    // Safety: checked above.
                    *b = unsafe { $load(panel.add(g * C + v)) };
                }
                for (r, acc) in acc.iter_mut().enumerate() {
                    // Safety: checked above.
                    let a = $set1(unsafe { *words.add(r * groups + g) } as i32);
                    for (acc, b) in acc.iter_mut().zip(b) {
                        *acc = $add(*acc, a, b);
                    }
                }
            }
            for (r, acc) in acc.iter().enumerate() {
                let mut lanes = [[0u32; $lanes]; C];
                for (lanes, acc) in lanes.iter_mut().zip(acc) {
                    // Safety: the array holds one vector.
                    unsafe { $store(lanes.as_mut_ptr().cast(), *acc) };
                }
                // Safety: the caller's promise.
                let row = unsafe { core::slice::from_raw_parts_mut(out.add(r * ldc), width) };
                for (out, lane) in row.iter_mut().zip(lanes.as_flattened()) {
                    *out = out.wrapping_add(*lane).wrapping_add($bias * sums[r]);
                }
            }
        }
    };
}

/// Four rows of 16 columns, one column in each 32-bit lane, less 128 so that they are signed.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn pack_vnni(from: &[[u8; 16]; 4], to: &mut [u8; 64]) {
    let row = |r: usize| {
        // Safety: 16 bytes.
        unsafe { _mm_loadu_si128(from[r].as_ptr().cast()) }
    };
    let (low, high) = (
        _mm_unpacklo_epi8(row(0), row(1)),
        _mm_unpackhi_epi8(row(0), row(1)),
    );
    let (low2, high2) = (
        _mm_unpacklo_epi8(row(2), row(3)),
        _mm_unpackhi_epi8(row(2), row(3)),
    );
    let parts = [
        _mm_unpacklo_epi16(low, low2),
        _mm_unpackhi_epi16(low, low2),
        _mm_unpacklo_epi16(high, high2),
        _mm_unpackhi_epi16(high, high2),
    ];
    for (to, part) in to.as_chunks_mut::<16>().0.iter_mut().zip(parts) {
        // Safety: 16 bytes.
        unsafe {
            _mm_storeu_si128(
                to.as_mut_ptr().cast(),
                _mm_xor_si128(part, _mm_set1_epi8(-128)),
            )
        };
    }
}

/// Two rows of eight columns, one column in each 32-bit lane, as 16-bit values.
#[target_feature(enable = "avx2")]
fn pack_avx2(from: &[[u8; 8]; 2], to: &mut [u8; 32]) {
    // Safety: eight bytes in, 32 out.
    unsafe {
        let row = |r: usize| _mm_loadl_epi64(from[r].as_ptr().cast());
        let wide = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(row(0), row(1)));
        _mm256_storeu_si256(to.as_mut_ptr().cast(), wide);
    }
}

kernel!(
    rectangle_vnni,
    tile_vnni,
    "avx512f,avx512bw,avx512vnni",
    __m512i,
    16,
    4,
    8,
    3,
    |x: &[u8; 4]| u32::from_le_bytes(*x),
    pack_vnni,
    _mm512_loadu_si512,
    _mm512_storeu_si512,
    _mm512_set1_epi32,
    _mm512_setzero_si512,
    128,
    |sum, a, b| _mm512_dpbusd_epi32(sum, a, b),
    [
        (8, 3),
        (7, 3),
        (6, 3),
        (5, 3),
        (4, 3),
        (3, 3),
        (2, 3),
        (1, 3),
        (8, 2),
        (7, 2),
        (6, 2),
        (5, 2),
        (4, 2),
        (3, 2),
        (2, 2),
        (1, 2),
        (8, 1),
        (7, 1),
        (6, 1),
        (5, 1),
        (4, 1),
        (3, 1),
        (2, 1),
        (1, 1)
    ]
);

kernel!(
    rectangle_avx2,
    tile_avx2,
    "avx2",
    __m256i,
    8,
    2,
    4,
    2,
    |x: &[u8; 2]| u32::from(x[0]) | u32::from(x[1]) << 16,
    pack_avx2,
    _mm256_loadu_si256,
    _mm256_storeu_si256,
    _mm256_set1_epi32,
    _mm256_setzero_si256,
    0,
    |sum, a, b| _mm256_add_epi32(sum, _mm256_madd_epi16(a, b)),
    [
        (4, 2),
        (3, 2),
        (2, 2),
        (1, 2),
        (4, 1),
        (3, 1),
        (2, 1),
        (1, 1)
    ]
);

/// `A * B` modulo `modulus`, which is 2 to 256. The caller checked the lengths.
#[inline(never)]
pub(crate) fn gemm(
    isa: Isa,
    a: &[u8],
    b: &[u8],
    m: usize,
    k: usize,
    n: usize,
    modulus: u32,
) -> Vec<u32> {
    let mut out = vec![0; m * n];
    let product = Product {
        a,
        b,
        k,
        n,
        modulus,
        out: out.as_mut_ptr(),
    };
    let run = |i0: usize, rows: usize, j0: usize, cols: usize| {
        // Safety: `isa` was detected, and the callers below cover `out` once.
        unsafe {
            match isa {
                Isa::Vnni => rectangle_vnni(&product, i0, rows, j0, cols),
                Isa::Avx2 => rectangle_avx2(&product, i0, rows, j0, cols),
            }
        }
    };
    // Expected nanoseconds for a byte of B, and for an output and a product of whole vectors.
    let ns = (k * n) as f64 * 0.1 + (m * n.next_multiple_of(16)) as f64 * (1.0 + 0.008 * k as f64);
    // Columns split first, because each task packs the B of its own columns.
    let tasks = match threads(ns) {
        1 => 1,
        threads => 2 * threads,
    };
    let cols = n.div_ceil(tasks).next_multiple_of(48);
    let across = n.div_ceil(cols);
    let rows = m.div_ceil(tasks.div_ceil(across)).next_multiple_of(8);
    let mut cells = vec![(); m.div_ceil(rows) * across];
    for_rows(
        &mut cells,
        1,
        ns,
        || (),
        |(), cell, _| {
            let (i0, j0) = (cell / across * rows, cell % across * cols);
            run(i0, rows.min(m - i0), j0, cols.min(n - j0));
        },
    );
    out
}

// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Compensated products, dots and sums of half-precision values on AVX-512F and AVX2.
//!
//! The canonical result is one [`Sum2`] chain per output. A half has few significant bits, so
//! every product is a multiple of a unit that the smallest operand sets. Two facts follow.
//!
//! - A plain sum of products is exact while it stays below `2^53` units. [`Span::run`] is the
//!   number of steps for which that holds.
//! - While the errors that the chain collects stay below `2^53` units too, the chain holds the
//!   exact sum, and its value is that sum rounded once. Every other exact way gives those bits.
//!
//! So a tile adds up to `run` products without compensation and then adds that part to its
//! `Sum2` pair. Operands with an infinity, a NaN or too wide a range take the chain itself,
//! several outputs side by side.

use alloc::vec;
use core::arch::x86_64::*;

use crate::eft::{Sum2, isa_flags, running_nan};
use crate::half::{Half, product};
use crate::shared::for_rows;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Isa {
    Avx512,
    Avx2,
}

/// The instruction set for these kernels, if the CPU has one.
pub(crate) fn isa() -> Option<Isa> {
    #[cfg(test)]
    if let Some(isa) = tests::ISA.get() {
        return isa;
    }
    let isa = isa_flags();
    if isa.avx512f {
        Some(Isa::Avx512)
    } else if isa.avx2 && isa.fma {
        Some(Isa::Avx2)
    } else {
        None
    }
}

/// Vectors of columns in one panel of B.
const WIDE: usize = 2;
/// Every integer up to here is an `f64`.
const EXACT: f64 = 9_007_199_254_740_992.0;
/// Shorter runs than this leave the work to the chain.
const LEAST: usize = 8;
/// With a run of `LEAST`, the errors of this many steps stay below `2^53` units.
const LONGEST: usize = 1 << 27;

/// The largest magnitude among some halves, and the unit that all of them are multiples of.
#[derive(Clone, Copy)]
struct Span {
    high: f64,
    unit: f64,
}

impl Span {
    const ONE: Self = Self {
        high: 1.0,
        unit: 1.0,
    };

    /// `None` with an infinity or a NaN.
    ///
    /// A function of its own for AVX2. AVX-512F has no 16-bit operations, so the compiler would
    /// split its vectors for each step.
    #[target_feature(enable = "avx2")]
    #[inline(never)]
    fn of<'a, H: Half>(parts: impl Iterator<Item = &'a [u16]>) -> Option<Self> {
        // Without the sign, the bits order as the magnitudes do. A zero wraps to the largest.
        let (mut high, mut low) = (0, u16::MAX);
        for part in parts {
            for &x in part {
                let x = x << 1;
                high = high.max(x);
                low = low.min(x.wrapping_sub(1));
            }
        }
        let (high, low) = (high >> 1, low / 2 + 1);
        if high == 0 {
            return Some(Self::ONE);
        }
        let power = |x: f64| f64::from_bits(x.to_bits() & (0x7ff << 52));
        let high = H::widen(high);
        // The lowest bit of the smallest number, which is no less than the least subnormal.
        let epsilon = 1.0 / (1 << H::FRACTION) as f64;
        let unit = (power(H::widen(low)) * epsilon).max(H::widen(1));
        high.is_finite().then_some(Self { high, unit })
    }

    /// Steps of a product of the two for which a plain sum is exact. Zero sends `k` steps to the
    /// chain.
    #[inline]
    fn run(a: Option<Self>, b: Option<Self>, k: usize) -> usize {
        let (Some(a), Some(b)) = (a, b) else { return 0 };
        let run = (EXACT * a.unit * b.unit / (a.high * b.high)) as usize;
        if run < LEAST || k > LONGEST {
            0
        } else {
            run.min(k)
        }
    }

    /// Whether plain sums of up to `part` products each hold no error, and the chain of all `k`
    /// products holds their exact sum.
    #[inline]
    fn exact(a: Self, b: Self, k: usize, part: usize) -> bool {
        let (high, unit) = (a.high * b.high, a.unit * b.unit);
        let k = k as f64;
        part as f64 * high <= EXACT * unit && k * k * high <= EXACT * EXACT * unit
    }
}

macro_rules! kernels {
    (
        $tile:ident, $exact:ident, $rows:ident, $columns:ident, $dot:ident, $flush:ident, $vec:ty, $feature:literal, $lanes:literal, $load:ident,
        $store:ident, $set1:ident, $zero:ident, $add:ident, $sub:ident, $fmadd:ident, $fmsub:ident
    ) => {
        /// The chains of `R` rows of A and one panel of B. Writes `width` columns of each row.
        ///
        /// # Safety
        ///
        /// The CPU has the named features, and `out` holds `R` rows of `width` at stride `n`.
        #[target_feature(enable = $feature)]
        unsafe fn $tile<const R: usize>(
            a: &[f64],
            panel: &[f64],
            k: usize,
            out: *mut f64,
            n: usize,
            width: usize,
        ) {
            const PANEL: usize = $lanes * WIDE;
            assert!(a.len() >= R * k && panel.len() >= k * PANEL);
            let mut sum = [[$zero(); WIDE]; R];
            let mut comp = [[$zero(); WIDE]; R];
            for t in 0..k {
                let mut b = [$zero(); WIDE];
                for (v, b) in b.iter_mut().enumerate() {
                    // Safety: checked above.
                    *b = unsafe { $load(panel.as_ptr().add(t * PANEL + v * $lanes)) };
                }
                for r in 0..R {
                    // Safety: checked above.
                    let x = $set1(unsafe { *a.get_unchecked(r * k + t) });
                    for v in 0..WIDE {
                        // The product is exact, so the fused forms are the `two_sum` of it.
                        let p = sum[r][v];
                        let s = $fmadd(x, b[v], p);
                        let z = $sub(s, p);
                        let q = $add($sub(p, $sub(s, z)), $fmsub(x, b[v], z));
                        comp[r][v] = $add(comp[r][v], q);
                        sum[r][v] = s;
                    }
                }
            }
            for r in 0..R {
                let (mut p, mut c) = ([0.0; PANEL], [0.0; PANEL]);
                for v in 0..WIDE {
                    // Safety: both arrays hold `WIDE` vectors.
                    unsafe {
                        $store(p.as_mut_ptr().add(v * $lanes), sum[r][v]);
                        $store(c.as_mut_ptr().add(v * $lanes), comp[r][v]);
                    }
                }
                for (j, (p, c)) in p.into_iter().zip(c).enumerate().take(width) {
                    let mut value = Sum2::from_parts(p, c).value();
                    if value.is_nan() {
                        // A sum of two NaNs has the payload of either, so take the first one.
                        let b = panel[j..].iter().step_by(PANEL);
                        value = running_nan(
                            a[r * k..][..k].iter().zip(b).map(|(&a, &b)| product(a, b)),
                        );
                    }
                    // Safety: the caller's promise.
                    unsafe { *out.add(r * n + j) = value };
                }
            }
        }

        /// As the other tile, for a `run` from [`Span::run`].
        ///
        /// # Safety
        ///
        /// As for the other tile.
        #[target_feature(enable = $feature)]
        unsafe fn $exact<const R: usize>(
            a: &[f64],
            panel: &[f64],
            k: usize,
            run: usize,
            out: *mut f64,
            n: usize,
            width: usize,
        ) {
            const PANEL: usize = $lanes * WIDE;
            assert!(a.len() >= R * k && panel.len() >= k * PANEL);
            let mut sum = [[[0.0; PANEL]; 2]; R];
            let mut from = 0;
            while from < k {
                let to = k.min(from + run);
                let mut part = [[$zero(); WIDE]; R];
                for t in from..to {
                    let mut b = [$zero(); WIDE];
                    for (v, b) in b.iter_mut().enumerate() {
                        // Safety: checked above.
                        *b = unsafe { $load(panel.as_ptr().add(t * PANEL + v * $lanes)) };
                    }
                    for r in 0..R {
                        // Safety: checked above.
                        let x = $set1(unsafe { *a.get_unchecked(r * k + t) });
                        for v in 0..WIDE {
                            part[r][v] = $fmadd(x, b[v], part[r][v]);
                        }
                    }
                }
                for ([sum, comp], part) in sum.iter_mut().zip(&part) {
                    for v in 0..WIDE {
                        // Safety: both arrays hold `WIDE` vectors.
                        unsafe {
                            let (at, to) = (sum.as_mut_ptr().add(v * $lanes), v * $lanes);
                            let p = $load(at);
                            let s = $add(p, part[v]);
                            let z = $sub(s, p);
                            let q = $add($sub(p, $sub(s, z)), $sub(part[v], z));
                            $store(at, s);
                            let at = comp.as_mut_ptr().add(to);
                            $store(at, $add($load(at), q));
                        }
                    }
                }
                from = to;
            }
            for (r, [sum, comp]) in sum.iter().enumerate() {
                for j in 0..width {
                    // Safety: the caller's promise.
                    unsafe { *out.add(r * n + j) = sum[j] + comp[j] };
                }
            }
        }

        /// Widen `rows` rows of A.
        #[target_feature(enable = $feature)]
        fn $rows<H: Half>(from: &[u16], to: &mut [f64]) -> Option<Span> {
            H::widen_all(from, to);
            Span::of::<H>(core::iter::once(from))
        }

        /// Widen the columns of B from `j` into one panel.
        #[target_feature(enable = $feature)]
        fn $columns<H: Half>(b: &[u16], n: usize, j: usize, to: &mut [f64]) -> Option<Span> {
            const PANEL: usize = $lanes * WIDE;
            if n - j >= PANEL {
                for (from, to) in b.chunks_exact(n).zip(to.chunks_exact_mut(PANEL)) {
                    // A constant length keeps the loop in vectors.
                    H::widen_all(&from[j..][..PANEL], to);
                }
                Span::of::<H>(b.chunks_exact(n).map(|row| &row[j..][..PANEL]))
            } else {
                let mut part = vec![0; to.len()];
                for (from, to) in b.chunks_exact(n).zip(part.chunks_exact_mut(PANEL)) {
                    to[..n - j].copy_from_slice(&from[j..]);
                }
                $rows::<H>(&part, to)
            }
        }

        /// See [`dot`].
        #[target_feature(enable = $feature)]
        fn $dot<H: Half>(a: &[u16], b: Option<&[u16]>) -> Option<f64> {
            const PART: usize = 128;
            const WAYS: usize = 4;
            /// Parts that the vectors add before the chain takes their lanes.
            const PARTS: usize = 4;
            // The first values tell most of the ranges that are too wide.
            for len in [a.len().min(PART / 4), a.len()] {
                let one = Span::of::<H>(core::iter::once(&a[..len]));
                let two = b.map_or(Some(Span::ONE), |b| {
                    Span::of::<H>(core::iter::once(&b[..len]))
                });
                let (Some(one), Some(two)) = (one, two) else {
                    // The chain would end in the plain sum as well, which stops at a NaN.
                    let term = |t: usize| {
                        let x = H::widen(a[t]);
                        b.map_or(x, |b| product(x, H::widen(b[t])))
                    };
                    return Some(running_nan((0..a.len()).map(term)));
                };
                if !Span::exact(one, two, a.len(), PARTS * PART / ($lanes * WAYS)) {
                    return None;
                }
            }
            let (mut terms, mut other) = ([0.0; PART], [0.0; PART]);
            let mut sums = [$zero(); WAYS];
            let mut chain = Sum2::new();
            for (at, a) in a.chunks(PART).enumerate() {
                H::widen_all(a, &mut terms);
                if let Some(b) = b {
                    // The product of two halves is exact in `binary64`.
                    H::widen_all(&b[at * PART..][..a.len()], &mut other);
                    terms.iter_mut().zip(&other).for_each(|(x, y)| *x *= y);
                }
                terms[a.len()..].fill(0.0);
                for four in terms.chunks_exact($lanes * WAYS) {
                    for (v, sum) in sums.iter_mut().enumerate() {
                        // Safety: `four` holds `WAYS` vectors.
                        *sum = $add(*sum, unsafe { $load(four.as_ptr().add(v * $lanes)) });
                    }
                }
                if at % PARTS == PARTS - 1 {
                    $flush(&mut sums, &mut chain);
                }
            }
            $flush(&mut sums, &mut chain);
            Some(chain.value())
        }

        /// Add every lane of `sums` to `chain`, and start from zero again.
        #[target_feature(enable = $feature)]
        fn $flush<const WAYS: usize>(sums: &mut [$vec; WAYS], chain: &mut Sum2) {
            for sum in sums {
                let mut lanes = [0.0; $lanes];
                // Safety: the array holds one vector.
                unsafe { $store(lanes.as_mut_ptr(), *sum) };
                lanes.into_iter().for_each(|x| chain.step(x));
                *sum = $zero();
            }
        }
    };
}

kernels!(
    tile_avx512,
    exact_avx512,
    rows_avx512,
    columns_avx512,
    dot_avx512,
    flush_avx512,
    __m512d,
    "avx512f",
    8,
    _mm512_loadu_pd,
    _mm512_storeu_pd,
    _mm512_set1_pd,
    _mm512_setzero_pd,
    _mm512_add_pd,
    _mm512_sub_pd,
    _mm512_fmadd_pd,
    _mm512_fmsub_pd
);
kernels!(
    tile_avx2,
    exact_avx2,
    rows_avx2,
    columns_avx2,
    dot_avx2,
    flush_avx2,
    __m256d,
    "avx2,fma",
    4,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_set1_pd,
    _mm256_setzero_pd,
    _mm256_add_pd,
    _mm256_sub_pd,
    _mm256_fmadd_pd,
    _mm256_fmsub_pd
);

/// The chain of `a`, or of its products with `b`, which is as long. `None` if the range is too wide
/// for a plain sum, so that only the chain itself gives its value.
pub(crate) fn dot<H: Half>(isa: Isa, a: &[u16], b: Option<&[u16]>) -> Option<f64> {
    // Safety: `isa` was detected.
    unsafe {
        match isa {
            Isa::Avx512 => dot_avx512::<H>(a, b),
            Isa::Avx2 => dot_avx2::<H>(a, b),
        }
    }
}

/// One tile, `rows` rows of A by one panel of B.
///
/// # Safety
///
/// As for the tiles, on `isa`.
#[allow(clippy::too_many_arguments)]
unsafe fn cell(
    isa: Isa,
    rows: usize,
    a: &[f64],
    b: &[f64],
    k: usize,
    run: usize,
    out: *mut f64,
    n: usize,
    width: usize,
) {
    macro_rules! pick {
        ($exact:ident, $tile:ident, $high:literal, [$($rows:literal)*], [$($few:literal)*]) => {
            if run > 0 {
                match rows {
                    $($rows => unsafe { $exact::<$rows>(a, b, k, run, out, n, width) },)*
                    _ => unreachable!(),
                }
            } else {
                for i in (0..rows).step_by($high) {
                    let (a, out) = (&a[i * k..], unsafe { out.add(i * n) });
                    match rows - i {
                        $($few => unsafe { $tile::<$few>(a, b, k, out, n, width) },)*
                        _ => unsafe { $tile::<$high>(a, b, k, out, n, width) },
                    }
                }
            }
        };
    }
    match isa {
        Isa::Avx512 => {
            pick!(exact_avx512, tile_avx512, 6, [1 2 3 4 5 6 7 8 9 10 11 12], [1 2 3 4 5]);
        }
        Isa::Avx2 => pick!(exact_avx2, tile_avx2, 2, [1 2 3 4], [1]),
    }
}

/// Where the tasks of one loop write. They own disjoint parts.
struct Shared(*mut f64);
// Safety: as above.
unsafe impl Sync for Shared {}
impl Shared {
    /// # Safety
    ///
    /// The offset is inside the buffer.
    unsafe fn at(&self, offset: usize) -> *mut f64 {
        // Safety: the caller's promise.
        unsafe { self.0.add(offset) }
    }
}

/// `C = A * B` with one [`Sum2`] chain per output.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm<H: Half>(
    isa: Isa,
    a: &[u16],
    b: &[u16],
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f64],
) {
    assert!(a.len() == m * k && b.len() == k * n && out.len() == m * n);
    if m == 0 || n == 0 || k == 0 {
        out.fill(0.0);
        return;
    }
    let (high, panel) = match isa {
        Isa::Avx512 => (12, 8 * WIDE),
        Isa::Avx2 => (4, 4 * WIDE),
    };
    let (down, across) = (m.div_ceil(high), n.div_ceil(panel));
    let mut rows = vec![0.0; m * k];
    // Columns past `n` stay zero, and no tile writes them.
    let mut panels = vec![0.0; k * panel * across];
    let (mut a_spans, mut b_spans) = (vec![None; down], vec![None; across]);
    // Expected nanoseconds for a value to widen, and for a product.
    let (widen_ns, product_ns) = (0.3, 0.06);

    let to = Shared(rows.as_mut_ptr());
    let ns = widen_ns * a.len() as f64;
    for_rows(
        &mut a_spans,
        1,
        ns,
        || (),
        |(), i, span| {
            let from = &a[i * high * k..a.len().min((i + 1) * high * k)];
            // Safety: each task has rows of its own, and `isa` was detected.
            span[0] = unsafe {
                let to = core::slice::from_raw_parts_mut(to.at(i * high * k), from.len());
                match isa {
                    Isa::Avx512 => rows_avx512::<H>(from, to),
                    Isa::Avx2 => rows_avx2::<H>(from, to),
                }
            };
        },
    );
    let to = Shared(panels.as_mut_ptr());
    let ns = widen_ns * b.len() as f64;
    for_rows(
        &mut b_spans,
        1,
        ns,
        || (),
        |(), j, span| {
            // Safety: each task has a panel of its own, and `isa` was detected.
            span[0] = unsafe {
                let to = core::slice::from_raw_parts_mut(to.at(j * k * panel), k * panel);
                match isa {
                    Isa::Avx512 => columns_avx512::<H>(b, n, j * panel, to),
                    Isa::Avx2 => columns_avx2::<H>(b, n, j * panel, to),
                }
            };
        },
    );

    let out = Shared(out.as_mut_ptr());
    let ns = (m * n) as f64 * (2.0 + product_ns * k as f64);
    for_rows(
        &mut vec![(); down * across],
        1,
        ns,
        || (),
        |(), at, _| {
            let (i, j) = (at % down, at / down);
            let steps = Span::run(a_spans[i], b_spans[j], k);
            let (a, b) = (&rows[i * high * k..], &panels[j * k * panel..]);
            let (i, j) = (i * high, j * panel);
            let (rows, width) = (high.min(m - i), panel.min(n - j));
            // Safety: the cells are disjoint rectangles of `out`, and `isa` was detected.
            unsafe { cell(isa, rows, a, b, k, steps, out.at(i * n + j), n, width) };
        },
    );
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use core::cell::Cell;

    std::thread_local! {
        /// What [`isa`] returns on this thread, if a test has set it.
        pub(super) static ISA: Cell<Option<Option<Isa>>> = const { Cell::new(None) };
    }

    /// Runs `body` on each instruction set of this CPU, and on the portable path.
    pub(crate) fn with_isa(mut body: impl FnMut(Option<Isa>)) {
        let flags = isa_flags();
        let sets = [
            (true, None),
            (flags.avx2 && flags.fma, Some(Isa::Avx2)),
            (flags.avx512f, Some(Isa::Avx512)),
        ];
        for (_, isa) in sets.into_iter().filter(|set| set.0) {
            ISA.set(Some(isa));
            body(isa);
        }
        ISA.set(None);
    }
}

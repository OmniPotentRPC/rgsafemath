// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Binary128 matrix-vector and matrix-matrix products.
//!
//! Storage is row-major.
//! A blocked product keeps a 32 KiB panel of `A` beside a 32 KiB panel of `B`.
//! It applies the fused multiply-add in `k` order and matches the unblocked bits.
//! A thread owns only the rows it writes.
//! Column tiles are not padded out to the kernel width.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use super::reduce::{self, ReproDot};
use super::round::{self, Class, RoundMode, classify};
use super::sched;
use super::u256::U256;
use super::{Acc, Binary128, Binary128Error, Binary128Opts, Block};
use crate::environment::in_default;

const MR: usize = 4;
const NR: usize = 4;
const MC: usize = 16;
const KC: usize = 128;
const NC: usize = 16;

/// `y = A x` with `A` stored row-major as `m` rows of `k`.
pub fn gemv(
    a: &[Binary128],
    m: usize,
    k: usize,
    x: &[Binary128],
    y: &mut [Binary128],
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    let mk = m.checked_mul(k).ok_or(Binary128Error::Shape)?;
    if a.len() < mk || x.len() < k || y.len() < m {
        return Err(Binary128Error::Shape);
    }
    if m == 0 {
        return Ok(());
    }
    let part = |lo: usize, hi: usize, rows: &mut [Binary128]| {
        let mut repro = ReproDot::new();
        for i in lo..hi {
            rows[i - lo] = row_dot(&a[i * k..(i + 1) * k], x, 1, k, opts, &mut repro);
        }
    };
    // Approximate operations use binary64 numbers.
    in_default(|| sched::for_rows(m, 1, opts.threads, y, part));
    fence(opts);
    Ok(())
}

/// `C = A B`. `A` is `m` by `k`, `B` is `k` by `n`, and `C` is `m` by `n`.
#[allow(clippy::too_many_arguments)]
pub fn gemm(
    a: &[Binary128],
    b: &[Binary128],
    c: &mut [Binary128],
    m: usize,
    n: usize,
    k: usize,
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    let mk = m.checked_mul(k).ok_or(Binary128Error::Shape)?;
    let kn = k.checked_mul(n).ok_or(Binary128Error::Shape)?;
    let mn = m.checked_mul(n).ok_or(Binary128Error::Shape)?;
    if a.len() < mk || b.len() < kn || c.len() < mn {
        return Err(Binary128Error::Shape);
    }
    // Approximate operations use binary64 numbers.
    in_default(|| product(a, b, &mut c[..mn], m, n, k, opts));
    fence(opts);
    Ok(())
}

/// [`gemm`] of matrices with enough entries.
fn product(
    a: &[Binary128],
    b: &[Binary128],
    c: &mut [Binary128],
    m: usize,
    n: usize,
    k: usize,
    opts: Binary128Opts,
) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        return c.fill(Binary128::ZERO);
    }
    if opts.accumulate == Acc::Reproducible as u32 {
        // Blocked reproducible products pack `B` by columns and keep each
        // output exact. The unblocked option keeps the strided triple loop.
        // A product that does not fit in memory stays strided as well.
        if opts.block != Block::Unblocked as u32 && n.saturating_mul(k) <= (1 << 20) {
            let mut columns = vec![Binary128::ZERO; n * k];
            for j in 0..n {
                for p in 0..k {
                    columns[j * k + p] = b[p * n + j];
                }
            }
            let unit = unit_signed(a, m, k) && unit_signed(&columns, n, k);
            sched::for_rows(m, n, opts.threads, c, |lo, hi, rows| {
                repro_rows(
                    &a[lo * k..hi * k],
                    &columns,
                    rows,
                    hi - lo,
                    n,
                    k,
                    opts,
                    unit,
                );
            });
        } else {
            sched::for_rows(m, n, opts.threads, c, |lo, hi, rows| {
                unblocked(&a[lo * k..hi * k], b, rows, hi - lo, n, k, opts);
            });
        }
        return;
    }
    if opts.accumulate == Acc::Plain as u32
        && opts.arith == 0
        && opts.block != Block::Unblocked as u32
        && let Some(columns) = packed_columns(a, b, m, n, k)
    {
        sched::for_rows(m, n, opts.threads, c, |lo, hi, rows| {
            plain_rows(&a[lo * k..hi * k], &columns, rows, hi - lo, n, k, opts);
        });
        return;
    }
    if opts.accumulate == Acc::Plain as u32
        && opts.arith == 0
        && opts.block != Block::Unblocked as u32
        && finite_columns(a, b, c, m, n, k, opts)
    {
        return;
    }
    sched::for_rows(m, n, opts.threads, c, |lo, hi, rows| {
        let a_rows = &a[lo * k..hi * k];
        let rows_n = hi - lo;
        if opts.block == Block::Unblocked as u32 {
            unblocked(a_rows, b, rows, rows_n, n, k, opts);
        } else {
            blocked(a_rows, b, rows, rows_n, n, k, opts);
        }
    });
}

fn row_dot(
    row: &[Binary128],
    y: &[Binary128],
    stride: usize,
    len: usize,
    opts: Binary128Opts,
    repro: &mut ReproDot,
) -> Binary128 {
    if opts.accumulate == Acc::Reproducible as u32 {
        repro.eval(row, y, stride, len, opts)
    } else {
        reduce::dot_strided(row, y, stride, len, opts)
    }
}

/// Column-major copy of `B` for the x86_64 short dot with `std`.
/// The short dot needs BMI2 and `k` of at most 1024.
/// Every entry is at least 1 and below 2.
/// Other builds and other inputs return `None`.
#[allow(clippy::needless_return)]
fn packed_columns(
    a: &[Binary128],
    b: &[Binary128],
    rows: usize,
    n: usize,
    k: usize,
) -> Option<alloc::vec::Vec<Binary128>> {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if !bmi2_ready() || k > 1024 || !unit_matrix(a, rows, k, b, n) {
            return None;
        }
        let mut columns = vec![Binary128::ZERO; n * k];
        for j in 0..n {
            for p in 0..k {
                columns[j * k + p] = b[p * n + j];
            }
        }
        return Some(columns);
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        let _ = (a, b, rows, n, k);
        None
    }
}

/// One sequential chain per output, over a column-major `B` already packed.
fn plain_rows(
    a: &[Binary128],
    columns: &[Binary128],
    c: &mut [Binary128],
    rows: usize,
    n: usize,
    k: usize,
    opts: Binary128Opts,
) {
    // A panel of 16 columns of `B` is 16 * k * 16 bytes, 256 KiB at k = 1024.
    // The panel is reused across every row.
    // Each output stays one chain along k.
    let mut panel = wide_plain_panels(a, columns, c, rows, n, k, opts);
    while panel < n {
        let panel_end = (panel + 16).min(n);
        for i in 0..rows {
            let row = &a[i * k..(i + 1) * k];
            let mut j = panel;
            #[cfg(target_arch = "x86_64")]
            while j + 4 <= panel_end {
                prefetch_columns(columns, j + 4, n, k, opts);
                let cols = [
                    &columns[j * k..(j + 1) * k],
                    &columns[(j + 1) * k..(j + 2) * k],
                    &columns[(j + 2) * k..(j + 3) * k],
                    &columns[(j + 3) * k..(j + 4) * k],
                ];
                let Some(values) = (unsafe { super::arith::dot4_unit(row, cols) }) else {
                    break;
                };
                for (jj, value) in values.into_iter().enumerate() {
                    store(&mut c[i * n + j + jj], value, opts.streaming != 0);
                }
                j += 4;
            }
            while j < panel_end {
                prefetch_columns(columns, j + 1, n, k, opts);
                let column = &columns[j * k..(j + 1) * k];
                #[cfg(target_arch = "x86_64")]
                let value = unsafe { super::arith::dot_unpacked(row, column) }
                    .unwrap_or_else(|| plain_dot(row, column, 1, k, opts));
                // `dot_unpacked` is x86_64. Other targets call `plain_dot`.
                #[cfg(not(target_arch = "x86_64"))]
                let value = plain_dot(row, column, 1, k, opts);
                store(&mut c[i * n + j], value, opts.streaming != 0);
                j += 1;
            }
        }
        panel = panel_end;
    }
}

/// AVX-512 panels of eight columns. Returns the first column still to be done.
#[allow(clippy::needless_return)]
fn wide_plain_panels(
    a: &[Binary128],
    columns: &[Binary128],
    c: &mut [Binary128],
    rows: usize,
    n: usize,
    k: usize,
    opts: Binary128Opts,
) -> usize {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if !super::dot_x86::ifma_ready() {
            return 0;
        }
        let mut j = 0;
        let mut packed = vec![Binary128::ZERO; k * 8];
        while j + 8 <= n {
            for lane in 0..8 {
                let col = &columns[(j + lane) * k..(j + lane + 1) * k];
                for p in 0..k {
                    packed[p * 8 + lane] = col[p];
                }
            }
            let mut i = 0;
            while i < rows {
                let nrows = (rows - i).min(4);
                let row0 = &a[i * k..(i + 1) * k];
                let row1 = if nrows > 1 {
                    &a[(i + 1) * k..(i + 2) * k]
                } else {
                    row0
                };
                let row2 = if nrows > 2 {
                    &a[(i + 2) * k..(i + 3) * k]
                } else {
                    row0
                };
                let row3 = if nrows > 3 {
                    &a[(i + 3) * k..(i + 4) * k]
                } else {
                    row0
                };
                let Some(got) =
                    super::dot_x86::tile_unit_plain([row0, row1, row2, row3], &packed, k, nrows)
                else {
                    return j;
                };
                for r in 0..nrows {
                    for lane in 0..8 {
                        store(
                            &mut c[(i + r) * n + j + lane],
                            got[r][lane],
                            opts.streaming != 0,
                        );
                    }
                }
                i += nrows;
            }
            j += 8;
        }
        return j;
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        let _ = (a, columns, c, rows, n, k, opts);
        0
    }
}

/// Exact outputs over a column-major `B`. Panels stay inside the real column count.
#[allow(clippy::too_many_arguments)]
fn repro_rows(
    a: &[Binary128],
    columns: &[Binary128],
    c: &mut [Binary128],
    rows: usize,
    n: usize,
    k: usize,
    opts: Binary128Opts,
    unit: bool,
) {
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    let (_, panel) = (unit, 0);
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    let mut panel = 0;
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if unit && super::dot_x86::ifma_ready() {
        // The sample reads the columns in place. The panel copy is allocated
        // only once a panel fits the unit product. A wide panel takes the
        // exact dots, and the next panel is still offered to unit IFMA.
        let mut packed: Vec<Binary128> = Vec::new();
        while panel + 8 <= n {
            let mut wide =
                rows > 0 && super::dot_x86::columns_span_exceeds(&a[..k], &columns[panel * k..], k);
            if !wide {
                if packed.is_empty() {
                    packed = vec![Binary128::ZERO; k * 8];
                }
                for lane in 0..8 {
                    let col = &columns[(panel + lane) * k..(panel + lane + 1) * k];
                    for p in 0..k {
                        packed[p * 8 + lane] = col[p];
                    }
                }
                for i in 0..rows {
                    let row = &a[i * k..(i + 1) * k];
                    let Some(accs) = super::dot_x86::accum_unit_packed(row, &packed, k) else {
                        wide = true;
                        break;
                    };
                    for lane in 0..8 {
                        let value = super::dot_x86::round_wide(accs[lane], reduce_mode(opts));
                        store(&mut c[i * n + panel + lane], value, opts.streaming != 0);
                    }
                }
            }
            if wide {
                repro_exact_columns(a, columns, c, rows, n, k, panel, panel + 8, opts);
            }
            panel += 8;
        }
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if super::dot_x86::ifma_ready() {
        // The sample reads the columns in place. The panel copy is allocated
        // only once a panel fits the window. A wide panel takes the exact
        // dots, and the next panel is still offered to IFMA.
        let mut packed: Vec<Binary128> = Vec::new();
        while panel + 8 <= n {
            let mut wide =
                rows > 0 && super::dot_x86::columns_span_exceeds(&a[..k], &columns[panel * k..], k);
            if !wide {
                if packed.is_empty() {
                    packed = vec![Binary128::ZERO; k * 8];
                }
                for lane in 0..8 {
                    let col = &columns[(panel + lane) * k..(panel + lane + 1) * k];
                    for p in 0..k {
                        packed[p * 8 + lane] = col[p];
                    }
                }
                for i in 0..rows {
                    let row = &a[i * k..(i + 1) * k];
                    let Some(spans) = super::dot_x86::accum_span_packed(row, &packed, k) else {
                        wide = true;
                        break;
                    };
                    for lane in 0..8 {
                        let value = super::dot_x86::round_anchored(
                            spans[lane].acc,
                            spans[lane].anchor,
                            reduce_mode(opts),
                        );
                        store(&mut c[i * n + panel + lane], value, opts.streaming != 0);
                    }
                }
            }
            if wide {
                repro_exact_columns(a, columns, c, rows, n, k, panel, panel + 8, opts);
            }
            panel += 8;
        }
    }
    repro_exact_columns(a, columns, c, rows, n, k, panel, n, opts);
}

/// Exact outputs for columns `from..to` of a column-major `B`.
#[allow(clippy::too_many_arguments)]
fn max_exp(values: &[Binary128]) -> i32 {
    let mut max_e = 0i32;
    for v in values {
        let e = ((v.hi >> 48) & 0x7fff) as i32;
        if e > max_e {
            max_e = e;
        }
    }
    max_e
}

/// True when some pair of entries can reach the binary128 overflow threshold.
/// Two normals overflow only when their biased exponents sum to at least 49150.
fn exponents_may_overflow(a: &[Binary128], b: &[Binary128]) -> bool {
    max_exp(a).saturating_add(max_exp(b)) >= 49_150
}

fn column_maxes(columns: &[Binary128], n: usize, k: usize) -> alloc::vec::Vec<i32> {
    let mut out = alloc::vec::Vec::with_capacity(n);
    for j in 0..n {
        let start = j.saturating_mul(k);
        out.push(max_exp(&columns[start..start + k]));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn repro_exact_columns(
    a: &[Binary128],
    columns: &[Binary128],
    c: &mut [Binary128],
    rows: usize,
    n: usize,
    k: usize,
    from: usize,
    to: usize,
    opts: Binary128Opts,
) {
    let may = exponents_may_overflow(a, columns);
    let col_max = if may {
        column_maxes(columns, n, k)
    } else {
        alloc::vec::Vec::new()
    };
    let mut panel = from;
    while panel < to {
        let panel_end = (panel + 16).min(to);
        for i in 0..rows {
            let row = &a[i * k..(i + 1) * k];
            let row_max = if may { max_exp(row) } else { 0 };
            let mut j = panel;
            while j + 4 <= panel_end {
                prefetch_columns(columns, j + 4, n, k, opts);
                if may {
                    let mut overs = [None; 4];
                    let mut any = false;
                    for jj in 0..4 {
                        if row_max.saturating_add(col_max[j + jj]) < 49_150 {
                            continue;
                        }
                        let col = &columns[(j + jj) * k..(j + jj + 1) * k];
                        if let Some(value) = super::reduce::nonnegative_overflow(row, col, opts) {
                            overs[jj] = Some(value);
                            any = true;
                        }
                    }
                    if any {
                        for jj in 0..4 {
                            let value = if let Some(value) = overs[jj] {
                                value
                            } else {
                                let col = &columns[(j + jj) * k..(j + jj + 1) * k];
                                super::reduce::dot_one(row, col, 1, k, opts)
                            };
                            store(&mut c[i * n + j + jj], value, opts.streaming != 0);
                        }
                        j += 4;
                        continue;
                    }
                }
                let cols = [
                    &columns[j * k..(j + 1) * k],
                    &columns[(j + 1) * k..(j + 2) * k],
                    &columns[(j + 2) * k..(j + 3) * k],
                    &columns[(j + 3) * k..(j + 4) * k],
                ];
                let values = super::reduce::dot4_exact(row, cols, opts);
                for (jj, value) in values.into_iter().enumerate() {
                    store(&mut c[i * n + j + jj], value, opts.streaming != 0);
                }
                j += 4;
            }
            while j < panel_end {
                prefetch_columns(columns, j + 1, n, k, opts);
                let column = &columns[j * k..(j + 1) * k];
                let value = if may && row_max.saturating_add(col_max[j]) >= 49_150 {
                    super::reduce::nonnegative_overflow(row, column, opts)
                        .unwrap_or_else(|| super::reduce::dot_one(row, column, 1, k, opts))
                } else {
                    super::reduce::dot_one(row, column, 1, k, opts)
                };
                store(&mut c[i * n + j], value, opts.streaming != 0);
                j += 1;
            }
        }
        panel = panel_end;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn reduce_mode(opts: Binary128Opts) -> super::round::RoundMode {
    if opts.arith == super::Arith::TowardZero as u32 {
        super::round::RoundMode::TowardZero
    } else {
        super::round::RoundMode::NearestEven
    }
}

#[allow(clippy::needless_return)]
fn unit_signed(values: &[Binary128], rows: usize, k: usize) -> bool {
    let count = rows.saturating_mul(k);
    if values.len() < count {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        return super::dot_x86::all_unit_binade(&values[..count]);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = values;
        false
    }
}

/// Plain product of finite normals. Eight columns share one IFMA product.
/// `false` leaves the general kernel to handle subnormals and specials.
#[allow(clippy::needless_return)]
fn finite_columns(
    a: &[Binary128],
    b: &[Binary128],
    c: &mut [Binary128],
    m: usize,
    n: usize,
    k: usize,
    opts: Binary128Opts,
) -> bool {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if !super::dot_x86::ifma_ready() || n.saturating_mul(k) > (1 << 20) {
            return false;
        }
        let count_a = m.saturating_mul(k);
        let count_b = n.saturating_mul(k);
        if a.len() < count_a || b.len() < count_b {
            return false;
        }
        let Some((min_a, max_a)) = normal_exp_bounds(&a[..count_a]) else {
            return false;
        };
        let Some((min_b, max_b)) = normal_exp_bounds(&b[..count_b]) else {
            return false;
        };
        let mut columns = vec![Binary128::ZERO; n * k];
        for j in 0..n {
            for p in 0..k {
                columns[j * k + p] = b[p * n + j];
            }
        }
        // The eight-column tile keeps one finite normal per lane.
        // A wider exponent span drops that exponent. The serial chain
        // matches libquadmath. That chain scans each output for overflow.
        // A narrow span that can overflow stays on the per-output scan
        // inside the tile rows.
        let wide = max_a.saturating_sub(min_a) > 31 || max_b.saturating_sub(min_b) > 31;
        if wide {
            sched::for_rows(m, n, opts.threads, c, |lo, hi, out| {
                serial_plain_rows(&a[lo * k..hi * k], &columns, out, hi - lo, n, k, opts);
            });
            return true;
        }
        sched::for_rows(m, n, opts.threads, c, |lo, hi, rows| {
            finite_rows(&a[lo * k..hi * k], &columns, rows, hi - lo, n, k, opts);
        });
        return true;
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        let _ = (a, b, c, m, n, k, opts);
        false
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn finite_rows(
    a: &[Binary128],
    columns: &[Binary128],
    c: &mut [Binary128],
    rows: usize,
    n: usize,
    k: usize,
    opts: Binary128Opts,
) {
    if exponents_may_overflow(a, columns) {
        finite_rows_overflow(a, columns, c, rows, n, k, opts);
        return;
    }
    let mut j = 0;
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        let mut packed = vec![Binary128::ZERO; k * 8];
        while j + 8 <= n {
            for lane in 0..8 {
                let col = &columns[(j + lane) * k..(j + lane + 1) * k];
                for p in 0..k {
                    packed[p * 8 + lane] = col[p];
                }
            }
            if opts.prefetch != 0 {
                hint(packed.as_ptr());
            }
            let mut i = 0;
            let mut failed = false;
            while i < rows {
                let nrows = (rows - i).min(4);
                let row0 = &a[i * k..(i + 1) * k];
                let row1 = if nrows > 1 {
                    &a[(i + 1) * k..(i + 2) * k]
                } else {
                    row0
                };
                let row2 = if nrows > 2 {
                    &a[(i + 2) * k..(i + 3) * k]
                } else {
                    row0
                };
                let row3 = if nrows > 3 {
                    &a[(i + 3) * k..(i + 4) * k]
                } else {
                    row0
                };
                let Some(got) =
                    super::dot_x86::tile_finite_plain([row0, row1, row2, row3], &packed, k, nrows)
                else {
                    failed = true;
                    break;
                };
                for r in 0..nrows {
                    for lane in 0..8 {
                        store(
                            &mut c[(i + r) * n + j + lane],
                            got[r][lane],
                            opts.streaming != 0,
                        );
                    }
                }
                i += nrows;
            }
            if failed {
                for lane in 0..8 {
                    finite_column(a, columns, c, rows, n, k, j + lane, opts);
                }
            }
            j += 8;
        }
    }
    while j < n {
        finite_column(a, columns, c, rows, n, k, j, opts);
        j += 1;
    }
}

/// Plain finite product when a pair of entries can overflow.
/// A 4 by 8 tile with no overflowing output stays on IFMA.
/// An output whose nonnegative product is at least `2^16384` is the overflow
/// value, and that lane is left out of the tile so it cannot force the scalar chain.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn finite_rows_overflow(
    a: &[Binary128],
    columns: &[Binary128],
    c: &mut [Binary128],
    rows: usize,
    n: usize,
    k: usize,
    opts: Binary128Opts,
) {
    let col_max = column_maxes(columns, n, k);
    let mut j = 0;
    while j + 8 <= n {
        let mut i = 0;
        while i < rows {
            let nrows = (rows - i).min(4);
            let mut over = [[None; 8]; 4];
            let mut any = false;
            for r in 0..nrows {
                let row = &a[(i + r) * k..(i + r + 1) * k];
                let row_max = max_exp(row);
                for lane in 0..8 {
                    if row_max.saturating_add(col_max[j + lane]) < 49_150 {
                        continue;
                    }
                    let col = &columns[(j + lane) * k..(j + lane + 1) * k];
                    if let Some(value) = super::reduce::nonnegative_overflow(row, col, opts) {
                        over[r][lane] = Some(value);
                        any = true;
                    }
                }
            }
            if !any {
                let mut packed = vec![Binary128::ZERO; k * 8];
                for lane in 0..8 {
                    let col = &columns[(j + lane) * k..(j + lane + 1) * k];
                    for p in 0..k {
                        packed[p * 8 + lane] = col[p];
                    }
                }
                let row0 = &a[i * k..(i + 1) * k];
                let row1 = if nrows > 1 {
                    &a[(i + 1) * k..(i + 2) * k]
                } else {
                    row0
                };
                let row2 = if nrows > 2 {
                    &a[(i + 2) * k..(i + 3) * k]
                } else {
                    row0
                };
                let row3 = if nrows > 3 {
                    &a[(i + 3) * k..(i + 4) * k]
                } else {
                    row0
                };
                if let Some(got) =
                    super::dot_x86::tile_finite_plain([row0, row1, row2, row3], &packed, k, nrows)
                {
                    for r in 0..nrows {
                        for lane in 0..8 {
                            store(
                                &mut c[(i + r) * n + j + lane],
                                got[r][lane],
                                opts.streaming != 0,
                            );
                        }
                    }
                } else {
                    for r in 0..nrows {
                        let row = &a[(i + r) * k..(i + r + 1) * k];
                        for lane in 0..8 {
                            let col = &columns[(j + lane) * k..(j + lane + 1) * k];
                            store(
                                &mut c[(i + r) * n + j + lane],
                                fma_dot(row, col, opts),
                                opts.streaming != 0,
                            );
                        }
                    }
                }
            } else {
                for r in 0..nrows {
                    let row = &a[(i + r) * k..(i + r + 1) * k];
                    let mut live = [0usize; 8];
                    let mut nlive = 0usize;
                    for lane in 0..8 {
                        if let Some(value) = over[r][lane] {
                            store(&mut c[(i + r) * n + j + lane], value, opts.streaming != 0);
                        } else {
                            live[nlive] = lane;
                            nlive += 1;
                        }
                    }
                    if nlive == 0 {
                        continue;
                    }
                    let mut packed = vec![Binary128::ONE; k * 8];
                    for slot in 0..nlive {
                        let col = &columns[(j + live[slot]) * k..(j + live[slot] + 1) * k];
                        for p in 0..k {
                            packed[p * 8 + slot] = col[p];
                        }
                    }
                    if let Some(got) =
                        super::dot_x86::tile_finite_plain([row, row, row, row], &packed, k, 1)
                    {
                        for slot in 0..nlive {
                            store(
                                &mut c[(i + r) * n + j + live[slot]],
                                got[0][slot],
                                opts.streaming != 0,
                            );
                        }
                    } else {
                        for slot in 0..nlive {
                            let col = &columns[(j + live[slot]) * k..(j + live[slot] + 1) * k];
                            store(
                                &mut c[(i + r) * n + j + live[slot]],
                                fma_dot(row, col, opts),
                                opts.streaming != 0,
                            );
                        }
                    }
                }
            }
            i += nrows;
        }
        j += 8;
    }
    while j < n {
        for i in 0..rows {
            let row = &a[i * k..(i + 1) * k];
            let col = &columns[j * k..(j + 1) * k];
            let value = if max_exp(row).saturating_add(col_max[j]) >= 49_150 {
                super::reduce::nonnegative_overflow(row, col, opts)
                    .unwrap_or_else(|| fma_dot(row, col, opts))
            } else {
                fma_dot(row, col, opts)
            };
            store(&mut c[i * n + j], value, opts.streaming != 0);
        }
        j += 1;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn fma_dot(row: &[Binary128], col: &[Binary128], opts: Binary128Opts) -> Binary128 {
    let mut acc = Binary128::ZERO;
    for p in 0..row.len() {
        let a = row[p];
        let b = col[p];
        acc = super::arith::fma_normals(a, b, acc).unwrap_or_else(|| madd(a, b, acc, opts));
    }
    acc
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn finite_column(
    a: &[Binary128],
    columns: &[Binary128],
    c: &mut [Binary128],
    rows: usize,
    n: usize,
    k: usize,
    j: usize,
    opts: Binary128Opts,
) {
    for i in 0..rows {
        let row = &a[i * k..(i + 1) * k];
        let col = &columns[j * k..(j + 1) * k];
        let mut acc = Binary128::ZERO;
        for p in 0..k {
            let a = row[p];
            let b = col[p];
            acc = super::arith::fma_normals(a, b, acc).unwrap_or_else(|| madd(a, b, acc, opts));
        }
        store(&mut c[i * n + j], acc, opts.streaming != 0);
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn normal_exp_bounds(values: &[Binary128]) -> Option<(u64, u64)> {
    let mut min_e = u64::MAX;
    let mut max_e = 0u64;
    for v in values {
        let exp = (v.hi >> 48) & 0x7fff;
        if exp == 0 || exp == 0x7fff {
            return None;
        }
        if exp < min_e {
            min_e = exp;
        }
        if exp > max_e {
            max_e = exp;
        }
    }
    if values.is_empty() {
        return Some((0, 0));
    }
    Some((min_e, max_e))
}

/// Plain outputs for a panel the eight-column tile does not round.
/// A nonnegative overflow is the exponent scan.
/// A negative product, or a wide span that stays finite, uses the chain.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn serial_plain_rows(
    a: &[Binary128],
    columns: &[Binary128],
    c: &mut [Binary128],
    rows: usize,
    n: usize,
    k: usize,
    opts: Binary128Opts,
) {
    for i in 0..rows {
        let row = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let column = &columns[j * k..(j + 1) * k];
            let value = reduce::plain_serial(row, column, opts);
            store(&mut c[i * n + j], value, opts.streaming != 0);
        }
    }
}

/// Bring the head of column `next` of a packed `B` into cache when prefetch is on.
fn prefetch_columns(columns: &[Binary128], next: usize, n: usize, k: usize, opts: Binary128Opts) {
    if opts.prefetch != 0 && next < n {
        hint(columns[next * k..].as_ptr());
    }
}

/// One sequential chain per output on x86_64 with `std`.
/// The columns are gathered once and reused across the rows.
/// The short dot needs BMI2 and `k` of at most 1024.
/// Every entry is at least 1 and below 2.
/// Other builds and other inputs return false.
#[allow(clippy::needless_return)]
fn plain_columns(
    a: &[Binary128],
    b: &[Binary128],
    c: &mut [Binary128],
    rows: usize,
    n: usize,
    k: usize,
    opts: Binary128Opts,
) -> bool {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if !bmi2_ready() || k > 1024 || !unit_matrix(a, rows, k, b, n) {
            return false;
        }
        let mut columns = vec![Binary128::ZERO; n * k];
        for j in 0..n {
            for p in 0..k {
                columns[j * k + p] = b[p * n + j];
            }
        }
        for i in 0..rows {
            let row = &a[i * k..(i + 1) * k];
            let mut j = 0;
            while j + 4 <= n {
                prefetch_columns(&columns, j + 4, n, k, opts);
                let cols = [
                    &columns[j * k..(j + 1) * k],
                    &columns[(j + 1) * k..(j + 2) * k],
                    &columns[(j + 2) * k..(j + 3) * k],
                    &columns[(j + 3) * k..(j + 4) * k],
                ];
                let Some(values) = (unsafe { super::arith::dot4_unit(row, cols) }) else {
                    return false;
                };
                for (jj, value) in values.into_iter().enumerate() {
                    store(&mut c[i * n + j + jj], value, opts.streaming != 0);
                }
                j += 4;
            }
            while j < n {
                prefetch_columns(&columns, j + 1, n, k, opts);
                let column = &columns[j * k..(j + 1) * k];
                let Some(value) = (unsafe { super::arith::dot_unpacked(row, column) }) else {
                    return false;
                };
                store(&mut c[i * n + j], value, opts.streaming != 0);
                j += 1;
            }
        }
        return true;
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        let _ = (a, b, c, rows, n, k, opts);
        false
    }
}

fn unblocked(
    a: &[Binary128],
    b: &[Binary128],
    c: &mut [Binary128],
    rows: usize,
    n: usize,
    k: usize,
    opts: Binary128Opts,
) {
    // The unblocked product is the triple loop over the row-major inputs.
    let mut repro = ReproDot::new();
    for i in 0..rows {
        let row = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let value = if opts.accumulate == Acc::Plain as u32 {
                plain_dot(row, &b[j..], n, k, opts)
            } else {
                row_dot(row, &b[j..], n, k, opts, &mut repro)
            };
            store(&mut c[i * n + j], value, opts.streaming != 0);
        }
    }
}

fn sample_may_overflow_strided(
    row: &[Binary128],
    col: &[Binary128],
    stride: usize,
    k: usize,
) -> bool {
    if k == 0 {
        return false;
    }
    for i in [0, k / 3, (2 * k) / 3, k - 1] {
        let ea = (row[i].hi >> 48) & 0x7fff;
        let eb = (col[i * stride].hi >> 48) & 0x7fff;
        if ea >= 24_575 || eb >= 24_575 || ea == 0x7fff || eb == 0x7fff {
            return true;
        }
    }
    false
}

fn plain_dot(
    row: &[Binary128],
    col: &[Binary128],
    stride: usize,
    k: usize,
    opts: Binary128Opts,
) -> Binary128 {
    // A nonnegative overflow is fixed by one exponent scan.
    // Narrow products fail the sample and keep the fused chain.
    if opts.arith != super::Arith::Approximate as u32
        && sample_may_overflow_strided(row, col, stride, k)
        && let Some(value) = super::reduce::nonnegative_overflow_strided(row, col, stride, k, opts)
    {
        return value;
    }
    #[cfg(target_arch = "x86_64")]
    if opts.arith == 0
        && bmi2_ready()
        && let Some(value) = unsafe { super::arith::dot_ptr(row, col.as_ptr(), stride, None) }
    {
        return value;
    }
    let mut acc = Binary128::ZERO;
    for p in 0..k {
        if opts.prefetch != 0 && p + 8 < k {
            hint(unsafe { row.as_ptr().add(p + 8) });
            hint(unsafe { col.as_ptr().add((p + 8) * stride) });
        }
        let b = col[p * stride];
        acc = madd(row[p], b, acc, opts);
    }
    acc
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn unit_matrix(a: &[Binary128], rows: usize, k: usize, b: &[Binary128], n: usize) -> bool {
    let ak = rows.saturating_mul(k);
    let bk = n.saturating_mul(k);
    if a.len() < ak || b.len() < bk {
        return false;
    }
    a[..ak]
        .iter()
        .chain(b[..bk].iter())
        .all(|v| (v.hi >> 63) == 0 && ((v.hi >> 48) & 0x7fff) == 0x3fff)
}

#[cfg(target_arch = "x86_64")]
fn bmi2_ready() -> bool {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        false
    }
}

fn madd_fast(a: Binary128, b: Binary128, c: Binary128, opts: Binary128Opts) -> Binary128 {
    if opts.arith == 0
        && let Some(value) = super::arith::fma_normals(a, b, c)
    {
        return value;
    }
    madd(a, b, c, opts)
}

fn madd(a: Binary128, b: Binary128, c: Binary128, opts: Binary128Opts) -> Binary128 {
    if c.is_nan() {
        return super::round::quiet(c);
    }
    match opts.arith {
        1 => super::approx::approx_fma(a, b, c),
        2 => super::arith::fma_toward_zero(a, b, c),
        _ => a.fma(b, c),
    }
}

fn blocked(
    a: &[Binary128],
    b: &[Binary128],
    c: &mut [Binary128],
    rows: usize,
    n: usize,
    k: usize,
    opts: Binary128Opts,
) {
    if opts.accumulate != Acc::Plain as u32 {
        unblocked(a, b, c, rows, n, k, opts);
        return;
    }
    if opts.arith == 0 && plain_columns(a, b, c, rows, n, k, opts) {
        return;
    }
    let mut ap = vec![Binary128::ZERO; MC * KC];
    let mut bp = vec![Binary128::ZERO; KC * NC];
    let mut jc = 0;
    while jc < n {
        let nc = NC.min(n - jc);
        let mut pc = 0;
        while pc < k {
            let kc = KC.min(k - pc);
            pack_b(b, n, pc, kc, jc, nc, &mut bp);
            let mut ic = 0;
            while ic < rows {
                let mc = MC.min(rows - ic);
                pack_a(&a[ic * k..], k, mc, pc, kc, &mut ap);
                kernel(
                    &ap,
                    &bp,
                    &mut c[ic * n + jc..],
                    mc,
                    nc,
                    n,
                    kc,
                    pc == 0,
                    pc + kc == k,
                    opts,
                );
                ic += mc;
            }
            pc += kc;
        }
        jc += nc;
    }
}

fn pack_a(a: &[Binary128], k: usize, rows: usize, pc: usize, kc: usize, dst: &mut [Binary128]) {
    for i in 0..rows {
        for p in 0..kc {
            dst[i * kc + p] = a[i * k + pc + p];
        }
    }
}

fn pack_b(
    b: &[Binary128],
    n: usize,
    pc: usize,
    kc: usize,
    jc: usize,
    nc: usize,
    dst: &mut [Binary128],
) {
    for j in 0..nc {
        for p in 0..kc {
            dst[j * kc + p] = b[(pc + p) * n + jc + j];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn kernel(
    ap: &[Binary128],
    bp: &[Binary128],
    c: &mut [Binary128],
    mc: usize,
    nc: usize,
    n: usize,
    kc: usize,
    first: bool,
    last: bool,
    opts: Binary128Opts,
) {
    let mut i = 0;
    while i < mc {
        let mr = MR.min(mc - i);
        let mut j = 0;
        while j < nc {
            let nr = NR.min(nc - j);
            #[cfg(target_arch = "x86_64")]
            if opts.arith == 0 && bmi2_ready() {
                let mut failed = false;
                // Hold the tile aside so a later failure leaves the incoming C intact.
                let mut tile = [[Binary128::ZERO; NR]; MR];
                for ii in 0..mr {
                    let row = &ap[(i + ii) * kc..(i + ii) * kc + kc];
                    for jj in 0..nr {
                        let start = if first {
                            None
                        } else {
                            Some(c[(i + ii) * n + j + jj])
                        };
                        let col = &bp[(j + jj) * kc..(j + jj) * kc + kc];
                        let value = unsafe { super::arith::dot_ptr(row, col.as_ptr(), 1, start) };
                        if let Some(value) = value {
                            tile[ii][jj] = value;
                        } else {
                            failed = true;
                            break;
                        }
                    }
                    if failed {
                        break;
                    }
                }
                if !failed {
                    for ii in 0..mr {
                        for jj in 0..nr {
                            store(
                                &mut c[(i + ii) * n + j + jj],
                                tile[ii][jj],
                                last && opts.streaming != 0,
                            );
                        }
                    }
                    j += nr;
                    continue;
                }
            }
            let mut acc = [[Binary128::ZERO; NR]; MR];
            if !first {
                for ii in 0..mr {
                    for jj in 0..nr {
                        acc[ii][jj] = c[(i + ii) * n + j + jj];
                    }
                }
            }
            for p in 0..kc {
                if opts.prefetch != 0 && p + 4 < kc {
                    hint(unsafe { ap.as_ptr().add((i * kc) + p + 4) });
                    hint(unsafe { bp.as_ptr().add((j * kc) + p + 4) });
                }
                for ii in 0..mr {
                    let av = ap[(i + ii) * kc + p];
                    for jj in 0..nr {
                        let bv = bp[(j + jj) * kc + p];
                        acc[ii][jj] = madd_fast(av, bv, acc[ii][jj], opts);
                    }
                }
            }
            for ii in 0..mr {
                for jj in 0..nr {
                    store(
                        &mut c[(i + ii) * n + j + jj],
                        acc[ii][jj],
                        last && opts.streaming != 0,
                    );
                }
            }
            j += nr;
        }
        i += mr;
    }
}

#[allow(clippy::cast_possible_wrap)]
fn store(dst: &mut Binary128, value: Binary128, streaming: bool) {
    if !streaming {
        *dst = value;
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let addr = dst as *mut Binary128 as usize;
        if addr.is_multiple_of(16) {
            unsafe {
                let packed = core::arch::x86_64::_mm_set_epi64x(value.hi as i64, value.lo as i64);
                core::arch::x86_64::_mm_stream_si128(
                    (dst as *mut Binary128).cast::<core::arch::x86_64::__m128i>(),
                    packed,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if (dst as *mut Binary128 as usize).is_multiple_of(16) {
            unsafe {
                core::arch::asm!(
                    "stnp {lo}, {hi}, [{ptr}]",
                    lo = in(reg) value.lo,
                    hi = in(reg) value.hi,
                    ptr = in(reg) dst,
                    options(nostack)
                );
            }
            return;
        }
    }
    *dst = value;
}

fn hint(p: *const Binary128) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch(p.cast::<i8>(), core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) p, options(readonly, nostack));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = p;
    }
}

fn fence(opts: Binary128Opts) {
    #[cfg(target_arch = "x86_64")]
    if opts.streaming != 0 {
        unsafe {
            core::arch::x86_64::_mm_sfence();
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = opts;
}

#[cfg(test)]
mod wide_product_tests {
    use super::*;

    fn unit_entry(bits: u64) -> Binary128 {
        Binary128::from_bits(bits, 0x3fff_0000_0000_0000 | (bits & 0x0000_ffff_ffff_ffff))
    }

    fn wide_entry(index: u64) -> Binary128 {
        let field = 1 + ((index.wrapping_mul(17).wrapping_add(31)) % 0x7ffd);
        let hi = (field << 48) | (index & 0x0000_ffff_ffff_ffff);
        Binary128::from_bits(index.wrapping_mul(3), hi)
    }

    #[test]
    fn later_narrow_panel_matches_the_exact_dot() {
        let k = 32usize;
        let n = 16usize;
        let rows = 2usize;
        let mut a = alloc::vec::Vec::new();
        for r in 0..rows {
            for p in 0..k {
                a.push(unit_entry((r as u64 + 1).wrapping_mul(1000 + p as u64)));
            }
        }
        let mut b = alloc::vec![Binary128::ZERO; k * n];
        for p in 0..k {
            for j in 0..8 {
                b[p * n + j] = wide_entry((p * 8 + j) as u64 + 9);
            }
            for j in 8..16 {
                b[p * n + j] = unit_entry((p as u64 + 3).wrapping_mul(50 + j as u64));
            }
        }
        let mut opts = Binary128Opts::correct();
        opts.accumulate = Acc::Reproducible as u32;
        let mut c = alloc::vec![Binary128::ZERO; rows * n];
        gemm(&a, &b, &mut c, rows, n, k, opts).unwrap();
        for r in 0..rows {
            let row = &a[r * k..(r + 1) * k];
            for j in 0..n {
                let mut col = alloc::vec::Vec::with_capacity(k);
                for p in 0..k {
                    col.push(b[p * n + j]);
                }
                let expect = reduce::dot_one(row, &col, 1, k, opts);
                assert_eq!(c[r * n + j], expect, "row {r} col {j}");
            }
        }
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        if super::super::dot_x86::ifma_ready() {
            let mut columns = alloc::vec![Binary128::ZERO; n * k];
            for j in 0..n {
                for p in 0..k {
                    columns[j * k + p] = b[p * n + j];
                }
            }
            assert!(super::super::dot_x86::columns_span_exceeds(
                &a[..k],
                &columns,
                k
            ));
            assert!(!super::super::dot_x86::columns_span_exceeds(
                &a[..k],
                &columns[8 * k..],
                k
            ));
        }
    }

    #[test]
    fn plain_full_span_panel_matches_the_serial_dot() {
        let k = 32usize;
        let n = 8usize;
        let rows = 4usize;
        let big = Binary128::from_bits(0, 0x7ffe << 48);
        let two = Binary128::from_bits(0, 0x4000 << 48);
        let mut a = alloc::vec![Binary128::ONE; rows * k];
        for r in 0..rows {
            a[r * k] = big;
        }
        let mut b = alloc::vec![Binary128::ONE; k * n];
        for slot in b.iter_mut().take(n) {
            *slot = two;
        }
        let mut opts = Binary128Opts::default();
        let mut c = alloc::vec![Binary128::ZERO; rows * n];
        gemm(&a, &b, &mut c, rows, n, k, opts).unwrap();
        for value in &c {
            assert_eq!(*value, Binary128::INFINITY);
        }
        opts.threads = 4;
        let mut parallel = alloc::vec![Binary128::ZERO; rows * n];
        gemm(&a, &b, &mut parallel, rows, n, k, opts).unwrap();
        assert_eq!(parallel, c);
        // A negative product is not a positive overflow.
        b[0].hi |= 1u64 << 63;
        opts.threads = 1;
        opts.accumulate = Acc::Plain as u32;
        gemm(&a, &b, &mut c, rows, n, k, opts).unwrap();
        let row = &a[..k];
        let mut col = alloc::vec::Vec::with_capacity(k);
        for p in 0..k {
            col.push(b[p * n]);
        }
        let expect = reduce::dot(row, &col, opts);
        let mut chain = Binary128::ZERO;
        for p in 0..k {
            chain = row[p].fma(col[p], chain);
        }
        assert_eq!(expect, chain);
        assert_ne!(expect, Binary128::INFINITY);
        assert_eq!(c[0], expect);
        assert_eq!(c[1], Binary128::INFINITY);
        opts.accumulate = Acc::Reproducible as u32;
        gemm(&a, &b, &mut c, rows, n, k, opts).unwrap();
        let expect = reduce::dot_one(row, &col, 1, k, opts);
        assert_eq!(c[0], expect);
        assert_ne!(expect, Binary128::INFINITY);
    }

    #[test]
    fn wide_span_plain_panel_matches_the_fused_chain() {
        let k = 32usize;
        let n = 8usize;
        let rows = 2usize;
        let mut a = alloc::vec::Vec::new();
        for i in 0..rows * k {
            let field = 0x2000 + ((i as u64) % 0x800);
            a.push(Binary128::from_bits(
                (i as u64) | 1,
                (field << 48) | ((i as u64) & 0x0000_ffff_ffff_ffff),
            ));
        }
        let mut b = alloc::vec![Binary128::ZERO; k * n];
        for p in 0..k {
            for j in 0..n {
                let field = 0x2100 + (((p * n + j) as u64) % 0x400);
                b[p * n + j] = Binary128::from_bits(
                    (p as u64).wrapping_mul(16) | 1,
                    (field << 48) | ((j as u64) & 0x0000_ffff_ffff_ffff),
                );
            }
        }
        let opts = Binary128Opts::default();
        let mut c = alloc::vec![Binary128::ZERO; rows * n];
        gemm(&a, &b, &mut c, rows, n, k, opts).unwrap();
        for r in 0..rows {
            let row = &a[r * k..(r + 1) * k];
            for j in 0..n {
                let mut chain = Binary128::ZERO;
                for p in 0..k {
                    chain = row[p].fma(b[p * n + j], chain);
                }
                assert_eq!(c[r * n + j], chain, "row {r} col {j}");
            }
        }
    }

    fn full_span(values: &mut [Binary128], salt: u64) {
        for (i, v) in values.iter_mut().enumerate() {
            let field = 1 + ((i as u64 * 17 + salt) % 0x7ffd);
            let s = salt.wrapping_add((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            *v = Binary128::from_bits(s | 1, (field << 48) | (s & 0x0000_ffff_ffff_ffff));
        }
    }

    /// The order-64 full-span plain product keeps its exponent.
    /// The earlier eight-column tile stored `0001_6dd4_7af0_2627` in the high word.
    #[test]
    fn wide_plain_gemm_keeps_the_exponent() {
        let k = 64usize;
        let mut a = alloc::vec![Binary128::ZERO; k * k];
        let mut b = alloc::vec![Binary128::ZERO; k * k];
        full_span(&mut a, 7);
        full_span(&mut b, 13);
        let want = Binary128::from_bits(0xee77_4eb0_20c4_e91a, 0x4317_6dd4_7af0_2627);
        for accumulate in [Acc::Plain as u32, Acc::Reproducible as u32] {
            for threads in [1u32, 4] {
                let opts = Binary128Opts {
                    accumulate,
                    threads,
                    ..Binary128Opts::default()
                };
                let mut c = alloc::vec![Binary128::ZERO; k * k];
                gemm(&a, &b, &mut c, k, k, k, opts).unwrap();
                assert_eq!(c[0], want, "accumulate {accumulate} threads {threads}");
                assert_ne!(c[0].hi >> 48, 0, "the exponent was dropped");
            }
        }
    }

    fn chain(row: &[Binary128], col: &[Binary128]) -> Binary128 {
        let mut acc = Binary128::ZERO;
        for i in 0..row.len() {
            acc = row[i].fma(col[i], acc);
        }
        acc
    }

    fn fill_product(
        rows: usize,
        n: usize,
        k: usize,
        neg_col: Option<usize>,
    ) -> (alloc::vec::Vec<Binary128>, alloc::vec::Vec<Binary128>) {
        let big = Binary128::from_bits(0, 0x7ffe << 48);
        let two = Binary128::from_bits(0, 0x4000 << 48);
        let mut a = alloc::vec![Binary128::ONE; rows * k];
        let mut b = alloc::vec![Binary128::ONE; k * n];
        for r in 0..rows {
            a[r * k + 3] = big;
        }
        for j in 0..n {
            let mut value = two;
            if neg_col == Some(j) {
                value.hi |= 1 << 63;
            }
            b[3 * n + j] = value;
        }
        (a, b)
    }

    #[test]
    fn overflow_gemm_matches_the_fused_chain() {
        let rows = 8usize;
        let n = 10usize;
        let k = 6usize;
        let (a, b) = fill_product(rows, n, k, None);
        for accumulate in [Acc::Plain as u32, Acc::Reproducible as u32] {
            for threads in [1u32, 4] {
                let mut opts = Binary128Opts::correct();
                opts.accumulate = accumulate;
                opts.threads = threads;
                opts.share = 1;
                let mut c = alloc::vec![Binary128::ZERO; rows * n];
                gemm(&a, &b, &mut c, rows, n, k, opts).unwrap();
                let mut one = opts;
                one.threads = 1;
                for r in 0..rows {
                    let row = &a[r * k..(r + 1) * k];
                    for j in 0..n {
                        let mut col = alloc::vec::Vec::with_capacity(k);
                        for p in 0..k {
                            col.push(b[p * n + j]);
                        }
                        let expect = if accumulate == Acc::Plain as u32 {
                            chain(row, &col)
                        } else {
                            super::reduce::dot_one(row, &col, 1, k, one)
                        };
                        assert_eq!(c[r * n + j], expect, "r {r} c {j}");
                        assert_eq!(expect, Binary128::INFINITY);
                    }
                }
            }
        }
        let (a, b) = fill_product(rows, n, k, Some(0));
        let mut opts = Binary128Opts::correct();
        opts.threads = 4;
        opts.share = 1;
        let mut c = alloc::vec![Binary128::ZERO; rows * n];
        gemm(&a, &b, &mut c, rows, n, k, opts).unwrap();
        for r in 0..rows {
            let row = &a[r * k..(r + 1) * k];
            for j in 0..n {
                let mut col = alloc::vec::Vec::with_capacity(k);
                for p in 0..k {
                    col.push(b[p * n + j]);
                }
                let expect = chain(row, &col);
                assert_eq!(c[r * n + j], expect, "neg r {r} c {j}");
            }
        }
        assert_eq!(c[0], Binary128::NEG_INFINITY);
        assert_eq!(c[1], Binary128::INFINITY);
    }

    fn pow2(exp: i32, neg: bool) -> Binary128 {
        let mut hi = ((exp + 16_383) as u64) << 48;
        if neg {
            hi |= 1u64 << 63;
        }
        Binary128::from_bits(0, hi)
    }

    fn gemm_matches_chain(
        a: &[Binary128],
        b: &[Binary128],
        rows: usize,
        n: usize,
        k: usize,
        threads: u32,
    ) {
        let opts = Binary128Opts {
            threads,
            ..Binary128Opts::default()
        };
        let mut c = alloc::vec![Binary128::ZERO; rows * n];
        gemm(a, b, &mut c, rows, n, k, opts).unwrap();
        for r in 0..rows {
            let row = &a[r * k..(r + 1) * k];
            for j in 0..n {
                let mut chain = Binary128::ZERO;
                for p in 0..k {
                    chain = row[p].fma(b[p * n + j], chain);
                }
                assert_eq!(
                    c[r * n + j],
                    chain,
                    "threads {threads} row {r} col {j} got {:x}:{:x} chain {:x}:{:x}",
                    c[r * n + j].hi,
                    c[r * n + j].lo,
                    chain.hi,
                    chain.lo
                );
            }
        }
    }

    /// A narrow plain product cancels and then continues.
    /// Even lanes cancel to zero and then add a fraction.
    /// Odd lanes stay positive. Every entry is a finite normal, so the
    /// eight-column tile owns the product. A second matrix ends on zero.
    #[test]
    fn cancelled_narrow_plain_gemm_keeps_the_exponent() {
        let k = 4usize;
        let n = 8usize;
        let rows = 4usize;
        let mut a = alloc::vec![Binary128::ZERO; rows * k];
        for r in 0..rows {
            let frac = (r as u64 + 1) << 20;
            a[r * k] = pow2(4, false);
            a[r * k + 1] = pow2(4, false);
            a[r * k + 2] = Binary128::from_bits(frac, pow2(4, false).hi);
            a[r * k + 3] = pow2(3, false);
        }
        let mut b = alloc::vec![Binary128::ONE; k * n];
        for j in (0..n).step_by(2) {
            b[n + j] = pow2(0, true);
        }
        for threads in [1u32, 4] {
            gemm_matches_chain(&a, &b, rows, n, k, threads);
        }
        let a0 = alloc::vec![pow2(4, false); 2 * 2];
        let mut b0 = alloc::vec![Binary128::ONE; 2 * 8];
        for j in 0..8 {
            b0[8 + j] = pow2(0, true);
        }
        for threads in [1u32, 4] {
            gemm_matches_chain(&a0, &b0, 2, 8, 2, threads);
        }
    }

    /// Cancellation near the bottom of the normal range leaves a subnormal,
    /// and the next product is a normal ten binades higher.
    #[test]
    fn subnormal_residual_plain_gemm_keeps_the_exponent() {
        let k = 3usize;
        let n = 8usize;
        let rows = 2usize;
        let tiny = Binary128::from_bits(1, 3u64 << 48);
        let cancel = pow2(-16_380, false);
        let later = pow2(-16_370, false);
        let mut a = alloc::vec![Binary128::ZERO; rows * k];
        for r in 0..rows {
            a[r * k] = tiny;
            a[r * k + 1] = cancel;
            a[r * k + 2] = later;
        }
        let mut b = alloc::vec![Binary128::ONE; k * n];
        for j in (0..n).step_by(2) {
            b[n + j] = pow2(0, true);
        }
        for threads in [1u32, 4] {
            gemm_matches_chain(&a, &b, rows, n, k, threads);
        }
    }

    #[test]
    fn ozaki2_binary128_gemm_matches_reproducible_within_one_ulp() {
        let (m, n, k) = (6usize, 5usize, 17usize);
        let mut a = alloc::vec![Binary128::ZERO; m * k];
        let mut b = alloc::vec![Binary128::ZERO; k * n];
        for i in 0..m {
            for p in 0..k {
                let num = Binary128::from_i64(((i as i64 * 13 + p as i64 * 7) % 29) - 14);
                let den = Binary128::from_u64((p as u64) + 3);
                a[i * k + p] = num.div(den);
            }
        }
        for p in 0..k {
            for j in 0..n {
                let num = Binary128::from_i64(((p as i64 * 11 - j as i64 * 19) % 31) - 15);
                let den = Binary128::from_u64((j as u64) + 5);
                b[p * n + j] = num.div(den);
            }
        }
        let mut c_oz = alloc::vec![Binary128::ZERO; m * n];
        let mut c_ref = alloc::vec![Binary128::ZERO; m * n];
        let oz_opts = Binary128Opts::default();
        let ref_opts = Binary128Opts {
            accumulate: Acc::Reproducible as u32,
            ..Binary128Opts::default()
        };
        gemm_ozaki2(&a, &b, &mut c_oz, m, n, k, oz_opts).unwrap();
        gemm(&a, &b, &mut c_ref, m, n, k, ref_opts).unwrap();
        for idx in 0..(m * n) {
            let diff = c_oz[idx].sub(c_ref[idx]).abs();
            // Same-binade/narrow-dynamic-range entries agree to <= 2 binary128 ULPs (~4e-34).
            let scale = c_ref[idx].abs().max(Binary128::ONE);
            let tol = scale.mul(Binary128::from_f64(1e-31));
            assert!(
                diff.le(tol),
                "entry {idx}: ozaki2={} ref={} diff={}",
                c_oz[idx].to_hex(),
                c_ref[idx].to_hex(),
                diff.to_hex()
            );
        }

        // Exact single-binade cancellation recovers the bit-exact Reproducible sum.
        let mut a_c = alloc::vec![Binary128::ZERO; 2 * 4];
        let mut b_c = alloc::vec![Binary128::ZERO; 4 * 2];
        let big = Binary128::from_u64(1u64 << 50).add(Binary128::ONE.div(Binary128::from_u64(3)));
        a_c[0] = big;
        a_c[1] = big.neg();
        a_c[2] = Binary128::ONE;
        a_c[3] = Binary128::TWO;
        a_c[4] = Binary128::ONE;
        a_c[5] = Binary128::TWO;
        a_c[6] = Binary128::from_u64(3);
        a_c[7] = Binary128::from_u64(4);
        for p in 0..4 {
            b_c[p * 2] = Binary128::ONE;
            b_c[p * 2 + 1] = Binary128::from_i64((p as i64) - 1);
        }
        let mut out_oz = alloc::vec![Binary128::ZERO; 4];
        let mut out_ref = alloc::vec![Binary128::ZERO; 4];
        gemm_ozaki2(&a_c, &b_c, &mut out_oz, 2, 2, 4, oz_opts).unwrap();
        gemm(&a_c, &b_c, &mut out_ref, 2, 2, 4, ref_opts).unwrap();
        for idx in 0..4 {
            assert_eq!(out_oz[idx], out_ref[idx], "cancelling entry {idx}");
        }
    }
}

/// Seventeen pairwise-coprime 15-bit primes (`< 2^15`), whose product
/// `P_17 ~= 2^254.94 < 2^255` fits inside [`U256`] and covers `|Z| <= k * 2^226`
/// for inner dimensions up to `k <= 2^26`.
const Q112_CRT_PRIMES: [u32; 17] = [
    32749, 32719, 32717, 32713, 32707, 32693, 32687, 32653, 32647, 32633, 32621, 32611, 32609,
    32603, 32587, 32579, 32573,
];

/// Inner chunk depth per exact binary64 residue GEMM:
/// `16_384 * 16_374^2 < 4.4e12 < 2^43 << 2^53`, so every FMA is bit-exact.
const Q112_CRT_CHUNK: usize = 16_384;

#[inline]
fn mod_pow_u64(mut base: u64, mut exp: u64, modulus: u64) -> u64 {
    let mut acc = 1u64;
    base %= modulus;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = (acc * base) % modulus;
        }
        base = (base * base) % modulus;
        exp >>= 1;
    }
    acc
}

#[inline]
fn mul_u256_u64(x: U256, k: u64) -> U256 {
    let k128 = u128::from(k);
    let mask = u128::from(u64::MAX);
    let w0 = x.lo & mask;
    let w1 = x.lo >> 64;
    let w2 = x.hi & mask;
    let w3 = x.hi >> 64;

    let p0 = w0 * k128;
    let p1 = w1 * k128 + (p0 >> 64);
    let p2 = w2 * k128 + (p1 >> 64);
    let p3 = w3 * k128 + (p2 >> 64);

    U256 {
        lo: (p0 & mask) | ((p1 & mask) << 64),
        hi: (p2 & mask) | ((p3 & mask) << 64),
    }
}

/// Quantize a finite [`Binary128`] entry into `(sign, mag)` where
/// `x ~= (-1)^sign * mag * 2^scale_exp` and `mag <= 2^113`.
#[inline]
fn quantize_q112_entry(x: Binary128, scale_exp: i32) -> (u32, u128) {
    match classify(x) {
        Class::Finite { sign, lsb_exp, sig } => {
            let delta = lsb_exp - scale_exp;
            if delta == 0 {
                (sign, sig)
            } else if delta > 0 {
                (sign, sig << (delta as u32))
            } else {
                let sh = (-delta) as u32;
                if sh >= 114 {
                    (0, 0)
                } else {
                    let q = sig >> sh;
                    let half = 1u128 << (sh - 1);
                    let rem = sig & ((1u128 << sh) - 1);
                    let round_up = rem > half || (rem == half && (q & 1) == 1);
                    (sign, q + u128::from(round_up))
                }
            }
        }
        _ => (0, 0),
    }
}

#[inline]
fn centered_residue_f64(sign: u32, mag: u128, p: u32) -> f64 {
    let rem = (mag % u128::from(p)) as i32;
    let signed = if sign != 0 { -rem } else { rem };
    let half = (p as i32) / 2;
    let centered = if signed > half {
        signed - (p as i32)
    } else if signed < -half {
        signed + (p as i32)
    } else {
        signed
    };
    f64::from(centered)
}

/// Exact binary64 matrix product `c_out += a_r * b_r` where entries are centered
/// 15-bit integer residues (`|a_r|, |b_r| <= 16_374`) and `depth <= 16_384`.
fn exact_f64_residue_gemm(
    a_r: &[f64],
    b_r: &[f64],
    c_out: &mut [f64],
    rows: usize,
    n: usize,
    depth: usize,
) {
    c_out.fill(0.0);
    // Cache-blocked i-p-j order keeps B_r rows sequential for SIMD auto-vectorization.
    let mut i = 0usize;
    while i + 4 <= rows {
        let r0 = &a_r[i * depth..(i + 1) * depth];
        let r1 = &a_r[(i + 1) * depth..(i + 2) * depth];
        let r2 = &a_r[(i + 2) * depth..(i + 3) * depth];
        let r3 = &a_r[(i + 3) * depth..(i + 4) * depth];
        let (c01, c23) = c_out[i * n..(i + 4) * n].split_at_mut(2 * n);
        let (c0, c1) = c01.split_at_mut(n);
        let (c2, c3) = c23.split_at_mut(n);
        for p in 0..depth {
            let a0 = r0[p];
            let a1 = r1[p];
            let a2 = r2[p];
            let a3 = r3[p];
            let brow = &b_r[p * n..(p + 1) * n];
            for j in 0..n {
                let bv = brow[j];
                c0[j] += a0 * bv;
                c1[j] += a1 * bv;
                c2[j] += a2 * bv;
                c3[j] += a3 * bv;
            }
        }
        i += 4;
    }
    while i < rows {
        let row = &a_r[i * depth..(i + 1) * depth];
        let crow = &mut c_out[i * n..(i + 1) * n];
        for p in 0..depth {
            let av = row[p];
            if av == 0.0 {
                continue;
            }
            let brow = &b_r[p * n..(p + 1) * n];
            for j in 0..n {
                crow[j] += av * brow[j];
            }
        }
        i += 1;
    }
}

/// `C = A B` via Ozaki Scheme II CRT over 15-bit pairwise-coprime primes.
///
/// Equilibrates each row of `A` and column of `B` by an exact power of two,
/// quantizes entries to exact signed 114-bit integers (`|q| <= 2^113`),
/// evaluates `16` (`k <= 2048`) or `17` (`k <= 2^26`) residue GEMMs in exact
/// binary64 arithmetic, reconstructs each signed ~255-bit integer product via
/// Garner's mixed-radix CRT inside [`U256`], and rounds once to [`Binary128`].
/// Rows or columns with non-finite entries fall back to exact [`ReproDot`].
#[allow(clippy::too_many_arguments)]
pub fn gemm_ozaki2(
    a: &[Binary128],
    b: &[Binary128],
    c: &mut [Binary128],
    m: usize,
    n: usize,
    k: usize,
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    let mk = m.checked_mul(k).ok_or(Binary128Error::Shape)?;
    let kn = k.checked_mul(n).ok_or(Binary128Error::Shape)?;
    let mn = m.checked_mul(n).ok_or(Binary128Error::Shape)?;
    if a.len() < mk || b.len() < kn || c.len() < mn {
        return Err(Binary128Error::Shape);
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 {
        c[..mn].fill(Binary128::ZERO);
        return Ok(());
    }
    // Beyond 2^26 inner products, fall back to exact ReproDot.
    if k > (1usize << 26) {
        let mut repro_opts = opts;
        repro_opts.accumulate = Acc::Reproducible as u32;
        return gemm(a, b, c, m, n, k, repro_opts);
    }

    let num_primes = if k <= 2048 { 16 } else { 17 };
    let primes = &Q112_CRT_PRIMES[..num_primes];

    // Precompute Garner modular inverses inv[i][j] = primes[i]^{-1} mod primes[j] for i < j,
    // plus full product P and half_P = P >> 1.
    let mut inv = [[0u64; 17]; 17];
    for i in 0..num_primes {
        for j in (i + 1)..num_primes {
            let pj = u64::from(primes[j]);
            inv[i][j] = mod_pow_u64(u64::from(primes[i]), pj - 2, pj);
        }
    }
    let mut prod_p = U256::from_u128(1);
    for &p in primes {
        prod_p = mul_u256_u64(prod_p, u64::from(p));
    }
    let half_p = prod_p.shr(1);

    let mode = if opts.arith == super::Arith::TowardZero as u32 {
        RoundMode::TowardZero
    } else {
        RoundMode::NearestEven
    };

    // Scan row scales of A and column scales of B.
    let mut row_scale = vec![0i32; m];
    let mut row_zero = vec![true; m];
    let mut row_special = vec![false; m];
    for i in 0..m {
        let mut max_exp = i32::MIN;
        for p in 0..k {
            match classify(a[i * k + p]) {
                Class::Nan(_) | Class::Inf(_) => {
                    row_special[i] = true;
                    row_zero[i] = false;
                }
                Class::Zero(_) => {}
                Class::Finite { lsb_exp, sig, .. } => {
                    let msb = 127 - sig.leading_zeros() as i32;
                    let e = lsb_exp + msb;
                    if e > max_exp {
                        max_exp = e;
                    }
                    row_zero[i] = false;
                }
            }
        }
        if !row_zero[i] && !row_special[i] {
            row_scale[i] = max_exp - 112;
        }
    }

    let mut col_scale = vec![0i32; n];
    let mut col_zero = vec![true; n];
    let mut col_special = vec![false; n];
    for j in 0..n {
        let mut max_exp = i32::MIN;
        for p in 0..k {
            match classify(b[p * n + j]) {
                Class::Nan(_) | Class::Inf(_) => {
                    col_special[j] = true;
                    col_zero[j] = false;
                }
                Class::Zero(_) => {}
                Class::Finite { lsb_exp, sig, .. } => {
                    let msb = 127 - sig.leading_zeros() as i32;
                    let e = lsb_exp + msb;
                    if e > max_exp {
                        max_exp = e;
                    }
                    col_zero[j] = false;
                }
            }
        }
        if !col_zero[j] && !col_special[j] {
            col_scale[j] = max_exp - 112;
        }
    }

    in_default(|| {
        // Quantize A and B entries once into exact (sign, mag) pairs.
        let mut qa = Vec::with_capacity(mk);
        for i in 0..m {
            let sc = row_scale[i];
            let skip = row_zero[i] || row_special[i];
            for p in 0..k {
                if skip {
                    qa.push((0u32, 0u128));
                } else {
                    qa.push(quantize_q112_entry(a[i * k + p], sc));
                }
            }
        }
        let mut qb = Vec::with_capacity(kn);
        for p in 0..k {
            for j in 0..n {
                if col_zero[j] || col_special[j] {
                    qb.push((0u32, 0u128));
                } else {
                    qb.push(quantize_q112_entry(b[p * n + j], col_scale[j]));
                }
            }
        }

        // Accumulate residues modulo each prime across chunks of `Q112_CRT_CHUNK`.
        let mut residues = vec![0u16; num_primes * mn];
        let mut b_r = Vec::new();
        for start in (0..k).step_by(Q112_CRT_CHUNK) {
            let depth = (k - start).min(Q112_CRT_CHUNK);
            b_r.resize(depth * n, 0.0);
            for (r_idx, &p_u32) in primes.iter().enumerate() {
                let p_i64 = i64::from(p_u32);
                for p in 0..depth {
                    let src = &qb[(start + p) * n..(start + p + 1) * n];
                    let dst = &mut b_r[p * n..(p + 1) * n];
                    for j in 0..n {
                        dst[j] = centered_residue_f64(src[j].0, src[j].1, p_u32);
                    }
                }
                let res_slice = &mut residues[r_idx * mn..(r_idx + 1) * mn];
                sched::for_rows(m, n, opts.threads, res_slice, |lo, hi, out_r| {
                    let rows = hi - lo;
                    let mut a_r = vec![0.0_f64; rows * depth];
                    for i in 0..rows {
                        let row_off = (lo + i) * k + start;
                        let dst = &mut a_r[i * depth..(i + 1) * depth];
                        for p in 0..depth {
                            let (sg, mg) = qa[row_off + p];
                            dst[p] = centered_residue_f64(sg, mg, p_u32);
                        }
                    }
                    let mut c_r = vec![0.0_f64; rows * n];
                    exact_f64_residue_gemm(&a_r, &b_r, &mut c_r, rows, n, depth);
                    for idx in 0..(rows * n) {
                        let chunk_mod = (c_r[idx] as i64).rem_euclid(p_i64) as u32;
                        out_r[idx] = ((u32::from(out_r[idx]) + chunk_mod) % p_u32) as u16;
                    }
                });
            }
        }

        // Reconstruct each output entry via Garner's mixed-radix CRT and round once.
        let repro_opts = Binary128Opts {
            accumulate: Acc::Reproducible as u32,
            ..opts
        };
        sched::for_rows(m, n, opts.threads, &mut c[..mn], |lo, hi, c_rows| {
            let mut repro = ReproDot::new();
            let mut v = [0u64; 17];
            for i in lo..hi {
                for j in 0..n {
                    let out_slot = (i - lo) * n + j;
                    if row_special[i] || col_special[j] {
                        let value = repro.eval(&a[i * k..(i + 1) * k], &b[j..], n, k, repro_opts);
                        store(&mut c_rows[out_slot], value, opts.streaming != 0);
                        continue;
                    }
                    if row_zero[i] || col_zero[j] {
                        store(&mut c_rows[out_slot], Binary128::ZERO, opts.streaming != 0);
                        continue;
                    }
                    let entry = i * n + j;
                    v[0] = u64::from(residues[entry]);
                    for r_j in 1..num_primes {
                        let pj = u64::from(primes[r_j]);
                        let mut t = u64::from(residues[r_j * mn + entry]);
                        for r_i in 0..r_j {
                            let diff = (t + pj - (v[r_i] % pj)) % pj;
                            t = (diff * inv[r_i][r_j]) % pj;
                        }
                        v[r_j] = t;
                    }
                    let mut x = U256::from_u128(u128::from(v[num_primes - 1]));
                    for r_j in (0..(num_primes - 1)).rev() {
                        x = mul_u256_u64(x, u64::from(primes[r_j]));
                        x = x.wrapping_add(U256::from_u128(u128::from(v[r_j])));
                    }
                    let (sign, mag) = if x.cmp_u(half_p) == Ordering::Greater {
                        (1u32, prod_p.wrapping_sub(x))
                    } else {
                        (0u32, x)
                    };
                    let exp0 = row_scale[i] + col_scale[j];
                    let value = round::round_mag(sign, exp0, mag, false, mode);
                    store(&mut c_rows[out_slot], value, opts.streaming != 0);
                }
            }
        });
    });
    fence(opts);
    Ok(())
}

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

use super::reduce::{self, ReproDot};
use super::sched;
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
}

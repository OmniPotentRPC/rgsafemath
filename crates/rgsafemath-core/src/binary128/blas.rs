// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Products of matrices with vectors and with matrices, whose rows are contiguous.

use super::elem::threads;
use super::exact::{self, Products};
use super::products::{MOST_TERMS, Product};
use super::reduce::{TERM_NS, chain, is_exact};
use super::scalar::RoundMode;
use super::words::Isa;
use super::{Binary128, Binary128Error, Binary128Opts};
use crate::shared::for_rows_on;
use alloc::vec::Vec;

/// Expected time in nanoseconds for a step of a sum that rounds each time.
const STEP_NS: f64 = 10.0;

/// `y = A x` with `A` stored row-major as `m` rows of `k`.
pub fn gemv(
    a: &[Binary128],
    m: usize,
    k: usize,
    x: &[Binary128],
    y: &mut [Binary128],
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    let len = m.checked_mul(k).ok_or(Binary128Error::Shape)?;
    if a.len() < len || x.len() < k || y.len() < m {
        return Err(Binary128Error::Shape);
    }
    rows_times_columns(&a[..len], &x[..k], &mut y[..m], 1, k, opts);
    Ok(())
}

/// `C = A B`. `A` is `m` by `k`, `B` is `k` by `n`, and `C` is `m` by `n`.
pub fn gemm(
    a: &[Binary128],
    b: &[Binary128],
    c: &mut [Binary128],
    m: usize,
    n: usize,
    k: usize,
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    let product = |x: usize, y| x.checked_mul(y).ok_or(Binary128Error::Shape);
    let (a_len, b_len, c_len) = (product(m, k)?, product(k, n)?, product(m, n)?);
    if a.len() < a_len || b.len() < b_len || c.len() < c_len {
        return Err(Binary128Error::Shape);
    }
    let (a, b, c) = (&a[..a_len], &b[..b_len], &mut c[..c_len]);
    if c.is_empty() || k == 0 {
        c.fill(Binary128::ZERO);
        return Ok(());
    }
    if is_exact(opts) && n > 2 && k <= MOST_TERMS {
        let product = Product {
            a,
            b,
            terms: k,
            width: n,
            mode: RoundMode::of(opts.arith),
            isa: Isa::of(opts.tier),
        };
        product.write(c, threads(c_len.saturating_mul(k), TERM_NS, opts));
        return Ok(());
    }
    let mut columns = Vec::with_capacity(b_len);
    for j in 0..n {
        columns.extend(b[j..].iter().step_by(n));
    }
    rows_times_columns(a, &columns, c, n, k, opts);
    Ok(())
}

/// Computes `out` with rows of `n` numbers, one after the other. The `n` columns of the second
/// matrix are contiguous.
fn rows_times_columns(
    a: &[Binary128],
    columns: &[Binary128],
    out: &mut [Binary128],
    n: usize,
    k: usize,
    opts: Binary128Opts,
) {
    let (mode, isa) = (RoundMode::of(opts.arith), Isa::of(opts.tier));
    let ns = if is_exact(opts) { TERM_NS } else { STEP_NS };
    let threads = threads(out.len().saturating_mul(k), ns, opts);
    // Few long rows share the threads one by one.
    let long = is_exact(opts) && out.len() / n < threads;
    let (outer, inner) = if long { (1, threads) } else { (threads, 1) };
    let row = |_: &mut (), i: usize, out: &mut [Binary128]| {
        let row = &a[i * k..][..k];
        for (j, out) in out.iter_mut().enumerate() {
            let column = &columns[j * k..][..k];
            *out = if is_exact(opts) {
                exact::sum(Products(row, column), isa, mode, inner)
            } else {
                chain(row, column, mode)
            };
        }
    };
    for_rows_on(outer, out, n, || (), row);
}

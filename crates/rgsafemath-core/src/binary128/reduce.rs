// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Sums and dot products.

use super::elem::threads;
use super::exact::{self, Numbers, Products};
use super::scalar::{self, RoundMode};
use super::words::Isa;
use super::{Acc, Binary128, Binary128Opts};

/// Expected time in nanoseconds for a term of an exact sum.
pub(super) const TERM_NS: f64 = 2.0;

/// Whether a sum is rounded only once.
pub(super) fn is_exact(opts: Binary128Opts) -> bool {
    [Acc::Compensated as u32, Acc::Reproducible as u32].contains(&opts.accumulate)
}

pub(super) fn sum(values: &[Binary128], opts: Binary128Opts) -> Binary128 {
    let mode = RoundMode::of(opts.arith);
    if is_exact(opts) {
        let threads = threads(values.len(), TERM_NS, opts);
        return exact::sum(Numbers(values), Isa::of(opts.tier), mode, threads);
    }
    let mut sum = Binary128::ZERO;
    for &x in values {
        sum = scalar::add(sum, x, mode);
    }
    sum
}

/// The sum of products of the first numbers of both slices, as many as the shorter one has.
pub(super) fn dot(x: &[Binary128], y: &[Binary128], opts: Binary128Opts) -> Binary128 {
    let len = x.len().min(y.len());
    let (x, y) = (&x[..len], &y[..len]);
    let mode = RoundMode::of(opts.arith);
    if is_exact(opts) {
        let threads = threads(len, TERM_NS, opts);
        return exact::sum(Products(x, y), Isa::of(opts.tier), mode, threads);
    }
    chain(x, y, mode)
}

pub(super) fn norm2(values: &[Binary128], opts: Binary128Opts) -> Binary128 {
    scalar::sqrt(dot(values, values, opts), RoundMode::of(opts.arith))
}

/// Adds the products one after the other. Each step rounds once, and the first NaN stays.
pub(super) fn chain(x: &[Binary128], y: &[Binary128], mode: RoundMode) -> Binary128 {
    let mut sum = Binary128::ZERO;
    for (&x, &y) in x.iter().zip(y) {
        sum = scalar::fma(x, y, sum, mode);
        if sum.is_nan() {
            return sum;
        }
    }
    sum
}

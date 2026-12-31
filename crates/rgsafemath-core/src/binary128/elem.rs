// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Loops over the elements of slices.

use super::scalar::RoundMode;
use super::vector::{self, Map, Operation};
use super::words::Isa;
use super::{Binary128, Binary128Opts};
use crate::environment::in_default;
use crate::shared;

/// Lengths differ.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Binary128Error {
    Shape,
}

impl core::fmt::Display for Binary128Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => write!(f, "binary128 slice or matrix shape mismatch"),
        }
    }
}

/// The tier that runs for a request. [`super::Tier::Auto`] and tiers beyond those of this CPU
/// give its widest one. A tier without kernels of its own gives the next lower one.
pub fn selected_tier(requested: u32) -> u32 {
    Isa::of(requested).tier() as u32
}

/// `out[i] = a[i] + b[i]`.
pub fn add_slice(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    map(vector::Add, 2.0, [a, b], out, opts)
}

/// `out[i] = a[i] - b[i]`.
pub fn sub_slice(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    map(vector::Sub, 2.0, [a, b], out, opts)
}

/// `out[i] = a[i] * b[i]`.
pub fn mul_slice(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    map(vector::Mul, 2.0, [a, b], out, opts)
}

/// `out[i] = a[i] / b[i]`.
pub fn div_slice(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    map(vector::Div, 4.0, [a, b], out, opts)
}

/// `out[i] = sqrt(a[i])`.
pub fn sqrt_slice(
    a: &[Binary128],
    out: &mut [Binary128],
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    map(vector::Sqrt, 4.0, [a], out, opts)
}

/// `out[i] = a[i] * b[i] + c[i]`, rounded once.
pub fn fma_slice(
    a: &[Binary128],
    b: &[Binary128],
    c: &[Binary128],
    out: &mut [Binary128],
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    map(vector::Fma, 4.0, [a, b, c], out, opts)
}

/// Numbers that a thread computes at once.
const PART: usize = 1024;

/// `ns` is the time in nanoseconds that one number is expected to take.
fn map<O: Operation<N>, const N: usize>(
    _operation: O,
    ns: f64,
    inputs: [&[Binary128]; N],
    out: &mut [Binary128],
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    let len = out.len();
    if inputs.iter().any(|input| input.len() != len) {
        return Err(Binary128Error::Shape);
    }
    let isa = Isa::of(opts.tier);
    let row = |_: &mut (), i: usize, out: &mut [Binary128]| {
        let end = i * PART + out.len();
        isa.run(Map {
            _operation: core::marker::PhantomData::<O>,
            inputs: inputs.map(|input| &input[i * PART..end]),
            out,
            mode: RoundMode::of(opts.arith),
            stream: opts.streaming != 0,
        });
    };
    in_default(|| shared::for_rows_on(threads(len, ns, opts), out, PART, || (), row));
    Ok(())
}

/// Threads for `count` steps that take `ns` nanoseconds each.
#[inline(never)]
pub(super) fn threads(count: usize, ns: f64, opts: Binary128Opts) -> usize {
    let useful = match opts.share {
        0 => shared::threads(count as f64 * ns),
        share => count / share as usize,
    };
    useful.min(opts.threads as usize).max(1)
}

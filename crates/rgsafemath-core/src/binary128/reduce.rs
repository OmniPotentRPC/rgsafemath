// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Sum, dot product, and Euclidean norm.
//!
//! Plain rounds a running total. Compensated keeps a binary128 residual.
//! Reproducible adds the exact significands and rounds once, so the bits do
//! not depend on how many threads own the slices.
//! A run of finite products stays in a 384-bit window and rounds once.
//! A special, or a product that does not fit, spills into the full bins.

use crate::environment::in_default;
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use super::approx::{approx_add, approx_fma};
use super::arith::{self, add_toward_zero};
use super::round::{self, CANON_NAN, Class, RoundMode, classify, quiet, round_mag};
use super::sched;
use super::u256::{U256, widening_mul};
use super::{Acc, Arith, Binary128, Binary128Opts};

/// Lowest power of two that a product of two binary128 values can occupy.
const MIN_EXP: i32 = -32_988;
const LIMBS: usize = 2057;
const FLUSH: u32 = 1 << 20;

const NAN: u32 = 1;
const POS_INF: u32 = 2;
const NEG_INF: u32 = 4;
const NEG_ZERO: u32 = 8;
const NONZERO: u32 = 16;
const POS_ZERO: u32 = 32;
/// The recorded NaN came after a positive infinity in this accumulator.
const NAN_AFTER_POS_INF: u32 = 64;
/// The recorded NaN came after a negative infinity in this accumulator.
const NAN_AFTER_NEG_INF: u32 = 128;

pub(super) fn sum(xs: &[Binary128], opts: Binary128Opts) -> Binary128 {
    in_default(|| match acc(opts) {
        Acc::Compensated => comp_sum(xs, opts),
        Acc::Reproducible => repro_sum(xs, opts),
        Acc::Plain => plain_sum(xs, opts),
    })
}

pub(super) fn dot(x: &[Binary128], y: &[Binary128], opts: Binary128Opts) -> Binary128 {
    let n = x.len().min(y.len());
    in_default(|| match acc(opts) {
        Acc::Compensated => comp_dot(&x[..n], &y[..n], opts),
        Acc::Reproducible => repro_dot(&x[..n], &y[..n], opts),
        Acc::Plain => plain_dot(&x[..n], &y[..n], opts),
    })
}

pub(super) fn norm2(x: &[Binary128], opts: Binary128Opts) -> Binary128 {
    let square = dot(x, x, opts);
    if square.is_finite() && !is_full(square, opts) {
        square.sqrt()
    } else {
        norm2_scaled(x, square, opts)
    }
}

/// [`norm2`] where the sum of the squares overflows. The norm itself may not.
#[cold]
#[inline(never)]
fn norm2_scaled(x: &[Binary128], square: Binary128, opts: Binary128Opts) -> Binary128 {
    // Every scaled square is below `2^-16`. What underflows is far below the last bit.
    const DOWN: i32 = -8200;
    if x.iter().any(|x| !x.is_finite()) {
        return square.sqrt();
    }
    let down: Vec<_> = x.iter().map(|&x| x * power_of_two(DOWN)).collect();
    two_prod(dot(&down, &down, opts).sqrt(), power_of_two(-DOWN), opts).0
}

fn power_of_two(exponent: i32) -> Binary128 {
    let field = (exponent + round::EXP_BIAS) as u64;
    Binary128::from_bits(0, field << 48)
}

/// Reusable exact dot. One call serves every output of a thread.
pub(super) struct ReproDot;

impl ReproDot {
    pub(super) fn new() -> Self {
        Self
    }

    pub(super) fn eval(
        &mut self,
        x: &[Binary128],
        y: &[Binary128],
        stride: usize,
        len: usize,
        opts: Binary128Opts,
    ) -> Binary128 {
        let _ = self;
        dot_one(x, y, stride, len, opts)
    }
}

/// Dot of `x[0..len]` with `y[i * stride]`. One thread, so a product that
/// already split its rows does not split a single output again.
pub(super) fn dot_strided(
    x: &[Binary128],
    y: &[Binary128],
    stride: usize,
    len: usize,
    opts: Binary128Opts,
) -> Binary128 {
    let mut one = opts;
    one.threads = 1;
    match acc(one) {
        Acc::Compensated => {
            let mut c = Comp::new();
            for i in 0..len {
                c = c.add_prod(x[i], y[i * stride], one);
            }
            c.finish(one)
                .unwrap_or_else(|| dot_one(x, y, stride, len, one))
        }
        Acc::Reproducible => dot_one(x, y, stride, len, one),
        Acc::Plain => {
            if one.arith == 0 && stride == 1 {
                plain_chain(x, &y[..len])
            } else {
                let mut s = Binary128::ZERO;
                for i in 0..len {
                    s = chain_fma(x[i], y[i * stride], s, one);
                }
                s
            }
        }
    }
}

fn acc(opts: Binary128Opts) -> Acc {
    match opts.accumulate {
        1 => Acc::Compensated,
        2 => Acc::Reproducible,
        _ => Acc::Plain,
    }
}

fn plain_sum(xs: &[Binary128], opts: Binary128Opts) -> Binary128 {
    let parts = sched::run(xs.len(), opts.threads, opts.share, |lo, hi| {
        let mut s = Binary128::ZERO;
        for &x in &xs[lo..hi] {
            s = add_one(s, x, opts);
        }
        s
    });
    let mut s = Binary128::ZERO;
    for p in parts {
        s = add_one(s, p, opts);
    }
    if s.is_nan() {
        earliest_sum_nan(xs).unwrap_or(s)
    } else {
        s
    }
}

fn plain_dot(x: &[Binary128], y: &[Binary128], opts: Binary128Opts) -> Binary128 {
    let parts = sched::run(x.len(), opts.threads, opts.share, |lo, hi| {
        if opts.arith == 0 {
            plain_chain(&x[lo..hi], &y[lo..hi])
        } else {
            let mut s = Binary128::ZERO;
            for i in lo..hi {
                s = chain_fma(x[i], y[i], s, opts);
            }
            s
        }
    });
    let mut s = Binary128::ZERO;
    for p in parts {
        s = add_one(s, p, opts);
    }
    if s.is_nan() {
        earliest_dot_nan(x, y).unwrap_or(s)
    } else {
        s
    }
}

/// The earliest NaN event of a sum, in input order.
/// An opposite pair of infinities is an invalid operation at the later infinity.
#[cold]
#[inline(never)]
fn earliest_sum_nan(xs: &[Binary128]) -> Option<Binary128> {
    let mut infs = 0u32;
    for &x in xs {
        match classify(x) {
            Class::Nan(n) => return Some(n),
            Class::Inf(sign) => {
                if infs & opposite_inf(sign) != 0 {
                    return Some(CANON_NAN);
                }
                infs |= inf_flag(sign);
            }
            _ => {}
        }
    }
    None
}

/// The earliest NaN event of a dot product, in input order.
#[cold]
#[inline(never)]
fn earliest_dot_nan(x: &[Binary128], y: &[Binary128]) -> Option<Binary128> {
    let mut infs = 0u32;
    for i in 0..x.len() {
        let sign = match (classify(x[i]), classify(y[i])) {
            (Class::Nan(n), _) | (_, Class::Nan(n)) => return Some(n),
            (Class::Inf(_), Class::Zero(_)) | (Class::Zero(_), Class::Inf(_)) => {
                return Some(CANON_NAN);
            }
            (Class::Inf(sa), Class::Inf(sb)) => sa ^ sb,
            (Class::Inf(s), Class::Finite { sign, .. })
            | (Class::Finite { sign, .. }, Class::Inf(s)) => s ^ sign,
            _ => continue,
        };
        if infs & opposite_inf(sign) != 0 {
            return Some(CANON_NAN);
        }
        infs |= inf_flag(sign);
    }
    None
}

fn inf_flag(sign: u32) -> u32 {
    if sign == 0 { POS_INF } else { NEG_INF }
}

fn opposite_inf(sign: u32) -> u32 {
    if sign == 0 { NEG_INF } else { POS_INF }
}

fn add_one(a: Binary128, b: Binary128, opts: Binary128Opts) -> Binary128 {
    match opts.arith {
        x if x == Arith::Approximate as u32 => approx_add(a, b),
        x if x == Arith::TowardZero as u32 => add_toward_zero(a, b),
        _ => a + b,
    }
}

fn plain_chain(x: &[Binary128], y: &[Binary128]) -> Binary128 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("bmi2") {
        if let Some(value) = unsafe { super::arith::dot_unpacked(x, y) } {
            return value;
        }
        if let Some(value) = super::arith::dot_mixed(x, y) {
            return value;
        }
    }
    let mut s = Binary128::ZERO;
    for i in 0..x.len() {
        s = super::arith::fma_normals(x[i], y[i], s)
            .unwrap_or_else(|| chain_fma(x[i], y[i], s, Binary128Opts::correct()));
    }
    s
}

/// One step of a reduction chain.
/// A NaN already in the accumulator came first in input order.
/// That NaN keeps its sign and payload.
#[inline]
pub(super) fn chain_fma(
    a: Binary128,
    b: Binary128,
    acc: Binary128,
    opts: Binary128Opts,
) -> Binary128 {
    if acc.is_nan() {
        return quiet(acc);
    }
    fma_one(a, b, acc, opts)
}

fn fma_one(a: Binary128, b: Binary128, c: Binary128, opts: Binary128Opts) -> Binary128 {
    match opts.arith {
        x if x == Arith::Approximate as u32 => approx_fma(a, b, c),
        x if x == Arith::TowardZero as u32 => arith::fma_toward_zero(a, b, c),
        _ => a.fma(b, c),
    }
}

#[derive(Clone, Copy)]
struct Comp {
    sum: Binary128,
    err: Binary128,
    /// Whether rounding toward zero may have cut an overflow down to the largest number.
    full: bool,
}

/// Whether `x` is the largest number of its sign, which is what an overflow gives with rounding
/// toward zero.
fn is_full(x: Binary128, opts: Binary128Opts) -> bool {
    opts.arith == Arith::TowardZero as u32 && (x.hi << 1) >> 1 == 0x7ffe_ffff_ffff_ffff
}

impl Comp {
    fn new() -> Self {
        Self {
            sum: Binary128::ZERO,
            err: Binary128::ZERO,
            full: false,
        }
    }

    fn add(self, x: Binary128, opts: Binary128Opts) -> Self {
        let (s, e) = two_sum(self.sum, x, opts);
        Self {
            sum: s,
            err: add_one(self.err, e, opts),
            full: self.full || is_full(s, opts),
        }
    }

    fn add_prod(self, a: Binary128, b: Binary128, opts: Binary128Opts) -> Self {
        let (p, e) = two_prod(a, b, opts);
        let mut sum = self.add(p, opts);
        sum.full |= is_full(p, opts);
        // The error of a product that is not finite is a NaN or the opposite infinity.
        if p.is_finite() { sum.add(e, opts) } else { sum }
    }

    fn merge(self, other: Self, opts: Binary128Opts) -> Self {
        let (s, e) = two_sum(self.sum, other.sum, opts);
        let err = add_one(add_one(self.err, other.err, opts), e, opts);
        Self {
            sum: s,
            err,
            full: self.full || other.full || is_full(s, opts),
        }
    }

    /// The sum, unless a term or a running sum overflowed. The exact sum tells what it is then.
    fn finish(self, opts: Binary128Opts) -> Option<Binary128> {
        let value = add_one(self.sum, self.err, opts);
        (value.is_finite() && !self.full).then_some(value)
    }
}

fn two_sum(a: Binary128, b: Binary128, opts: Binary128Opts) -> (Binary128, Binary128) {
    let s = add_one(a, b, opts);
    let z = add_one(s, -a, opts);
    let e = add_one(
        add_one(a, -add_one(s, -z, opts), opts),
        add_one(b, -z, opts),
        opts,
    );
    (s, e)
}

fn two_prod(a: Binary128, b: Binary128, opts: Binary128Opts) -> (Binary128, Binary128) {
    let p = match opts.arith {
        x if x == Arith::Approximate as u32 => super::approx::approx_mul(a, b),
        x if x == Arith::TowardZero as u32 => arith::mul_toward_zero(a, b),
        _ => a * b,
    };
    let e = fma_one(a, b, -p, opts);
    (p, e)
}

fn comp_sum(xs: &[Binary128], opts: Binary128Opts) -> Binary128 {
    let parts = sched::run(xs.len(), opts.threads, opts.share, |lo, hi| {
        let mut c = Comp::new();
        for &x in &xs[lo..hi] {
            c = c.add(x, opts);
        }
        c
    });
    let mut c = Comp::new();
    for p in parts {
        c = c.merge(p, opts);
    }
    c.finish(opts).unwrap_or_else(|| repro_sum(xs, opts))
}

fn comp_dot(x: &[Binary128], y: &[Binary128], opts: Binary128Opts) -> Binary128 {
    let parts = sched::run(x.len(), opts.threads, opts.share, |lo, hi| {
        let mut c = Comp::new();
        for i in lo..hi {
            c = c.add_prod(x[i], y[i], opts);
        }
        c
    });
    let mut c = Comp::new();
    for p in parts {
        c = c.merge(p, opts);
    }
    c.finish(opts).unwrap_or_else(|| repro_dot(x, y, opts))
}

struct Exact {
    bins: Box<[i64]>,
    pending: u32,
    flags: u32,
    /// The earliest NaN in input order, quieted.
    nan: Binary128,
}

impl Exact {
    fn new() -> Self {
        Self {
            bins: vec![0i64; LIMBS].into_boxed_slice(),
            pending: 0,
            flags: 0,
            nan: CANON_NAN,
        }
    }

    fn note_nan(&mut self, n: Binary128) {
        if self.flags & NAN == 0 {
            self.flags |= NAN;
            if self.flags & POS_INF != 0 {
                self.flags |= NAN_AFTER_POS_INF;
            }
            if self.flags & NEG_INF != 0 {
                self.flags |= NAN_AFTER_NEG_INF;
            }
            self.nan = n;
        }
    }

    fn note_zero(&mut self, sign: u32) {
        self.flags |= if sign == 0 { POS_ZERO } else { NEG_ZERO };
    }

    fn add_value(&mut self, x: Binary128) {
        match classify(x) {
            Class::Nan(n) => self.note_nan(n),
            Class::Inf(s) => self.flag_inf(s),
            Class::Zero(s) => self.note_zero(s),
            Class::Finite { sign, lsb_exp, sig } => {
                self.flags |= NONZERO;
                self.add_mag(sign, lsb_exp, U256::from_u128(sig));
            }
        }
    }

    fn add_product(&mut self, a: Binary128, b: Binary128) {
        let ea = a.exp_field();
        let eb = b.exp_field();
        if ea.wrapping_sub(1) < 0x7ffe && eb.wrapping_sub(1) < 0x7ffe {
            let sign = ((a.hi ^ b.hi) >> 63) as u32;
            let xa = a.frac() | (1u128 << 112);
            let xb = b.frac() | (1u128 << 112);
            self.flags |= NONZERO;
            let exp = (ea as i32) + (eb as i32) - 2 * (round::EXP_BIAS + 112);
            self.add_mag(sign, exp, widening_mul(xa, xb));
            return;
        }
        match (classify(a), classify(b)) {
            (Class::Nan(n), _) | (_, Class::Nan(n)) => self.note_nan(n),
            (Class::Inf(sa), Class::Inf(sb)) => self.flag_inf(sa ^ sb),
            (Class::Inf(_), Class::Zero(_)) | (Class::Zero(_), Class::Inf(_)) => {
                self.note_nan(CANON_NAN)
            }
            (Class::Inf(s), Class::Finite { sign, .. })
            | (Class::Finite { sign, .. }, Class::Inf(s)) => self.flag_inf(s ^ sign),
            (Class::Zero(sa), Class::Zero(sb)) => self.note_zero(sa ^ sb),
            (Class::Zero(s), Class::Finite { sign, .. })
            | (Class::Finite { sign, .. }, Class::Zero(s)) => self.note_zero(s ^ sign),
            (
                Class::Finite {
                    sign: sa,
                    lsb_exp: ea,
                    sig: xa,
                },
                Class::Finite {
                    sign: sb,
                    lsb_exp: eb,
                    sig: xb,
                },
            ) => {
                self.flags |= NONZERO;
                self.add_mag(sa ^ sb, ea + eb, widening_mul(xa, xb));
            }
        }
    }

    fn flag_inf(&mut self, sign: u32) {
        let opposite = if sign == 0 { NEG_INF } else { POS_INF };
        if self.flags & opposite != 0 {
            self.note_nan(CANON_NAN);
        }
        if sign == 0 {
            self.flags |= POS_INF
        } else {
            self.flags |= NEG_INF
        }
    }

    fn add_mag(&mut self, sign: u32, lsb_exp: i32, mag: U256) {
        if mag.is_zero() {
            return;
        }
        let bit_pos = (lsb_exp - MIN_EXP) as usize;
        let limb0 = bit_pos / 32;
        let shift = (bit_pos % 32) as u32;
        let mut carry = 0u64;
        for chunk in 0..8 {
            let digit = limb32(mag, chunk);
            let combined = (digit << shift) + carry;
            let low = (combined & 0xffff_ffff) as i64;
            let idx = limb0 + chunk;
            if idx < LIMBS {
                if sign == 0 {
                    self.bins[idx] += low;
                } else {
                    self.bins[idx] -= low;
                }
            }
            carry = combined >> 32;
        }
        if carry != 0 {
            let idx = limb0 + 8;
            if idx < LIMBS {
                if sign == 0 {
                    self.bins[idx] += carry as i64;
                } else {
                    self.bins[idx] -= carry as i64;
                }
            }
        }
        self.pending += 1;
        if self.pending >= FLUSH {
            self.normalize();
        }
    }

    fn merge(&mut self, other: &Exact) {
        self.normalize();
        let mut rhs = Exact {
            bins: other.bins.clone(),
            pending: other.pending,
            flags: other.flags,
            nan: other.nan,
        };
        rhs.normalize();
        for i in 0..LIMBS {
            self.bins[i] += rhs.bins[i];
        }
        if self.flags & NAN == 0 && rhs.flags & NAN != 0 {
            // An infinity before this chunk and the opposite infinity inside it
            // make an invalid sum at that later infinity. A NaN after that
            // infinity in the later chunk is not the earliest NaN.
            let crossed_pos = self.flags & POS_INF != 0 && rhs.flags & NAN_AFTER_NEG_INF != 0;
            let crossed_neg = self.flags & NEG_INF != 0 && rhs.flags & NAN_AFTER_POS_INF != 0;
            if crossed_pos || crossed_neg {
                self.note_nan(CANON_NAN);
            } else {
                self.note_nan(rhs.nan);
                self.flags |= rhs.flags & (NAN_AFTER_POS_INF | NAN_AFTER_NEG_INF);
            }
        }
        if rhs.flags & POS_INF != 0 {
            self.flag_inf(0);
        }
        if rhs.flags & NEG_INF != 0 {
            self.flag_inf(1);
        }
        self.flags |= rhs.flags;
        self.pending = 0;
        self.normalize();
    }

    fn normalize(&mut self) {
        let mut carry = 0i64;
        for i in 0..LIMBS - 1 {
            let v = self.bins[i] + carry;
            self.bins[i] = v & 0xffff_ffff;
            carry = v >> 32;
        }
        self.bins[LIMBS - 1] += carry;
        self.pending = 0;
    }

    fn negate(&mut self) {
        let mut borrow = 0i64;
        for i in 0..LIMBS - 1 {
            let mut v = -self.bins[i] - borrow;
            if v < 0 {
                v += 1i64 << 32;
                borrow = 1;
            } else {
                borrow = 0;
            }
            self.bins[i] = v;
        }
        self.bins[LIMBS - 1] = -self.bins[LIMBS - 1] - borrow;
    }

    fn finish(&mut self, opts: Binary128Opts) -> Binary128 {
        self.normalize();
        if self.flags & NAN != 0 {
            return self.nan;
        }
        if self.flags & POS_INF != 0 && self.flags & NEG_INF != 0 {
            return CANON_NAN;
        }
        if self.flags & POS_INF != 0 {
            return Binary128::INFINITY;
        }
        if self.flags & NEG_INF != 0 {
            return Binary128::NEG_INFINITY;
        }
        let mut sign = 0u32;
        if self.bins[LIMBS - 1] < 0 {
            sign = 1;
            self.negate();
            self.normalize();
        }
        let mut highest = None;
        for i in (0..LIMBS).rev() {
            if self.bins[i] != 0 {
                highest = Some(i);
                break;
            }
        }
        let Some(h) = highest else {
            if self.flags & NEG_ZERO != 0 && self.flags & (POS_ZERO | NONZERO) == 0 {
                return Binary128::NEG_ZERO;
            }
            return Binary128::ZERO;
        };
        if self.bins[h] >= 1i64 << 32 {
            return if sign == 0 {
                Binary128::INFINITY
            } else {
                Binary128::NEG_INFINITY
            };
        }
        let start = h.saturating_sub(7);
        let mut mag = U256::zero();
        for i in start..=h {
            let digit = (self.bins[i] as u32) as u128;
            mag = place(mag, digit, ((i - start) * 32) as u32);
        }
        let exp0 = MIN_EXP + (start as i32) * 32;
        let sticky = self.bins[..start].iter().any(|b| *b != 0);
        let mode = if opts.arith == Arith::TowardZero as u32 {
            RoundMode::TowardZero
        } else {
            RoundMode::NearestEven
        };
        round_mag(sign, exp0, mag, sticky, mode)
    }
}

fn limb32(mag: U256, chunk: usize) -> u64 {
    let bit = chunk * 32;
    if bit >= 128 {
        ((mag.hi >> (bit - 128)) as u64) & 0xffff_ffff
    } else {
        ((mag.lo >> bit) as u64) & 0xffff_ffff
    }
}

fn place(mag: U256, digit: u128, bit: u32) -> U256 {
    if bit >= 128 {
        U256 {
            lo: mag.lo,
            hi: mag.hi | (digit << (bit - 128)),
        }
    } else {
        U256 {
            lo: mag.lo | (digit << bit),
            hi: mag.hi,
        }
    }
}

fn repro_sum(xs: &[Binary128], opts: Binary128Opts) -> Binary128 {
    let parts = sched::run(xs.len(), opts.threads, opts.share, |lo, hi| {
        let mut acc = Exact::new();
        for &x in &xs[lo..hi] {
            acc.add_value(x);
        }
        acc
    });
    let mut acc = Exact::new();
    for p in parts {
        acc.merge(&p);
    }
    acc.finish(opts)
}

fn repro_dot(x: &[Binary128], y: &[Binary128], opts: Binary128Opts) -> Binary128 {
    // One thread keeps the window and rounds it directly.
    // Several threads still merge full bins, in input order.
    if sched::thread_count(opts.threads, x.len()) <= 1 {
        return dot_one(x, y, 1, x.len(), opts);
    }
    // A span that fits the leading bins is summed exactly.
    // A wider span merges the full bins, in input order.
    if wide_sample(x, y)
        && let Some(value) = cluster_dot(x, y, x.len(), opts)
    {
        return value;
    }
    let parts = sched::run(x.len(), opts.threads, opts.share, |lo, hi| {
        partial_part(&x[lo..hi], &y[lo..hi])
    });
    let mut acc = None;
    for part in parts {
        acc = Some(match acc {
            None => part,
            Some(prev) => merge_part(prev, part),
        });
    }
    match acc {
        Some(part) => finish_part(part, opts),
        None => Binary128::ZERO,
    }
}

fn exponent_field(v: Binary128) -> u64 {
    (v.hi >> 48) & 0x7fff
}

fn magnitude_zero(v: Binary128) -> bool {
    v.lo == 0 && (v.hi & 0x7fff_ffff_ffff_ffff) == 0
}

/// Nearest overflow is infinity. Toward zero stops at the largest finite value.
fn positive_overflow(opts: Binary128Opts) -> Binary128 {
    if opts.arith == Arith::TowardZero as u32 {
        Binary128::from_bits(u64::MAX, 0x7ffe_ffff_ffff_ffff)
    } else {
        Binary128::INFINITY
    }
}

/// `Some` when every product is nonnegative and finite and one product is at
/// least `2^16384`. Later nonnegative terms cannot bring that sum back.
/// A special, a negative finite product, or an approximate request returns
/// `None` so the general sum still runs.
fn try_positive_overflow(
    x: &[Binary128],
    y: &[Binary128],
    stride: usize,
    len: usize,
    opts: Binary128Opts,
) -> Option<Binary128> {
    if len == 0 || opts.arith == Arith::Approximate as u32 {
        return None;
    }
    let mut saw = false;
    for i in 0..len {
        let a = x[i];
        let b = y[i * stride];
        let ea = exponent_field(a);
        let eb = exponent_field(b);
        if ea == 0x7fff || eb == 0x7fff {
            return None;
        }
        let negative = ((a.hi ^ b.hi) >> 63) == 1;
        if negative && !magnitude_zero(a) && !magnitude_zero(b) {
            return None;
        }
        // Two normals whose unbiased exponents sum to at least 16384.
        // The product is then at least 2^16384.
        if ea >= 1 && eb >= 1 && ea + eb >= 49_150 {
            saw = true;
        }
    }
    if saw {
        Some(positive_overflow(opts))
    } else {
        None
    }
}

/// Exact dot of `x[0..len]` with `y[i * stride]`.
pub(super) fn dot_one(
    x: &[Binary128],
    y: &[Binary128],
    stride: usize,
    len: usize,
    opts: Binary128Opts,
) -> Binary128 {
    if len == 0 {
        return Binary128::ZERO;
    }
    #[cfg(target_arch = "x86_64")]
    if stride == 1 {
        let y = &y[..len];
        let x = &x[..len];
        // A sample that already leaves the window skips the packed product.
        if !super::dot_x86::sample_span_exceeds(x, y) {
            if let Some(acc) = super::dot_x86::accum_unit(x, y) {
                return super::dot_x86::round_wide(acc, round_mode(opts));
            }
            if let Some(span) = super::dot_x86::accum_span(x, y) {
                return super::dot_x86::round_anchored(span.acc, span.anchor, round_mode(opts));
            }
        }
        // The cluster records an overflowing product in its own first pass.
        if wide_sample(x, y)
            && let Some(value) = cluster_dot(x, y, len, opts)
        {
            return value;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    if stride == 1 {
        let x = &x[..len];
        let y = &y[..len];
        if wide_sample(x, y)
            && let Some(value) = cluster_dot(x, y, len, opts)
        {
            return value;
        }
    }
    let mut win = Window::new();
    let mut spilled: Option<Exact> = None;
    for i in 0..len {
        let b = y[i * stride];
        if win.push(x[i], b) {
            continue;
        }
        let spilled = spilled.get_or_insert_with(Exact::new);
        win.flush(spilled);
        spilled.add_product(x[i], b);
    }
    if let Some(spilled) = spilled.as_mut() {
        win.flush(spilled);
        spilled.finish(opts)
    } else {
        win.finish(opts)
    }
}

/// Four exact dots that share one pass over `row`.
/// A column that leaves the window is recomputed on its own.
pub(super) fn dot4_exact(
    row: &[Binary128],
    cols: [&[Binary128]; 4],
    opts: Binary128Opts,
) -> [Binary128; 4] {
    let n = row.len();
    #[cfg(target_arch = "x86_64")]
    if let Some(out) = unit_dot4(row, cols, opts) {
        return out;
    }
    // A sample wider than 383 bits cannot fit the scalar window.
    // The cluster owns that dot, and a later narrow column is unaffected.
    #[cfg(target_arch = "x86_64")]
    if cols
        .iter()
        .all(|col| super::dot_x86::sample_window_exceeds(row, col))
    {
        let mut out = [Binary128::ZERO; 4];
        for j in 0..4 {
            out[j] = dot_one(row, cols[j], 1, n, opts);
        }
        return out;
    }
    let mut wins = [Window::new(), Window::new(), Window::new(), Window::new()];
    let mut failed = [false; 4];
    for (p, a) in row.iter().copied().enumerate() {
        for j in 0..4 {
            if failed[j] {
                continue;
            }
            if !wins[j].push(a, cols[j][p]) {
                failed[j] = true;
            }
        }
    }
    let mut out = [Binary128::ZERO; 4];
    for j in 0..4 {
        out[j] = if failed[j] {
            dot_one(row, cols[j], 1, n, opts)
        } else {
            wins[j].finish(opts)
        };
    }
    out
}

/// One worker's products. Finite values that fit stay in a window so the
/// workers can add those windows instead of the full bin array.
enum Part {
    Fast(Window),
    Slow(Exact),
}

#[cfg(target_arch = "x86_64")]
fn unit_dot4(
    row: &[Binary128],
    cols: [&[Binary128]; 4],
    opts: Binary128Opts,
) -> Option<[Binary128; 4]> {
    let mut out = [Binary128::ZERO; 4];
    let mode = round_mode(opts);
    for j in 0..4 {
        if super::dot_x86::sample_span_exceeds(row, cols[j]) {
            return None;
        }
        if let Some(acc) = super::dot_x86::accum_unit(row, cols[j]) {
            out[j] = super::dot_x86::round_wide(acc, mode);
            continue;
        }
        if let Some(span) = super::dot_x86::accum_span(row, cols[j]) {
            out[j] = super::dot_x86::round_anchored(span.acc, span.anchor, mode);
            continue;
        }
        return None;
    }
    Some(out)
}

#[cfg(target_arch = "x86_64")]
fn window_from_wide(acc: super::dot_x86::WideAcc, anchor: i32) -> Window {
    Window {
        pos: Limbs { w: acc.pos },
        neg: Limbs { w: acc.neg },
        hot_ea: 0,
        hot_eb: 0,
        hot: false,
        anchor,
        anchored: acc.saw,
        flags: if acc.saw { NONZERO } else { 0 },
    }
}

fn partial_part(x: &[Binary128], y: &[Binary128]) -> Part {
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(acc) = super::dot_x86::accum_unit(x, y) {
            return Part::Fast(window_from_wide(acc, -224));
        }
        if let Some(span) = super::dot_x86::accum_span(x, y) {
            return Part::Fast(window_from_wide(span.acc, span.anchor));
        }
    }
    let mut win = Window::new();
    for i in 0..x.len() {
        if win.push(x[i], y[i]) {
            continue;
        }
        let mut exact = Exact::new();
        win.flush(&mut exact);
        exact.add_product(x[i], y[i]);
        for j in (i + 1)..x.len() {
            exact.add_product(x[j], y[j]);
        }
        return Part::Slow(exact);
    }
    Part::Fast(win)
}

fn merge_part(left: Part, right: Part) -> Part {
    match (left, right) {
        (Part::Fast(mut win), Part::Fast(other)) => {
            if win.absorb(other) {
                Part::Fast(win)
            } else {
                let mut exact = Exact::new();
                win.flush(&mut exact);
                let mut other = other;
                other.flush(&mut exact);
                Part::Slow(exact)
            }
        }
        (Part::Fast(mut win), Part::Slow(slow)) => {
            let mut exact = Exact::new();
            win.flush(&mut exact);
            exact.merge(&slow);
            Part::Slow(exact)
        }
        (Part::Slow(mut exact), Part::Fast(mut win)) => {
            let mut other = Exact::new();
            win.flush(&mut other);
            exact.merge(&other);
            Part::Slow(exact)
        }
        (Part::Slow(mut exact), Part::Slow(slow)) => {
            exact.merge(&slow);
            Part::Slow(exact)
        }
    }
}

fn finish_part(part: Part, opts: Binary128Opts) -> Binary128 {
    match part {
        Part::Fast(win) => win.finish(opts),
        Part::Slow(mut exact) => exact.finish(opts),
    }
}

/// 384-bit magnitude. Bit 0 has weight `2^anchor` once a product has been seen.
#[derive(Clone, Copy)]
struct Limbs {
    w: [u64; 6],
}

impl Limbs {
    const fn zero() -> Self {
        Self { w: [0; 6] }
    }

    fn is_zero(self) -> bool {
        self.w.iter().all(|part| *part == 0)
    }

    fn msb(self) -> Option<u32> {
        for i in (0..6).rev() {
            if self.w[i] != 0 {
                return Some(i as u32 * 64 + 63 - self.w[i].leading_zeros());
            }
        }
        None
    }

    /// Shift left. `None` when a set bit would leave the 384-bit window.
    fn shl(self, shift: u32) -> Option<Self> {
        if shift == 0 {
            return Some(self);
        }
        if shift >= 384 {
            return None;
        }
        let words = (shift / 64) as usize;
        let bits = shift % 64;
        for part in &self.w[6 - words..] {
            if *part != 0 {
                return None;
            }
        }
        if bits != 0 && self.w[5 - words] >> (64 - bits) != 0 {
            return None;
        }
        let mut out = Self::zero();
        if bits == 0 {
            for i in 0..(6 - words) {
                out.w[i + words] = self.w[i];
            }
            return Some(out);
        }
        let mut carry = 0u64;
        for i in 0..(6 - words) {
            let value = self.w[i];
            out.w[i + words] = (value << bits) | carry;
            carry = value >> (64 - bits);
        }
        if carry != 0 {
            return None;
        }
        Some(out)
    }

    fn add_prod(&mut self, prod: U256, bit: u32) -> bool {
        if bit >= 384 {
            return prod.is_zero();
        }
        let src = [
            prod.lo as u64,
            (prod.lo >> 64) as u64,
            prod.hi as u64,
            (prod.hi >> 64) as u64,
        ];
        let mut part = [0u64; 6];
        let word = (bit / 64) as usize;
        let sh = bit % 64;
        if sh == 0 {
            for i in 0..4 {
                if word + i >= 6 {
                    if src[i] != 0 {
                        return false;
                    }
                } else {
                    part[word + i] = src[i];
                }
            }
        } else {
            let mut prev = 0u64;
            for i in 0..4 {
                let cur = src[i];
                let low = (cur << sh) | prev;
                prev = cur >> (64 - sh);
                if word + i >= 6 {
                    if low != 0 {
                        return false;
                    }
                } else {
                    part[word + i] = low;
                }
            }
            if prev != 0 {
                if word + 4 >= 6 {
                    return false;
                }
                part[word + 4] = prev;
            }
        }
        let mut tmp = self.w;
        let mut carry = 0u64;
        for i in 0..6 {
            let (sum, c1) = tmp[i].overflowing_add(part[i]);
            let (sum, c2) = sum.overflowing_add(carry);
            tmp[i] = sum;
            carry = u64::from(c1) + u64::from(c2);
        }
        if carry != 0 {
            return false;
        }
        self.w = tmp;
        true
    }

    /// Add a product whose least bit already sits on bit 0.
    #[inline(always)]
    fn add_aligned(&mut self, prod: U256) -> bool {
        let lo = (self.w[0] as u128) | ((self.w[1] as u128) << 64);
        let hi = (self.w[2] as u128) | ((self.w[3] as u128) << 64);
        let (lo, c0) = lo.overflowing_add(prod.lo);
        let (hi, c1) = hi.overflowing_add(prod.hi);
        let (hi, c2) = hi.overflowing_add(u128::from(c0));
        let carry = u64::from(c1) + u64::from(c2);
        let (w4, c4) = self.w[4].overflowing_add(carry);
        if c4 {
            // `carry` is at most 2, so one overflow means the next limb gains 1.
            let (w5, c5) = self.w[5].overflowing_add(1);
            if c5 {
                return false;
            }
            self.w[5] = w5;
        }
        self.w[0] = lo as u64;
        self.w[1] = (lo >> 64) as u64;
        self.w[2] = hi as u64;
        self.w[3] = (hi >> 64) as u64;
        self.w[4] = w4;
        true
    }

    fn cmp(self, other: Self) -> core::cmp::Ordering {
        for i in (0..6).rev() {
            match self.w[i].cmp(&other.w[i]) {
                core::cmp::Ordering::Equal => {}
                order => return order,
            }
        }
        core::cmp::Ordering::Equal
    }

    fn add_limbs(self, other: Self) -> Option<Self> {
        let mut out = Self::zero();
        let mut carry = 0u64;
        for i in 0..6 {
            let (sum, c1) = self.w[i].overflowing_add(other.w[i]);
            let (sum, c2) = sum.overflowing_add(carry);
            out.w[i] = sum;
            carry = u64::from(c1) + u64::from(c2);
        }
        if carry == 0 { Some(out) } else { None }
    }

    fn sub(self, other: Self) -> Self {
        let mut out = Self::zero();
        let mut borrow = 0u64;
        for i in 0..6 {
            let (d1, b1) = self.w[i].overflowing_sub(other.w[i]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            out.w[i] = d2;
            borrow = u64::from(b1) + u64::from(b2);
        }
        debug_assert_eq!(borrow, 0);
        out
    }

    fn low_u256(self) -> U256 {
        U256 {
            lo: (self.w[0] as u128) | ((self.w[1] as u128) << 64),
            hi: (self.w[2] as u128) | ((self.w[3] as u128) << 64),
        }
    }

    /// Bits `[shift, shift + 256)`, and whether any bit below `shift` was set.
    fn shr_u256(self, shift: u32) -> (U256, bool) {
        let word = (shift / 64) as usize;
        let bits = shift % 64;
        let mut sticky = self.w[..word].iter().any(|part| *part != 0);
        if bits != 0 && word < 6 && self.w[word] & ((1u64 << bits) - 1) != 0 {
            sticky = true;
        }
        let out = [
            self.word_at(shift),
            self.word_at(shift + 64),
            self.word_at(shift + 128),
            self.word_at(shift + 192),
        ];
        (
            U256 {
                lo: (out[0] as u128) | ((out[1] as u128) << 64),
                hi: (out[2] as u128) | ((out[3] as u128) << 64),
            },
            sticky,
        )
    }

    fn word_at(self, bit: u32) -> u64 {
        if bit >= 384 {
            return 0;
        }
        let word = (bit / 64) as usize;
        let bits = bit % 64;
        if bits == 0 {
            return self.w[word];
        }
        let lo = self.w[word] >> bits;
        let hi = if word + 1 < 6 {
            self.w[word + 1] << (64 - bits)
        } else {
            0
        };
        lo | hi
    }
}

/// Finite products whose least bits stay inside one 384-bit window.
#[derive(Clone, Copy)]
struct Window {
    pos: Limbs,
    neg: Limbs,
    /// Exponent pair that currently lands on bit 0. Normals only.
    hot_ea: u64,
    hot_eb: u64,
    hot: bool,
    anchor: i32,
    anchored: bool,
    flags: u32,
}

impl Window {
    const fn new() -> Self {
        Self {
            pos: Limbs::zero(),
            neg: Limbs::zero(),
            hot_ea: 0,
            hot_eb: 0,
            hot: false,
            anchor: 0,
            anchored: false,
            flags: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, a: Binary128, b: Binary128) -> bool {
        let ea = (a.hi >> 48) & 0x7fff;
        let eb = (b.hi >> 48) & 0x7fff;
        if ea == 0x7fff || eb == 0x7fff {
            return false;
        }
        if self.hot && ea == self.hot_ea && eb == self.hot_eb {
            let sign = ((a.hi ^ b.hi) >> 63) as u32;
            let prod = widening_mul(normal_sig(a), normal_sig(b));
            return self.add_unshifted(sign, prod);
        }
        if is_zero_mag(a, ea) || is_zero_mag(b, eb) {
            self.note_zero(((a.hi ^ b.hi) >> 63) as u32);
            return true;
        }
        let fa = mag_factor(a, ea);
        let fb = mag_factor(b, eb);
        self.push_mag(
            fa.sign ^ fb.sign,
            fa.lsb + fb.lsb,
            widening_mul(fa.sig, fb.sig),
            ea,
            eb,
        )
    }

    #[inline(always)]
    fn add_unshifted(&mut self, sign: u32, prod: U256) -> bool {
        let slot = if sign == 0 {
            &mut self.pos
        } else {
            &mut self.neg
        };
        if !slot.add_aligned(prod) {
            return false;
        }
        self.flags |= NONZERO;
        true
    }

    fn push_mag(&mut self, sign: u32, lsb: i32, prod: U256, ea: u64, eb: u64) -> bool {
        // The whole window has to land in the bin array, or the slow path owns it.
        if !self.anchored {
            if !span_fits(lsb) {
                return false;
            }
            let mut pos = Limbs::zero();
            let mut neg = Limbs::zero();
            let fits = if sign == 0 {
                pos.add_aligned(prod)
            } else {
                neg.add_aligned(prod)
            };
            if !fits {
                return false;
            }
            self.pos = pos;
            self.neg = neg;
            self.anchor = lsb;
            self.anchored = true;
            self.remember(ea, eb);
            self.flags |= NONZERO;
            return true;
        }
        let delta = i64::from(lsb) - i64::from(self.anchor);
        if delta >= 0 {
            if delta >= 384 {
                return false;
            }
            let mut pos = self.pos;
            let mut neg = self.neg;
            let fits = if sign == 0 {
                pos.add_prod(prod, delta as u32)
            } else {
                neg.add_prod(prod, delta as u32)
            };
            if !fits {
                return false;
            }
            self.pos = pos;
            self.neg = neg;
            if delta == 0 {
                self.remember(ea, eb);
            }
            self.flags |= NONZERO;
            return true;
        }
        let shift = (-delta) as u32;
        if shift >= 384 || !span_fits(lsb) {
            return false;
        }
        let Some(mut pos) = self.pos.shl(shift) else {
            return false;
        };
        let Some(mut neg) = self.neg.shl(shift) else {
            return false;
        };
        let fits = if sign == 0 {
            pos.add_aligned(prod)
        } else {
            neg.add_aligned(prod)
        };
        if !fits {
            return false;
        }
        self.pos = pos;
        self.neg = neg;
        self.anchor = lsb;
        // The old hot pair no longer sits on bit 0.
        self.hot = false;
        self.remember(ea, eb);
        self.flags |= NONZERO;
        true
    }

    fn remember(&mut self, ea: u64, eb: u64) {
        if !self.hot && ea != 0 && eb != 0 {
            self.hot_ea = ea;
            self.hot_eb = eb;
            self.hot = true;
        }
    }

    fn note_zero(&mut self, sign: u32) {
        self.flags |= if sign == 0 { POS_ZERO } else { NEG_ZERO };
    }

    /// Add another finished window. A `false` return leaves this window as it was.
    fn absorb(&mut self, other: Self) -> bool {
        if !other.anchored {
            self.flags |= other.flags;
            return true;
        }
        if !self.anchored {
            let flags = self.flags | other.flags;
            *self = other;
            self.flags = flags;
            return true;
        }
        let (pos, neg, anchor) = if other.anchor == self.anchor {
            let Some(pos) = self.pos.add_limbs(other.pos) else {
                return false;
            };
            let Some(neg) = self.neg.add_limbs(other.neg) else {
                return false;
            };
            (pos, neg, self.anchor)
        } else if other.anchor > self.anchor {
            let delta = (other.anchor - self.anchor) as u32;
            let Some(pos) = other.pos.shl(delta) else {
                return false;
            };
            let Some(neg) = other.neg.shl(delta) else {
                return false;
            };
            let Some(pos) = self.pos.add_limbs(pos) else {
                return false;
            };
            let Some(neg) = self.neg.add_limbs(neg) else {
                return false;
            };
            (pos, neg, self.anchor)
        } else {
            let delta = (self.anchor - other.anchor) as u32;
            let Some(pos) = self.pos.shl(delta) else {
                return false;
            };
            let Some(neg) = self.neg.shl(delta) else {
                return false;
            };
            let Some(pos) = pos.add_limbs(other.pos) else {
                return false;
            };
            let Some(neg) = neg.add_limbs(other.neg) else {
                return false;
            };
            (pos, neg, other.anchor)
        };
        self.pos = pos;
        self.neg = neg;
        self.anchor = anchor;
        self.flags |= other.flags;
        self.hot = false;
        true
    }

    fn finish(&self, opts: Binary128Opts) -> Binary128 {
        let mode = round_mode(opts);
        if !self.anchored {
            return signed_zero(self.flags);
        }
        let (sign, mag) = mag_diff(self.pos, self.neg);
        let Some(msb) = mag.msb() else {
            return signed_zero(self.flags);
        };
        if msb <= 255 {
            round_mag(sign, self.anchor, mag.low_u256(), false, mode)
        } else {
            let shift = msb - 255;
            let (kept, sticky) = mag.shr_u256(shift);
            round_mag(sign, self.anchor + shift as i32, kept, sticky, mode)
        }
    }

    fn flush(&mut self, exact: &mut Exact) {
        if self.anchored {
            deposit(exact, 0, self.anchor, self.pos);
            deposit(exact, 1, self.anchor, self.neg);
        }
        exact.flags |= self.flags;
        *self = Self::new();
    }
}

/// Products whose least bits lie in this many places share one small bin row.
/// A narrower span stays on the 384-bit window.
const CLUSTER_MARGIN: i32 = 400;
const CLUSTER_DEFER: i32 = 100;
const CLUSTER_BINS: usize = 24;

enum ProdKind {
    Special,
    Zero(u32),
    Finite { lsb: i32 },
}

fn factor_lsb(exp: u64) -> i32 {
    if exp == 0 {
        round::SUB_LSB
    } else {
        exp as i32 - round::EXP_BIAS - 112
    }
}

fn prod_kind(a: Binary128, b: Binary128) -> ProdKind {
    let ea = (a.hi >> 48) & 0x7fff;
    let eb = (b.hi >> 48) & 0x7fff;
    if ea == 0x7fff || eb == 0x7fff {
        return ProdKind::Special;
    }
    if is_zero_mag(a, ea) || is_zero_mag(b, eb) {
        return ProdKind::Zero(((a.hi ^ b.hi) >> 63) as u32);
    }
    ProdKind::Finite {
        lsb: factor_lsb(ea) + factor_lsb(eb),
    }
}

/// True when a few lanes already span more than the fast window.
fn wide_sample(x: &[Binary128], y: &[Binary128]) -> bool {
    let n = x.len().min(y.len());
    if n < 2 {
        return false;
    }
    let mut min_l = i32::MAX;
    let mut max_l = i32::MIN;
    let mut saw = false;
    for i in [0, n / 3, (2 * n) / 3, n - 1] {
        match prod_kind(x[i], y[i]) {
            ProdKind::Special => return true,
            ProdKind::Zero(_) => {}
            ProdKind::Finite { lsb } => {
                saw = true;
                min_l = min_l.min(lsb);
                max_l = max_l.max(lsb);
            }
        }
    }
    saw && max_l.saturating_sub(min_l) > CLUSTER_DEFER
}

/// Exact sum of products whose least bits lie in the leading bins.
/// A product below that margin still overlaps the round bit of a leading tie,
/// so this returns `None` and the full bin array owns the sum.
fn cluster_dot(
    x: &[Binary128],
    y: &[Binary128],
    len: usize,
    opts: Binary128Opts,
) -> Option<Binary128> {
    if len == 0 {
        return Some(Binary128::ZERO);
    }
    // A long dot overflows, or it does not, in one tight pass.
    // A short matrix dot folds that test into the pass below, so a finite
    // product does not walk its exponents twice.
    if len >= 4096
        && let Some(value) = try_positive_overflow(x, y, 1, len, opts)
    {
        return Some(value);
    }
    let mut max_lsb = i32::MIN;
    let mut min_lsb = i32::MAX;
    let mut saw = false;
    let mut saw_negative = false;
    let mut saw_overflow = false;
    for i in 0..len {
        match prod_kind(x[i], y[i]) {
            ProdKind::Special => return None,
            ProdKind::Zero(_) => {}
            ProdKind::Finite { lsb } => {
                saw = true;
                let ea = (x[i].hi >> 48) & 0x7fff;
                let eb = (y[i].hi >> 48) & 0x7fff;
                if ((x[i].hi ^ y[i].hi) >> 63) == 1 {
                    saw_negative = true;
                }
                // Two normals whose unbiased exponents sum to at least 16384.
                // The product is then at least 2^16384.
                if ea >= 1 && eb >= 1 && ea + eb >= 49_150 {
                    saw_overflow = true;
                }
                max_lsb = max_lsb.max(lsb);
                min_lsb = min_lsb.min(lsb);
            }
        }
    }
    // One product at or above 2^16384, and no negative finite product.
    // Later nonnegative terms cannot bring that sum back, so the multiply
    // pass is not required. Approximate arithmetic keeps the general sum.
    if saw_overflow && !saw_negative && opts.arith != Arith::Approximate as u32 {
        return Some(positive_overflow(opts));
    }
    if !saw || max_lsb.saturating_sub(min_lsb) <= CLUSTER_DEFER {
        return None;
    }
    let anchor = max_lsb - CLUSTER_MARGIN;
    let mut bins = [0i64; CLUSTER_BINS];
    let mut flags = 0u32;
    for i in 0..len {
        match prod_kind(x[i], y[i]) {
            ProdKind::Special => return None,
            ProdKind::Zero(sign) => {
                flags |= if sign == 0 { POS_ZERO } else { NEG_ZERO };
            }
            ProdKind::Finite { lsb } => {
                flags |= NONZERO;
                // The significand sits up to 225 bits above `lsb`. Dropping
                // every product below the anchor throws that mass away and a
                // sticky bit cannot stand in for a cancelled tail.
                if lsb < anchor {
                    return None;
                }
                let ea = (x[i].hi >> 48) & 0x7fff;
                let eb = (y[i].hi >> 48) & 0x7fff;
                let fa = mag_factor(x[i], ea);
                let fb = mag_factor(y[i], eb);
                let prod = widening_mul(fa.sig, fb.sig);
                if !cluster_add(&mut bins, anchor, fa.sign ^ fb.sign, lsb, prod) {
                    return None;
                }
            }
        }
    }
    cluster_round(&mut bins, anchor, flags, opts)
}

#[inline(always)]
fn cluster_add(
    bins: &mut [i64; CLUSTER_BINS],
    anchor: i32,
    sign: u32,
    lsb: i32,
    mag: U256,
) -> bool {
    if mag.is_zero() {
        return true;
    }
    let bit_pos = lsb - anchor;
    if bit_pos < 0 {
        return false;
    }
    let limb0 = (bit_pos / 32) as usize;
    let shift = (bit_pos % 32) as u32;
    let mut carry = 0u64;
    for chunk in 0..8 {
        let digit = limb32(mag, chunk);
        let combined = (digit << shift) + carry;
        let low = (combined & 0xffff_ffff) as i64;
        let idx = limb0 + chunk;
        if idx >= CLUSTER_BINS {
            if low != 0 {
                return false;
            }
        } else if !cluster_acc(&mut bins[idx], low, sign) {
            return false;
        }
        carry = combined >> 32;
    }
    if carry != 0 {
        let idx = limb0 + 8;
        if idx >= CLUSTER_BINS || !cluster_acc(&mut bins[idx], carry as i64, sign) {
            return false;
        }
    }
    true
}

#[inline(always)]
fn cluster_acc(bin: &mut i64, term: i64, sign: u32) -> bool {
    let (next, overflowed) = if sign == 0 {
        bin.overflowing_add(term)
    } else {
        bin.overflowing_sub(term)
    };
    if overflowed {
        return false;
    }
    *bin = next;
    true
}

fn cluster_norm(bins: &mut [i64; CLUSTER_BINS]) -> bool {
    let mut carry = 0i64;
    for bin in bins.iter_mut().take(CLUSTER_BINS - 1) {
        let Some(value) = bin.checked_add(carry) else {
            return false;
        };
        *bin = value & 0xffff_ffff;
        carry = value >> 32;
    }
    let Some(tail) = bins[CLUSTER_BINS - 1].checked_add(carry) else {
        return false;
    };
    bins[CLUSTER_BINS - 1] = tail;
    true
}

fn cluster_negate(bins: &mut [i64; CLUSTER_BINS]) -> bool {
    let mut borrow = 0i64;
    for bin in bins.iter_mut().take(CLUSTER_BINS - 1) {
        let Some(neg) = bin.checked_neg() else {
            return false;
        };
        let Some(mut value) = neg.checked_sub(borrow) else {
            return false;
        };
        if value < 0 {
            value += 1i64 << 32;
            borrow = 1;
        } else {
            borrow = 0;
        }
        *bin = value;
    }
    let Some(neg) = bins[CLUSTER_BINS - 1].checked_neg() else {
        return false;
    };
    let Some(tail) = neg.checked_sub(borrow) else {
        return false;
    };
    bins[CLUSTER_BINS - 1] = tail;
    true
}

fn cluster_round(
    bins: &mut [i64; CLUSTER_BINS],
    anchor: i32,
    flags: u32,
    opts: Binary128Opts,
) -> Option<Binary128> {
    if !cluster_norm(bins) {
        return None;
    }
    let mut sign = 0u32;
    if bins[CLUSTER_BINS - 1] < 0 {
        sign = 1;
        if !cluster_negate(bins) || !cluster_norm(bins) {
            return None;
        }
    }
    if bins[CLUSTER_BINS - 1] < 0 || bins[CLUSTER_BINS - 1] >= (1i64 << 32) {
        return None;
    }
    let mut highest = None;
    for i in (0..CLUSTER_BINS).rev() {
        if bins[i] != 0 {
            highest = Some(i);
            break;
        }
    }
    let Some(h) = highest else {
        return Some(signed_zero(flags));
    };
    let start = h.saturating_sub(7);
    let mut mag = U256::zero();
    for (offset, bin) in bins[start..=h].iter().enumerate() {
        let digit = (*bin as u32) as u128;
        mag = place(mag, digit, (offset * 32) as u32);
    }
    let exp0 = anchor + (start as i32) * 32;
    let low_sticky = bins[..start].iter().any(|bin| *bin != 0);
    Some(round_mag(sign, exp0, mag, low_sticky, round_mode(opts)))
}

fn span_fits(lsb: i32) -> bool {
    let top = i64::from(lsb) + 383 - i64::from(MIN_EXP);
    top >= 0 && top < i64::from(LIMBS as u32) * 32
}

fn round_mode(opts: Binary128Opts) -> RoundMode {
    if opts.arith == Arith::TowardZero as u32 {
        RoundMode::TowardZero
    } else {
        RoundMode::NearestEven
    }
}

fn signed_zero(flags: u32) -> Binary128 {
    if flags & NEG_ZERO != 0 && flags & (POS_ZERO | NONZERO) == 0 {
        Binary128::NEG_ZERO
    } else {
        Binary128::ZERO
    }
}

fn mag_diff(pos: Limbs, neg: Limbs) -> (u32, Limbs) {
    match pos.cmp(neg) {
        core::cmp::Ordering::Less => (1, neg.sub(pos)),
        _ => (0, pos.sub(neg)),
    }
}

fn deposit(exact: &mut Exact, sign: u32, lsb: i32, mag: Limbs) {
    if mag.is_zero() {
        return;
    }
    let low = mag.low_u256();
    if !low.is_zero() {
        exact.add_mag(sign, lsb, low);
    }
    let top = (mag.w[4] as u128) | ((mag.w[5] as u128) << 64);
    if top != 0 {
        exact.add_mag(sign, lsb + 256, U256 { lo: top, hi: 0 });
    }
}

struct MagFactor {
    sign: u32,
    lsb: i32,
    sig: u128,
}

fn mag_factor(x: Binary128, exp: u64) -> MagFactor {
    let sign = (x.hi >> 63) as u32;
    let frac = ((x.hi & 0x0000_ffff_ffff_ffff) as u128) << 64 | (x.lo as u128);
    if exp == 0 {
        MagFactor {
            sign,
            lsb: round::SUB_LSB,
            sig: frac,
        }
    } else {
        MagFactor {
            sign,
            lsb: exp as i32 - round::EXP_BIAS - 112,
            sig: frac | (1u128 << 112),
        }
    }
}

#[inline(always)]
fn normal_sig(x: Binary128) -> u128 {
    let frac = ((x.hi & 0x0000_ffff_ffff_ffff) as u128) << 64 | (x.lo as u128);
    frac | (1u128 << 112)
}

fn is_zero_mag(x: Binary128, exp: u64) -> bool {
    exp == 0 && x.lo == 0 && (x.hi & 0x0000_ffff_ffff_ffff) == 0
}

#[cfg(test)]
mod window_tests {
    use super::{Exact, dot_one, dot4_exact, finish_part, merge_part, partial_part};
    use crate::binary128::{Acc, Arith, Binary128, Binary128Opts};
    use alloc::vec;
    use alloc::vec::Vec;

    fn slow(x: &[Binary128], y: &[Binary128], opts: Binary128Opts) -> Binary128 {
        let mut exact = Exact::new();
        for i in 0..x.len().min(y.len()) {
            exact.add_product(x[i], y[i]);
        }
        exact.finish(opts)
    }

    fn merged(x: &[Binary128], y: &[Binary128], opts: Binary128Opts) -> Binary128 {
        let mid = x.len() / 2;
        let left = partial_part(&x[..mid], &y[..mid]);
        let right = partial_part(&x[mid..], &y[mid..]);
        finish_part(merge_part(left, right), opts)
    }

    fn check(x: &[Binary128], y: &[Binary128], opts: Binary128Opts) {
        let expect = slow(x, y, opts);
        assert_eq!(dot_one(x, y, 1, x.len(), opts), expect);
        assert_eq!(merged(x, y, opts), expect);
        let mut wide = Vec::with_capacity(y.len() * 3);
        for value in y {
            wide.push(*value);
            wide.push(Binary128::NAN);
            wide.push(Binary128::ONE);
        }
        if !y.is_empty() {
            assert_eq!(dot_one(x, &wide, 3, x.len(), opts), expect);
        }
    }

    fn repro(arith: u32) -> Binary128Opts {
        Binary128Opts {
            arith,
            accumulate: Acc::Reproducible as u32,
            ..Binary128Opts::default()
        }
    }

    fn unit(n: usize, seed: u64, sign: bool) -> Vec<Binary128> {
        let mut state = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mut hi = 0x3fff_0000_0000_0000 | (state & 0x0000_ffff_ffff_ffff);
            if sign && state & 0x80 != 0 {
                hi |= 1u64 << 63;
            }
            out.push(Binary128::from_bits(state, hi));
        }
        out
    }

    #[test]
    fn window_matches_the_bins() {
        let near = repro(Arith::Correct as u32);
        let zero = repro(Arith::TowardZero as u32);
        for n in [0usize, 1, 2, 3, 7, 64, 65, 300, 1024] {
            let x = unit(n, 3, false);
            let y = unit(n, 9, false);
            check(&x, &y, near);
            check(&x, &y, zero);
            check(&unit(n, 4, true), &unit(n, 5, true), near);
        }
        let mut x = unit(40, 11, true);
        let mut y = unit(40, 13, true);
        x[5] = Binary128::ZERO;
        y[8] = Binary128::NEG_ZERO;
        x[9] = Binary128::from_bits(1, 0);
        y[9] = Binary128::from_bits(3, 0);
        check(&x, &y, near);
        // Exponents differ by up to 40, still inside one window.
        let mut state = 17u64;
        let mut spread_x = Vec::new();
        let mut spread_y = Vec::new();
        for _ in 0..48 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let exp = 0x3fff + (state % 40);
            let hi = (exp << 48) | (state & 0xff);
            spread_x.push(Binary128::from_bits(state, hi));
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let exp = 0x3ff0 + (state % 30);
            let sign = (state & 4) << 61;
            spread_y.push(Binary128::from_bits(state >> 3, sign | (exp << 48) | 1));
        }
        check(&spread_x, &spread_y, near);
        check(&spread_x, &spread_y, zero);
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        if super::super::dot_x86::ifma_ready() {
            assert!(super::super::dot_x86::accum_span(&spread_x, &spread_y).is_some());
        }
        let spread_cols = [
            spread_x.clone(),
            spread_y.clone(),
            spread_x.clone(),
            spread_y.clone(),
        ];
        let got = dot4_exact(
            &spread_x,
            [
                &spread_cols[0],
                &spread_cols[1],
                &spread_cols[2],
                &spread_cols[3],
            ],
            near,
        );
        for j in 0..4 {
            assert_eq!(got[j], slow(&spread_x, &spread_cols[j], near));
        }
        // Far exponents spill out of the window and must still match.
        let hi_x = [
            Binary128::from_bits(1, 0x7ffe_0000_0000_0000),
            Binary128::from_bits(1, 0x0001_0000_0000_0000),
            Binary128::from_bits(u64::MAX, 0x7ffe_ffff_ffff_ffff),
        ];
        let hi_y = [
            Binary128::from_bits(1, 0x7ffe_0000_0000_0001),
            Binary128::ONE,
            Binary128::from_bits(1, 0x3fff_0000_0000_0000),
        ];
        check(&hi_x, &hi_y, near);
        let mut wide_x = Vec::new();
        let mut wide_y = Vec::new();
        let mut state = 99u64;
        for i in 0..256u64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let field = 1 + ((i.wrapping_mul(17).wrapping_add(state)) % 0x7ffd);
            let hi = (field << 48) | (state & 0x0000_ffff_ffff_ffff);
            wide_x.push(Binary128::from_bits(state, hi));
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let field = 1 + ((i.wrapping_mul(29).wrapping_add(state)) % 0x7ffd);
            let sign = (state & 2) << 62;
            let hi = sign | (field << 48) | (state & 0x0000_ffff_ffff_fffe);
            wide_y.push(Binary128::from_bits(state.wrapping_mul(3), hi));
        }
        check(&wide_x, &wide_y, near);
        check(&wide_x, &wide_y, zero);
        for value in &mut wide_y {
            value.hi &= !(1u64 << 63);
        }
        assert!(super::cluster_dot(&wide_x, &wide_y, wide_x.len(), near).is_some());
        check(&wide_x, &wide_y, near);
        let huge = Binary128::from_bits(0, 0x7ffe_0000_0000_0000);
        let two = Binary128::from_bits(0, 0x4000_0000_0000_0000);
        check(&[huge, Binary128::ONE], &[two, Binary128::ONE], near);
        check(&[huge, Binary128::ONE], &[two, Binary128::ONE], zero);
        assert_eq!(dot_one(&[huge], &[two], 1, 1, near), Binary128::INFINITY);
        let mut special_x = unit(16, 21, false);
        let mut special_y = unit(16, 22, false);
        special_x[4] = Binary128::INFINITY;
        special_y[7] = Binary128::NEG_ZERO;
        special_x[10] = Binary128::from_bits(0x12, 0x7fff_8000_0000_0001);
        check(&special_x, &special_y, near);
        let cancel_x = [Binary128::from_f64(1.25), Binary128::from_f64(1.25)];
        let cancel_y = [Binary128::from_f64(0.5), Binary128::from_f64(-0.5)];
        check(&cancel_x, &cancel_y, near);
        let zeros = [Binary128::NEG_ZERO, Binary128::NEG_ZERO];
        let ones = [Binary128::ONE, Binary128::ONE];
        check(&zeros, &ones, near);
        let cols = [
            unit(32, 1, false),
            unit(32, 2, true),
            unit(32, 3, false),
            unit(32, 4, true),
        ];
        let row = unit(32, 8, true);
        let got = dot4_exact(&row, [&cols[0], &cols[1], &cols[2], &cols[3]], near);
        for j in 0..4 {
            assert_eq!(got[j], slow(&row, &cols[j], near));
        }
    }

    #[test]
    fn cancelled_tail_does_not_bump_an_exact_tie() {
        let near = repro(Arith::Correct as u32);
        let pow2 = |exp: i32, neg: bool| {
            let field = (exp + 16_383) as u64;
            let mut hi = field << 48;
            if neg {
                hi |= 1u64 << 63;
            }
            Binary128::from_bits(0, hi)
        };
        // 2^200 + 2^87 is the tie between 2^200 and the next binary128 value.
        // The two tiny products cancel, so the exact sum is that tie.
        // Tie-to-even keeps 2^200. A sticky bit in place of the tail rounds up.
        let x = [
            pow2(100, false),
            pow2(40, false),
            pow2(-100, false),
            pow2(-100, false),
        ];
        let y = [
            pow2(100, false),
            pow2(47, false),
            pow2(-101, false),
            pow2(-101, true),
        ];
        let expect = pow2(200, false);
        assert_eq!(slow(&x, &y, near), expect);
        assert!(super::cluster_dot(&x, &y, x.len(), near).is_none());
        assert_eq!(dot_one(&x, &y, 1, x.len(), near), expect);
        let mut parallel = near;
        parallel.threads = 4;
        parallel.share = 1;
        assert_eq!(super::repro_dot(&x, &y, parallel), expect);
        let zero = repro(Arith::TowardZero as u32);
        assert_eq!(dot_one(&x, &y, 1, x.len(), zero), slow(&x, &y, zero));
        // Least bits 200 apart still sit inside the 400-bit margin, so the
        // leading bins own every product and the rounded value matches.
        let x = [pow2(100, false), pow2(0, false)];
        let y = [pow2(100, false), pow2(0, false)];
        assert!(super::cluster_dot(&x, &y, x.len(), near).is_some());
        assert_eq!(dot_one(&x, &y, 1, x.len(), near), slow(&x, &y, near));
        assert_eq!(dot_one(&x, &y, 1, x.len(), near), pow2(200, false));
    }

    #[test]
    fn cluster_bin_refuses_an_overflowing_add() {
        let mut bins = [0i64; super::CLUSTER_BINS];
        bins[0] = i64::MAX - 5;
        let mag = super::super::u256::U256::from_u128(100);
        assert!(!super::cluster_add(&mut bins, 0, 0, 0, mag));
        assert_eq!(bins[0], i64::MAX - 5);
    }

    #[test]
    fn long_dot_overflow_stays_on_the_tight_walk() {
        let near = repro(Arith::Correct as u32);
        let zero = repro(Arith::TowardZero as u32);
        let mut x = vec![Binary128::ONE; 4096];
        let mut y = vec![Binary128::ONE; 4096];
        x[100] = Binary128::from_bits(0, 0x7ffe_0000_0000_0000);
        y[100] = Binary128::from_bits(0, 0x4000_0000_0000_0000);
        assert_eq!(dot_one(&x, &y, 1, x.len(), near), Binary128::INFINITY);
        assert_eq!(
            dot_one(&x, &y, 1, x.len(), zero),
            Binary128::from_bits(u64::MAX, 0x7ffe_ffff_ffff_ffff)
        );
        // Opposite overflow products cancel, so the tight walk must not
        // return infinity.
        x[200] = Binary128::from_bits(0, 0x7ffe_0000_0000_0000);
        y[200] = Binary128::from_bits(0, 0xc000_0000_0000_0000);
        let expect = slow(&x, &y, near);
        assert_eq!(dot_one(&x, &y, 1, x.len(), near), expect);
        assert_eq!(dot_one(&x, &y, 1, x.len(), zero), slow(&x, &y, zero));
    }

    /// `(1 + 2^-111) * (1 + 2^-2) = 1.25 + 2^-111 + 2^-113` is an exact tie.
    /// The last kept bit is even, so a cancelled or negative sticky tail must
    /// not round away from zero.
    #[test]
    fn wide_dot_tail_does_not_invent_sticky() {
        let near = repro(Arith::Correct as u32);
        let a = Binary128::from_bits(2, 0x3fff_0000_0000_0000);
        let b = Binary128::from_bits(0, 0x3fff_0000_0000_0000 | (1 << 46));
        let tiny = Binary128::from_bits(1, 0);
        let neg_tiny = Binary128::from_bits(1, 0x8000_0000_0000_0000);
        let negative = [a, Binary128::ONE];
        let negative_y = [b, neg_tiny];
        assert_eq!(
            dot_one(&negative, &negative_y, 1, 2, near),
            slow(&negative, &negative_y, near),
            "negative tail below a tie"
        );
        let cancel_x = [a, tiny, Binary128::ONE];
        let cancel_y = [b, Binary128::ONE, neg_tiny];
        assert_eq!(
            dot_one(&cancel_x, &cancel_y, 1, 3, near),
            slow(&cancel_x, &cancel_y, near),
            "cancelled tail under a tie"
        );
        let up_x = [a, tiny];
        let up_y = [b, Binary128::ONE];
        assert!(super::cluster_dot(&up_x, &up_y, 2, near).is_none());
        assert_eq!(
            dot_one(&up_x, &up_y, 1, 2, near),
            slow(&up_x, &up_y, near),
            "positive tail still rounds the tie up"
        );
        let neg_b = Binary128::from_bits(b.lo, b.hi | (1 << 63));
        let down_x = [a, tiny];
        let down_y = [neg_b, neg_tiny];
        assert!(super::cluster_dot(&down_x, &down_y, 2, near).is_none());
        assert_eq!(
            dot_one(&down_x, &down_y, 1, 2, near),
            slow(&down_x, &down_y, near),
            "negative tail makes a negative tie more negative"
        );
        let mut threaded = near;
        threaded.threads = 4;
        assert_eq!(
            crate::binary128::dot(&negative, &negative_y, threaded),
            slow(&negative, &negative_y, near),
            "parallel negative tail"
        );
        assert_eq!(
            crate::binary128::dot(&cancel_x, &cancel_y, threaded),
            slow(&cancel_x, &cancel_y, near),
            "parallel cancelled tail"
        );
        let zero = repro(Arith::TowardZero as u32);
        assert!(super::cluster_dot(&up_x, &up_y, 2, zero).is_none());
        assert_eq!(
            dot_one(&up_x, &up_y, 1, 2, zero),
            slow(&up_x, &up_y, zero),
            "toward zero keeps the tie under a positive tail"
        );
        assert!(super::cluster_dot(&down_x, &down_y, 2, zero).is_none());
        assert_eq!(
            dot_one(&down_x, &down_y, 1, 2, zero),
            slow(&down_x, &down_y, zero),
            "toward zero keeps a negative tie"
        );
    }

    /// Every product is positive and the dropped one is far below the round
    /// bit, yet the kept bits under the round bit are all ones. Adding the
    /// tail carries into the round bit, which a sticky bit cannot do.
    #[test]
    fn same_sign_tail_carries_into_the_round_bit() {
        let near = repro(Arith::Correct as u32);
        let zero = repro(Arith::TowardZero as u32);
        let field = |exp: i32| ((exp + 16_383) as u64) << 48;
        let pow2 = |exp: i32| Binary128::from_bits(0, field(exp));
        let ones = |exp: i32| Binary128::from_bits(u64::MAX, field(exp) | 0xffff_ffff_ffff);
        let y = [Binary128::ONE; 5];
        // 1 + (2^-113 - 2^-452) + 2^-420 rounds up to 1 + 2^-112.
        let x = [
            Binary128::ONE,
            ones(-114),
            ones(-227),
            ones(-340),
            pow2(-420),
        ];
        assert!(super::cluster_dot(&x, &y, x.len(), near).is_none());
        assert_eq!(
            dot_one(&x, &y, 1, x.len(), near),
            Binary128::from_bits(1, 0x3fff_0000_0000_0000)
        );
        // (2 - 2^-112) + (2^-112 - 2^-451) + 2^-420 truncates to 2.
        let x = [ones(0), ones(-113), ones(-226), ones(-339), pow2(-420)];
        assert_eq!(dot_one(&x, &y, 1, x.len(), zero), pow2(1));
        assert_eq!(dot_one(&x, &y, 1, x.len(), zero), slow(&x, &y, zero));
        let mut threaded = near;
        threaded.threads = 4;
        let x = [
            Binary128::ONE,
            ones(-114),
            ones(-227),
            ones(-340),
            pow2(-420),
        ];
        assert_eq!(crate::binary128::dot(&x, &y, threaded), slow(&x, &y, near));
    }

    #[test]
    fn same_sign_dropped_tail_does_not_carry() {
        let near = repro(Arith::Correct as u32);
        let zero = repro(Arith::TowardZero as u32);
        let pow2 = |exp: i32, neg: bool| {
            let field = (exp + 16_383) as u64;
            let mut hi = field << 48;
            if neg {
                hi |= 1u64 << 63;
            }
            Binary128::from_bits(0, hi)
        };
        let big = pow2(112, false);
        let neg_big = pow2(112, true);
        let half = pow2(-25, false);
        let low = pow2(-178, false);
        let drop_a = pow2(-88, false);
        let drop_b = pow2(-89, false);
        let ones = Binary128::from_bits(0, 0x400d_fffc_0000_0000);
        let ones_ulp = Binary128::from_bits(0, 0x400e_fffe_0000_0000);
        assert_eq!(
            slow(&[ones], &[low], near),
            Binary128::from_bits(0, 0x3f5b_fffc_0000_0000),
            "kept gap below the tie"
        );
        assert_eq!(
            slow(&[ones_ulp], &[low], near),
            Binary128::from_bits(0, 0x3f5c_fffe_0000_0000),
            "kept gap below the next ulp"
        );
        let base = pow2(-50, false);
        let up = Binary128::from_bits(1, base.hi);
        let x = [big, drop_a, neg_big, half, ones];
        let y = [big, drop_b, big, half, low];
        assert_eq!(slow(&x, &y, near), up, "oracle rounds the carried tie up");
        assert_eq!(dot_one(&x, &y, 1, x.len(), near), up);
        assert!(super::cluster_dot(&x, &y, x.len(), near).is_none());
        let mut parallel = near;
        parallel.threads = 4;
        parallel.share = 1;
        assert_eq!(super::repro_dot(&x, &y, parallel), up);
        let x = [big, drop_a, neg_big, half, ones_ulp];
        let y = [big, drop_b, big, half, low];
        assert_eq!(slow(&x, &y, zero), up, "oracle crosses the ulp");
        assert_eq!(dot_one(&x, &y, 1, x.len(), zero), up);
        assert!(super::cluster_dot(&x, &y, x.len(), zero).is_none());
        let mut parallel_z = zero;
        parallel_z.threads = 4;
        parallel_z.share = 1;
        assert_eq!(super::repro_dot(&x, &y, parallel_z), up);
        let x = [big, drop_a, neg_big, half, ones];
        let y = [
            neg_big,
            pow2(-89, true),
            neg_big,
            pow2(-25, true),
            pow2(-178, true),
        ];
        let neg_up = Binary128::from_bits(1, base.hi | (1 << 63));
        assert_eq!(slow(&x, &y, near), neg_up, "negative oracle");
        assert_eq!(dot_one(&x, &y, 1, x.len(), near), neg_up);
        assert!(super::cluster_dot(&x, &y, x.len(), near).is_none());
    }
}

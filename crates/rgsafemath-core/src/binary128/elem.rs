// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Elementwise binary128 loops.
//! Correctly rounded addition, multiplication, division, square root, and fma
//! use the runtime SIMD tier when rounding is nearest-even.
//! Subtraction flips the sign of its second operand first.
//! Opposite-sign addition of finite normals stays on the same tier.
//! On x86_64, a finite normal product stays in an SSE2, AVX2, or AVX-512
//! register.
//! A subnormal product or a special input uses the scalar multiply for that
//! lane.
//! A fused addend more than 130 binades from the product stays in those
//! registers.
//! A closer addend, an opposite-sign tie, or a special uses the scalar kernel.
//! Approximate and toward-zero rounding stay on the scalar kernel.
//! A short slice stays on the calling thread.
//! Every tier returns the bits of that scalar path.

use crate::environment::in_default;

use super::arith;
use super::sched;
use super::{Binary128, Binary128Opts, Tier};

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

/// Widest tier that can run on this CPU. An explicit scalar request stays scalar.
/// A request the CPU cannot run falls back to that widest tier.
pub fn selected_tier(requested: u32) -> u32 {
    if requested == Tier::Scalar as u32 {
        return Tier::Scalar as u32;
    }
    let widest = widest_tier();
    if requested == Tier::Auto as u32 || !tier_available(requested) {
        widest
    } else {
        requested
    }
}

fn widest_tier() -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "std")]
        {
            if std::is_x86_feature_detected!("avx512f") {
                return Tier::Avx512 as u32;
            }
            if std::is_x86_feature_detected!("avx2") {
                return Tier::Avx2 as u32;
            }
        }
        Tier::Sse2 as u32
    }
    #[cfg(target_arch = "aarch64")]
    {
        Tier::Neon as u32
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        Tier::Scalar as u32
    }
}

fn tier_available(requested: u32) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if requested == Tier::Sse2 as u32 {
            return true;
        }
        #[cfg(feature = "std")]
        {
            if requested == Tier::Avx2 as u32 {
                return std::is_x86_feature_detected!("avx2");
            }
            if requested == Tier::Avx512 as u32 {
                return std::is_x86_feature_detected!("avx512f");
            }
        }
        let _ = requested;
        false
    }
    #[cfg(target_arch = "aarch64")]
    {
        requested == Tier::Neon as u32
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = requested;
        false
    }
}

/// `out[i] = a[i] + b[i]`.
pub fn add_slice(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    same_len(&[a.len(), b.len(), out.len()])?;
    let threads = sched::element_threads(a.len(), opts.threads, opts.share);
    sched::for_rows(a.len(), 1, threads, out, |lo, hi, rows| {
        add_range(&a[lo..hi], &b[lo..hi], rows, opts, false);
    });
    Ok(())
}

/// `out[i] = a[i] - b[i]`.
pub fn sub_slice(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    same_len(&[a.len(), b.len(), out.len()])?;
    let threads = sched::element_threads(a.len(), opts.threads, opts.share);
    sched::for_rows(a.len(), 1, threads, out, |lo, hi, rows| {
        add_range(&a[lo..hi], &b[lo..hi], rows, opts, true);
    });
    Ok(())
}

/// `out[i] = a[i] * b[i]`.
pub fn mul_slice(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    same_len(&[a.len(), b.len(), out.len()])?;
    let threads = sched::element_threads(a.len(), opts.threads, opts.share);
    sched::for_rows(a.len(), 1, threads, out, |lo, hi, rows| {
        if opts.arith != 0 {
            let aa = &a[lo..hi];
            let bb = &b[lo..hi];
            prefetch_loop(aa.len(), aa.as_ptr(), opts, |i| {
                rows[i] = arith::mul_with(aa[i], bb[i], opts.arith);
            });
            fence(opts);
            return;
        }
        mul_range(&a[lo..hi], &b[lo..hi], rows, opts);
    });
    Ok(())
}

/// `out[i] = a[i] / b[i]`.
pub fn div_slice(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    same_len(&[a.len(), b.len(), out.len()])?;
    let threads = sched::element_threads(a.len(), opts.threads, opts.share);
    sched::for_rows(a.len(), 1, threads, out, |lo, hi, rows| {
        if opts.arith != 0 {
            let aa = &a[lo..hi];
            let bb = &b[lo..hi];
            prefetch_loop(aa.len(), aa.as_ptr(), opts, |i| {
                rows[i] = arith::div_with(aa[i], bb[i], opts.arith);
            });
            fence(opts);
            return;
        }
        div_range(&a[lo..hi], &b[lo..hi], rows, opts);
    });
    Ok(())
}

/// `out[i] = sqrt(a[i])`.
pub fn sqrt_slice(
    a: &[Binary128],
    out: &mut [Binary128],
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    same_len(&[a.len(), out.len()])?;
    let threads = sched::sqrt_threads(a.len(), opts.threads, opts.share);
    sched::for_rows(a.len(), 1, threads, out, |lo, hi, rows| {
        if opts.arith != 0 {
            map1(&a[lo..hi], rows, opts, arith::sqrt_with);
            return;
        }
        in_default(|| sqrt_range(&a[lo..hi], rows, opts));
    });
    Ok(())
}

/// `out[i] = a[i] * b[i] + c[i]`, rounded once.
pub fn fma_slice(
    a: &[Binary128],
    b: &[Binary128],
    c: &[Binary128],
    out: &mut [Binary128],
    opts: Binary128Opts,
) -> Result<(), Binary128Error> {
    same_len(&[a.len(), b.len(), c.len(), out.len()])?;
    let threads = sched::element_threads(a.len(), opts.threads, opts.share);
    sched::for_rows(a.len(), 1, threads, out, |lo, hi, rows| {
        if opts.arith != 0 {
            let aa = &a[lo..hi];
            let bb = &b[lo..hi];
            let cc = &c[lo..hi];
            prefetch_loop(aa.len(), aa.as_ptr(), opts, |i| {
                rows[i] = arith::fma_with(aa[i], bb[i], cc[i], opts.arith);
            });
            fence(opts);
            return;
        }
        fma_range(&a[lo..hi], &b[lo..hi], &c[lo..hi], rows, opts);
    });
    Ok(())
}

fn map1(
    a: &[Binary128],
    out: &mut [Binary128],
    opts: Binary128Opts,
    op: fn(Binary128, u32) -> Binary128,
) {
    prefetch_loop(a.len(), a.as_ptr(), opts, |i| {
        out[i] = op(a[i], opts.arith);
    });
    fence(opts);
}

fn add_range(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    opts: Binary128Opts,
    negate_b: bool,
) {
    if opts.arith != 0 {
        prefetch_loop(a.len(), a.as_ptr(), opts, |i| {
            out[i] = if negate_b {
                arith::sub_with(a[i], b[i], opts.arith)
            } else {
                arith::add_with(a[i], b[i], opts.arith)
            };
        });
        fence(opts);
        return;
    }
    let tier = selected_tier(opts.tier);
    let prefetch = opts.prefetch != 0;
    let streaming = opts.streaming != 0;
    #[cfg(target_arch = "x86_64")]
    {
        if tier == Tier::Avx512 as u32 {
            unsafe { super::simd_x86::add_avx512(a, b, out, prefetch, streaming, negate_b) };
            return;
        }
        if tier == Tier::Avx2 as u32 {
            unsafe { super::simd_x86::add_avx2(a, b, out, prefetch, streaming, negate_b) };
            return;
        }
        if tier == Tier::Sse2 as u32 {
            unsafe { super::simd_x86::add_sse2(a, b, out, prefetch, streaming, negate_b) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if tier == Tier::Neon as u32 {
            unsafe { super::simd_neon::add_neon(a, b, out, prefetch, streaming, negate_b) };
            return;
        }
    }
    let _ = (tier, prefetch, streaming);
    for i in 0..a.len() {
        out[i] = if negate_b { a[i] - b[i] } else { a[i] + b[i] };
    }
}

fn mul_range(a: &[Binary128], b: &[Binary128], out: &mut [Binary128], opts: Binary128Opts) {
    let tier = selected_tier(opts.tier);
    let prefetch = opts.prefetch != 0;
    let streaming = opts.streaming != 0;
    #[cfg(target_arch = "x86_64")]
    {
        if tier == Tier::Avx512 as u32 {
            unsafe { super::simd_mul::mul_avx512(a, b, out, prefetch, streaming) };
            return;
        }
        if tier == Tier::Avx2 as u32 {
            unsafe { super::simd_mul::mul_avx2(a, b, out, prefetch, streaming) };
            return;
        }
        if tier == Tier::Sse2 as u32 {
            unsafe { super::simd_mul::mul_sse2(a, b, out, prefetch, streaming) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if tier == Tier::Neon as u32 {
            unsafe { super::simd_neon::mul_neon(a, b, out, prefetch, streaming) };
            return;
        }
    }
    let _ = (tier, prefetch, streaming);
    for i in 0..a.len() {
        out[i] = a[i] * b[i];
    }
}

fn div_range(a: &[Binary128], b: &[Binary128], out: &mut [Binary128], opts: Binary128Opts) {
    let tier = selected_tier(opts.tier);
    let prefetch = opts.prefetch != 0;
    let streaming = opts.streaming != 0;
    #[cfg(target_arch = "x86_64")]
    {
        if tier == Tier::Avx512 as u32 {
            unsafe { super::simd_x86::div_avx512(a, b, out, prefetch, streaming) };
            return;
        }
        if tier == Tier::Avx2 as u32 {
            unsafe { super::simd_x86::div_avx2(a, b, out, prefetch, streaming) };
            return;
        }
        if tier == Tier::Sse2 as u32 {
            unsafe { super::simd_x86::div_sse2(a, b, out, prefetch, streaming) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if tier == Tier::Neon as u32 {
            unsafe { super::simd_neon::div_neon(a, b, out, prefetch, streaming) };
            return;
        }
    }
    let _ = (tier, prefetch, streaming);
    for i in 0..a.len() {
        out[i] = a[i] / b[i];
    }
}

fn sqrt_range(a: &[Binary128], out: &mut [Binary128], opts: Binary128Opts) {
    let tier = selected_tier(opts.tier);
    let prefetch = opts.prefetch != 0;
    let streaming = opts.streaming != 0;
    #[cfg(target_arch = "x86_64")]
    {
        if tier == Tier::Avx512 as u32 {
            unsafe { super::simd_x86::sqrt_avx512(a, out, prefetch, streaming) };
            return;
        }
        if tier == Tier::Avx2 as u32 {
            unsafe { super::simd_x86::sqrt_avx2(a, out, prefetch, streaming) };
            return;
        }
        if tier == Tier::Sse2 as u32 {
            unsafe { super::simd_x86::sqrt_sse2(a, out, prefetch, streaming) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if tier == Tier::Neon as u32 {
            unsafe { super::simd_neon::sqrt_neon(a, out, prefetch, streaming) };
            return;
        }
    }
    let _ = (tier, prefetch, streaming);
    for i in 0..a.len() {
        out[i] = a[i].sqrt();
    }
}

fn fma_range(
    a: &[Binary128],
    b: &[Binary128],
    c: &[Binary128],
    out: &mut [Binary128],
    opts: Binary128Opts,
) {
    let tier = selected_tier(opts.tier);
    let prefetch = opts.prefetch != 0;
    let streaming = opts.streaming != 0;
    #[cfg(target_arch = "x86_64")]
    {
        if tier == Tier::Avx512 as u32 {
            unsafe { super::simd_mul::fma_avx512(a, b, c, out, prefetch, streaming) };
            return;
        }
        if tier == Tier::Avx2 as u32 {
            unsafe { super::simd_mul::fma_avx2(a, b, c, out, prefetch, streaming) };
            return;
        }
        if tier == Tier::Sse2 as u32 {
            unsafe { super::simd_mul::fma_sse2(a, b, c, out, prefetch, streaming) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if tier == Tier::Neon as u32 {
            unsafe { super::simd_neon::fma_neon(a, b, c, out, prefetch, streaming) };
            return;
        }
    }
    let _ = (tier, prefetch, streaming);
    for i in 0..a.len() {
        out[i] = arith::fma(a[i], b[i], c[i]);
    }
}

fn prefetch_loop(
    n: usize,
    base: *const Binary128,
    opts: Binary128Opts,
    mut body: impl FnMut(usize),
) {
    let ahead = match selected_tier(opts.tier) {
        x if x == Tier::Avx512 as u32 => 64,
        x if x == Tier::Avx2 as u32 => 32,
        x if x == Tier::Sse2 as u32 || x == Tier::Neon as u32 => 16,
        _ => 8,
    };
    for i in 0..n {
        if opts.prefetch != 0 && i + ahead < n {
            hint(unsafe { base.add(i + ahead) }.cast());
        }
        body(i);
    }
}

fn hint(p: *const u8) {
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

fn same_len(lens: &[usize]) -> Result<(), Binary128Error> {
    if lens.windows(2).all(|w| w[0] == w[1]) {
        Ok(())
    } else {
        Err(Binary128Error::Shape)
    }
}

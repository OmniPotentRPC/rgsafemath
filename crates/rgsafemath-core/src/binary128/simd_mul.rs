// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! SIMD binary128 multiply and fused multiply-add.
//! Finite normals with unlike exponents stay in the vector kernel.
//! Overflow becomes an infinity and a deep underflow becomes a signed zero.
//! A subnormal product or a special input uses the scalar kernel for that lane.
//! A fused addend more than 130 binades away uses the same vector product.
//! A closer addend, an opposite-sign tie, or a special value uses the scalar kernel.
//! Every tier returns the scalar bits.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    unsafe_op_in_unsafe_fn
)]

use core::arch::x86_64::*;

use super::Binary128;
use super::lane::{self, FastKind};

const MASK48: u64 = 0x0000_ffff_ffff_ffff;

macro_rules! srli2 {
    ($a:expr, $n:expr) => {
        _mm_srli_epi64($a, $n)
    };
}
macro_rules! slli2 {
    ($a:expr, $n:expr) => {
        _mm_slli_epi64($a, $n)
    };
}

#[target_feature(enable = "sse2")]
#[allow(clippy::too_many_lines)]
pub(super) unsafe fn mul_sse2(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
) {
    let n = a.len();
    let mut i = 0;
    while i + 2 <= n {
        if prefetch && i + 16 < n {
            _mm_prefetch(a.as_ptr().add(i + 16).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(b.as_ptr().add(i + 16).cast::<i8>(), _MM_HINT_T0);
        }
        mul2(
            a.as_ptr().add(i),
            b.as_ptr().add(i),
            out.as_mut_ptr().add(i),
            streaming,
        );
        debug_mul(a.as_ptr().add(i), b.as_ptr().add(i), out.as_ptr().add(i), 2);
        i += 2;
    }
    if i < n {
        out[i] = a[i] * b[i];
    }
    if streaming {
        _mm_sfence();
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn mul_avx2(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
) {
    let n = a.len();
    let mut i = 0;
    while i + 4 <= n {
        if prefetch && i + 32 < n {
            _mm_prefetch(a.as_ptr().add(i + 32).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(b.as_ptr().add(i + 32).cast::<i8>(), _MM_HINT_T0);
        }
        mul4(
            a.as_ptr().add(i),
            b.as_ptr().add(i),
            out.as_mut_ptr().add(i),
            streaming,
        );
        debug_mul(a.as_ptr().add(i), b.as_ptr().add(i), out.as_ptr().add(i), 4);
        i += 4;
    }
    if i < n {
        mul_sse2(&a[i..], &b[i..], &mut out[i..], false, streaming);
    } else if streaming {
        _mm_sfence();
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn mul_avx512(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
) {
    let n = a.len();
    let mut i = 0;
    let ifma = ifma_on();
    while i + 8 <= n {
        if prefetch && i + 64 < n {
            _mm_prefetch(a.as_ptr().add(i + 64).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(b.as_ptr().add(i + 64).cast::<i8>(), _MM_HINT_T0);
        }
        let easy = product_stays_normal(&a[i..i + 8], &b[i..i + 8]);
        if ifma && easy {
            mul8_ifma_fast(
                a.as_ptr().add(i),
                b.as_ptr().add(i),
                out.as_mut_ptr().add(i),
                streaming,
            );
        } else if ifma {
            mul8_ifma(
                a.as_ptr().add(i),
                b.as_ptr().add(i),
                out.as_mut_ptr().add(i),
                streaming,
            );
        } else if easy {
            mul8_fast(
                a.as_ptr().add(i),
                b.as_ptr().add(i),
                out.as_mut_ptr().add(i),
                streaming,
            );
        } else {
            mul8(
                a.as_ptr().add(i),
                b.as_ptr().add(i),
                out.as_mut_ptr().add(i),
                streaming,
            );
        }
        debug_mul(a.as_ptr().add(i), b.as_ptr().add(i), out.as_ptr().add(i), 8);
        i += 8;
    }
    if i < n {
        mul_avx2(&a[i..], &b[i..], &mut out[i..], false, streaming);
    } else if streaming {
        _mm_sfence();
    }
}

#[target_feature(enable = "sse2")]
pub(super) unsafe fn fma_sse2(
    a: &[Binary128],
    b: &[Binary128],
    c: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
) {
    let n = a.len();
    let mut i = 0;
    while i + 2 <= n {
        if prefetch && i + 16 < n {
            prefetch3(
                a.as_ptr().add(i + 16),
                b.as_ptr().add(i + 16),
                c.as_ptr().add(i + 16),
            );
        }
        dispatch_fma(
            &a[i..i + 2],
            &b[i..i + 2],
            &c[i..i + 2],
            &mut out[i..i + 2],
            streaming,
            Width::Sse,
        );
        i += 2;
    }
    if i < n {
        out[i] = a[i].fma(b[i], c[i]);
    }
    if streaming {
        _mm_sfence();
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn fma_avx2(
    a: &[Binary128],
    b: &[Binary128],
    c: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
) {
    let n = a.len();
    let mut i = 0;
    while i + 4 <= n {
        if prefetch && i + 32 < n {
            prefetch3(
                a.as_ptr().add(i + 32),
                b.as_ptr().add(i + 32),
                c.as_ptr().add(i + 32),
            );
        }
        dispatch_fma(
            &a[i..i + 4],
            &b[i..i + 4],
            &c[i..i + 4],
            &mut out[i..i + 4],
            streaming,
            Width::Avx2,
        );
        i += 4;
    }
    if i < n {
        fma_sse2(&a[i..], &b[i..], &c[i..], &mut out[i..], false, streaming);
    } else if streaming {
        _mm_sfence();
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn fma_avx512(
    a: &[Binary128],
    b: &[Binary128],
    c: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
) {
    let n = a.len();
    let mut i = 0;
    while i + 8 <= n {
        if prefetch && i + 64 < n {
            prefetch3(
                a.as_ptr().add(i + 64),
                b.as_ptr().add(i + 64),
                c.as_ptr().add(i + 64),
            );
        }
        dispatch_fma(
            &a[i..i + 8],
            &b[i..i + 8],
            &c[i..i + 8],
            &mut out[i..i + 8],
            streaming,
            Width::Avx512,
        );
        i += 8;
    }
    if i < n {
        fma_avx2(&a[i..], &b[i..], &c[i..], &mut out[i..], false, streaming);
    } else if streaming {
        _mm_sfence();
    }
}

#[derive(Clone, Copy)]
enum Width {
    Sse,
    Avx2,
    Avx512,
}

unsafe fn dispatch_fma(
    a: &[Binary128],
    b: &[Binary128],
    c: &[Binary128],
    out: &mut [Binary128],
    streaming: bool,
    width: Width,
) {
    let mut mul = true;
    let mut dom = true;
    let mut close = true;
    for i in 0..a.len() {
        match lane::fast_kind(a[i], b[i], c[i]) {
            FastKind::Mul => {
                dom = false;
                close = false;
            }
            FastKind::Dom => {
                mul = false;
                close = false;
            }
            FastKind::Close => {
                mul = false;
                dom = false;
            }
            FastKind::Slow => {
                mul = false;
                dom = false;
                close = false;
            }
        }
    }
    if mul {
        match width {
            Width::Sse => mul2(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), streaming),
            Width::Avx2 => mul4(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), streaming),
            Width::Avx512 => {
                if ifma_on() {
                    mul8_ifma(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), streaming);
                } else {
                    mul8(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), streaming);
                }
            }
        }
        debug_fma(a.as_ptr(), b.as_ptr(), c.as_ptr(), out.as_ptr(), a.len());
        return;
    }
    if dom {
        match width {
            Width::Sse => dom2(
                a.as_ptr(),
                b.as_ptr(),
                c.as_ptr(),
                out.as_mut_ptr(),
                streaming,
            ),
            Width::Avx2 => dom4(
                a.as_ptr(),
                b.as_ptr(),
                c.as_ptr(),
                out.as_mut_ptr(),
                streaming,
            ),
            Width::Avx512 => dom8(
                a.as_ptr(),
                b.as_ptr(),
                c.as_ptr(),
                out.as_mut_ptr(),
                streaming,
            ),
        }
        debug_fma(a.as_ptr(), b.as_ptr(), c.as_ptr(), out.as_ptr(), a.len());
        return;
    }
    if close && !matches!(width, Width::Sse) {
        match width {
            Width::Avx2 => close4(
                a.as_ptr(),
                b.as_ptr(),
                c.as_ptr(),
                out.as_mut_ptr(),
                streaming,
            ),
            Width::Avx512 => close8(
                a.as_ptr(),
                b.as_ptr(),
                c.as_ptr(),
                out.as_mut_ptr(),
                streaming,
            ),
            Width::Sse => unreachable!(),
        }
        debug_fma(a.as_ptr(), b.as_ptr(), c.as_ptr(), out.as_ptr(), a.len());
        return;
    }
    match width {
        Width::Sse => mixed2(
            a.as_ptr(),
            b.as_ptr(),
            c.as_ptr(),
            out.as_mut_ptr(),
            streaming,
        ),
        Width::Avx2 => mixed4(
            a.as_ptr(),
            b.as_ptr(),
            c.as_ptr(),
            out.as_mut_ptr(),
            streaming,
        ),
        Width::Avx512 => {
            if ifma_on() {
                mixed8_ifma(
                    a.as_ptr(),
                    b.as_ptr(),
                    c.as_ptr(),
                    out.as_mut_ptr(),
                    streaming,
                );
            } else {
                mixed8(
                    a.as_ptr(),
                    b.as_ptr(),
                    c.as_ptr(),
                    out.as_mut_ptr(),
                    streaming,
                );
            }
        }
    }
    debug_fma(a.as_ptr(), b.as_ptr(), c.as_ptr(), out.as_ptr(), a.len());
}

fn ifma_on() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx512ifma")
    }
    #[cfg(not(feature = "std"))]
    {
        false
    }
}

#[target_feature(enable = "sse2")]
unsafe fn prefetch3(a: *const Binary128, b: *const Binary128, c: *const Binary128) {
    _mm_prefetch(a.cast::<i8>(), _MM_HINT_T0);
    _mm_prefetch(b.cast::<i8>(), _MM_HINT_T0);
    _mm_prefetch(c.cast::<i8>(), _MM_HINT_T0);
}

// The product kernels accept every finite normal. A lane that is not a finite
// normal, or whose rounded product is subnormal, is repaired from the scalar kernel.

#[target_feature(enable = "sse2")]
unsafe fn mul2(a: *const Binary128, b: *const Binary128, out: *mut Binary128, streaming: bool) {
    let (alo, ahi) = load2(a);
    let (blo, bhi) = load2(b);
    let (lo, hi, repair) = round_product2(alo, ahi, blo, bhi);
    store_repaired2(a, b, out, lo, hi, repair, streaming);
}

#[target_feature(enable = "avx2")]
unsafe fn mul4(a: *const Binary128, b: *const Binary128, out: *mut Binary128, streaming: bool) {
    let (alo, ahi) = load4(a);
    let (blo, bhi) = load4(b);
    let (lo, hi, repair) = round_product4(alo, ahi, blo, bhi, false);
    store_repaired4(a, b, out, lo, hi, repair, streaming);
}

#[target_feature(enable = "avx512f")]
unsafe fn mul8(a: *const Binary128, b: *const Binary128, out: *mut Binary128, streaming: bool) {
    let (alo, ahi) = load8(a);
    let (blo, bhi) = load8(b);
    let (lo, hi, repair) = round_product8::<false>(alo, ahi, blo, bhi, false);
    store_repaired8(a, b, out, lo, hi, repair, streaming);
}

#[target_feature(enable = "avx512f")]
unsafe fn mul8_fast(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
) {
    let (alo, ahi) = load8(a);
    let (blo, bhi) = load8(b);
    let (lo, hi, _) = round_product8::<true>(alo, ahi, blo, bhi, false);
    store8(out, lo, hi, streaming);
}

#[target_feature(enable = "avx512ifma,avx512f")]
unsafe fn mul8_ifma(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
) {
    let (alo, ahi) = load8(a);
    let (blo, bhi) = load8(b);
    let (lo, hi, repair) = round_ifma8::<false>(alo, ahi, blo, bhi, false);
    store_repaired8(a, b, out, lo, hi, repair, streaming);
}

#[target_feature(enable = "avx512ifma,avx512f")]
unsafe fn mul8_ifma_fast(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
) {
    let (alo, ahi) = load8(a);
    let (blo, bhi) = load8(b);
    let (lo, hi, _) = round_ifma8::<true>(alo, ahi, blo, bhi, false);
    store8(out, lo, hi, streaming);
}

fn product_stays_normal(a: &[Binary128], b: &[Binary128]) -> bool {
    a.iter().zip(b).all(|(x, y)| lane::mul_easy(*x, *y))
}

#[target_feature(enable = "sse2")]
unsafe fn dom2(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
) {
    let (alo, ahi) = load2(a);
    let (blo, bhi) = load2(b);
    let (p0, p1, p2, p3, top, bit) = schoolbook2(alo, ahi, blo, bhi);
    let (sticky_lo, sticky_hi, _) = finish2(alo, ahi, blo, bhi, p0, p1, p2, p3, top, bit, true);
    let (clo, chi) = load2(c);
    let mut lo = sticky_lo;
    let mut hi = sticky_hi;
    for lane in 0..2 {
        if gap_at(a.add(lane), b.add(lane), c.add(lane)).is_some_and(|gap| gap >= 131) {
            lo = blend2_lane(lo, clo, lane);
            hi = blend2_lane(hi, chi, lane);
        }
    }
    store2(out, lo, hi, streaming);
}

#[target_feature(enable = "avx2")]
unsafe fn dom4(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
) {
    let (alo, ahi) = load4(a);
    let (blo, bhi) = load4(b);
    let (clo, chi) = load4(c);
    let (lo, hi) = dominate4(alo, ahi, blo, bhi, clo, chi);
    store4(out, lo, hi, streaming);
}

#[target_feature(enable = "avx512f")]
unsafe fn dom8(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
) {
    let (alo, ahi) = load8(a);
    let (blo, bhi) = load8(b);
    let (clo, chi) = load8(c);
    let (lo, hi) = dominate8(alo, ahi, blo, bhi, clo, chi);
    store8(out, lo, hi, streaming);
}

#[target_feature(enable = "avx2")]
unsafe fn close4(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
) {
    let (alo, ahi) = load4(a);
    let (blo, bhi) = load4(b);
    let (clo, chi) = load4(c);
    let (lo, hi) = close_add4(alo, ahi, blo, bhi, clo, chi);
    store4(out, lo, hi, streaming);
}

#[target_feature(enable = "avx512f")]
unsafe fn close8(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
) {
    let (alo, ahi) = load8(a);
    let (blo, bhi) = load8(b);
    let (clo, chi) = load8(c);
    let (lo, hi) = close_add8(alo, ahi, blo, bhi, clo, chi);
    store8(out, lo, hi, streaming);
}

fn gap_at(a: *const Binary128, b: *const Binary128, c: *const Binary128) -> Option<i32> {
    unsafe {
        let a = *a;
        let b = *b;
        let c = *c;
        let limbs = lane::mul_limbs(a, b)?;
        let ec = ((c.hi >> 48) & 0x7fff) as i32;
        Some(ec - 16383 - limbs.top)
    }
}

#[target_feature(enable = "sse2")]
unsafe fn blend2_lane(cur: __m128i, alt: __m128i, lane: usize) -> __m128i {
    if lane == 0 {
        let mask = _mm_set_epi64x(0, -1);
        _mm_or_si128(_mm_and_si128(mask, alt), _mm_andnot_si128(mask, cur))
    } else {
        let mask = _mm_set_epi64x(-1, 0);
        _mm_or_si128(_mm_and_si128(mask, alt), _mm_andnot_si128(mask, cur))
    }
}

// ---- shared rounding of a schoolbook product ----

#[target_feature(enable = "sse2")]
unsafe fn round_product2(
    alo: __m128i,
    ahi: __m128i,
    blo: __m128i,
    bhi: __m128i,
) -> (__m128i, __m128i, __m128i) {
    let (p0, p1, p2, p3, top, bit) = schoolbook2(alo, ahi, blo, bhi);
    let (lo, hi, band) = finish2(alo, ahi, blo, bhi, p0, p1, p2, p3, top, bit, false);
    (lo, hi, or2(band, or2(special2(ahi), special2(bhi))))
}

#[target_feature(enable = "sse2")]
unsafe fn finish2(
    _alo: __m128i,
    ahi: __m128i,
    _blo: __m128i,
    bhi: __m128i,
    p0: __m128i,
    p1: __m128i,
    p2: __m128i,
    p3: __m128i,
    top: __m128i,
    bit: __m128i,
    sticky_extra: bool,
) -> (__m128i, __m128i, __m128i) {
    let sign = xor2(srli2!(ahi, 63), srli2!(bhi, 63));
    let s48 = splat2(48);
    let s49 = splat2(49);
    let bit_mask = sub2(zero2(), bit);
    let low48 = or2(srli2!(p1, 48), slli2!(p2, 16));
    let high48 = or2(srli2!(p2, 48), slli2!(p3, 16));
    let low49 = or2(srli2!(p1, 49), slli2!(p2, 15));
    let high49 = or2(srli2!(p2, 49), slli2!(p3, 15));
    let low = blend2(low48, low49, bit_mask);
    let high = blend2(high48, high49, bit_mask);
    let rb = blend2(
        and2(srli2!(p1, 47), splat2(1)),
        and2(srli2!(p1, 48), splat2(1)),
        bit_mask,
    );
    let m47 = splat2((1u64 << 47) - 1);
    let m48 = splat2((1u64 << 48) - 1);
    let dropped = blend2(and2(p1, m47), and2(p1, m48), bit_mask);
    let mut sticky_bit = and2(or2(neq0_2(p0), neq0_2(dropped)), splat2(1));
    if sticky_extra {
        sticky_bit = or2(sticky_bit, splat2(1));
    }
    let _ = (s48, s49);
    pack_sig2(sign, top, bit, low, high, rb, sticky_bit)
}

#[target_feature(enable = "sse2")]
unsafe fn pack_sig2(
    sign: __m128i,
    top: __m128i,
    bit: __m128i,
    low: __m128i,
    high: __m128i,
    round_bit: __m128i,
    sticky: __m128i,
) -> (__m128i, __m128i, __m128i) {
    let (sig0, sig1, e0, round_bit, sticky) = renorm2(low, high, add2(top, bit), round_bit, sticky);
    let lsb = and2(sig0, splat2(1));
    let round_up = and2(round_bit, or2(sticky, lsb));
    let (sig0, carry) = add_carry2(sig0, round_up);
    let sig1 = add2(sig1, carry);
    let (sig0, sig1, exp, _, _) = renorm2(sig0, sig1, e0, zero2(), zero2());
    let frac_hi = and2(sig1, splat2(MASK48));
    let field = add2(exp, splat2(16383));
    let hi = or2(or2(slli2!(sign, 63), slli2!(field, 48)), frac_hi);
    apply_range2(sig0, hi, sign, e0)
}

#[target_feature(enable = "sse2")]
unsafe fn renorm2(
    sig0: __m128i,
    sig1: __m128i,
    exp: __m128i,
    round_bit: __m128i,
    sticky: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i, __m128i) {
    let ov = and2(srli2!(sig1, 49), splat2(1));
    let mask = sub2(zero2(), ov);
    let dropped = and2(sig0, splat2(1));
    let new0 = or2(srli2!(sig0, 1), slli2!(sig1, 63));
    let new1 = srli2!(sig1, 1);
    let sig0 = blend2(sig0, new0, mask);
    let sig1 = and2(blend2(sig1, new1, mask), splat2((1u64 << 49) - 1));
    let exp = add2(exp, ov);
    let sticky = or2(sticky, and2(ov, round_bit));
    let round_bit = blend2(round_bit, dropped, mask);
    (sig0, sig1, exp, round_bit, sticky)
}

#[target_feature(enable = "sse2")]
unsafe fn schoolbook2(
    alo: __m128i,
    ahi: __m128i,
    blo: __m128i,
    bhi: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i, __m128i, __m128i) {
    let a1 = or2(and2(ahi, splat2(MASK48)), splat2(1u64 << 48));
    let b1 = or2(and2(bhi, splat2(MASK48)), splat2(1u64 << 48));
    let (p00_lo, p00_hi) = mul64_2(alo, blo);
    let (p01_lo, p01_hi) = mul64_2(alo, b1);
    let (p10_lo, p10_hi) = mul64_2(a1, blo);
    let (p11_lo, p11_hi) = mul64_2(a1, b1);
    let (s1, c1) = add_carry2(p00_hi, p01_lo);
    let (mid, c2) = add_carry2(s1, p10_lo);
    let mid_carry = add2(c1, c2);
    let (t1, k1) = add_carry2(p11_lo, p01_hi);
    let (t2, k2) = add_carry2(t1, p10_hi);
    let (p2, k3) = add_carry2(t2, mid_carry);
    let p3 = add2(add2(add2(p11_hi, k1), k2), k3);
    let ea = and2(srli2!(ahi, 48), splat2(0x7fff));
    let eb = and2(srli2!(bhi, 48), splat2(0x7fff));
    let bit = and2(srli2!(p3, 33), splat2(1));
    let top = sub2(add2(ea, eb), splat2(32766));
    (p00_lo, mid, p2, p3, top, bit)
}

#[target_feature(enable = "sse2")]
unsafe fn mul64_2(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    let mask = splat2(0xffff_ffff);
    let al = and2(a, mask);
    let bl = and2(b, mask);
    let ah = srli2!(a, 32);
    let bh = srli2!(b, 32);
    let ll = _mm_mul_epu32(al, bl);
    let lh = _mm_mul_epu32(al, bh);
    let hl = _mm_mul_epu32(ah, bl);
    let hh = _mm_mul_epu32(ah, bh);
    let (cross, cross_hi) = add_carry2(lh, hl);
    let (low, low_carry) = add_carry2(ll, slli2!(cross, 32));
    let high = add2(
        add2(add2(hh, srli2!(cross, 32)), slli2!(cross_hi, 32)),
        low_carry,
    );
    (low, high)
}

#[target_feature(enable = "sse2")]
unsafe fn add_carry2(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    let sum = add2(a, b);
    let ah = srli2!(a, 63);
    let bh = srli2!(b, 63);
    let sh = srli2!(sum, 63);
    let both = and2(ah, bh);
    let mixed = and2(xor2(ah, bh), andnot2(sh, splat2(1)));
    (sum, or2(both, mixed))
}

#[target_feature(enable = "avx2")]
unsafe fn round_product4(
    alo: __m256i,
    ahi: __m256i,
    blo: __m256i,
    bhi: __m256i,
    sticky_extra: bool,
) -> (__m256i, __m256i, __m256i) {
    let (p0, p1, p2, p3, top, bit) = schoolbook4(alo, ahi, blo, bhi);
    let (lo, hi, band) = finish4(ahi, bhi, p0, p1, p2, p3, top, bit, sticky_extra);
    (
        lo,
        hi,
        _mm256_or_si256(band, _mm256_or_si256(special4(ahi), special4(bhi))),
    )
}

#[target_feature(enable = "avx2")]
unsafe fn finish4(
    ahi: __m256i,
    bhi: __m256i,
    p0: __m256i,
    p1: __m256i,
    p2: __m256i,
    p3: __m256i,
    top: __m256i,
    bit: __m256i,
    sticky_extra: bool,
) -> (__m256i, __m256i, __m256i) {
    let sign = _mm256_xor_si256(_mm256_srli_epi64(ahi, 63), _mm256_srli_epi64(bhi, 63));
    let s = _mm256_add_epi64(splat4(48), bit);
    let sh = _mm256_sub_epi64(splat4(64), s);
    let sm1 = _mm256_sub_epi64(s, splat4(1));
    let low = _mm256_or_si256(_mm256_srlv_epi64(p1, s), _mm256_sllv_epi64(p2, sh));
    let high = _mm256_or_si256(_mm256_srlv_epi64(p2, s), _mm256_sllv_epi64(p3, sh));
    let round_bit = _mm256_and_si256(_mm256_srlv_epi64(p1, sm1), splat4(1));
    let mask = _mm256_sub_epi64(_mm256_sllv_epi64(splat4(1), sm1), splat4(1));
    let mut sticky = bit_or4(neq0_4(p0), neq0_4(_mm256_and_si256(p1, mask)));
    if sticky_extra {
        sticky = _mm256_or_si256(sticky, splat4(1));
    }
    pack_sig4(
        sign,
        _mm256_add_epi64(top, bit),
        low,
        high,
        round_bit,
        sticky,
    )
}

#[target_feature(enable = "avx2")]
unsafe fn pack_sig4(
    sign: __m256i,
    exp: __m256i,
    low: __m256i,
    high: __m256i,
    round_bit: __m256i,
    sticky: __m256i,
) -> (__m256i, __m256i, __m256i) {
    let (sig0, sig1, e0, round_bit, sticky) = renorm4(low, high, exp, round_bit, sticky);
    let lsb = _mm256_and_si256(sig0, splat4(1));
    let round_up = _mm256_and_si256(round_bit, _mm256_or_si256(sticky, lsb));
    let (sig0, carry) = add_carry4(sig0, round_up);
    let sig1 = _mm256_add_epi64(sig1, carry);
    let (sig0, sig1, exp, _, _) = renorm4(sig0, sig1, e0, splat4(0), splat4(0));
    let frac_hi = _mm256_and_si256(sig1, splat4(MASK48));
    let field = _mm256_add_epi64(exp, splat4(16383));
    let hi = _mm256_or_si256(
        _mm256_or_si256(_mm256_slli_epi64(sign, 63), _mm256_slli_epi64(field, 48)),
        frac_hi,
    );
    apply_range4(sig0, hi, sign, e0)
}

#[target_feature(enable = "avx2")]
unsafe fn renorm4(
    mut sig0: __m256i,
    mut sig1: __m256i,
    mut exp: __m256i,
    mut round_bit: __m256i,
    mut sticky: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i, __m256i) {
    let ov = _mm256_and_si256(_mm256_srli_epi64(sig1, 49), splat4(1));
    let mask = _mm256_sub_epi64(splat4(0), ov);
    let dropped = _mm256_and_si256(sig0, splat4(1));
    let new0 = _mm256_or_si256(_mm256_srli_epi64(sig0, 1), _mm256_slli_epi64(sig1, 63));
    let new1 = _mm256_srli_epi64(sig1, 1);
    sig0 = blend4(sig0, new0, mask);
    sig1 = _mm256_and_si256(blend4(sig1, new1, mask), splat4((1u64 << 49) - 1));
    exp = _mm256_add_epi64(exp, ov);
    sticky = _mm256_or_si256(sticky, _mm256_and_si256(ov, round_bit));
    round_bit = blend4(round_bit, dropped, mask);
    (sig0, sig1, exp, round_bit, sticky)
}

#[target_feature(enable = "avx2")]
unsafe fn schoolbook4(
    alo: __m256i,
    ahi: __m256i,
    blo: __m256i,
    bhi: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i, __m256i, __m256i) {
    let a1 = _mm256_or_si256(_mm256_and_si256(ahi, splat4(MASK48)), splat4(1u64 << 48));
    let b1 = _mm256_or_si256(_mm256_and_si256(bhi, splat4(MASK48)), splat4(1u64 << 48));
    let (p00_lo, p00_hi) = mul64_4(alo, blo);
    let (p01_lo, p01_hi) = mul64_4(alo, b1);
    let (p10_lo, p10_hi) = mul64_4(a1, blo);
    let (p11_lo, p11_hi) = mul64_4(a1, b1);
    let (s1, c1) = add_carry4(p00_hi, p01_lo);
    let (mid, c2) = add_carry4(s1, p10_lo);
    let mid_carry = _mm256_add_epi64(c1, c2);
    let (t1, k1) = add_carry4(p11_lo, p01_hi);
    let (t2, k2) = add_carry4(t1, p10_hi);
    let (p2, k3) = add_carry4(t2, mid_carry);
    let p3 = _mm256_add_epi64(_mm256_add_epi64(_mm256_add_epi64(p11_hi, k1), k2), k3);
    let ea = _mm256_and_si256(_mm256_srli_epi64(ahi, 48), splat4(0x7fff));
    let eb = _mm256_and_si256(_mm256_srli_epi64(bhi, 48), splat4(0x7fff));
    let bit = _mm256_and_si256(_mm256_srli_epi64(p3, 33), splat4(1));
    let top = _mm256_sub_epi64(_mm256_add_epi64(ea, eb), splat4(32766));
    (p00_lo, mid, p2, p3, top, bit)
}

#[target_feature(enable = "avx2")]
unsafe fn mul64_4(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    let mask = splat4(0xffff_ffff);
    let al = _mm256_and_si256(a, mask);
    let bl = _mm256_and_si256(b, mask);
    let ah = _mm256_srli_epi64(a, 32);
    let bh = _mm256_srli_epi64(b, 32);
    let ll = _mm256_mul_epu32(al, bl);
    let lh = _mm256_mul_epu32(al, bh);
    let hl = _mm256_mul_epu32(ah, bl);
    let hh = _mm256_mul_epu32(ah, bh);
    let (cross, cross_hi) = add_carry4(lh, hl);
    let (low, low_carry) = add_carry4(ll, _mm256_slli_epi64(cross, 32));
    let high = _mm256_add_epi64(
        _mm256_add_epi64(
            _mm256_add_epi64(hh, _mm256_srli_epi64(cross, 32)),
            _mm256_slli_epi64(cross_hi, 32),
        ),
        low_carry,
    );
    (low, high)
}

#[target_feature(enable = "avx2")]
unsafe fn add_carry4(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    let sum = _mm256_add_epi64(a, b);
    let ah = _mm256_srli_epi64(a, 63);
    let bh = _mm256_srli_epi64(b, 63);
    let sh = _mm256_srli_epi64(sum, 63);
    let both = _mm256_and_si256(ah, bh);
    let mixed = _mm256_and_si256(_mm256_xor_si256(ah, bh), _mm256_andnot_si256(sh, splat4(1)));
    (sum, _mm256_or_si256(both, mixed))
}

#[target_feature(enable = "avx2")]
unsafe fn dominate4(
    alo: __m256i,
    ahi: __m256i,
    blo: __m256i,
    bhi: __m256i,
    clo: __m256i,
    chi: __m256i,
) -> (__m256i, __m256i) {
    let (p0, p1, p2, p3, top, bit) = schoolbook4(alo, ahi, blo, bhi);
    let (sticky_lo, sticky_hi, _) = finish4(ahi, bhi, p0, p1, p2, p3, top, bit, true);
    let ec = _mm256_and_si256(_mm256_srli_epi64(chi, 48), splat4(0x7fff));
    let top_c = _mm256_sub_epi64(ec, splat4(16383));
    let prod_top = _mm256_add_epi64(top, bit);
    let gap = _mm256_sub_epi64(top_c, prod_top);
    let c_wins = _mm256_cmpgt_epi64(gap, splat4(130));
    blend_pair4(sticky_lo, sticky_hi, clo, chi, c_wins)
}

#[target_feature(enable = "avx2")]
unsafe fn close_add4(
    alo: __m256i,
    ahi: __m256i,
    blo: __m256i,
    bhi: __m256i,
    clo: __m256i,
    chi: __m256i,
) -> (__m256i, __m256i) {
    let (p0, p1, p2, p3, top, bit) = schoolbook4(alo, ahi, blo, bhi);
    let sign = _mm256_xor_si256(_mm256_srli_epi64(ahi, 63), _mm256_srli_epi64(bhi, 63));
    let c1 = _mm256_or_si256(_mm256_and_si256(chi, splat4(MASK48)), splat4(1u64 << 48));
    let ec = _mm256_and_si256(_mm256_srli_epi64(chi, 48), splat4(0x7fff));
    let top_c = _mm256_sub_epi64(ec, splat4(16383));
    let prod_top = _mm256_add_epi64(top, bit);
    let gap = _mm256_sub_epi64(top_c, prod_top);
    let ge = _mm256_cmpgt_epi64(gap, splat4(-1i64 as u64));
    let g_pos = _mm256_and_si256(gap, ge);
    let g_neg = _mm256_andnot_si256(ge, _mm256_sub_epi64(splat4(0), gap));

    let s_ge = _mm256_add_epi64(_mm256_add_epi64(splat4(48), bit), g_pos);
    let (low_ge, high_ge, rb_ge, st_ge) = align4(p0, p1, p2, p3, s_ge);
    let (sum0, carry) = add_carry4(clo, low_ge);
    let sum1 = _mm256_add_epi64(_mm256_add_epi64(c1, high_ge), carry);
    let (ge_lo, ge_hi, _) = pack_sig4(sign, top_c, sum0, sum1, rb_ge, st_ge);

    let s_lt = _mm256_add_epi64(splat4(48), bit);
    let (sig0, sig1, rb, _) = align4(p0, p1, p2, p3, s_lt);
    let km1 = _mm256_sub_epi64(g_neg, splat4(1));
    let ksh = _mm256_sub_epi64(splat4(64), g_neg);
    let aligned0 = _mm256_or_si256(_mm256_srlv_epi64(clo, g_neg), _mm256_sllv_epi64(c1, ksh));
    let aligned1 = _mm256_srlv_epi64(c1, g_neg);
    let c_round = _mm256_and_si256(_mm256_srlv_epi64(clo, km1), splat4(1));
    let c_mask = _mm256_sub_epi64(_mm256_sllv_epi64(splat4(1), km1), splat4(1));
    let low_shift = _mm256_sub_epi64(s_lt, g_neg);
    let prod_low = _mm256_and_si256(_mm256_srlv_epi64(p1, low_shift), c_mask);
    let (low_sum, _) = add_carry4(prod_low, _mm256_and_si256(clo, c_mask));
    let into_round = _mm256_and_si256(_mm256_srlv_epi64(low_sum, km1), splat4(1));
    let lower_mask = _mm256_sub_epi64(_mm256_sllv_epi64(splat4(1), low_shift), splat4(1));
    let sticky = bit_or4(
        neq0_4(_mm256_and_si256(low_sum, c_mask)),
        bit_or4(neq0_4(p0), neq0_4(_mm256_and_si256(p1, lower_mask))),
    );
    let (sum0, carry) = add_carry4(sig0, aligned0);
    let sum1 = _mm256_add_epi64(_mm256_add_epi64(sig1, aligned1), carry);
    let round_sum = _mm256_add_epi64(_mm256_add_epi64(rb, c_round), into_round);
    let (sum0, bcarry) = add_carry4(sum0, _mm256_srli_epi64(round_sum, 1));
    let sum1 = _mm256_add_epi64(sum1, bcarry);
    let round_bit = _mm256_and_si256(round_sum, splat4(1));
    let (lt_lo, lt_hi, _) = pack_sig4(sign, prod_top, sum0, sum1, round_bit, sticky);
    blend_pair4(lt_lo, lt_hi, ge_lo, ge_hi, ge)
}

#[target_feature(enable = "avx2")]
unsafe fn align4(
    p0: __m256i,
    p1: __m256i,
    p2: __m256i,
    p3: __m256i,
    s: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let sh = _mm256_sub_epi64(splat4(64), s);
    let sm1 = _mm256_sub_epi64(s, splat4(1));
    let low = _mm256_or_si256(_mm256_srlv_epi64(p1, s), _mm256_sllv_epi64(p2, sh));
    let high = _mm256_or_si256(_mm256_srlv_epi64(p2, s), _mm256_sllv_epi64(p3, sh));
    let round_bit = _mm256_and_si256(_mm256_srlv_epi64(p1, sm1), splat4(1));
    let mask = _mm256_sub_epi64(_mm256_sllv_epi64(splat4(1), sm1), splat4(1));
    let sticky = bit_or4(neq0_4(p0), neq0_4(_mm256_and_si256(p1, mask)));
    (low, high, round_bit, sticky)
}

#[target_feature(enable = "avx512f")]
unsafe fn round_product8<const BOUNDED: bool>(
    alo: __m512i,
    ahi: __m512i,
    blo: __m512i,
    bhi: __m512i,
    sticky_extra: bool,
) -> (__m512i, __m512i, __m512i) {
    let (p0, p1, p2, p3, top, bit) = schoolbook8(alo, ahi, blo, bhi);
    let (lo, hi, band) = finish8::<BOUNDED>(ahi, bhi, p0, p1, p2, p3, top, bit, sticky_extra);
    let repair = if BOUNDED {
        band
    } else {
        _mm512_or_si512(band, _mm512_or_si512(special8(ahi), special8(bhi)))
    };
    (lo, hi, repair)
}

#[target_feature(enable = "avx512f")]
unsafe fn finish8<const BOUNDED: bool>(
    ahi: __m512i,
    bhi: __m512i,
    p0: __m512i,
    p1: __m512i,
    p2: __m512i,
    p3: __m512i,
    top: __m512i,
    bit: __m512i,
    sticky_extra: bool,
) -> (__m512i, __m512i, __m512i) {
    let sign = _mm512_xor_si512(_mm512_srli_epi64(ahi, 63), _mm512_srli_epi64(bhi, 63));
    let s = _mm512_add_epi64(splat8(48), bit);
    let sh = _mm512_sub_epi64(splat8(64), s);
    let sm1 = _mm512_sub_epi64(s, splat8(1));
    let low = _mm512_or_si512(_mm512_srlv_epi64(p1, s), _mm512_sllv_epi64(p2, sh));
    let high = _mm512_or_si512(_mm512_srlv_epi64(p2, s), _mm512_sllv_epi64(p3, sh));
    let round_bit = _mm512_and_si512(_mm512_srlv_epi64(p1, sm1), splat8(1));
    let mask = _mm512_sub_epi64(_mm512_sllv_epi64(splat8(1), sm1), splat8(1));
    let mut sticky = bit_or8(neq0_8(p0), neq0_8(_mm512_and_si512(p1, mask)));
    if sticky_extra {
        sticky = _mm512_or_si512(sticky, splat8(1));
    }
    pack_sig8::<BOUNDED>(
        sign,
        _mm512_add_epi64(top, bit),
        low,
        high,
        round_bit,
        sticky,
    )
}

#[target_feature(enable = "avx512f")]
unsafe fn pack_sig8<const BOUNDED: bool>(
    sign: __m512i,
    exp: __m512i,
    low: __m512i,
    high: __m512i,
    round_bit: __m512i,
    sticky: __m512i,
) -> (__m512i, __m512i, __m512i) {
    let (sig0, sig1, e0, round_bit, sticky) = renorm8(low, high, exp, round_bit, sticky);
    let lsb = _mm512_and_si512(sig0, splat8(1));
    let round_up = _mm512_and_si512(round_bit, _mm512_or_si512(sticky, lsb));
    let (sig0, carry) = add_carry8(sig0, round_up);
    let sig1 = _mm512_add_epi64(sig1, carry);
    let (sig0, sig1, exp, _, _) = renorm8(sig0, sig1, e0, splat8(0), splat8(0));
    let frac_hi = _mm512_and_si512(sig1, splat8(MASK48));
    let field = _mm512_add_epi64(exp, splat8(16383));
    let hi = _mm512_or_si512(
        _mm512_or_si512(_mm512_slli_epi64(sign, 63), _mm512_slli_epi64(field, 48)),
        frac_hi,
    );
    if BOUNDED {
        (sig0, hi, _mm512_setzero_si512())
    } else {
        apply_range8(sig0, hi, sign, e0)
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn renorm8(
    mut sig0: __m512i,
    mut sig1: __m512i,
    mut exp: __m512i,
    mut round_bit: __m512i,
    mut sticky: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i, __m512i) {
    let ov = _mm512_and_si512(_mm512_srli_epi64(sig1, 49), splat8(1));
    let mask = _mm512_sub_epi64(splat8(0), ov);
    let dropped = _mm512_and_si512(sig0, splat8(1));
    let new0 = _mm512_or_si512(_mm512_srli_epi64(sig0, 1), _mm512_slli_epi64(sig1, 63));
    let new1 = _mm512_srli_epi64(sig1, 1);
    sig0 = blend8(sig0, new0, mask);
    sig1 = _mm512_and_si512(blend8(sig1, new1, mask), splat8((1u64 << 49) - 1));
    exp = _mm512_add_epi64(exp, ov);
    sticky = _mm512_or_si512(sticky, _mm512_and_si512(ov, round_bit));
    round_bit = blend8(round_bit, dropped, mask);
    (sig0, sig1, exp, round_bit, sticky)
}

#[target_feature(enable = "avx512f")]
unsafe fn schoolbook8(
    alo: __m512i,
    ahi: __m512i,
    blo: __m512i,
    bhi: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i, __m512i, __m512i) {
    let a1 = _mm512_or_si512(_mm512_and_si512(ahi, splat8(MASK48)), splat8(1u64 << 48));
    let b1 = _mm512_or_si512(_mm512_and_si512(bhi, splat8(MASK48)), splat8(1u64 << 48));
    let (p00_lo, p00_hi) = mul64_8(alo, blo);
    let (p01_lo, p01_hi) = mul64_8(alo, b1);
    let (p10_lo, p10_hi) = mul64_8(a1, blo);
    let (p11_lo, p11_hi) = mul64_8(a1, b1);
    let (s1, c1) = add_carry8(p00_hi, p01_lo);
    let (mid, c2) = add_carry8(s1, p10_lo);
    let mid_carry = _mm512_add_epi64(c1, c2);
    let (t1, k1) = add_carry8(p11_lo, p01_hi);
    let (t2, k2) = add_carry8(t1, p10_hi);
    let (p2, k3) = add_carry8(t2, mid_carry);
    let p3 = _mm512_add_epi64(_mm512_add_epi64(_mm512_add_epi64(p11_hi, k1), k2), k3);
    let ea = _mm512_and_si512(_mm512_srli_epi64(ahi, 48), splat8(0x7fff));
    let eb = _mm512_and_si512(_mm512_srli_epi64(bhi, 48), splat8(0x7fff));
    let bit = _mm512_and_si512(_mm512_srli_epi64(p3, 33), splat8(1));
    let top = _mm512_sub_epi64(_mm512_add_epi64(ea, eb), splat8(32766));
    (p00_lo, mid, p2, p3, top, bit)
}

#[target_feature(enable = "avx512f")]
unsafe fn mul64_8(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    let mask = splat8(0xffff_ffff);
    let al = _mm512_and_si512(a, mask);
    let bl = _mm512_and_si512(b, mask);
    let ah = _mm512_srli_epi64(a, 32);
    let bh = _mm512_srli_epi64(b, 32);
    let ll = _mm512_mul_epu32(al, bl);
    let lh = _mm512_mul_epu32(al, bh);
    let hl = _mm512_mul_epu32(ah, bl);
    let hh = _mm512_mul_epu32(ah, bh);
    let (cross, cross_hi) = add_carry8(lh, hl);
    let (low, low_carry) = add_carry8(ll, _mm512_slli_epi64(cross, 32));
    let high = _mm512_add_epi64(
        _mm512_add_epi64(
            _mm512_add_epi64(hh, _mm512_srli_epi64(cross, 32)),
            _mm512_slli_epi64(cross_hi, 32),
        ),
        low_carry,
    );
    (low, high)
}

#[target_feature(enable = "avx512f")]
unsafe fn add_carry8(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    let sum = _mm512_add_epi64(a, b);
    let ah = _mm512_srli_epi64(a, 63);
    let bh = _mm512_srli_epi64(b, 63);
    let sh = _mm512_srli_epi64(sum, 63);
    let both = _mm512_and_si512(ah, bh);
    let mixed = _mm512_and_si512(_mm512_xor_si512(ah, bh), _mm512_andnot_si512(sh, splat8(1)));
    (sum, _mm512_or_si512(both, mixed))
}

#[target_feature(enable = "avx512f")]
unsafe fn dominate8(
    alo: __m512i,
    ahi: __m512i,
    blo: __m512i,
    bhi: __m512i,
    clo: __m512i,
    chi: __m512i,
) -> (__m512i, __m512i) {
    let (p0, p1, p2, p3, top, bit) = schoolbook8(alo, ahi, blo, bhi);
    let (sticky_lo, sticky_hi, _) = finish8::<true>(ahi, bhi, p0, p1, p2, p3, top, bit, true);
    let ec = _mm512_and_si512(_mm512_srli_epi64(chi, 48), splat8(0x7fff));
    let top_c = _mm512_sub_epi64(ec, splat8(16383));
    let prod_top = _mm512_add_epi64(top, bit);
    let gap = _mm512_sub_epi64(top_c, prod_top);
    let c_wins = cmpgt8(gap, splat8(130));
    blend_pair8(sticky_lo, sticky_hi, clo, chi, c_wins)
}

#[target_feature(enable = "avx512f")]
unsafe fn close_add8(
    alo: __m512i,
    ahi: __m512i,
    blo: __m512i,
    bhi: __m512i,
    clo: __m512i,
    chi: __m512i,
) -> (__m512i, __m512i) {
    let (p0, p1, p2, p3, top, bit) = schoolbook8(alo, ahi, blo, bhi);
    let sign = _mm512_xor_si512(_mm512_srli_epi64(ahi, 63), _mm512_srli_epi64(bhi, 63));
    let c1 = _mm512_or_si512(_mm512_and_si512(chi, splat8(MASK48)), splat8(1u64 << 48));
    let ec = _mm512_and_si512(_mm512_srli_epi64(chi, 48), splat8(0x7fff));
    let top_c = _mm512_sub_epi64(ec, splat8(16383));
    let prod_top = _mm512_add_epi64(top, bit);
    let gap = _mm512_sub_epi64(top_c, prod_top);
    let ge = cmpgt8(gap, splat8(-1i64 as u64));
    let g_pos = _mm512_and_si512(gap, ge);
    let g_neg = _mm512_andnot_si512(ge, _mm512_sub_epi64(splat8(0), gap));
    let s_ge = _mm512_add_epi64(_mm512_add_epi64(splat8(48), bit), g_pos);
    let (low_ge, high_ge, rb_ge, st_ge) = align8(p0, p1, p2, p3, s_ge);
    let (sum0, carry) = add_carry8(clo, low_ge);
    let sum1 = _mm512_add_epi64(_mm512_add_epi64(c1, high_ge), carry);
    let (ge_lo, ge_hi, _) = pack_sig8::<true>(sign, top_c, sum0, sum1, rb_ge, st_ge);
    let s_lt = _mm512_add_epi64(splat8(48), bit);
    let (sig0, sig1, rb, _) = align8(p0, p1, p2, p3, s_lt);
    let km1 = _mm512_sub_epi64(g_neg, splat8(1));
    let ksh = _mm512_sub_epi64(splat8(64), g_neg);
    let aligned0 = _mm512_or_si512(_mm512_srlv_epi64(clo, g_neg), _mm512_sllv_epi64(c1, ksh));
    let aligned1 = _mm512_srlv_epi64(c1, g_neg);
    let c_round = _mm512_and_si512(_mm512_srlv_epi64(clo, km1), splat8(1));
    let c_mask = _mm512_sub_epi64(_mm512_sllv_epi64(splat8(1), km1), splat8(1));
    let low_shift = _mm512_sub_epi64(s_lt, g_neg);
    let prod_low = _mm512_and_si512(_mm512_srlv_epi64(p1, low_shift), c_mask);
    let (low_sum, _) = add_carry8(prod_low, _mm512_and_si512(clo, c_mask));
    let into_round = _mm512_and_si512(_mm512_srlv_epi64(low_sum, km1), splat8(1));
    let lower_mask = _mm512_sub_epi64(_mm512_sllv_epi64(splat8(1), low_shift), splat8(1));
    let sticky = bit_or8(
        neq0_8(_mm512_and_si512(low_sum, c_mask)),
        bit_or8(neq0_8(p0), neq0_8(_mm512_and_si512(p1, lower_mask))),
    );
    let (sum0, carry) = add_carry8(sig0, aligned0);
    let sum1 = _mm512_add_epi64(_mm512_add_epi64(sig1, aligned1), carry);
    let round_sum = _mm512_add_epi64(_mm512_add_epi64(rb, c_round), into_round);
    let (sum0, bcarry) = add_carry8(sum0, _mm512_srli_epi64(round_sum, 1));
    let sum1 = _mm512_add_epi64(sum1, bcarry);
    let round_bit = _mm512_and_si512(round_sum, splat8(1));
    let (lt_lo, lt_hi, _) = pack_sig8::<true>(sign, prod_top, sum0, sum1, round_bit, sticky);
    blend_pair8(lt_lo, lt_hi, ge_lo, ge_hi, ge)
}

#[target_feature(enable = "avx512f")]
unsafe fn align8(
    p0: __m512i,
    p1: __m512i,
    p2: __m512i,
    p3: __m512i,
    s: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    let sh = _mm512_sub_epi64(splat8(64), s);
    let sm1 = _mm512_sub_epi64(s, splat8(1));
    let low = _mm512_or_si512(_mm512_srlv_epi64(p1, s), _mm512_sllv_epi64(p2, sh));
    let high = _mm512_or_si512(_mm512_srlv_epi64(p2, s), _mm512_sllv_epi64(p3, sh));
    let round_bit = _mm512_and_si512(_mm512_srlv_epi64(p1, sm1), splat8(1));
    let mask = _mm512_sub_epi64(_mm512_sllv_epi64(splat8(1), sm1), splat8(1));
    let sticky = bit_or8(neq0_8(p0), neq0_8(_mm512_and_si512(p1, mask)));
    (low, high, round_bit, sticky)
}

/// IFMA product of eight normals. The 113-bit significand is three 52-bit limbs.
#[target_feature(enable = "avx512ifma,avx512f")]
unsafe fn ifma_limbs(
    alo: __m512i,
    ahi: __m512i,
    blo: __m512i,
    bhi: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i, __m512i, __m512i) {
    let a1 = _mm512_or_si512(_mm512_and_si512(ahi, splat8(MASK48)), splat8(1u64 << 48));
    let b1 = _mm512_or_si512(_mm512_and_si512(bhi, splat8(MASK48)), splat8(1u64 << 48));
    let mask52 = splat8((1u64 << 52) - 1);
    let a0 = _mm512_and_si512(alo, mask52);
    let b0 = _mm512_and_si512(blo, mask52);
    let a_mid = _mm512_or_si512(
        _mm512_srli_epi64(alo, 52),
        _mm512_slli_epi64(_mm512_and_si512(a1, splat8((1u64 << 40) - 1)), 12),
    );
    let b_mid = _mm512_or_si512(
        _mm512_srli_epi64(blo, 52),
        _mm512_slli_epi64(_mm512_and_si512(b1, splat8((1u64 << 40) - 1)), 12),
    );
    let a2 = _mm512_srli_epi64(a1, 40);
    let b2 = _mm512_srli_epi64(b1, 40);
    let zero = _mm512_setzero_si512();
    let t0 = _mm512_madd52lo_epu64(zero, a0, b0);
    let mut t1 = _mm512_madd52hi_epu64(zero, a0, b0);
    t1 = _mm512_madd52lo_epu64(t1, a_mid, b0);
    let mut t2 = _mm512_madd52hi_epu64(zero, a_mid, b0);
    t2 = _mm512_madd52lo_epu64(t2, a2, b0);
    let mut t3 = _mm512_madd52hi_epu64(zero, a2, b0);
    t1 = _mm512_madd52lo_epu64(t1, a0, b_mid);
    t2 = _mm512_madd52hi_epu64(t2, a0, b_mid);
    t2 = _mm512_madd52lo_epu64(t2, a_mid, b_mid);
    t3 = _mm512_madd52hi_epu64(t3, a_mid, b_mid);
    t3 = _mm512_madd52lo_epu64(t3, a2, b_mid);
    let mut t4 = _mm512_madd52hi_epu64(zero, a2, b_mid);
    t2 = _mm512_madd52lo_epu64(t2, a0, b2);
    t3 = _mm512_madd52hi_epu64(t3, a0, b2);
    t3 = _mm512_madd52lo_epu64(t3, a_mid, b2);
    t4 = _mm512_madd52hi_epu64(t4, a_mid, b2);
    t4 = _mm512_madd52lo_epu64(t4, a2, b2);
    let mut t5 = _mm512_madd52hi_epu64(zero, a2, b2);
    let (l0, c0) = carry52(t0);
    t1 = _mm512_add_epi64(t1, c0);
    let (l1, c1) = carry52(t1);
    t2 = _mm512_add_epi64(t2, c1);
    let (l2, c2) = carry52(t2);
    t3 = _mm512_add_epi64(t3, c2);
    let (l3, c3) = carry52(t3);
    t4 = _mm512_add_epi64(t4, c3);
    let (l4, c4) = carry52(t4);
    t5 = _mm512_add_epi64(t5, c4);
    let p0 = _mm512_or_si512(l0, _mm512_slli_epi64(l1, 52));
    let p1 = _mm512_or_si512(_mm512_srli_epi64(l1, 12), _mm512_slli_epi64(l2, 40));
    let p2 = _mm512_or_si512(
        _mm512_srli_epi64(l2, 24),
        _mm512_slli_epi64(_mm512_and_si512(l3, splat8((1u64 << 36) - 1)), 28),
    );
    let p3 = _mm512_or_si512(_mm512_srli_epi64(l3, 36), _mm512_slli_epi64(l4, 16));
    let _ = t5;
    let ea = _mm512_and_si512(_mm512_srli_epi64(ahi, 48), splat8(0x7fff));
    let eb = _mm512_and_si512(_mm512_srli_epi64(bhi, 48), splat8(0x7fff));
    let bit = _mm512_and_si512(_mm512_srli_epi64(p3, 33), splat8(1));
    let top = _mm512_sub_epi64(_mm512_add_epi64(ea, eb), splat8(32766));
    (p0, p1, p2, p3, top, bit)
}

#[target_feature(enable = "avx512ifma,avx512f")]
unsafe fn round_ifma8<const BOUNDED: bool>(
    alo: __m512i,
    ahi: __m512i,
    blo: __m512i,
    bhi: __m512i,
    sticky_extra: bool,
) -> (__m512i, __m512i, __m512i) {
    let (p0, p1, p2, p3, top, bit) = ifma_limbs(alo, ahi, blo, bhi);
    let (lo, hi, band) = finish8::<BOUNDED>(ahi, bhi, p0, p1, p2, p3, top, bit, sticky_extra);
    let repair = if BOUNDED {
        band
    } else {
        _mm512_or_si512(band, _mm512_or_si512(special8(ahi), special8(bhi)))
    };
    (lo, hi, repair)
}

#[target_feature(enable = "avx512f")]
unsafe fn carry52(v: __m512i) -> (__m512i, __m512i) {
    let limb = _mm512_and_si512(v, splat8((1u64 << 52) - 1));
    let carry = _mm512_srli_epi64(v, 52);
    (limb, carry)
}

#[target_feature(enable = "sse2")]
unsafe fn neq0_2(x: __m128i) -> __m128i {
    let z = _mm_cmpeq_epi32(x, _mm_setzero_si128());
    let swapped = _mm_shuffle_epi32(z, 0xB1);
    let both = _mm_and_si128(z, swapped);
    _mm_xor_si128(both, _mm_set1_epi32(-1))
}

#[target_feature(enable = "avx2")]
unsafe fn neq0_4(x: __m256i) -> __m256i {
    _mm256_xor_si256(
        _mm256_cmpeq_epi64(x, _mm256_setzero_si256()),
        splat4(u64::MAX),
    )
}

#[target_feature(enable = "avx512f")]
unsafe fn neq0_8(x: __m512i) -> __m512i {
    _mm512_xor_si512(cmpeq8(x, _mm512_setzero_si512()), splat8(u64::MAX))
}

/// Collapse a 0/1 mask from `neq0` into a 0/1 bit. `neq0` is already all-ones or zero.
#[target_feature(enable = "avx2")]
unsafe fn bit_or4(a: __m256i, b: __m256i) -> __m256i {
    _mm256_and_si256(_mm256_or_si256(a, b), splat4(1))
}

#[target_feature(enable = "avx512f")]
unsafe fn bit_or8(a: __m512i, b: __m512i) -> __m512i {
    _mm512_and_si512(_mm512_or_si512(a, b), splat8(1))
}

#[target_feature(enable = "sse2")]
unsafe fn load2(p: *const Binary128) -> (__m128i, __m128i) {
    let m0 = _mm_loadu_si128(p.cast());
    let m1 = _mm_loadu_si128(p.add(1).cast());
    (_mm_unpacklo_epi64(m0, m1), _mm_unpackhi_epi64(m0, m1))
}

#[target_feature(enable = "sse2")]
unsafe fn store2(p: *mut Binary128, lo: __m128i, hi: __m128i, streaming: bool) {
    let m0 = _mm_unpacklo_epi64(lo, hi);
    let m1 = _mm_unpackhi_epi64(lo, hi);
    store128(p, m0, streaming);
    store128(p.add(1), m1, streaming);
}

#[target_feature(enable = "sse2")]
unsafe fn store128(p: *mut Binary128, v: __m128i, streaming: bool) {
    if streaming && (p as usize).is_multiple_of(16) {
        _mm_stream_si128(p.cast(), v);
    } else {
        _mm_storeu_si128(p.cast(), v);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn load4(p: *const Binary128) -> (__m256i, __m256i) {
    let m0 = _mm256_loadu_si256(p.cast());
    let m1 = _mm256_loadu_si256(p.add(2).cast());
    let lo = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(m0, m1), 0xD8);
    let hi = _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(m0, m1), 0xD8);
    (lo, hi)
}

#[target_feature(enable = "avx2")]
unsafe fn store4(p: *mut Binary128, lo: __m256i, hi: __m256i, streaming: bool) {
    let lo_p = _mm256_permute4x64_epi64(lo, 0xD8);
    let hi_p = _mm256_permute4x64_epi64(hi, 0xD8);
    let m0 = _mm256_unpacklo_epi64(lo_p, hi_p);
    let m1 = _mm256_unpackhi_epi64(lo_p, hi_p);
    let aligned = (p as usize).is_multiple_of(32);
    if streaming && aligned {
        _mm256_stream_si256(p.cast(), m0);
        _mm256_stream_si256(p.add(2).cast(), m1);
    } else {
        _mm256_storeu_si256(p.cast(), m0);
        _mm256_storeu_si256(p.add(2).cast(), m1);
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn load8(p: *const Binary128) -> (__m512i, __m512i) {
    let m0 = _mm512_loadu_si512(p.cast());
    let m1 = _mm512_loadu_si512(p.add(4).cast());
    let idx_lo = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_hi = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    (
        _mm512_permutex2var_epi64(m0, idx_lo, m1),
        _mm512_permutex2var_epi64(m0, idx_hi, m1),
    )
}

#[target_feature(enable = "avx512f")]
unsafe fn store8(p: *mut Binary128, lo: __m512i, hi: __m512i, streaming: bool) {
    let idx0 = _mm512_set_epi64(11, 3, 10, 2, 9, 1, 8, 0);
    let idx1 = _mm512_set_epi64(15, 7, 14, 6, 13, 5, 12, 4);
    let m0 = _mm512_permutex2var_epi64(lo, idx0, hi);
    let m1 = _mm512_permutex2var_epi64(lo, idx1, hi);
    let aligned = (p as usize).is_multiple_of(64);
    if streaming && aligned {
        _mm512_stream_si512(p.cast(), m0);
        _mm512_stream_si512(p.add(4).cast(), m1);
    } else {
        _mm512_storeu_si512(p.cast(), m0);
        _mm512_storeu_si512(p.add(4).cast(), m1);
    }
}

#[target_feature(enable = "sse2")]
#[inline]
unsafe fn splat2(x: u64) -> __m128i {
    _mm_set1_epi64x(x as i64)
}
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn zero2() -> __m128i {
    _mm_setzero_si128()
}
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn add2(a: __m128i, b: __m128i) -> __m128i {
    _mm_add_epi64(a, b)
}
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn sub2(a: __m128i, b: __m128i) -> __m128i {
    _mm_sub_epi64(a, b)
}
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn and2(a: __m128i, b: __m128i) -> __m128i {
    _mm_and_si128(a, b)
}
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn andnot2(a: __m128i, b: __m128i) -> __m128i {
    _mm_andnot_si128(a, b)
}
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn or2(a: __m128i, b: __m128i) -> __m128i {
    _mm_or_si128(a, b)
}
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn xor2(a: __m128i, b: __m128i) -> __m128i {
    _mm_xor_si128(a, b)
}
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn blend2(a: __m128i, b: __m128i, mask: __m128i) -> __m128i {
    _mm_or_si128(_mm_and_si128(mask, b), _mm_andnot_si128(mask, a))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn splat4(x: u64) -> __m256i {
    _mm256_set1_epi64x(x as i64)
}
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn blend4(a: __m256i, b: __m256i, mask: __m256i) -> __m256i {
    _mm256_blendv_epi8(a, b, mask)
}
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn blend_pair4(
    a0: __m256i,
    a1: __m256i,
    b0: __m256i,
    b1: __m256i,
    mask: __m256i,
) -> (__m256i, __m256i) {
    (blend4(a0, b0, mask), blend4(a1, b1, mask))
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn splat8(x: u64) -> __m512i {
    _mm512_set1_epi64(x as i64)
}
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn blend8(a: __m512i, b: __m512i, mask: __m512i) -> __m512i {
    _mm512_or_si512(_mm512_and_si512(mask, b), _mm512_andnot_si512(mask, a))
}
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn blend_pair8(
    a0: __m512i,
    a1: __m512i,
    b0: __m512i,
    b1: __m512i,
    mask: __m512i,
) -> (__m512i, __m512i) {
    (blend8(a0, b0, mask), blend8(a1, b1, mask))
}
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn cmpgt8(a: __m512i, b: __m512i) -> __m512i {
    _mm512_maskz_mov_epi64(_mm512_cmpgt_epi64_mask(a, b), splat8(u64::MAX))
}
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn cmpeq8(a: __m512i, b: __m512i) -> __m512i {
    _mm512_maskz_mov_epi64(_mm512_cmpeq_epi64_mask(a, b), splat8(u64::MAX))
}

#[target_feature(enable = "sse2")]
#[inline]
unsafe fn eq0_2(x: __m128i) -> __m128i {
    xor2(neq0_2(x), splat2(u64::MAX))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn eq0_4(x: __m256i) -> __m256i {
    _mm256_xor_si256(neq0_4(x), splat4(u64::MAX))
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn eq0_8(x: __m512i) -> __m512i {
    _mm512_xor_si512(neq0_8(x), splat8(u64::MAX))
}

#[target_feature(enable = "sse2")]
#[inline]
unsafe fn gt_mask2(a: __m128i, b: __m128i) -> __m128i {
    sub2(zero2(), srli2!(sub2(b, a), 63))
}

#[target_feature(enable = "sse2")]
#[inline]
unsafe fn special2(hi: __m128i) -> __m128i {
    let exp = and2(srli2!(hi, 48), splat2(0x7fff));
    or2(eq0_2(exp), eq0_2(xor2(exp, splat2(0x7fff))))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn special4(hi: __m256i) -> __m256i {
    let exp = _mm256_and_si256(_mm256_srli_epi64(hi, 48), splat4(0x7fff));
    _mm256_or_si256(eq0_4(exp), eq0_4(_mm256_xor_si256(exp, splat4(0x7fff))))
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn special8(hi: __m512i) -> __m512i {
    let exp = _mm512_and_si512(_mm512_srli_epi64(hi, 48), splat8(0x7fff));
    _mm512_or_si512(eq0_8(exp), eq0_8(_mm512_xor_si512(exp, splat8(0x7fff))))
}

#[target_feature(enable = "sse2")]
unsafe fn apply_range2(
    lo: __m128i,
    hi: __m128i,
    sign: __m128i,
    e0: __m128i,
) -> (__m128i, __m128i, __m128i) {
    let overflow = gt_mask2(e0, splat2(16383));
    let below = gt_mask2(splat2(-16382i64 as u64), e0);
    let deep = gt_mask2(splat2(-16496i64 as u64), e0);
    let band = andnot2(deep, below);
    let inf_hi = or2(slli2!(sign, 63), splat2(0x7fff << 48));
    let lo = blend2(lo, zero2(), or2(overflow, deep));
    let hi = blend2(hi, inf_hi, overflow);
    let hi = blend2(hi, slli2!(sign, 63), deep);
    (lo, hi, band)
}

#[target_feature(enable = "avx2")]
unsafe fn apply_range4(
    lo: __m256i,
    hi: __m256i,
    sign: __m256i,
    e0: __m256i,
) -> (__m256i, __m256i, __m256i) {
    let overflow = _mm256_cmpgt_epi64(e0, splat4(16383));
    let below = _mm256_cmpgt_epi64(splat4(-16382i64 as u64), e0);
    let deep = _mm256_cmpgt_epi64(splat4(-16496i64 as u64), e0);
    let band = _mm256_andnot_si256(deep, below);
    let inf_hi = _mm256_or_si256(_mm256_slli_epi64(sign, 63), splat4(0x7fff << 48));
    let lo = blend4(lo, _mm256_setzero_si256(), _mm256_or_si256(overflow, deep));
    let hi = blend4(hi, inf_hi, overflow);
    let hi = blend4(hi, _mm256_slli_epi64(sign, 63), deep);
    (lo, hi, band)
}

#[target_feature(enable = "avx512f")]
unsafe fn apply_range8(
    lo: __m512i,
    hi: __m512i,
    sign: __m512i,
    e0: __m512i,
) -> (__m512i, __m512i, __m512i) {
    let overflow = cmpgt8(e0, splat8(16383));
    let below = cmpgt8(splat8(-16382i64 as u64), e0);
    let deep = cmpgt8(splat8(-16496i64 as u64), e0);
    let band = _mm512_andnot_si512(deep, below);
    let inf_hi = _mm512_or_si512(_mm512_slli_epi64(sign, 63), splat8(0x7fff << 48));
    let lo = blend8(lo, _mm512_setzero_si512(), _mm512_or_si512(overflow, deep));
    let hi = blend8(hi, inf_hi, overflow);
    let hi = blend8(hi, _mm512_slli_epi64(sign, 63), deep);
    (lo, hi, band)
}

#[target_feature(enable = "sse2")]
#[inline]
unsafe fn repair_bits2(mask: __m128i) -> u8 {
    _mm_movemask_pd(_mm_castsi128_pd(mask)) as u8
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn repair_bits4(mask: __m256i) -> u8 {
    _mm256_movemask_pd(_mm256_castsi256_pd(mask)) as u8
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn repair_bits8(mask: __m512i) -> u8 {
    _mm512_cmplt_epi64_mask(mask, _mm512_setzero_si512())
}

#[target_feature(enable = "sse2")]
unsafe fn store_repaired2(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    lo: __m128i,
    hi: __m128i,
    repair: __m128i,
    streaming: bool,
) {
    let bits = repair_bits2(repair);
    if bits == 0 {
        store2(out, lo, hi, streaming);
        return;
    }
    repair_store_mul2(a, b, out, lo, hi, bits);
}

#[target_feature(enable = "avx2")]
unsafe fn store_repaired4(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    lo: __m256i,
    hi: __m256i,
    repair: __m256i,
    streaming: bool,
) {
    let bits = repair_bits4(repair);
    if bits == 0 {
        store4(out, lo, hi, streaming);
        return;
    }
    repair_store_mul4(a, b, out, lo, hi, bits);
}

#[target_feature(enable = "avx512f")]
unsafe fn store_repaired8(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    lo: __m512i,
    hi: __m512i,
    repair: __m512i,
    streaming: bool,
) {
    let bits = repair_bits8(repair);
    if bits == 0 {
        store8(out, lo, hi, streaming);
        return;
    }
    repair_store_mul8(a, b, out, lo, hi, bits);
}

#[cold]
#[inline(never)]
#[target_feature(enable = "sse2")]
unsafe fn repair_store_mul2(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    lo: __m128i,
    hi: __m128i,
    bits: u8,
) {
    let saved = save_mul(a, b, bits, 2);
    store2(out, lo, hi, false);
    write_mul(out, &saved, bits, 2);
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn repair_store_mul4(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    lo: __m256i,
    hi: __m256i,
    bits: u8,
) {
    let saved = save_mul(a, b, bits, 4);
    store4(out, lo, hi, false);
    write_mul(out, &saved, bits, 4);
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f")]
unsafe fn repair_store_mul8(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    lo: __m512i,
    hi: __m512i,
    bits: u8,
) {
    let saved = save_mul(a, b, bits, 8);
    store8(out, lo, hi, false);
    write_mul(out, &saved, bits, 8);
}

unsafe fn save_mul(
    a: *const Binary128,
    b: *const Binary128,
    bits: u8,
    n: usize,
) -> [(Binary128, Binary128); 8] {
    let mut saved = [(Binary128::ZERO, Binary128::ZERO); 8];
    for (lane, slot) in saved.iter_mut().enumerate().take(n) {
        if bits & (1 << lane) != 0 {
            *slot = unsafe { (*a.add(lane), *b.add(lane)) };
        }
    }
    saved
}

unsafe fn write_mul(out: *mut Binary128, saved: &[(Binary128, Binary128); 8], bits: u8, n: usize) {
    for (lane, &(x, y)) in saved.iter().enumerate().take(n) {
        if bits & (1 << lane) != 0 {
            unsafe {
                *out.add(lane) = x * y;
            }
        }
    }
}

#[target_feature(enable = "sse2")]
unsafe fn near_sticky2(p1: __m128i, bit: __m128i) -> __m128i {
    let width = splat2((1u64 << 17) - 1);
    let near48 = and2(srli2!(p1, 30), width);
    let near49 = and2(srli2!(p1, 31), width);
    blend2(near48, near49, sub2(zero2(), bit))
}

#[target_feature(enable = "avx2")]
unsafe fn near_sticky4(p1: __m256i, bit: __m256i) -> __m256i {
    let width = splat4((1u64 << 17) - 1);
    let near48 = _mm256_and_si256(_mm256_srli_epi64(p1, 30), width);
    let near49 = _mm256_and_si256(_mm256_srli_epi64(p1, 31), width);
    blend4(near48, near49, _mm256_sub_epi64(splat4(0), bit))
}

#[target_feature(enable = "avx512f")]
unsafe fn near_sticky8(p1: __m512i, bit: __m512i) -> __m512i {
    let width = splat8((1u64 << 17) - 1);
    let near48 = _mm512_and_si512(_mm512_srli_epi64(p1, 30), width);
    let near49 = _mm512_and_si512(_mm512_srli_epi64(p1, 31), width);
    blend8(near48, near49, _mm512_sub_epi64(splat8(0), bit))
}

#[target_feature(enable = "sse2")]
unsafe fn mixed2(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
) {
    let (alo, ahi) = load2(a);
    let (blo, bhi) = load2(b);
    let (clo, chi) = load2(c);
    let (p0, p1, p2, p3, top, bit) = schoolbook2(alo, ahi, blo, bhi);
    let (plain_lo, plain_hi, _) = finish2(alo, ahi, blo, bhi, p0, p1, p2, p3, top, bit, false);
    let (st_lo, st_hi, _) = finish2(alo, ahi, blo, bhi, p0, p1, p2, p3, top, bit, true);
    let (lo, hi, repair) = select_fma2(
        ahi, bhi, clo, chi, p1, top, bit, plain_lo, plain_hi, st_lo, st_hi,
    );
    store_repaired_fma2(a, b, c, out, lo, hi, repair, streaming);
}

#[target_feature(enable = "avx2")]
unsafe fn mixed4(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
) {
    let (alo, ahi) = load4(a);
    let (blo, bhi) = load4(b);
    let (clo, chi) = load4(c);
    let (p0, p1, p2, p3, top, bit) = schoolbook4(alo, ahi, blo, bhi);
    let (plain_lo, plain_hi, _) = finish4(ahi, bhi, p0, p1, p2, p3, top, bit, false);
    let (st_lo, st_hi, _) = finish4(ahi, bhi, p0, p1, p2, p3, top, bit, true);
    let (lo, hi, repair) = select_fma4(
        ahi, bhi, clo, chi, p1, top, bit, plain_lo, plain_hi, st_lo, st_hi,
    );
    store_repaired_fma4(a, b, c, out, lo, hi, repair, streaming);
}

#[target_feature(enable = "avx512f")]
unsafe fn mixed8(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
) {
    let (alo, ahi) = load8(a);
    let (blo, bhi) = load8(b);
    let (clo, chi) = load8(c);
    let (p0, p1, p2, p3, top, bit) = schoolbook8(alo, ahi, blo, bhi);
    let (plain_lo, plain_hi, _) = finish8::<false>(ahi, bhi, p0, p1, p2, p3, top, bit, false);
    let (st_lo, st_hi, _) = finish8::<false>(ahi, bhi, p0, p1, p2, p3, top, bit, true);
    let (lo, hi, repair) = select_fma8(
        ahi, bhi, clo, chi, p1, top, bit, plain_lo, plain_hi, st_lo, st_hi,
    );
    store_repaired_fma8(a, b, c, out, lo, hi, repair, streaming);
}

#[target_feature(enable = "avx512ifma,avx512f")]
unsafe fn mixed8_ifma(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
) {
    let (alo, ahi) = load8(a);
    let (blo, bhi) = load8(b);
    let (clo, chi) = load8(c);
    let (p0, p1, p2, p3, top, bit) = ifma_limbs(alo, ahi, blo, bhi);
    let (plain_lo, plain_hi, _) = finish8::<false>(ahi, bhi, p0, p1, p2, p3, top, bit, false);
    let (st_lo, st_hi, _) = finish8::<false>(ahi, bhi, p0, p1, p2, p3, top, bit, true);
    let (lo, hi, repair) = select_fma8(
        ahi, bhi, clo, chi, p1, top, bit, plain_lo, plain_hi, st_lo, st_hi,
    );
    store_repaired_fma8(a, b, c, out, lo, hi, repair, streaming);
}

#[target_feature(enable = "sse2")]
unsafe fn select_fma2(
    ahi: __m128i,
    bhi: __m128i,
    clo: __m128i,
    chi: __m128i,
    p1: __m128i,
    top: __m128i,
    bit: __m128i,
    plain_lo: __m128i,
    plain_hi: __m128i,
    st_lo: __m128i,
    st_hi: __m128i,
) -> (__m128i, __m128i, __m128i) {
    let prod_top = add2(top, bit);
    let ec = and2(srli2!(chi, 48), splat2(0x7fff));
    let frac = and2(chi, splat2(MASK48));
    let c_zero = and2(eq0_2(ec), and2(eq0_2(frac), eq0_2(clo)));
    let gap = sub2(sub2(ec, splat2(16383)), prod_top);
    let c_wins = gt_mask2(gap, splat2(130));
    let p_wins = gt_mask2(splat2(-130i64 as u64), gap);
    let sign_p = xor2(srli2!(ahi, 63), srli2!(bhi, 63));
    let same = eq0_2(xor2(sign_p, srli2!(chi, 63)));
    let ones = splat2(u64::MAX);
    let not_same = andnot2(same, ones);
    let not_zero = andnot2(c_zero, ones);
    let overflow_e = gt_mask2(prod_top, splat2(16383));
    let fragile = and2(
        and2(not_same, p_wins),
        and2(
            eq0_2(near_sticky2(p1, bit)),
            and2(andnot2(overflow_e, ones), not_zero),
        ),
    );
    let use_c = and2(c_wins, not_zero);
    let use_sticky = and2(and2(same, p_wins), not_zero);
    let use_plain = or2(c_zero, and2(not_same, and2(p_wins, andnot2(fragile, ones))));
    let lo = blend2(blend2(plain_lo, st_lo, use_sticky), clo, use_c);
    let hi = blend2(blend2(plain_hi, st_hi, use_sticky), chi, use_c);
    let below = gt_mask2(splat2(-16382i64 as u64), prod_top);
    let deep = gt_mask2(splat2(-16496i64 as u64), prod_top);
    let repair_band = and2(andnot2(deep, below), andnot2(use_c, ones));
    let handled = or2(use_c, or2(use_sticky, use_plain));
    let special = or2(
        special2(ahi),
        or2(special2(bhi), and2(special2(chi), not_zero)),
    );
    let repair = or2(special, or2(andnot2(handled, ones), repair_band));
    (lo, hi, repair)
}

#[target_feature(enable = "avx2")]
unsafe fn select_fma4(
    ahi: __m256i,
    bhi: __m256i,
    clo: __m256i,
    chi: __m256i,
    p1: __m256i,
    top: __m256i,
    bit: __m256i,
    plain_lo: __m256i,
    plain_hi: __m256i,
    st_lo: __m256i,
    st_hi: __m256i,
) -> (__m256i, __m256i, __m256i) {
    let prod_top = _mm256_add_epi64(top, bit);
    let ec = _mm256_and_si256(_mm256_srli_epi64(chi, 48), splat4(0x7fff));
    let frac = _mm256_and_si256(chi, splat4(MASK48));
    let c_zero = _mm256_and_si256(eq0_4(ec), _mm256_and_si256(eq0_4(frac), eq0_4(clo)));
    let gap = _mm256_sub_epi64(_mm256_sub_epi64(ec, splat4(16383)), prod_top);
    let c_wins = _mm256_cmpgt_epi64(gap, splat4(130));
    let p_wins = _mm256_cmpgt_epi64(splat4(-130i64 as u64), gap);
    let sign_p = _mm256_xor_si256(_mm256_srli_epi64(ahi, 63), _mm256_srli_epi64(bhi, 63));
    let same = eq0_4(_mm256_xor_si256(sign_p, _mm256_srli_epi64(chi, 63)));
    let ones = splat4(u64::MAX);
    let not_same = _mm256_andnot_si256(same, ones);
    let not_zero = _mm256_andnot_si256(c_zero, ones);
    let overflow_e = _mm256_cmpgt_epi64(prod_top, splat4(16383));
    let fragile = _mm256_and_si256(
        _mm256_and_si256(not_same, p_wins),
        _mm256_and_si256(
            eq0_4(near_sticky4(p1, bit)),
            _mm256_and_si256(_mm256_andnot_si256(overflow_e, ones), not_zero),
        ),
    );
    let use_c = _mm256_and_si256(c_wins, not_zero);
    let use_sticky = _mm256_and_si256(_mm256_and_si256(same, p_wins), not_zero);
    let use_plain = _mm256_or_si256(
        c_zero,
        _mm256_and_si256(
            not_same,
            _mm256_and_si256(p_wins, _mm256_andnot_si256(fragile, ones)),
        ),
    );
    let lo = blend4(blend4(plain_lo, st_lo, use_sticky), clo, use_c);
    let hi = blend4(blend4(plain_hi, st_hi, use_sticky), chi, use_c);
    let below = _mm256_cmpgt_epi64(splat4(-16382i64 as u64), prod_top);
    let deep = _mm256_cmpgt_epi64(splat4(-16496i64 as u64), prod_top);
    let repair_band = _mm256_and_si256(
        _mm256_andnot_si256(deep, below),
        _mm256_andnot_si256(use_c, ones),
    );
    let handled = _mm256_or_si256(use_c, _mm256_or_si256(use_sticky, use_plain));
    let special = _mm256_or_si256(
        special4(ahi),
        _mm256_or_si256(special4(bhi), _mm256_and_si256(special4(chi), not_zero)),
    );
    let repair = _mm256_or_si256(
        special,
        _mm256_or_si256(_mm256_andnot_si256(handled, ones), repair_band),
    );
    (lo, hi, repair)
}

#[target_feature(enable = "avx512f")]
unsafe fn select_fma8(
    ahi: __m512i,
    bhi: __m512i,
    clo: __m512i,
    chi: __m512i,
    p1: __m512i,
    top: __m512i,
    bit: __m512i,
    plain_lo: __m512i,
    plain_hi: __m512i,
    st_lo: __m512i,
    st_hi: __m512i,
) -> (__m512i, __m512i, __m512i) {
    let prod_top = _mm512_add_epi64(top, bit);
    let ec = _mm512_and_si512(_mm512_srli_epi64(chi, 48), splat8(0x7fff));
    let frac = _mm512_and_si512(chi, splat8(MASK48));
    let c_zero = _mm512_and_si512(eq0_8(ec), _mm512_and_si512(eq0_8(frac), eq0_8(clo)));
    let gap = _mm512_sub_epi64(_mm512_sub_epi64(ec, splat8(16383)), prod_top);
    let c_wins = cmpgt8(gap, splat8(130));
    let p_wins = cmpgt8(splat8(-130i64 as u64), gap);
    let sign_p = _mm512_xor_si512(_mm512_srli_epi64(ahi, 63), _mm512_srli_epi64(bhi, 63));
    let same = eq0_8(_mm512_xor_si512(sign_p, _mm512_srli_epi64(chi, 63)));
    let ones = splat8(u64::MAX);
    let not_same = _mm512_andnot_si512(same, ones);
    let not_zero = _mm512_andnot_si512(c_zero, ones);
    let overflow_e = cmpgt8(prod_top, splat8(16383));
    let fragile = _mm512_and_si512(
        _mm512_and_si512(not_same, p_wins),
        _mm512_and_si512(
            eq0_8(near_sticky8(p1, bit)),
            _mm512_and_si512(_mm512_andnot_si512(overflow_e, ones), not_zero),
        ),
    );
    let use_c = _mm512_and_si512(c_wins, not_zero);
    let use_sticky = _mm512_and_si512(_mm512_and_si512(same, p_wins), not_zero);
    let use_plain = _mm512_or_si512(
        c_zero,
        _mm512_and_si512(
            not_same,
            _mm512_and_si512(p_wins, _mm512_andnot_si512(fragile, ones)),
        ),
    );
    let lo = blend8(blend8(plain_lo, st_lo, use_sticky), clo, use_c);
    let hi = blend8(blend8(plain_hi, st_hi, use_sticky), chi, use_c);
    let below = cmpgt8(splat8(-16382i64 as u64), prod_top);
    let deep = cmpgt8(splat8(-16496i64 as u64), prod_top);
    let repair_band = _mm512_and_si512(
        _mm512_andnot_si512(deep, below),
        _mm512_andnot_si512(use_c, ones),
    );
    let handled = _mm512_or_si512(use_c, _mm512_or_si512(use_sticky, use_plain));
    let special = _mm512_or_si512(
        special8(ahi),
        _mm512_or_si512(special8(bhi), _mm512_and_si512(special8(chi), not_zero)),
    );
    let repair = _mm512_or_si512(
        special,
        _mm512_or_si512(_mm512_andnot_si512(handled, ones), repair_band),
    );
    (lo, hi, repair)
}

#[target_feature(enable = "sse2")]
unsafe fn store_repaired_fma2(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    lo: __m128i,
    hi: __m128i,
    repair: __m128i,
    streaming: bool,
) {
    let bits = repair_bits2(repair);
    if bits == 0 {
        store2(out, lo, hi, streaming);
        return;
    }
    repair_store_fma2(a, b, c, out, lo, hi, bits);
}

#[target_feature(enable = "avx2")]
unsafe fn store_repaired_fma4(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    lo: __m256i,
    hi: __m256i,
    repair: __m256i,
    streaming: bool,
) {
    let bits = repair_bits4(repair);
    if bits == 0 {
        store4(out, lo, hi, streaming);
        return;
    }
    repair_store_fma4(a, b, c, out, lo, hi, bits);
}

#[target_feature(enable = "avx512f")]
unsafe fn store_repaired_fma8(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    lo: __m512i,
    hi: __m512i,
    repair: __m512i,
    streaming: bool,
) {
    let bits = repair_bits8(repair);
    if bits == 0 {
        store8(out, lo, hi, streaming);
        return;
    }
    repair_store_fma8(a, b, c, out, lo, hi, bits);
}

#[cold]
#[inline(never)]
#[target_feature(enable = "sse2")]
unsafe fn repair_store_fma2(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    lo: __m128i,
    hi: __m128i,
    bits: u8,
) {
    let saved = save_fma(a, b, c, bits, 2);
    store2(out, lo, hi, false);
    write_fma(out, &saved, bits, 2);
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn repair_store_fma4(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    lo: __m256i,
    hi: __m256i,
    bits: u8,
) {
    let saved = save_fma(a, b, c, bits, 4);
    store4(out, lo, hi, false);
    write_fma(out, &saved, bits, 4);
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f")]
unsafe fn repair_store_fma8(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    lo: __m512i,
    hi: __m512i,
    bits: u8,
) {
    let saved = save_fma(a, b, c, bits, 8);
    store8(out, lo, hi, false);
    write_fma(out, &saved, bits, 8);
}

unsafe fn save_fma(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    bits: u8,
    n: usize,
) -> [(Binary128, Binary128, Binary128); 8] {
    let mut saved = [(Binary128::ZERO, Binary128::ZERO, Binary128::ZERO); 8];
    for (lane, slot) in saved.iter_mut().enumerate().take(n) {
        if bits & (1 << lane) != 0 {
            *slot = unsafe { (*a.add(lane), *b.add(lane), *c.add(lane)) };
        }
    }
    saved
}

unsafe fn write_fma(
    out: *mut Binary128,
    saved: &[(Binary128, Binary128, Binary128); 8],
    bits: u8,
    n: usize,
) {
    for (lane, &(x, y, z)) in saved.iter().enumerate().take(n) {
        if bits & (1 << lane) != 0 {
            unsafe {
                *out.add(lane) = lane::fast_fma(x, y, z).unwrap_or_else(|| x.fma(y, z));
            }
        }
    }
}

fn debug_mul(a: *const Binary128, b: *const Binary128, out: *const Binary128, n: usize) {
    #[cfg(debug_assertions)]
    unsafe {
        for i in 0..n {
            let x = *a.add(i);
            let y = *b.add(i);
            let got = *out.add(i);
            let expect = x * y;
            if got != expect {
                panic!("mul lane {i}: {x:?} * {y:?} -> {got:?} expected {expect:?}");
            }
        }
    }
    #[cfg(not(debug_assertions))]
    {
        let _ = (a, b, out, n);
    }
}

fn debug_fma(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *const Binary128,
    n: usize,
) {
    #[cfg(debug_assertions)]
    unsafe {
        for i in 0..n {
            let x = *a.add(i);
            let y = *b.add(i);
            let z = *c.add(i);
            let got = *out.add(i);
            let expect = x.fma(y, z);
            if got != expect {
                panic!("fma lane {i}: {x:?} {y:?} {z:?} -> {got:?} expected {expect:?}");
            }
        }
    }
    #[cfg(not(debug_assertions))]
    {
        let _ = (a, b, c, out, n);
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::super::{Binary128, Binary128Opts, Tier, fma_slice, mul_slice};

    #[test]
    fn lanes_match_scalar_mul_and_fma() {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            state
        };
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut c = Vec::new();
        for i in 0..80 {
            let exp = 0x2000 + (next() % 0x3000);
            let mut x = at(exp, next());
            let mut y = at(0x3fff, next());
            let mut z = at(exp.wrapping_add(next() % 17).wrapping_sub(8), next());
            if i % 5 == 0 {
                x.hi ^= 1 << 63;
                y.hi ^= 1 << 63;
                z.hi ^= 1 << 63;
            }
            if i % 2 == 0 {
                let sign = (x.hi ^ y.hi) & (1 << 63);
                z.hi = (z.hi & 0x7fff_ffff_ffff_ffff) | sign;
            }
            a.push(x);
            b.push(y);
            c.push(z);
        }
        a.extend_from_slice(&[
            Binary128::ONE,
            Binary128::NAN,
            Binary128::INFINITY,
            Binary128::ZERO,
            Binary128::from_bits(1, 0),
            Binary128::from_bits(3, 0),
        ]);
        b.extend_from_slice(&[
            Binary128::TWO,
            Binary128::ONE,
            Binary128::ONE,
            Binary128::ONE,
            Binary128::ONE,
            Binary128::from_bits(0, 0x3ffe_0000_0000_0000),
        ]);
        c.extend_from_slice(&[
            Binary128::ONE,
            Binary128::ONE,
            Binary128::ONE,
            Binary128::ZERO,
            Binary128::from_bits(1, 0),
            Binary128::ZERO,
        ]);
        // Pad so every width, including a tail, is exercised.
        while a.len() % 8 != 1 {
            a.push(at(0x3fff, next()));
            b.push(at(0x3fff, next()));
            let sign = (a.last().unwrap().hi ^ b.last().unwrap().hi) & (1 << 63);
            let mut z = at(0x3fff, next());
            z.hi = (z.hi & 0x7fff_ffff_ffff_ffff) | sign;
            c.push(z);
        }
        check(&a, &b, &c);
        let (ua, ub, uc) = uniform();
        check(&ua, &ub, &uc);
        let (sa, sb, sc) = spread();
        check(&sa, &sb, &sc);
        toward_zero(&ua, &ub, &uc);
    }

    fn spread() -> (Vec<Binary128>, Vec<Binary128>, Vec<Binary128>) {
        let mut state = 0x0f1e_2d3c_4b5a_6978u64;
        let mut next = || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            state
        };
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut c = Vec::new();
        for i in 0..512 {
            let ea = 1 + (next() % 0x7ffe);
            let eb = 1 + (next() % 0x7ffe);
            let ec = 1 + (next() % 0x7ffe);
            let mut x = at(ea, next());
            let mut y = at(eb, next());
            let mut z = at(ec, next());
            if i % 2 == 0 {
                x.hi ^= 1 << 63;
            }
            if i % 3 == 0 {
                y.hi ^= 1 << 63;
            }
            if i % 5 == 0 {
                z.hi ^= 1 << 63;
            }
            if i % 11 == 0 {
                z = Binary128::ZERO;
            }
            if i % 13 == 0 {
                z.lo = 0;
                z.hi &= 1 << 63;
            }
            a.push(x);
            b.push(y);
            c.push(z);
        }
        let edges = [
            (1u64, 1u64, 1u64),
            (0x7ffe, 0x7ffe, 0x3fff),
            (0x7ffe, 0x4000, 0x3fff),
            (0x3fff, 0x7ffe, 0x7ffe),
            (0x1000, 0x1000, 0x5000),
            (0x0100, 0x0100, 0x3fff),
            (0x3fff, 0x3fff, 0x3fff),
            (8136, 8136, 0x3fff),
            (8000, 8366, 0x3fff),
            (0x7ffe, 16383, 1),
        ];
        for (ea, eb, ec) in edges {
            for sign in 0..8u64 {
                let mut x = at(ea, 1);
                let mut y = at(eb, 1);
                let mut z = at(ec, 1);
                if sign & 1 != 0 {
                    x.hi ^= 1 << 63;
                }
                if sign & 2 != 0 {
                    y.hi ^= 1 << 63;
                }
                if sign & 4 != 0 {
                    z.hi ^= 1 << 63;
                }
                a.push(x);
                b.push(y);
                c.push(z);
            }
        }
        // Exact ties. Opposite signs far below the product must not follow ties-to-even.
        let ties = [
            (1u64, 4611404543450677248u64, 0u64, 4611545280939032576u64),
            (2, 4611404543450677248, 0, 4611474912194854912),
            (3, 4611404543450677248, 0, 4611545280939032576),
        ];
        for (alo, ahi, blo, bhi) in ties {
            let x = Binary128::from_bits(alo, ahi);
            let y = Binary128::from_bits(blo, bhi);
            let below = at(0x3fff - 200, 1);
            let above = at(0x3fff + 200, 1);
            a.push(x);
            b.push(y);
            c.push(below);
            a.push(x);
            b.push(y);
            c.push(-below);
            a.push(x);
            b.push(y);
            c.push(above);
            a.push(-x);
            b.push(y);
            c.push(above);
        }
        a.push(Binary128::INFINITY);
        b.push(Binary128::ONE);
        c.push(Binary128::ONE);
        a.push(Binary128::ZERO);
        b.push(Binary128::from_bits(1, 0));
        c.push(Binary128::NAN);
        a.push(Binary128::from_bits(3, 0));
        b.push(at(0x3fff, 1));
        c.push(at(1, 1));
        (a, b, c)
    }

    fn uniform() -> (Vec<Binary128>, Vec<Binary128>, Vec<Binary128>) {
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut c = Vec::new();
        let carried_a = Binary128::from_bits(3594242946851412786, 3356678066507619122);
        let carried_b = Binary128::from_bits(4186753746270983627, 4611499486127363530);
        let carried_c = Binary128::from_bits(15522117321767322609, 3354798503495795696);
        for _ in 0..8 {
            a.push(carried_a);
            b.push(carried_b);
            c.push(carried_c);
        }
        for gap in -13i32..=14 {
            for lane in 0..8u64 {
                let frac = 0x1234_5678_9abc_def0u64
                    .wrapping_mul((gap + 20) as u64)
                    .wrapping_add(lane * 17 + 1);
                let mut x = at(0x3fff, frac);
                let mut y = at(0x3fff, frac.wrapping_mul(3).wrapping_add(9));
                let mut z = at((0x3fff + gap) as u64, frac.wrapping_mul(5).wrapping_add(11));
                if lane % 2 == 0 {
                    x.hi ^= 1 << 63;
                    y.hi ^= 1 << 63;
                    z.hi ^= 1 << 63;
                }
                a.push(x);
                b.push(y);
                c.push(z);
            }
        }
        for (ea, eb, ec) in [
            (0x3000u64, 0x3000u64, 7983u64),
            (0x3000, 0x3000, 8383),
            (0x4100, 0x3f00, 0x2000),
        ] {
            for lane in 0..8u64 {
                let mut x = at(ea, lane * 19 + 3);
                let mut y = at(eb, lane * 23 + 5);
                let mut z = at(ec, lane * 29 + 7);
                if lane % 2 == 1 {
                    x.hi ^= 1 << 63;
                    y.hi ^= 1 << 63;
                    z.hi ^= 1 << 63;
                }
                a.push(x);
                b.push(y);
                c.push(z);
            }
        }
        for lane in 0..17u64 {
            let mut x = at(0x3fff, lane * 31 + 1);
            let y = at(0x4000, lane * 37 + 2);
            if lane % 3 == 0 {
                x.hi ^= 1 << 63;
            }
            a.push(x);
            b.push(y);
            c.push(if lane % 2 == 0 {
                Binary128::ZERO
            } else {
                Binary128::NEG_ZERO
            });
        }
        a.push(at(1, 1));
        b.push(at(16383, 1));
        c.push(Binary128::ZERO);
        a.push(at(0x7ffe, 1));
        b.push(at(16381, 1));
        c.push(Binary128::NEG_ZERO);
        (a, b, c)
    }

    fn toward_zero(a: &[Binary128], b: &[Binary128], c: &[Binary128]) {
        let mut opts = Binary128Opts::correct();
        opts.arith = 2;
        opts.tier = Tier::Scalar as u32;
        let mut want_m = vec![Binary128::ZERO; a.len()];
        let mut want_f = vec![Binary128::ZERO; a.len()];
        mul_slice(a, b, &mut want_m, opts).unwrap();
        fma_slice(a, b, c, &mut want_f, opts).unwrap();
        opts.tier = Tier::Avx512 as u32;
        opts.threads = 4;
        opts.prefetch = 1;
        opts.streaming = 1;
        let mut got = vec![Binary128::ZERO; a.len()];
        mul_slice(a, b, &mut got, opts).unwrap();
        assert_eq!(got, want_m);
        fma_slice(a, b, c, &mut got, opts).unwrap();
        assert_eq!(got, want_f);
    }

    fn check(a: &[Binary128], b: &[Binary128], c: &[Binary128]) {
        let mut scalar_m = vec![Binary128::ZERO; a.len()];
        let mut scalar_f = vec![Binary128::ZERO; a.len()];
        let mut opts = Binary128Opts::correct();
        opts.tier = Tier::Scalar as u32;
        mul_slice(a, b, &mut scalar_m, opts).unwrap();
        fma_slice(a, b, c, &mut scalar_f, opts).unwrap();
        for tier in [Tier::Sse2, Tier::Avx2, Tier::Avx512] {
            if !tier_ok(tier) {
                continue;
            }
            for streaming in [0u32, 1] {
                for prefetch in [0u32, 1] {
                    opts.tier = tier as u32;
                    opts.streaming = streaming;
                    opts.prefetch = prefetch;
                    opts.threads = if streaming == 0 { 1 } else { 4 };
                    let mut got = vec![Binary128::ZERO; a.len()];
                    mul_slice(a, b, &mut got, opts).unwrap();
                    assert_eq!(got, scalar_m, "mul {tier:?} stream {streaming}");
                    fma_slice(a, b, c, &mut got, opts).unwrap();
                    for i in 0..a.len() {
                        if got[i] != scalar_f[i] {
                            panic!(
                                "fma {tier:?} stream {streaming} i={i} kind={:?} got={:?} want={:?}\na={:?}\nb={:?}\nc={:?}",
                                crate::binary128::lane::fast_kind(a[i], b[i], c[i]),
                                got[i],
                                scalar_f[i],
                                a[i],
                                b[i],
                                c[i]
                            );
                        }
                    }
                }
            }
        }
    }

    fn tier_ok(tier: Tier) -> bool {
        match tier {
            Tier::Sse2 => true,
            Tier::Avx2 => std::is_x86_feature_detected!("avx2"),
            Tier::Avx512 => std::is_x86_feature_detected!("avx512f"),
            _ => false,
        }
    }

    fn at(exp: u64, frac: u64) -> Binary128 {
        Binary128::from_bits(frac, (exp << 48) | (frac & 0x0000_ffff_ffff_fffe))
    }
}

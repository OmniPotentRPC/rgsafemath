// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! x86_64 binary128 lanes.
//! AVX2 and AVX-512 add finite normals in registers, same sign and opposite sign.
//! SSE2 moves each value through vector loads and stores and runs that normal add.
//! Subnormals and specials take the scalar add for that element.
//! Division loads and stores by vector and calls the scalar kernel.
//! Square root on AVX-512 evaluates a triple-double residual in registers.
//! Specials take the scalar kernel. Every tier returns the scalar bits.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    unsafe_op_in_unsafe_fn
)]

use core::arch::x86_64::*;

use super::Binary128;
use super::arith;
use super::fast::add_finite_normals;

#[cfg(feature = "std")]
#[path = "sqrt_avx.rs"]
mod sqrt_avx;

macro_rules! bit_mask {
    ($src:expr, $bit:literal) => {{
        let extracted = _mm256_and_si256(_mm256_srli_epi64($src, $bit), splat(1));
        _mm256_cmpgt_epi64(extracted, _mm256_setzero_si256())
    }};
}

macro_rules! bit_mask512 {
    ($src:expr, $bit:literal) => {{
        let extracted = _mm512_and_si512(_mm512_srli_epi64($src, $bit), splat512(1));
        cmpgt512(extracted, _mm512_setzero_si512())
    }};
}

const EASY_EXP_MAX: u64 = 0x7ffe;

#[inline]
fn easy_pair(a: Binary128, b: Binary128, negate_b: bool) -> bool {
    let bh = if negate_b { b.hi ^ (1u64 << 63) } else { b.hi };
    let ea = (a.hi >> 48) & 0x7fff;
    let eb = (bh >> 48) & 0x7fff;
    ea != 0 && eb != 0 && ea <= EASY_EXP_MAX && eb <= EASY_EXP_MAX && (a.hi >> 63) == (bh >> 63)
}

#[inline]
fn chunk_easy(a: &[Binary128], b: &[Binary128], negate_b: bool) -> bool {
    a.iter().zip(b).all(|(&x, &y)| easy_pair(x, y, negate_b))
}

#[inline]
fn opposite_pair(a: Binary128, b: Binary128, negate_b: bool) -> bool {
    let bh = if negate_b { b.hi ^ (1u64 << 63) } else { b.hi };
    let ea = (a.hi >> 48) & 0x7fff;
    let eb = (bh >> 48) & 0x7fff;
    ea != 0 && eb != 0 && ea <= EASY_EXP_MAX && eb <= EASY_EXP_MAX && (a.hi >> 63) != (bh >> 63)
}

#[inline]
fn chunk_opposite(a: &[Binary128], b: &[Binary128], negate_b: bool) -> bool {
    a.iter()
        .zip(b)
        .all(|(&x, &y)| opposite_pair(x, y, negate_b))
}

#[target_feature(enable = "sse2")]
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub(super) unsafe fn add_sse2(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
    negate_b: bool,
) {
    let n = a.len();
    let mut i = 0;
    while i + 2 <= n {
        if prefetch && i + 16 < n {
            _mm_prefetch(a.as_ptr().add(i + 16).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(b.as_ptr().add(i + 16).cast::<i8>(), _MM_HINT_T0);
        }
        let pair = &a[i..i + 2];
        let rhs = &b[i..i + 2];
        if chunk_easy(pair, rhs, negate_b) || chunk_opposite(pair, rhs, negate_b) {
            add2_sse(
                a.as_ptr().add(i),
                b.as_ptr().add(i),
                out.as_mut_ptr().add(i),
                streaming,
                negate_b,
            );
        } else {
            scalar_pair(a, b, out, i, 2, negate_b);
        }
        i += 2;
    }
    scalar_pair(a, b, out, i, n - i, negate_b);
    if streaming {
        _mm_sfence();
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn add_avx2(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
    negate_b: bool,
) {
    let n = a.len();
    let mut i = 0;
    while i + 4 <= n {
        if prefetch && i + 32 < n {
            _mm_prefetch(a.as_ptr().add(i + 32).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(b.as_ptr().add(i + 32).cast::<i8>(), _MM_HINT_T0);
        }
        if chunk_easy(&a[i..i + 4], &b[i..i + 4], negate_b) {
            add4_avx2(
                a.as_ptr().add(i),
                b.as_ptr().add(i),
                out.as_mut_ptr().add(i),
                streaming,
                negate_b,
            );
        } else if chunk_opposite(&a[i..i + 4], &b[i..i + 4], negate_b) {
            sub4_avx2(
                a.as_ptr().add(i),
                b.as_ptr().add(i),
                out.as_mut_ptr().add(i),
                streaming,
                negate_b,
            );
        } else {
            scalar_pair(a, b, out, i, 4, negate_b);
        }
        i += 4;
    }
    if i < n {
        add_sse2(&a[i..], &b[i..], &mut out[i..], false, streaming, negate_b);
    } else if streaming {
        _mm_sfence();
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn add_avx512(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
    negate_b: bool,
) {
    let n = a.len();
    let mut i = 0;
    while i + 8 <= n {
        if prefetch && i + 64 < n {
            _mm_prefetch(a.as_ptr().add(i + 64).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(b.as_ptr().add(i + 64).cast::<i8>(), _MM_HINT_T0);
        }
        if chunk_easy(&a[i..i + 8], &b[i..i + 8], negate_b) {
            add8_avx512(
                a.as_ptr().add(i),
                b.as_ptr().add(i),
                out.as_mut_ptr().add(i),
                streaming,
                negate_b,
            );
        } else if chunk_opposite(&a[i..i + 8], &b[i..i + 8], negate_b) {
            sub8_avx512(
                a.as_ptr().add(i),
                b.as_ptr().add(i),
                out.as_mut_ptr().add(i),
                streaming,
                negate_b,
            );
        } else {
            scalar_pair(a, b, out, i, 8, negate_b);
        }
        i += 8;
    }
    if i < n {
        add_avx2(&a[i..], &b[i..], &mut out[i..], false, streaming, negate_b);
    } else if streaming {
        _mm_sfence();
    }
}

#[inline]
fn scalar_pair(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    i: usize,
    count: usize,
    negate_b: bool,
) {
    for k in 0..count {
        let x = a[i + k];
        let y = b[i + k];
        let flipped = if negate_b {
            Binary128 {
                lo: y.lo,
                hi: y.hi ^ (1u64 << 63),
            }
        } else {
            y
        };
        out[i + k] = add_finite_normals(x, flipped).unwrap_or(if negate_b { x - y } else { x + y });
    }
}

#[target_feature(enable = "sse2")]
unsafe fn add2_sse(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
    negate_b: bool,
) {
    for lane in 0..2 {
        let va = _mm_loadu_si128(a.add(lane).cast());
        let vb = _mm_loadu_si128(b.add(lane).cast());
        let a0 = from128(va);
        let mut b0 = from128(vb);
        if negate_b {
            b0.hi ^= 1u64 << 63;
        }
        let sum = add_finite_normals(a0, b0).unwrap_or(a0 + b0);
        store128(
            out.add(lane),
            _mm_set_epi64x(sum.hi as i64, sum.lo as i64),
            streaming,
        );
    }
    debug_check(a, b, out, 2, negate_b);
}

#[target_feature(enable = "sse2")]
unsafe fn from128(v: __m128i) -> Binary128 {
    let lo = _mm_cvtsi128_si64(v) as u64;
    let hi = _mm_cvtsi128_si64(_mm_srli_si128(v, 8)) as u64;
    Binary128 { lo, hi }
}

#[target_feature(enable = "avx2")]
#[allow(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::cognitive_complexity
)]
unsafe fn add4_avx2(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
    negate_b: bool,
) {
    let (lo_a, hi_a) = load4(a);
    let (lo_b, mut hi_b) = load4(b);
    if negate_b {
        hi_b = _mm256_xor_si256(hi_b, splat(1u64 << 63));
    }
    let exp_a = _mm256_and_si256(_mm256_srli_epi64(hi_a, 48), splat(0x7fff));
    let exp_b = _mm256_and_si256(_mm256_srli_epi64(hi_b, 48), splat(0x7fff));
    let sig_hi_a = _mm256_or_si256(
        _mm256_and_si256(hi_a, splat(0x0000_ffff_ffff_ffff)),
        splat(1u64 << 48),
    );
    let sig_hi_b = _mm256_or_si256(
        _mm256_and_si256(hi_b, splat(0x0000_ffff_ffff_ffff)),
        splat(1u64 << 48),
    );
    let a_smaller = _mm256_cmpgt_epi64(exp_b, exp_a);
    let ebig = blend(exp_a, exp_b, a_smaller);
    let esmall = blend(exp_b, exp_a, a_smaller);
    let sig_hi_big = blend(sig_hi_a, sig_hi_b, a_smaller);
    let sig_lo_big = blend(lo_a, lo_b, a_smaller);
    let sig_hi_small = blend(sig_hi_b, sig_hi_a, a_smaller);
    let sig_lo_small = blend(lo_b, lo_a, a_smaller);
    let diff = _mm256_sub_epi64(ebig, esmall);
    let (aligned_hi, aligned_lo, round, sticky) = srl128(sig_hi_small, sig_lo_small, diff);

    let sum_lo = _mm256_add_epi64(sig_lo_big, aligned_lo);
    let carry = ugt(sig_lo_big, sum_lo);
    let sum_hi = _mm256_add_epi64(
        _mm256_add_epi64(sig_hi_big, aligned_hi),
        _mm256_and_si256(carry, splat(1)),
    );

    let shift = bit_mask!(sum_hi, 49);
    let shifted_lo = _mm256_or_si256(_mm256_srli_epi64(sum_lo, 1), _mm256_slli_epi64(sum_hi, 63));
    let shifted_hi = _mm256_srli_epi64(sum_hi, 1);
    let lost = bit_mask!(sum_lo, 0);
    let sum_lo = blend(sum_lo, shifted_lo, shift);
    let sum_hi = blend(sum_hi, shifted_hi, shift);
    let sticky = blend(sticky, _mm256_or_si256(sticky, round), shift);
    let round = blend(round, lost, shift);
    let exp = _mm256_add_epi64(ebig, _mm256_and_si256(shift, splat(1)));

    let lsb = bit_mask!(sum_lo, 0);
    let round_up = _mm256_and_si256(
        _mm256_and_si256(round, _mm256_or_si256(sticky, lsb)),
        splat(1),
    );
    let sum_lo2 = _mm256_add_epi64(sum_lo, round_up);
    let carry2 = ugt(sum_lo, sum_lo2);
    let sum_hi2 = _mm256_add_epi64(sum_hi, _mm256_and_si256(carry2, splat(1)));

    let shift2 = bit_mask!(sum_hi2, 49);
    let final_lo = blend(
        sum_lo2,
        _mm256_or_si256(
            _mm256_srli_epi64(sum_lo2, 1),
            _mm256_slli_epi64(sum_hi2, 63),
        ),
        shift2,
    );
    let final_hi = blend(sum_hi2, _mm256_srli_epi64(sum_hi2, 1), shift2);
    let exp = _mm256_add_epi64(exp, _mm256_and_si256(shift2, splat(1)));

    let sign = _mm256_srli_epi64(hi_a, 63);
    let overflow = _mm256_cmpgt_epi64(exp, splat(0x7ffe));
    let packed_hi = _mm256_or_si256(
        _mm256_or_si256(_mm256_slli_epi64(sign, 63), _mm256_slli_epi64(exp, 48)),
        _mm256_and_si256(final_hi, splat(0x0000_ffff_ffff_ffff)),
    );
    let inf_hi = _mm256_or_si256(_mm256_slli_epi64(sign, 63), splat(0x7fff_0000_0000_0000));
    let out_hi = blend(packed_hi, inf_hi, overflow);
    let out_lo = blend(final_lo, _mm256_setzero_si256(), overflow);
    store4(out, out_lo, out_hi, streaming);
    debug_check(a, b, out, 4, negate_b);
}

#[target_feature(enable = "avx512f")]
#[allow(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::cognitive_complexity
)]
unsafe fn add8_avx512(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
    negate_b: bool,
) {
    let (lo_a, hi_a) = load8(a);
    let (lo_b, mut hi_b) = load8(b);
    if negate_b {
        hi_b = _mm512_xor_si512(hi_b, splat512(1u64 << 63));
    }
    let exp_a = _mm512_and_si512(_mm512_srli_epi64(hi_a, 48), splat512(0x7fff));
    let exp_b = _mm512_and_si512(_mm512_srli_epi64(hi_b, 48), splat512(0x7fff));
    let sig_hi_a = _mm512_or_si512(
        _mm512_and_si512(hi_a, splat512(0x0000_ffff_ffff_ffff)),
        splat512(1u64 << 48),
    );
    let sig_hi_b = _mm512_or_si512(
        _mm512_and_si512(hi_b, splat512(0x0000_ffff_ffff_ffff)),
        splat512(1u64 << 48),
    );
    let a_smaller = cmpgt512(exp_b, exp_a);
    let ebig = blend512(exp_a, exp_b, a_smaller);
    let sig_hi_big = blend512(sig_hi_a, sig_hi_b, a_smaller);
    let sig_lo_big = blend512(lo_a, lo_b, a_smaller);
    let sig_hi_small = blend512(sig_hi_b, sig_hi_a, a_smaller);
    let sig_lo_small = blend512(lo_b, lo_a, a_smaller);
    let diff = _mm512_sub_epi64(ebig, blend512(exp_b, exp_a, a_smaller));
    let (aligned_hi, aligned_lo, round, sticky) = srl512(sig_hi_small, sig_lo_small, diff);

    let sum_lo = _mm512_add_epi64(sig_lo_big, aligned_lo);
    let carry = ugt512(sig_lo_big, sum_lo);
    let sum_hi = _mm512_add_epi64(
        _mm512_add_epi64(sig_hi_big, aligned_hi),
        _mm512_and_si512(carry, splat512(1)),
    );
    let shift = bit_mask512!(sum_hi, 49);
    let shifted_lo = _mm512_or_si512(_mm512_srli_epi64(sum_lo, 1), _mm512_slli_epi64(sum_hi, 63));
    let shifted_hi = _mm512_srli_epi64(sum_hi, 1);
    let lost = bit_mask512!(sum_lo, 0);
    let sum_lo = blend512(sum_lo, shifted_lo, shift);
    let sum_hi = blend512(sum_hi, shifted_hi, shift);
    let sticky = blend512(sticky, _mm512_or_si512(sticky, round), shift);
    let round = blend512(round, lost, shift);
    let exp = _mm512_add_epi64(ebig, _mm512_and_si512(shift, splat512(1)));

    let lsb = bit_mask512!(sum_lo, 0);
    let round_up = _mm512_and_si512(
        _mm512_and_si512(round, _mm512_or_si512(sticky, lsb)),
        splat512(1),
    );
    let sum_lo2 = _mm512_add_epi64(sum_lo, round_up);
    let carry2 = ugt512(sum_lo, sum_lo2);
    let sum_hi2 = _mm512_add_epi64(sum_hi, _mm512_and_si512(carry2, splat512(1)));
    let shift2 = bit_mask512!(sum_hi2, 49);
    let final_lo = blend512(
        sum_lo2,
        _mm512_or_si512(
            _mm512_srli_epi64(sum_lo2, 1),
            _mm512_slli_epi64(sum_hi2, 63),
        ),
        shift2,
    );
    let final_hi = blend512(sum_hi2, _mm512_srli_epi64(sum_hi2, 1), shift2);
    let exp = _mm512_add_epi64(exp, _mm512_and_si512(shift2, splat512(1)));

    let sign = _mm512_srli_epi64(hi_a, 63);
    let overflow = cmpgt512(exp, splat512(0x7ffe));
    let packed_hi = _mm512_or_si512(
        _mm512_or_si512(_mm512_slli_epi64(sign, 63), _mm512_slli_epi64(exp, 48)),
        _mm512_and_si512(final_hi, splat512(0x0000_ffff_ffff_ffff)),
    );
    let inf_hi = _mm512_or_si512(_mm512_slli_epi64(sign, 63), splat512(0x7fff_0000_0000_0000));
    let out_hi = blend512(packed_hi, inf_hi, overflow);
    let out_lo = blend512(final_lo, _mm512_setzero_si512(), overflow);
    store8(out, out_lo, out_hi, streaming);
    debug_check(a, b, out, 8, negate_b);
}

#[target_feature(enable = "avx2")]
#[allow(clippy::similar_names)]
unsafe fn srl128(hi: __m256i, lo: __m256i, sh: __m256i) -> (__m256i, __m256i, __m256i, __m256i) {
    let zero = _mm256_setzero_si256();
    let one = splat(1);
    let sixty4 = splat(64);
    let is0 = _mm256_cmpeq_epi64(sh, zero);
    let ge64 = _mm256_cmpgt_epi64(sh, splat(63));
    let ge128 = _mm256_cmpgt_epi64(sh, splat(127));

    let new_lo_low = _mm256_or_si256(
        _mm256_srlv_epi64(lo, sh),
        _mm256_sllv_epi64(hi, _mm256_sub_epi64(sixty4, sh)),
    );
    let new_hi_low = _mm256_srlv_epi64(hi, sh);
    let shm1 = _mm256_sub_epi64(sh, one);
    let round_low = bit_from_count(lo, shm1);
    let mask_a = _mm256_sub_epi64(_mm256_sllv_epi64(one, shm1), one);
    let sticky_low = neq(_mm256_and_si256(lo, mask_a), zero);

    let sh2 = _mm256_sub_epi64(sh, sixty4);
    let new_lo_hi = _mm256_srlv_epi64(hi, sh2);
    let eq64 = _mm256_cmpeq_epi64(sh, sixty4);
    let bit63 = bit_mask!(lo, 63);
    let sh2m1 = _mm256_sub_epi64(sh2, one);
    let round_hi = blend(bit_from_count(hi, sh2m1), bit63, eq64);
    let low63 = _mm256_and_si256(lo, splat(0x7fff_ffff_ffff_ffff));
    let sticky64 = neq(low63, zero);
    let mask_b = _mm256_sub_epi64(_mm256_sllv_epi64(one, sh2m1), one);
    let sticky_gt = _mm256_or_si256(neq(_mm256_and_si256(hi, mask_b), zero), neq(lo, zero));
    let sticky_ge = blend(sticky_gt, sticky64, eq64);

    let mut new_lo = blend(new_lo_low, new_lo_hi, ge64);
    let mut new_hi = blend(new_hi_low, zero, ge64);
    let mut round = blend(round_low, round_hi, ge64);
    let mut sticky = blend(sticky_low, sticky_ge, ge64);
    new_lo = blend(new_lo, zero, ge128);
    new_hi = blend(new_hi, zero, ge128);
    round = blend(round, zero, ge128);
    sticky = blend(sticky, _mm256_or_si256(neq(lo, zero), neq(hi, zero)), ge128);
    round = blend(round, zero, is0);
    sticky = blend(sticky, zero, is0);
    (new_hi, new_lo, round, sticky)
}

#[target_feature(enable = "avx512f")]
#[allow(clippy::similar_names)]
unsafe fn srl512(hi: __m512i, lo: __m512i, sh: __m512i) -> (__m512i, __m512i, __m512i, __m512i) {
    let zero = _mm512_setzero_si512();
    let one = splat512(1);
    let sixty4 = splat512(64);
    let is0 = cmpeq512(sh, zero);
    let ge64 = cmpgt512(sh, splat512(63));
    let ge128 = cmpgt512(sh, splat512(127));

    let new_lo_low = _mm512_or_si512(
        _mm512_srlv_epi64(lo, sh),
        _mm512_sllv_epi64(hi, _mm512_sub_epi64(sixty4, sh)),
    );
    let new_hi_low = _mm512_srlv_epi64(hi, sh);
    let shm1 = _mm512_sub_epi64(sh, one);
    let round_low = bit_from_count512(lo, shm1);
    let mask_a = _mm512_sub_epi64(_mm512_sllv_epi64(one, shm1), one);
    let sticky_low = neq512(_mm512_and_si512(lo, mask_a), zero);

    let sh2 = _mm512_sub_epi64(sh, sixty4);
    let new_lo_hi = _mm512_srlv_epi64(hi, sh2);
    let eq64 = cmpeq512(sh, sixty4);
    let bit63 = bit_mask512!(lo, 63);
    let sh2m1 = _mm512_sub_epi64(sh2, one);
    let round_hi = blend512(bit_from_count512(hi, sh2m1), bit63, eq64);
    let low63 = _mm512_and_si512(lo, splat512(0x7fff_ffff_ffff_ffff));
    let sticky64 = neq512(low63, zero);
    let mask_b = _mm512_sub_epi64(_mm512_sllv_epi64(one, sh2m1), one);
    let sticky_gt = _mm512_or_si512(neq512(_mm512_and_si512(hi, mask_b), zero), neq512(lo, zero));
    let sticky_ge = blend512(sticky_gt, sticky64, eq64);

    let mut new_lo = blend512(new_lo_low, new_lo_hi, ge64);
    let mut new_hi = blend512(new_hi_low, zero, ge64);
    let mut round = blend512(round_low, round_hi, ge64);
    let mut sticky = blend512(sticky_low, sticky_ge, ge64);
    new_lo = blend512(new_lo, zero, ge128);
    new_hi = blend512(new_hi, zero, ge128);
    round = blend512(round, zero, ge128);
    sticky = blend512(
        sticky,
        _mm512_or_si512(neq512(lo, zero), neq512(hi, zero)),
        ge128,
    );
    round = blend512(round, zero, is0);
    sticky = blend512(sticky, zero, is0);
    (new_hi, new_lo, round, sticky)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bit_from_count(src: __m256i, sh: __m256i) -> __m256i {
    let bit = _mm256_and_si256(_mm256_srlv_epi64(src, sh), splat(1));
    _mm256_cmpgt_epi64(bit, _mm256_setzero_si256())
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn bit_from_count512(src: __m512i, sh: __m512i) -> __m512i {
    let bit = _mm512_and_si512(_mm512_srlv_epi64(src, sh), splat512(1));
    cmpgt512(bit, _mm512_setzero_si512())
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn blend(a: __m256i, b: __m256i, mask: __m256i) -> __m256i {
    _mm256_blendv_epi8(a, b, mask)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn blend512(a: __m512i, b: __m512i, mask: __m512i) -> __m512i {
    _mm512_or_si512(_mm512_and_si512(mask, b), _mm512_andnot_si512(mask, a))
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn cmpgt512(a: __m512i, b: __m512i) -> __m512i {
    mask512(_mm512_cmpgt_epi64_mask(a, b))
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn cmpeq512(a: __m512i, b: __m512i) -> __m512i {
    mask512(_mm512_cmpeq_epi64_mask(a, b))
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn neq512(a: __m512i, b: __m512i) -> __m512i {
    _mm512_xor_si512(cmpeq512(a, b), splat512(u64::MAX))
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn ugt512(a: __m512i, b: __m512i) -> __m512i {
    let sign = splat512(1u64 << 63);
    cmpgt512(_mm512_xor_si512(a, sign), _mm512_xor_si512(b, sign))
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn mask512(mask: __mmask8) -> __m512i {
    _mm512_maskz_mov_epi64(mask, splat512(u64::MAX))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn neq(a: __m256i, b: __m256i) -> __m256i {
    _mm256_xor_si256(_mm256_cmpeq_epi64(a, b), splat(u64::MAX))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ugt(a: __m256i, b: __m256i) -> __m256i {
    let sign = splat(1u64 << 63);
    _mm256_cmpgt_epi64(_mm256_xor_si256(a, sign), _mm256_xor_si256(b, sign))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn splat(x: u64) -> __m256i {
    _mm256_set1_epi64x(x as i64)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn splat512(x: u64) -> __m512i {
    _mm512_set1_epi64(x as i64)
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
    let lo = _mm512_permutex2var_epi64(m0, idx_lo, m1);
    let hi = _mm512_permutex2var_epi64(m0, idx_hi, m1);
    (lo, hi)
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
unsafe fn store128(p: *mut Binary128, v: __m128i, streaming: bool) {
    if streaming && (p as usize).is_multiple_of(16) {
        _mm_stream_si128(p.cast(), v);
    } else {
        _mm_storeu_si128(p.cast(), v);
    }
}

#[target_feature(enable = "avx2")]
#[allow(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::cognitive_complexity
)]
unsafe fn sub4_avx2(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
    negate_b: bool,
) {
    let (out_lo, out_hi) = sub4_parts(a, b, negate_b);
    store4(out, out_lo, out_hi, streaming);
    debug_check(a, b, out, 4, negate_b);
}

#[target_feature(enable = "avx512f")]
unsafe fn sub8_avx512(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
    negate_b: bool,
) {
    let (out_lo, out_hi) = sub8_parts(a, b, negate_b);
    store8(out, out_lo, out_hi, streaming);
    debug_check(a, b, out, 8, negate_b);
}

#[target_feature(enable = "avx2")]
#[allow(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::cognitive_complexity
)]
unsafe fn sub4_parts(
    a: *const Binary128,
    b: *const Binary128,
    negate_b: bool,
) -> (__m256i, __m256i) {
    let zero = _mm256_setzero_si256();
    let (lo_a, hi_a) = load4(a);
    let (lo_b, mut hi_b) = load4(b);
    if negate_b {
        hi_b = _mm256_xor_si256(hi_b, splat(1u64 << 63));
    }
    let exp_a = _mm256_and_si256(_mm256_srli_epi64(hi_a, 48), splat(0x7fff));
    let exp_b = _mm256_and_si256(_mm256_srli_epi64(hi_b, 48), splat(0x7fff));
    let sig_hi_a = _mm256_or_si256(
        _mm256_and_si256(hi_a, splat(0x0000_ffff_ffff_ffff)),
        splat(1u64 << 48),
    );
    let sig_hi_b = _mm256_or_si256(
        _mm256_and_si256(hi_b, splat(0x0000_ffff_ffff_ffff)),
        splat(1u64 << 48),
    );
    let sign_a = _mm256_srli_epi64(hi_a, 63);
    let sign_b = _mm256_srli_epi64(hi_b, 63);
    let exp_eq = _mm256_cmpeq_epi64(exp_a, exp_b);
    let a_exp_gt = _mm256_cmpgt_epi64(exp_a, exp_b);
    let sig_hi_eq = _mm256_cmpeq_epi64(sig_hi_a, sig_hi_b);
    let sig_lo_eq = _mm256_cmpeq_epi64(lo_a, lo_b);
    let sig_hi_gt = ugt(sig_hi_a, sig_hi_b);
    let sig_lo_ge = _mm256_xor_si256(ugt(lo_b, lo_a), splat(u64::MAX));
    let a_sig_ge = _mm256_or_si256(sig_hi_gt, _mm256_and_si256(sig_hi_eq, sig_lo_ge));
    let a_bigger = _mm256_or_si256(a_exp_gt, _mm256_and_si256(exp_eq, a_sig_ge));
    let equal = _mm256_and_si256(exp_eq, _mm256_and_si256(sig_hi_eq, sig_lo_eq));

    let ebig = blend(exp_b, exp_a, a_bigger);
    let esmall = blend(exp_a, exp_b, a_bigger);
    let sig_hi_big = blend(sig_hi_b, sig_hi_a, a_bigger);
    let sig_lo_big = blend(lo_b, lo_a, a_bigger);
    let sig_hi_small = blend(sig_hi_a, sig_hi_b, a_bigger);
    let sig_lo_small = blend(lo_a, lo_b, a_bigger);
    let sign = blend(sign_b, sign_a, a_bigger);
    let diff = _mm256_sub_epi64(ebig, esmall);

    let big_lo = _mm256_slli_epi64(sig_lo_big, 3);
    let big_hi = _mm256_or_si256(
        _mm256_slli_epi64(sig_hi_big, 3),
        _mm256_srli_epi64(sig_lo_big, 61),
    );
    let small_lo0 = _mm256_slli_epi64(sig_lo_small, 3);
    let small_hi0 = _mm256_or_si256(
        _mm256_slli_epi64(sig_hi_small, 3),
        _mm256_srli_epi64(sig_lo_small, 61),
    );
    let (small_hi, small_lo, lost_round, lost_tail) = srl128(small_hi0, small_lo0, diff);
    let sticky = _mm256_or_si256(lost_round, lost_tail);

    let mut z_lo = _mm256_sub_epi64(big_lo, small_lo);
    let borrow = ugt(small_lo, big_lo);
    let mut z_hi = _mm256_sub_epi64(
        _mm256_sub_epi64(big_hi, small_hi),
        _mm256_and_si256(borrow, splat(1)),
    );
    let z_lo_m = _mm256_sub_epi64(z_lo, splat(1));
    let borrow2 = _mm256_cmpeq_epi64(z_lo, zero);
    let z_hi_m = _mm256_sub_epi64(z_hi, _mm256_and_si256(borrow2, splat(1)));
    z_lo = blend(z_lo, z_lo_m, sticky);
    z_hi = blend(z_hi, z_hi_m, sticky);

    let clz_hi = lzcnt64(z_hi);
    let clz_lo = lzcnt64(z_lo);
    let hi_zero = _mm256_cmpeq_epi64(z_hi, zero);
    let clz = blend(clz_hi, _mm256_add_epi64(clz_lo, splat(64)), hi_zero);
    let sh = _mm256_sub_epi64(clz, splat(12));
    let (z_hi, z_lo) = shl128(z_hi, z_lo, sh);
    let exp_aligned = _mm256_sub_epi64(ebig, sh);
    let is_normal = _mm256_cmpgt_epi64(exp_aligned, zero);

    let mut sig_lo = _mm256_or_si256(_mm256_srli_epi64(z_lo, 3), _mm256_slli_epi64(z_hi, 61));
    let mut sig_hi = _mm256_srli_epi64(z_hi, 3);
    let round = bit_mask!(z_lo, 2);
    let low_sticky = neq(_mm256_and_si256(z_lo, splat(3)), zero);
    let sticky = _mm256_or_si256(sticky, low_sticky);
    let lsb = bit_mask!(sig_lo, 0);
    let round_up = _mm256_and_si256(round, _mm256_or_si256(sticky, lsb));
    let sig_lo2 = _mm256_add_epi64(sig_lo, _mm256_and_si256(round_up, splat(1)));
    let carry = _mm256_and_si256(ugt(sig_lo, sig_lo2), splat(1));
    let sig_hi2 = _mm256_add_epi64(sig_hi, carry);
    let widen = _mm256_and_si256(bit_mask!(sig_hi2, 49), is_normal);
    sig_lo = blend(
        sig_lo2,
        _mm256_or_si256(
            _mm256_srli_epi64(sig_lo2, 1),
            _mm256_slli_epi64(sig_hi2, 63),
        ),
        widen,
    );
    sig_hi = blend(sig_hi2, _mm256_srli_epi64(sig_hi2, 1), widen);
    let exp = _mm256_add_epi64(exp_aligned, _mm256_and_si256(widen, splat(1)));
    let packed_hi = _mm256_or_si256(
        _mm256_or_si256(_mm256_slli_epi64(sign, 63), _mm256_slli_epi64(exp, 48)),
        _mm256_and_si256(sig_hi, splat(0x0000_ffff_ffff_ffff)),
    );
    let overflow = _mm256_and_si256(_mm256_cmpgt_epi64(exp, splat(0x7ffe)), is_normal);

    let k = blend(_mm256_sub_epi64(splat(4), exp_aligned), zero, is_normal);
    let (f_hi, f_lo, f_round, f_tail) = srl128(z_hi, z_lo, k);
    let f_sticky = _mm256_or_si256(f_tail, sticky);
    let f_lsb = bit_mask!(f_lo, 0);
    let f_up = _mm256_and_si256(f_round, _mm256_or_si256(f_sticky, f_lsb));
    let f_lo2 = _mm256_add_epi64(f_lo, _mm256_and_si256(f_up, splat(1)));
    let f_carry = _mm256_and_si256(ugt(f_lo, f_lo2), splat(1));
    let f_hi2 = _mm256_add_epi64(f_hi, f_carry);
    let to_normal = bit_mask!(f_hi2, 48);
    let sub_lo = blend(f_lo2, zero, to_normal);
    let sub_hi = blend(
        _mm256_or_si256(
            _mm256_slli_epi64(sign, 63),
            _mm256_and_si256(f_hi2, splat(0x0000_ffff_ffff_ffff)),
        ),
        _mm256_or_si256(_mm256_slli_epi64(sign, 63), splat(1u64 << 48)),
        to_normal,
    );

    let mut out_lo = blend(sub_lo, sig_lo, is_normal);
    let mut out_hi = blend(sub_hi, packed_hi, is_normal);
    out_lo = blend(out_lo, zero, equal);
    out_hi = blend(out_hi, zero, equal);
    let inf_hi = _mm256_or_si256(_mm256_slli_epi64(sign, 63), splat(0x7fff_0000_0000_0000));
    out_lo = blend(out_lo, zero, overflow);
    out_hi = blend(out_hi, inf_hi, overflow);
    (out_lo, out_hi)
}

#[target_feature(enable = "avx512f")]
#[allow(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::cognitive_complexity
)]
unsafe fn sub8_parts(
    a: *const Binary128,
    b: *const Binary128,
    negate_b: bool,
) -> (__m512i, __m512i) {
    let zero = _mm512_setzero_si512();
    let (lo_a, hi_a) = load8(a);
    let (lo_b, mut hi_b) = load8(b);
    if negate_b {
        hi_b = _mm512_xor_si512(hi_b, splat512(1u64 << 63));
    }
    let exp_a = _mm512_and_si512(_mm512_srli_epi64(hi_a, 48), splat512(0x7fff));
    let exp_b = _mm512_and_si512(_mm512_srli_epi64(hi_b, 48), splat512(0x7fff));
    let sig_hi_a = _mm512_or_si512(
        _mm512_and_si512(hi_a, splat512(0x0000_ffff_ffff_ffff)),
        splat512(1u64 << 48),
    );
    let sig_hi_b = _mm512_or_si512(
        _mm512_and_si512(hi_b, splat512(0x0000_ffff_ffff_ffff)),
        splat512(1u64 << 48),
    );
    let sign_a = _mm512_srli_epi64(hi_a, 63);
    let sign_b = _mm512_srli_epi64(hi_b, 63);
    let exp_eq = cmpeq512(exp_a, exp_b);
    let a_exp_gt = cmpgt512(exp_a, exp_b);
    let sig_hi_eq = cmpeq512(sig_hi_a, sig_hi_b);
    let sig_lo_eq = cmpeq512(lo_a, lo_b);
    let sig_hi_gt = ugt512(sig_hi_a, sig_hi_b);
    let sig_lo_ge = _mm512_xor_si512(ugt512(lo_b, lo_a), splat512(u64::MAX));
    let a_sig_ge = _mm512_or_si512(sig_hi_gt, _mm512_and_si512(sig_hi_eq, sig_lo_ge));
    let a_bigger = _mm512_or_si512(a_exp_gt, _mm512_and_si512(exp_eq, a_sig_ge));
    let equal = _mm512_and_si512(exp_eq, _mm512_and_si512(sig_hi_eq, sig_lo_eq));

    let ebig = blend512(exp_b, exp_a, a_bigger);
    let esmall = blend512(exp_a, exp_b, a_bigger);
    let sig_hi_big = blend512(sig_hi_b, sig_hi_a, a_bigger);
    let sig_lo_big = blend512(lo_b, lo_a, a_bigger);
    let sig_hi_small = blend512(sig_hi_a, sig_hi_b, a_bigger);
    let sig_lo_small = blend512(lo_a, lo_b, a_bigger);
    let sign = blend512(sign_b, sign_a, a_bigger);
    let diff = _mm512_sub_epi64(ebig, esmall);

    let big_lo = _mm512_slli_epi64(sig_lo_big, 3);
    let big_hi = _mm512_or_si512(
        _mm512_slli_epi64(sig_hi_big, 3),
        _mm512_srli_epi64(sig_lo_big, 61),
    );
    let small_lo0 = _mm512_slli_epi64(sig_lo_small, 3);
    let small_hi0 = _mm512_or_si512(
        _mm512_slli_epi64(sig_hi_small, 3),
        _mm512_srli_epi64(sig_lo_small, 61),
    );
    let (small_hi, small_lo, lost_round, lost_tail) = srl512(small_hi0, small_lo0, diff);
    let sticky = _mm512_or_si512(lost_round, lost_tail);

    let mut z_lo = _mm512_sub_epi64(big_lo, small_lo);
    let borrow = ugt512(small_lo, big_lo);
    let mut z_hi = _mm512_sub_epi64(
        _mm512_sub_epi64(big_hi, small_hi),
        _mm512_and_si512(borrow, splat512(1)),
    );
    let z_lo_m = _mm512_sub_epi64(z_lo, splat512(1));
    let borrow2 = cmpeq512(z_lo, zero);
    let z_hi_m = _mm512_sub_epi64(z_hi, _mm512_and_si512(borrow2, splat512(1)));
    z_lo = blend512(z_lo, z_lo_m, sticky);
    z_hi = blend512(z_hi, z_hi_m, sticky);

    let clz_hi = lzcnt64_512(z_hi);
    let clz_lo = lzcnt64_512(z_lo);
    let hi_zero = cmpeq512(z_hi, zero);
    let clz = blend512(clz_hi, _mm512_add_epi64(clz_lo, splat512(64)), hi_zero);
    let sh = _mm512_sub_epi64(clz, splat512(12));
    let (z_hi, z_lo) = shl512(z_hi, z_lo, sh);
    let exp_aligned = _mm512_sub_epi64(ebig, sh);
    let is_normal = cmpgt512(exp_aligned, zero);

    let mut sig_lo = _mm512_or_si512(_mm512_srli_epi64(z_lo, 3), _mm512_slli_epi64(z_hi, 61));
    let mut sig_hi = _mm512_srli_epi64(z_hi, 3);
    let round = bit_mask512!(z_lo, 2);
    let low_sticky = neq512(_mm512_and_si512(z_lo, splat512(3)), zero);
    let sticky = _mm512_or_si512(sticky, low_sticky);
    let lsb = bit_mask512!(sig_lo, 0);
    let round_up = _mm512_and_si512(round, _mm512_or_si512(sticky, lsb));
    let sig_lo2 = _mm512_add_epi64(sig_lo, _mm512_and_si512(round_up, splat512(1)));
    let carry = _mm512_and_si512(ugt512(sig_lo, sig_lo2), splat512(1));
    let sig_hi2 = _mm512_add_epi64(sig_hi, carry);
    let widen = _mm512_and_si512(bit_mask512!(sig_hi2, 49), is_normal);
    sig_lo = blend512(
        sig_lo2,
        _mm512_or_si512(
            _mm512_srli_epi64(sig_lo2, 1),
            _mm512_slli_epi64(sig_hi2, 63),
        ),
        widen,
    );
    sig_hi = blend512(sig_hi2, _mm512_srli_epi64(sig_hi2, 1), widen);
    let exp = _mm512_add_epi64(exp_aligned, _mm512_and_si512(widen, splat512(1)));
    let packed_hi = _mm512_or_si512(
        _mm512_or_si512(_mm512_slli_epi64(sign, 63), _mm512_slli_epi64(exp, 48)),
        _mm512_and_si512(sig_hi, splat512(0x0000_ffff_ffff_ffff)),
    );
    let overflow = _mm512_and_si512(cmpgt512(exp, splat512(0x7ffe)), is_normal);

    let k = blend512(_mm512_sub_epi64(splat512(4), exp_aligned), zero, is_normal);
    let (f_hi, f_lo, f_round, f_tail) = srl512(z_hi, z_lo, k);
    let f_sticky = _mm512_or_si512(f_tail, sticky);
    let f_lsb = bit_mask512!(f_lo, 0);
    let f_up = _mm512_and_si512(f_round, _mm512_or_si512(f_sticky, f_lsb));
    let f_lo2 = _mm512_add_epi64(f_lo, _mm512_and_si512(f_up, splat512(1)));
    let f_carry = _mm512_and_si512(ugt512(f_lo, f_lo2), splat512(1));
    let f_hi2 = _mm512_add_epi64(f_hi, f_carry);
    let to_normal = bit_mask512!(f_hi2, 48);
    let sub_lo = blend512(f_lo2, zero, to_normal);
    let sub_hi = blend512(
        _mm512_or_si512(
            _mm512_slli_epi64(sign, 63),
            _mm512_and_si512(f_hi2, splat512(0x0000_ffff_ffff_ffff)),
        ),
        _mm512_or_si512(_mm512_slli_epi64(sign, 63), splat512(1u64 << 48)),
        to_normal,
    );

    let mut out_lo = blend512(sub_lo, sig_lo, is_normal);
    let mut out_hi = blend512(sub_hi, packed_hi, is_normal);
    out_lo = blend512(out_lo, zero, equal);
    out_hi = blend512(out_hi, zero, equal);
    let inf_hi = _mm512_or_si512(_mm512_slli_epi64(sign, 63), splat512(0x7fff_0000_0000_0000));
    out_lo = blend512(out_lo, zero, overflow);
    out_hi = blend512(out_hi, inf_hi, overflow);
    (out_lo, out_hi)
}

#[target_feature(enable = "avx2")]
unsafe fn lzcnt64(mut y: __m256i) -> __m256i {
    let zero = _mm256_setzero_si256();
    let mut n = zero;
    macro_rules! step {
        ($k:literal) => {{
            let shifted = _mm256_srli_epi64(y, $k);
            let high_zero = _mm256_cmpeq_epi64(shifted, zero);
            n = _mm256_add_epi64(n, _mm256_and_si256(high_zero, splat($k)));
            y = blend(shifted, y, high_zero);
        }};
    }
    step!(32);
    step!(16);
    step!(8);
    step!(4);
    step!(2);
    step!(1);
    let rest = _mm256_cmpeq_epi64(y, zero);
    _mm256_add_epi64(n, _mm256_and_si256(rest, splat(1)))
}

#[target_feature(enable = "avx512f")]
unsafe fn lzcnt64_512(mut y: __m512i) -> __m512i {
    let zero = _mm512_setzero_si512();
    let mut n = zero;
    macro_rules! step {
        ($k:literal) => {{
            let shifted = _mm512_srli_epi64(y, $k);
            let high_zero = cmpeq512(shifted, zero);
            n = _mm512_add_epi64(n, _mm512_and_si512(high_zero, splat512($k)));
            y = blend512(shifted, y, high_zero);
        }};
    }
    step!(32);
    step!(16);
    step!(8);
    step!(4);
    step!(2);
    step!(1);
    let rest = cmpeq512(y, zero);
    _mm512_add_epi64(n, _mm512_and_si512(rest, splat512(1)))
}

#[target_feature(enable = "avx2")]
unsafe fn shl128(hi: __m256i, lo: __m256i, sh: __m256i) -> (__m256i, __m256i) {
    let zero = _mm256_setzero_si256();
    let is0 = _mm256_cmpeq_epi64(sh, zero);
    let ge64 = _mm256_cmpgt_epi64(sh, splat(63));
    let ge128 = _mm256_cmpgt_epi64(sh, splat(127));
    let sh2 = _mm256_sub_epi64(sh, splat(64));
    let mut new_lo = _mm256_sllv_epi64(lo, sh);
    let mut new_hi = _mm256_or_si256(
        _mm256_sllv_epi64(hi, sh),
        _mm256_srlv_epi64(lo, _mm256_sub_epi64(splat(64), sh)),
    );
    new_lo = blend(new_lo, lo, is0);
    new_hi = blend(new_hi, hi, is0);
    new_lo = blend(new_lo, zero, ge64);
    new_hi = blend(new_hi, _mm256_sllv_epi64(lo, sh2), ge64);
    new_lo = blend(new_lo, zero, ge128);
    new_hi = blend(new_hi, zero, ge128);
    (new_hi, new_lo)
}

#[target_feature(enable = "avx512f")]
unsafe fn shl512(hi: __m512i, lo: __m512i, sh: __m512i) -> (__m512i, __m512i) {
    let zero = _mm512_setzero_si512();
    let is0 = cmpeq512(sh, zero);
    let ge64 = cmpgt512(sh, splat512(63));
    let ge128 = cmpgt512(sh, splat512(127));
    let sh2 = _mm512_sub_epi64(sh, splat512(64));
    let mut new_lo = _mm512_sllv_epi64(lo, sh);
    let mut new_hi = _mm512_or_si512(
        _mm512_sllv_epi64(hi, sh),
        _mm512_srlv_epi64(lo, _mm512_sub_epi64(splat512(64), sh)),
    );
    new_lo = blend512(new_lo, lo, is0);
    new_hi = blend512(new_hi, hi, is0);
    new_lo = blend512(new_lo, zero, ge64);
    new_hi = blend512(new_hi, _mm512_sllv_epi64(lo, sh2), ge64);
    new_lo = blend512(new_lo, zero, ge128);
    new_hi = blend512(new_hi, zero, ge128);
    (new_hi, new_lo)
}

fn debug_check(
    a: *const Binary128,
    b: *const Binary128,
    out: *const Binary128,
    n: usize,
    negate_b: bool,
) {
    #[cfg(debug_assertions)]
    unsafe {
        for i in 0..n {
            let x = *a.add(i);
            let y = *b.add(i);
            let got = *out.add(i);
            let expect = if negate_b { x - y } else { x + y };
            if got != expect {
                panic!("lane {i} negate={negate_b}: {x:?} op {y:?} -> {got:?} expected {expect:?}");
            }
        }
    }
    #[cfg(not(debug_assertions))]
    {
        let _ = (a, b, out, n, negate_b);
    }
}

struct Wide {
    width: usize,
    ahead: usize,
    prefetch: bool,
    streaming: bool,
}

fn pack_m128(value: Binary128) -> __m128i {
    unsafe { _mm_set_epi64x(value.hi as i64, value.lo as i64) }
}

#[target_feature(enable = "sse2")]
pub(super) unsafe fn sqrt_sse2(
    a: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
) {
    map1_sse(a, out, prefetch, streaming, arith::sqrt);
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn sqrt_avx2(
    a: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
) {
    map1_wide(
        a,
        out,
        Wide {
            width: 4,
            ahead: 32,
            prefetch,
            streaming,
        },
        arith::sqrt,
        sqrt_sse2,
    );
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn sqrt_avx512(
    a: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
) {
    #[cfg(feature = "std")]
    if std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("avx512dq") {
        let cd = std::is_x86_feature_detected!("avx512cd");
        sqrt_avx::sqrt_slice(a, out, prefetch, streaming, cd);
        return;
    }
    map1_wide(
        a,
        out,
        Wide {
            width: 8,
            ahead: 64,
            prefetch,
            streaming,
        },
        arith::sqrt,
        sqrt_avx2,
    );
}

#[target_feature(enable = "sse2")]
pub(super) unsafe fn div_sse2(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
) {
    map2_sse(a, b, out, prefetch, streaming, arith::div);
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn div_avx2(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
) {
    map2_wide(
        a,
        b,
        out,
        Wide {
            width: 4,
            ahead: 32,
            prefetch,
            streaming,
        },
        arith::div,
        div_sse2,
    );
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn div_avx512(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
) {
    map2_wide(
        a,
        b,
        out,
        Wide {
            width: 8,
            ahead: 64,
            prefetch,
            streaming,
        },
        arith::div,
        div_avx2,
    );
}

#[target_feature(enable = "sse2")]
unsafe fn map1_sse(
    a: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
    op: fn(Binary128) -> Binary128,
) {
    let n = a.len();
    let mut i = 0;
    while i + 2 <= n {
        if prefetch && i + 16 < n {
            _mm_prefetch(a.as_ptr().add(i + 16).cast::<i8>(), _MM_HINT_T0);
        }
        for lane in 0..2 {
            let value = op(from128(_mm_loadu_si128(a.as_ptr().add(i + lane).cast())));
            store128(out.as_mut_ptr().add(i + lane), pack_m128(value), streaming);
        }
        i += 2;
    }
    if i < n {
        out[i] = op(a[i]);
    }
    if streaming {
        _mm_sfence();
    }
}

#[target_feature(enable = "avx2")]
unsafe fn map1_wide(
    a: &[Binary128],
    out: &mut [Binary128],
    wide: Wide,
    op: fn(Binary128) -> Binary128,
    tail: unsafe fn(&[Binary128], &mut [Binary128], bool, bool),
) {
    let n = a.len();
    let mut i = 0;
    while i + wide.width <= n {
        if wide.prefetch && i + wide.ahead < n {
            _mm_prefetch(a.as_ptr().add(i + wide.ahead).cast::<i8>(), _MM_HINT_T0);
        }
        for lane in 0..wide.width {
            let value = op(a[i + lane]);
            store128(
                out.as_mut_ptr().add(i + lane),
                pack_m128(value),
                wide.streaming,
            );
        }
        i += wide.width;
    }
    if i < n {
        tail(&a[i..], &mut out[i..], false, wide.streaming);
    } else if wide.streaming {
        _mm_sfence();
    }
}

#[target_feature(enable = "sse2")]
unsafe fn map2_sse(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
    op: fn(Binary128, Binary128) -> Binary128,
) {
    let n = a.len();
    let mut i = 0;
    while i + 2 <= n {
        if prefetch && i + 16 < n {
            _mm_prefetch(a.as_ptr().add(i + 16).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(b.as_ptr().add(i + 16).cast::<i8>(), _MM_HINT_T0);
        }
        for lane in 0..2 {
            let left = from128(_mm_loadu_si128(a.as_ptr().add(i + lane).cast()));
            let right = from128(_mm_loadu_si128(b.as_ptr().add(i + lane).cast()));
            store128(
                out.as_mut_ptr().add(i + lane),
                pack_m128(op(left, right)),
                streaming,
            );
        }
        i += 2;
    }
    if i < n {
        out[i] = op(a[i], b[i]);
    }
    if streaming {
        _mm_sfence();
    }
}

#[target_feature(enable = "avx2")]
unsafe fn map2_wide(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    wide: Wide,
    op: fn(Binary128, Binary128) -> Binary128,
    tail: unsafe fn(&[Binary128], &[Binary128], &mut [Binary128], bool, bool),
) {
    let n = a.len();
    let mut i = 0;
    while i + wide.width <= n {
        if wide.prefetch && i + wide.ahead < n {
            _mm_prefetch(a.as_ptr().add(i + wide.ahead).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(b.as_ptr().add(i + wide.ahead).cast::<i8>(), _MM_HINT_T0);
        }
        for lane in 0..wide.width {
            let value = op(a[i + lane], b[i + lane]);
            store128(
                out.as_mut_ptr().add(i + lane),
                pack_m128(value),
                wide.streaming,
            );
        }
        i += wide.width;
    }
    if i < n {
        tail(&a[i..], &b[i..], &mut out[i..], false, wide.streaming);
    } else if wide.streaming {
        _mm_sfence();
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::super::{Binary128, Binary128Opts, Tier, add_slice, sqrt_slice, sub_slice};

    #[test]
    fn lanes_match_scalar_add() {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            state
        };
        let mut a = Vec::new();
        let mut b = Vec::new();
        for i in 0..32 {
            let mut x = normal(next(), next());
            let mut y = normal(next(), next());
            if i % 3 == 0 {
                x = -x;
                y = -y;
            }
            a.push(x);
            b.push(y);
        }
        for i in 0..64 {
            let mut x = normal(next(), next());
            let mut y = -normal(next(), next());
            if i % 4 == 0 {
                y = with_exp(exp_of(x), y.lo, y.hi);
            }
            if i % 9 == 0 {
                x = with_exp(1 + (i as u32 % 3), x.lo, x.hi);
                y = with_exp(1, y.lo, y.hi);
            }
            if i % 2 == 0 {
                x = -x;
                y = -y;
            }
            a.push(x);
            b.push(y);
        }
        let crafted = [
            (Binary128::ONE, -Binary128::ONE),
            (Binary128::TWO, -Binary128::ONE),
            (
                with_exp(0x7ffe, u64::MAX, 0x0000_ffff_ffff_ffff | (1u64 << 63)),
                -with_exp(0x7ffe, 1, 0),
            ),
            (with_exp(0x3fff, 0, 0), -with_exp(0x3f8e, 0, 0)),
            (with_exp(0x3fff, 0, 0), -with_exp(0x3f8d, 0, 0)),
            (with_exp(1, 0, 0), -with_exp(1, 1, 0)),
            (with_exp(1, 0, 0), -with_exp(2, 0, 0)),
            (
                with_exp(2, 1, 0),
                -with_exp(1, u64::MAX, 0x0000_ffff_ffff_ffff),
            ),
        ];
        for _ in 0..2 {
            for (x, y) in crafted {
                a.push(x);
                b.push(y);
            }
        }
        a.push(Binary128::ONE);
        b.push(Binary128::NAN);
        a.push(Binary128::from_bits(1, 0));
        b.push(Binary128::ONE);
        a.push(Binary128::ONE);
        b.push(-Binary128::ONE);
        let mut scalar = vec![Binary128::ZERO; a.len()];
        let mut opts = Binary128Opts::correct();
        opts.tier = Tier::Scalar as u32;
        add_slice(&a, &b, &mut scalar, opts).unwrap();
        for tier in [Tier::Sse2, Tier::Avx2, Tier::Avx512] {
            if !tier_ok(tier) {
                continue;
            }
            for streaming in [0u32, 1] {
                for prefetch in [0u32, 1] {
                    let mut got = vec![Binary128::ZERO; a.len()];
                    opts.tier = tier as u32;
                    opts.streaming = streaming;
                    opts.prefetch = prefetch;
                    add_slice(&a, &b, &mut got, opts).unwrap();
                    assert_eq!(
                        got, scalar,
                        "{tier:?} stream {streaming} prefetch {prefetch}"
                    );
                    let mut sub = vec![Binary128::ZERO; a.len()];
                    sub_slice(&a, &b, &mut sub, opts).unwrap();
                    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                        assert_eq!(sub[i], *x - *y, "{tier:?} sub {i}");
                    }
                }
            }
        }
    }

    fn with_exp(exp: u32, lo: u64, hi: u64) -> Binary128 {
        let sign = hi & 0x8000_0000_0000_0000;
        let frac = hi & 0x0000_ffff_ffff_ffff;
        Binary128::from_bits(lo, sign | (u64::from(exp) << 48) | frac)
    }

    fn exp_of(x: Binary128) -> u32 {
        ((x.hi >> 48) & 0x7fff) as u32
    }

    fn tier_ok(tier: Tier) -> bool {
        match tier {
            Tier::Sse2 => true,
            Tier::Avx2 => std::is_x86_feature_detected!("avx2"),
            Tier::Avx512 => std::is_x86_feature_detected!("avx512f"),
            _ => false,
        }
    }

    #[test]
    fn avx512_sqrt_matches_scalar_on_wide_samples() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }
        let mut state = 0x0f1e_2d3c_4b5a_6978u64;
        let mut next = || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            state
        };
        let mut values = Vec::new();
        for i in 0..4096 {
            let exp = (next() % 0x7ffe) + 1;
            let hi = (exp << 48) | (next() & 0x0000_ffff_ffff_ffff);
            values.push(Binary128::from_bits(next(), hi));
            if i % 16 == 0 {
                values.push(Binary128::from_bits(
                    next() | 1,
                    next() & 0x0000_ffff_ffff_ffff,
                ));
            }
            if i % 64 == 0 {
                values.push(Binary128::from_bits(0, exp << 48));
            }
        }
        values.push(Binary128::from_bits(3, 0));
        values.push(Binary128::from_bits(1, 1 << 16));
        values.push(Binary128::from_bits(1, 0));
        values.push(Binary128::from_bits(0, 0x3fff_0000_0000_0000));
        values.push(Binary128::from_bits(0, 0x4000_0000_0000_0000));
        values.push(Binary128::from_bits(0, 0x4001_0000_0000_0000));
        values.push(Binary128::from_bits(u64::MAX, 0x0000_ffff_ffff_ffff));
        values.push(Binary128::from_bits(0, 0x7ffe_ffff_ffff_ffff));
        values.push(Binary128::INFINITY);
        values.push(Binary128::NAN);
        values.push(-Binary128::ONE);
        values.push(Binary128::ZERO);
        let mut opts = Binary128Opts::correct();
        opts.tier = Tier::Scalar as u32;
        let mut expect = vec![Binary128::ZERO; values.len()];
        sqrt_slice(&values, &mut expect, opts).unwrap();
        opts.tier = Tier::Avx512 as u32;
        for streaming in [0u32, 1] {
            opts.streaming = streaming;
            let mut got = vec![Binary128::NAN; values.len()];
            sqrt_slice(&values, &mut got, opts).unwrap();
            for (i, (got, expect)) in got.iter().zip(&expect).enumerate() {
                assert_eq!(
                    got, expect,
                    "lane {i} streaming {streaming} in {:?}",
                    values[i]
                );
            }
        }
    }

    #[test]
    fn avx512_sqrt_matches_scalar_on_subnormals() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }
        let mut values = Vec::new();
        for i in 0..4096u64 {
            let lo = i.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(3);
            values.push(Binary128::from_bits(lo | 1, (i & 0xff) << 16));
        }
        values.push(Binary128::from_bits(3, 0));
        values.push(Binary128::from_bits(1, 0));
        values.push(Binary128::from_bits(1, 1 << 16));
        values.push(Binary128::from_bits(u64::MAX, 0x0000_ffff_ffff_ffff));
        values.push(Binary128::ZERO);
        let mut opts = Binary128Opts::correct();
        opts.tier = Tier::Scalar as u32;
        let mut expect = vec![Binary128::ZERO; values.len()];
        sqrt_slice(&values, &mut expect, opts).unwrap();
        opts.tier = Tier::Avx512 as u32;
        opts.threads = 4;
        let mut got = vec![Binary128::NAN; values.len()];
        sqrt_slice(&values, &mut got, opts).unwrap();
        for (i, (got, expect)) in got.iter().zip(&expect).enumerate() {
            assert_eq!(got, expect, "subnormal lane {i} in {:?}", values[i]);
        }
    }

    fn normal(lo: u64, hi_src: u64) -> Binary128 {
        let exp = 1 + (hi_src % 0x7ffd);
        let hi = (exp << 48) | (hi_src & 0x0000_ffff_ffff_ffff);
        Binary128::from_bits(lo, hi)
    }
}

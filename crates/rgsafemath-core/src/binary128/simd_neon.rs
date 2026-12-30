// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! ARM64 binary128 lanes. Two finite normals move together in NEON registers.
//! Same-sign and opposite-sign addition both round there.
//! Subnormals and specials take the scalar add for that pair.
//! Multiplication, division, square root, and fma call the scalar kernel.
//! Every tier returns the scalar bits.

#![allow(unsafe_op_in_unsafe_fn)]

use core::arch::aarch64::*;

use super::Binary128;
use super::arith;
use super::fast::add_finite_normals;

type V = uint64x2_t;

const EASY_EXP_MAX: u64 = 0x7ffe;

#[target_feature(enable = "neon")]
pub(super) unsafe fn add_neon(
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
            let p = a.as_ptr().add(i + 16);
            core::arch::asm!(
                "prfm pldl1keep, [{ptr}]",
                ptr = in(reg) p,
                options(readonly, nostack)
            );
        }
        let pair = &a[i..i + 2];
        let rhs = &b[i..i + 2];
        if chunk_same(pair, rhs, negate_b) {
            add2_same(
                a.as_ptr().add(i),
                b.as_ptr().add(i),
                out.as_mut_ptr().add(i),
                streaming,
                negate_b,
            );
        } else if chunk_opposite(pair, rhs, negate_b) {
            sub2(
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
    if i < n {
        scalar_pair(a, b, out, i, 1, negate_b);
    }
}

fn chunk_same(a: &[Binary128], b: &[Binary128], negate_b: bool) -> bool {
    a.iter().zip(b).all(|(&x, &y)| {
        let (ea, eb, same) = exponents(x, y, negate_b);
        ea != 0 && eb != 0 && ea <= EASY_EXP_MAX && eb <= EASY_EXP_MAX && same
    })
}

fn chunk_opposite(a: &[Binary128], b: &[Binary128], negate_b: bool) -> bool {
    a.iter().zip(b).all(|(&x, &y)| {
        let (ea, eb, same) = exponents(x, y, negate_b);
        ea != 0 && eb != 0 && ea <= EASY_EXP_MAX && eb <= EASY_EXP_MAX && !same
    })
}

fn exponents(a: Binary128, b: Binary128, negate_b: bool) -> (u64, u64, bool) {
    let bh = if negate_b { b.hi ^ (1u64 << 63) } else { b.hi };
    let ea = (a.hi >> 48) & 0x7fff;
    let eb = (bh >> 48) & 0x7fff;
    (ea, eb, (a.hi >> 63) == (bh >> 63))
}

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

#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::cognitive_complexity
)]
unsafe fn add2_same(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
    negate_b: bool,
) {
    let (lo_a, hi_a) = load2(a);
    let (lo_b, mut hi_b) = load2(b);
    if negate_b {
        hi_b = veor(hi_b, splat(1u64 << 63));
    }
    let exp_a = vand(shr_n::<48>(hi_a), splat(0x7fff));
    let exp_b = vand(shr_n::<48>(hi_b), splat(0x7fff));
    let sig_hi_a = vorr(vand(hi_a, splat(0x0000_ffff_ffff_ffff)), splat(1u64 << 48));
    let sig_hi_b = vorr(vand(hi_b, splat(0x0000_ffff_ffff_ffff)), splat(1u64 << 48));
    let a_smaller = cmpgt_u(exp_b, exp_a);
    let ebig = blend(exp_a, exp_b, a_smaller);
    let esmall = blend(exp_b, exp_a, a_smaller);
    let sig_hi_big = blend(sig_hi_a, sig_hi_b, a_smaller);
    let sig_lo_big = blend(lo_a, lo_b, a_smaller);
    let sig_hi_small = blend(sig_hi_b, sig_hi_a, a_smaller);
    let sig_lo_small = blend(lo_b, lo_a, a_smaller);
    let diff = vsub(ebig, esmall);
    let (aligned_hi, aligned_lo, round, sticky) = srl2(sig_hi_small, sig_lo_small, diff);

    let sum_lo = vadd(sig_lo_big, aligned_lo);
    let carry = ugt(sig_lo_big, sum_lo);
    let sum_hi = vadd(vadd(sig_hi_big, aligned_hi), vand(carry, splat(1)));
    let shift = bit_n::<49>(sum_hi);
    let shifted_lo = vorr(shr_n::<1>(sum_lo), shl_n::<63>(sum_hi));
    let shifted_hi = shr_n::<1>(sum_hi);
    let lost = bit0(sum_lo);
    let sum_lo = blend(sum_lo, shifted_lo, shift);
    let sum_hi = blend(sum_hi, shifted_hi, shift);
    let sticky = blend(sticky, vorr(sticky, round), shift);
    let round = blend(round, lost, shift);
    let exp = vadd(ebig, vand(shift, splat(1)));

    let lsb = bit0(sum_lo);
    let round_up = vand(vand(round, vorr(sticky, lsb)), splat(1));
    let sum_lo2 = vadd(sum_lo, round_up);
    let carry2 = ugt(sum_lo, sum_lo2);
    let sum_hi2 = vadd(sum_hi, vand(carry2, splat(1)));
    let shift2 = bit_n::<49>(sum_hi2);
    let final_lo = blend(
        sum_lo2,
        vorr(shr_n::<1>(sum_lo2), shl_n::<63>(sum_hi2)),
        shift2,
    );
    let final_hi = blend(sum_hi2, shr_n::<1>(sum_hi2), shift2);
    let exp = vadd(exp, vand(shift2, splat(1)));

    let sign = shr_n::<63>(hi_a);
    let overflow = cmpgt_u(exp, splat(0x7ffe));
    let packed_hi = vorr(
        vorr(shl_n::<63>(sign), shl_var(exp, splat(48))),
        vand(final_hi, splat(0x0000_ffff_ffff_ffff)),
    );
    let inf_hi = vorr(shl_n::<63>(sign), splat(0x7fff_0000_0000_0000));
    let out_hi = blend(packed_hi, inf_hi, overflow);
    let out_lo = blend(final_lo, splat(0), overflow);
    store2(out, out_lo, out_hi, streaming);
    debug_check(a, b, out, 2, negate_b);
}

#[target_feature(enable = "neon")]
unsafe fn sub2(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    streaming: bool,
    negate_b: bool,
) {
    let (out_lo, out_hi) = sub2_parts(a, b, negate_b);
    store2(out, out_lo, out_hi, streaming);
    debug_check(a, b, out, 2, negate_b);
}

#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::cognitive_complexity
)]
unsafe fn sub2_parts(a: *const Binary128, b: *const Binary128, negate_b: bool) -> (V, V) {
    let zero = splat(0);
    let (lo_a, hi_a) = load2(a);
    let (lo_b, mut hi_b) = load2(b);
    if negate_b {
        hi_b = veor(hi_b, splat(1u64 << 63));
    }
    let exp_a = vand(shr_n::<48>(hi_a), splat(0x7fff));
    let exp_b = vand(shr_n::<48>(hi_b), splat(0x7fff));
    let sig_hi_a = vorr(vand(hi_a, splat(0x0000_ffff_ffff_ffff)), splat(1u64 << 48));
    let sig_hi_b = vorr(vand(hi_b, splat(0x0000_ffff_ffff_ffff)), splat(1u64 << 48));
    let sign_a = shr_n::<63>(hi_a);
    let sign_b = shr_n::<63>(hi_b);
    let exp_eq = cmpeq(exp_a, exp_b);
    let a_exp_gt = cmpgt_u(exp_a, exp_b);
    let sig_hi_eq = cmpeq(sig_hi_a, sig_hi_b);
    let sig_lo_eq = cmpeq(lo_a, lo_b);
    let sig_hi_gt = ugt(sig_hi_a, sig_hi_b);
    let sig_lo_ge = vnot(ugt(lo_b, lo_a));
    let a_sig_ge = vorr(sig_hi_gt, vand(sig_hi_eq, sig_lo_ge));
    let a_bigger = vorr(a_exp_gt, vand(exp_eq, a_sig_ge));
    let equal = vand(exp_eq, vand(sig_hi_eq, sig_lo_eq));

    let ebig = blend(exp_b, exp_a, a_bigger);
    let esmall = blend(exp_a, exp_b, a_bigger);
    let sig_hi_big = blend(sig_hi_b, sig_hi_a, a_bigger);
    let sig_lo_big = blend(lo_b, lo_a, a_bigger);
    let sig_hi_small = blend(sig_hi_a, sig_hi_b, a_bigger);
    let sig_lo_small = blend(lo_a, lo_b, a_bigger);
    let sign = blend(sign_b, sign_a, a_bigger);
    let diff = vsub(ebig, esmall);

    let big_lo = shl_n::<3>(sig_lo_big);
    let big_hi = vorr(shl_n::<3>(sig_hi_big), shr_n::<61>(sig_lo_big));
    let small_lo0 = shl_n::<3>(sig_lo_small);
    let small_hi0 = vorr(shl_n::<3>(sig_hi_small), shr_n::<61>(sig_lo_small));
    let (small_hi, small_lo, lost_round, lost_tail) = srl2(small_hi0, small_lo0, diff);
    let sticky_align = vorr(lost_round, lost_tail);

    let mut z_lo = vsub(big_lo, small_lo);
    let borrow = ugt(small_lo, big_lo);
    let mut z_hi = vsub(vsub(big_hi, small_hi), vand(borrow, splat(1)));
    let z_lo_m = vsub(z_lo, splat(1));
    let borrow2 = cmpeq(z_lo, zero);
    let z_hi_m = vsub(z_hi, vand(borrow2, splat(1)));
    z_lo = blend(z_lo, z_lo_m, sticky_align);
    z_hi = blend(z_hi, z_hi_m, sticky_align);

    let clz_hi = lzcnt64(z_hi);
    let clz_lo = vadd(lzcnt64(z_lo), splat(64));
    let clz = blend(clz_hi, clz_lo, cmpeq(z_hi, zero));
    let sh = vsub(clz, splat(12));
    let (z_hi, z_lo) = shl2(z_hi, z_lo, sh);
    let exp_aligned = vsub(ebig, sh);
    let is_normal = cmpgt_s(exp_aligned, zero);

    let mut sig_lo = vorr(shr_n::<3>(z_lo), shl_n::<61>(z_hi));
    let mut sig_hi = shr_n::<3>(z_hi);
    let round = bit_n::<2>(z_lo);
    let low_sticky = neq(vand(z_lo, splat(3)), zero);
    let sticky = vorr(sticky_align, low_sticky);
    let round_up = vand(round, vorr(sticky, bit0(sig_lo)));
    let sig_lo2 = vadd(sig_lo, vand(round_up, splat(1)));
    let carry = vand(ugt(sig_lo, sig_lo2), splat(1));
    let sig_hi2 = vadd(sig_hi, carry);
    let widen = vand(bit_n::<49>(sig_hi2), is_normal);
    sig_lo = blend(
        sig_lo2,
        vorr(shr_n::<1>(sig_lo2), shl_n::<63>(sig_hi2)),
        widen,
    );
    sig_hi = blend(sig_hi2, shr_n::<1>(sig_hi2), widen);
    let exp = vadd(exp_aligned, vand(widen, splat(1)));

    let packed_hi = vorr(
        vorr(shl_n::<63>(sign), shl_var(exp, splat(48))),
        vand(sig_hi, splat(0x0000_ffff_ffff_ffff)),
    );
    let overflow = vand(cmpgt_s(exp, splat(0x7ffe)), is_normal);

    let k = blend(vsub(splat(4), exp_aligned), zero, is_normal);
    let (f_hi, f_lo, f_round, f_tail) = srl2(z_hi, z_lo, k);
    let f_sticky = vorr(f_tail, sticky);
    let f_up = vand(f_round, vorr(f_sticky, bit0(f_lo)));
    let f_lo2 = vadd(f_lo, vand(f_up, splat(1)));
    let f_carry = vand(ugt(f_lo, f_lo2), splat(1));
    let f_hi2 = vadd(f_hi, f_carry);
    let to_normal = bit_n::<48>(f_hi2);
    let sub_lo = blend(f_lo2, zero, to_normal);
    let sub_hi = blend(
        vorr(shl_n::<63>(sign), vand(f_hi2, splat(0x0000_ffff_ffff_ffff))),
        vorr(shl_n::<63>(sign), splat(1u64 << 48)),
        to_normal,
    );

    let mut out_lo = blend(sub_lo, sig_lo, is_normal);
    let mut out_hi = blend(sub_hi, packed_hi, is_normal);
    out_lo = blend(out_lo, zero, equal);
    out_hi = blend(out_hi, zero, equal);
    let inf_hi = vorr(shl_n::<63>(sign), splat(0x7fff_0000_0000_0000));
    out_lo = blend(out_lo, zero, overflow);
    out_hi = blend(out_hi, inf_hi, overflow);
    (out_lo, out_hi)
}

#[target_feature(enable = "neon")]
#[allow(clippy::similar_names)]
unsafe fn srl2(hi: V, lo: V, sh: V) -> (V, V, V, V) {
    let zero = splat(0);
    let one = splat(1);
    let is0 = cmpeq(sh, zero);
    let ge64 = cmpgt_u(sh, splat(63));
    let ge128 = cmpgt_u(sh, splat(127));

    let new_lo_low = vorr(shr_var(lo, sh), shl_var(hi, vsub(splat(64), sh)));
    let new_hi_low = shr_var(hi, sh);
    let shm1 = vsub(sh, one);
    let round_low = bit_at(lo, shm1);
    let mask_a = vsub(shl_var(one, shm1), one);
    let sticky_low = neq(vand(lo, mask_a), zero);

    let sh2 = vsub(sh, splat(64));
    let new_lo_hi = shr_var(hi, sh2);
    let eq64 = cmpeq(sh, splat(64));
    let bit63 = bit_n::<63>(lo);
    let sh2m1 = vsub(sh2, one);
    let round_hi = blend(bit_at(hi, sh2m1), bit63, eq64);
    let low63 = vand(lo, splat(0x7fff_ffff_ffff_ffff));
    let sticky64 = neq(low63, zero);
    let mask_b = vsub(shl_var(one, sh2m1), one);
    let sticky_gt = vorr(neq(vand(hi, mask_b), zero), neq(lo, zero));
    let sticky_ge = blend(sticky_gt, sticky64, eq64);

    let mut new_lo = blend(new_lo_low, new_lo_hi, ge64);
    let mut new_hi = blend(new_hi_low, zero, ge64);
    let mut round = blend(round_low, round_hi, ge64);
    let mut sticky = blend(sticky_low, sticky_ge, ge64);
    new_lo = blend(new_lo, zero, ge128);
    new_hi = blend(new_hi, zero, ge128);
    round = blend(round, zero, ge128);
    sticky = blend(sticky, vorr(neq(lo, zero), neq(hi, zero)), ge128);
    round = blend(round, zero, is0);
    sticky = blend(sticky, zero, is0);
    (new_hi, new_lo, round, sticky)
}

#[target_feature(enable = "neon")]
unsafe fn shl2(hi: V, lo: V, sh: V) -> (V, V) {
    let zero = splat(0);
    let ge64 = cmpgt_u(sh, splat(63));
    let ge128 = cmpgt_u(sh, splat(127));
    let sh2 = vsub(sh, splat(64));
    let new_lo_low = shl_var(lo, sh);
    let new_hi_low = vorr(shl_var(hi, sh), shr_var(lo, vsub(splat(64), sh)));
    let mut new_lo = blend(new_lo_low, zero, ge64);
    let mut new_hi = blend(new_hi_low, shl_var(lo, sh2), ge64);
    new_lo = blend(new_lo, zero, ge128);
    new_hi = blend(new_hi, zero, ge128);
    (new_hi, new_lo)
}

#[target_feature(enable = "neon")]
unsafe fn lzcnt64(mut y: V) -> V {
    let zero = splat(0);
    let mut n = zero;
    macro_rules! step {
        ($k:literal) => {{
            let shifted = shr_n::<$k>(y);
            let high_zero = cmpeq(shifted, zero);
            n = vadd(n, vand(high_zero, splat($k)));
            y = blend(shifted, y, high_zero);
        }};
    }
    step!(32);
    step!(16);
    step!(8);
    step!(4);
    step!(2);
    step!(1);
    vadd(n, vand(cmpeq(y, zero), splat(1)))
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn bit_at(src: V, sh: V) -> V {
    vcgtq_u64(vand(shr_var(src, sh), splat(1)), splat(0))
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn bit0(src: V) -> V {
    vcgtq_u64(vand(src, splat(1)), splat(0))
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn bit_n<const N: i32>(src: V) -> V {
    vcgtq_u64(vand(vshrq_n_u64::<N>(src), splat(1)), splat(0))
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn shr_n<const N: i32>(src: V) -> V {
    vshrq_n_u64::<N>(src)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn shl_n<const N: i32>(src: V) -> V {
    vshlq_n_u64::<N>(src)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn shr_var(src: V, sh: V) -> V {
    let neg = vnegq_s64(vreinterpretq_s64_u64(sh));
    vshlq_u64(src, neg)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn shl_var(src: V, sh: V) -> V {
    vshlq_u64(src, vreinterpretq_s64_u64(sh))
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn splat(x: u64) -> V {
    vdupq_n_u64(x)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vand(a: V, b: V) -> V {
    vandq_u64(a, b)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vorr(a: V, b: V) -> V {
    vorrq_u64(a, b)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn veor(a: V, b: V) -> V {
    veorq_u64(a, b)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vadd(a: V, b: V) -> V {
    vaddq_u64(a, b)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vsub(a: V, b: V) -> V {
    vsubq_u64(a, b)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn vnot(a: V) -> V {
    veor(a, splat(u64::MAX))
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn cmpeq(a: V, b: V) -> V {
    vceqq_u64(a, b)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn cmpgt_u(a: V, b: V) -> V {
    vcgtq_u64(a, b)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn cmpgt_s(a: V, b: V) -> V {
    vcgtq_s64(vreinterpretq_s64_u64(a), vreinterpretq_s64_u64(b))
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn neq(a: V, b: V) -> V {
    vnot(cmpeq(a, b))
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn ugt(a: V, b: V) -> V {
    vcgtq_u64(a, b)
}

/// `mask` selects `b`, matching the x86 blend used by the other tiers.
#[target_feature(enable = "neon")]
#[inline]
unsafe fn blend(a: V, b: V, mask: V) -> V {
    vbslq_u64(mask, b, a)
}

#[target_feature(enable = "neon")]
unsafe fn load2(p: *const Binary128) -> (V, V) {
    let v0 = vld1q_u64(p.cast());
    let v1 = vld1q_u64(p.add(1).cast());
    (vzip1q_u64(v0, v1), vzip2q_u64(v0, v1))
}

#[target_feature(enable = "neon")]
unsafe fn store2(p: *mut Binary128, lo: V, hi: V, streaming: bool) {
    let m0 = vzip1q_u64(lo, hi);
    let m1 = vzip2q_u64(lo, hi);
    store_one(p, m0, streaming);
    store_one(p.add(1), m1, streaming);
}

#[target_feature(enable = "neon")]
unsafe fn store_one(p: *mut Binary128, value: V, streaming: bool) {
    if streaming && (p as usize).is_multiple_of(16) {
        let lo = vgetq_lane_u64(value, 0);
        let hi = vgetq_lane_u64(value, 1);
        core::arch::asm!(
            "stnp {lo}, {hi}, [{ptr}]",
            lo = in(reg) lo,
            hi = in(reg) hi,
            ptr = in(reg) p,
            options(nostack)
        );
        return;
    }
    vst1q_u64(p.cast(), value);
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

#[target_feature(enable = "neon")]
pub(super) unsafe fn sqrt_neon(
    a: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
) {
    map1(a, out, prefetch, streaming, arith::sqrt);
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn mul_neon(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
) {
    map2(a, b, out, prefetch, streaming, mul_lane);
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn div_neon(
    a: &[Binary128],
    b: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
) {
    map2(a, b, out, prefetch, streaming, arith::div);
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn fma_neon(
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
            prefetch_ro(a.as_ptr().add(i + 16));
            prefetch_ro(c.as_ptr().add(i + 16));
        }
        for lane in 0..2 {
            let value = arith::fma(a[i + lane], b[i + lane], c[i + lane]);
            store(out.as_mut_ptr().add(i + lane), value, streaming);
        }
        i += 2;
    }
    if i < n {
        out[i] = arith::fma(a[i], b[i], c[i]);
    }
}

fn mul_lane(a: Binary128, b: Binary128) -> Binary128 {
    arith::mul_normals(a, b).unwrap_or(a * b)
}

#[target_feature(enable = "neon")]
unsafe fn load(p: *const Binary128) -> Binary128 {
    let v = vld1q_u64(p.cast());
    Binary128 {
        lo: vgetq_lane_u64(v, 0),
        hi: vgetq_lane_u64(v, 1),
    }
}

#[target_feature(enable = "neon")]
unsafe fn store(p: *mut Binary128, value: Binary128, streaming: bool) {
    if streaming && (p as usize).is_multiple_of(16) {
        core::arch::asm!(
            "stnp {lo}, {hi}, [{ptr}]",
            lo = in(reg) value.lo,
            hi = in(reg) value.hi,
            ptr = in(reg) p,
            options(nostack)
        );
        return;
    }
    let v = vsetq_lane_u64(value.hi, vsetq_lane_u64(value.lo, vdupq_n_u64(0), 0), 1);
    vst1q_u64(p.cast(), v);
}

#[target_feature(enable = "neon")]
unsafe fn map1(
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
            prefetch_ro(a.as_ptr().add(i + 16));
        }
        for lane in 0..2 {
            let value = op(load(a.as_ptr().add(i + lane)));
            store(out.as_mut_ptr().add(i + lane), value, streaming);
        }
        i += 2;
    }
    if i < n {
        out[i] = op(a[i]);
    }
}

#[target_feature(enable = "neon")]
unsafe fn map2(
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
            prefetch_ro(a.as_ptr().add(i + 16));
            prefetch_ro(b.as_ptr().add(i + 16));
        }
        for lane in 0..2 {
            let value = op(
                load(a.as_ptr().add(i + lane)),
                load(b.as_ptr().add(i + lane)),
            );
            store(out.as_mut_ptr().add(i + lane), value, streaming);
        }
        i += 2;
    }
    if i < n {
        out[i] = op(a[i], b[i]);
    }
}

#[target_feature(enable = "neon")]
unsafe fn prefetch_ro(p: *const Binary128) {
    core::arch::asm!(
        "prfm pldl1keep, [{ptr}]",
        ptr = in(reg) p,
        options(nostack, preserves_flags)
    );
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::super::{Binary128, Binary128Opts, Tier, add_slice, selected_tier, sub_slice};

    #[test]
    fn neon_add_and_sub_match_scalar() {
        assert_eq!(selected_tier(Tier::Auto as u32), Tier::Neon as u32);
        assert_eq!(selected_tier(Tier::Neon as u32), Tier::Neon as u32);
        assert_eq!(selected_tier(Tier::Scalar as u32), Tier::Scalar as u32);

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
        a.push(Binary128::INFINITY);
        b.push(Binary128::ONE);

        let mut scalar = vec![Binary128::ZERO; a.len()];
        let mut opts = Binary128Opts::correct();
        opts.tier = Tier::Scalar as u32;
        add_slice(&a, &b, &mut scalar, opts).unwrap();

        for streaming in [0u32, 1] {
            for prefetch in [0u32, 1] {
                let mut got = vec![Binary128::NAN; a.len()];
                opts.tier = Tier::Neon as u32;
                opts.streaming = streaming;
                opts.prefetch = prefetch;
                add_slice(&a, &b, &mut got, opts).unwrap();
                assert_eq!(got, scalar, "streaming {streaming} prefetch {prefetch}");
                let mut sub = vec![Binary128::NAN; a.len()];
                sub_slice(&a, &b, &mut sub, opts).unwrap();
                for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                    assert_eq!(sub[i], *x - *y, "sub {i}");
                }
            }
        }

        for n in [1usize, 2, 3, 15, 16, 17] {
            let mut direct = vec![Binary128::NAN; n];
            unsafe {
                super::add_neon(&a[..n], &b[..n], &mut direct, true, n % 2 == 0, false);
            }
            assert_eq!(direct, scalar[..n], "direct add {n}");
            unsafe {
                super::add_neon(&a[..n], &b[..n], &mut direct, false, false, true);
            }
            for i in 0..n {
                assert_eq!(direct[i], a[i] - b[i], "direct sub {n} lane {i}");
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

    fn normal(lo: u64, hi_src: u64) -> Binary128 {
        let exp = 1 + (hi_src % 0x7ffd);
        let hi = (exp << 48) | (hi_src & 0x0000_ffff_ffff_ffff);
        Binary128::from_bits(lo, hi)
    }
}

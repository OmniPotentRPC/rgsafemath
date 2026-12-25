// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! AVX-512 square root.
//!
//! Eight lanes share one triple-double residual. The integer pack is the same
//! scaled root as the scalar kernel. A lane whose fraction sits on an integer
//! boundary, or whose low limbs fall outside the fixed shifts, is replaced
//! with that scalar result.

use core::arch::x86_64::*;

use super::super::Binary128;
use super::super::arith;
use super::super::sqrt_td::{SCALE_HI, SCALE_LO, SCALE_MID};

const DANGER_BAND: u64 = 1 << 44;

type V = __m512d;

#[derive(Clone, Copy)]
struct Vdd {
    h: V,
    l: V,
}

#[derive(Clone, Copy)]
struct Vtd {
    x: V,
    y: V,
    z: V,
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn splat_i(x: u64) -> __m512i {
    _mm512_set1_epi64(x as i64)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn splat_d(x: f64) -> V {
    _mm512_set1_pd(x)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn vadd(a: V, b: V) -> V {
    _mm512_add_pd(a, b)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn vsub(a: V, b: V) -> V {
    _mm512_sub_pd(a, b)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn vmul(a: V, b: V) -> V {
    _mm512_mul_pd(a, b)
}

#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn vfma(a: V, b: V, c: V) -> V {
    _mm512_fmadd_pd(a, b, c)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn vdiv(a: V, b: V) -> V {
    _mm512_div_pd(a, b)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn vsqrt(a: V) -> V {
    _mm512_sqrt_pd(a)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn vneg(a: V) -> V {
    _mm512_xor_pd(a, splat_d(-0.0))
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn vtwo_sum(a: V, b: V) -> Vdd {
    let sum = vadd(a, b);
    let bb = vsub(sum, a);
    let err = vadd(vsub(a, vsub(sum, bb)), vsub(b, bb));
    Vdd { h: sum, l: err }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn vquick(a: V, b: V) -> Vdd {
    let sum = vadd(a, b);
    Vdd {
        h: sum,
        l: vsub(b, vsub(sum, a)),
    }
}

#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn vtwo_prod(a: V, b: V) -> Vdd {
    let prod = vmul(a, b);
    Vdd {
        h: prod,
        l: vfma(a, b, vneg(prod)),
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn vdd_add(a: Vdd, b: Vdd) -> Vdd {
    let sum = vtwo_sum(a.h, b.h);
    vquick(sum.h, vadd(vadd(sum.l, a.l), b.l))
}

#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn vdd_mul(a: Vdd, b: Vdd) -> Vdd {
    let prod = vtwo_prod(a.h, b.h);
    let mut err = vfma(a.h, b.l, prod.l);
    err = vfma(a.l, b.h, err);
    err = vfma(a.l, b.l, err);
    vquick(prod.h, err)
}

#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn vdd_recip(d: V) -> Vdd {
    let approx = vdiv(splat_d(1.0), d);
    let prod = vtwo_prod(d, approx);
    let err = vsub(vsub(splat_d(1.0), prod.h), prod.l);
    Vdd {
        h: approx,
        l: vmul(approx, err),
    }
}

#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn vdd_sqrt(d: Vdd) -> Vdd {
    let t = vsqrt(vadd(d.h, d.l));
    let sq = vtwo_prod(t, t);
    let sum = vdd_add(d, sq);
    let rec = vdd_recip(t);
    let prod = vdd_mul(sum, rec);
    let half = splat_d(0.5);
    Vdd {
        h: vmul(prod.h, half),
        l: vmul(prod.l, half),
    }
}

/// Three fast two-sums renormalize the limbs of one product or residual.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn vnorm3(x: V, y: V, z: V) -> Vtd {
    let u = vquick(x, y);
    let v = vquick(u.l, z);
    let u = vquick(u.h, v.h);
    Vtd {
        x: u.h,
        y: u.l,
        z: v.l,
    }
}

#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn vmul_td(x: Vtd, y: Vtd) -> Vtd {
    let d0 = vtwo_prod(x.x, y.x);
    let d1 = vtwo_prod(x.x, y.y);
    let d2 = vtwo_prod(x.y, y.x);
    let d4 = vtwo_sum(d0.l, d1.h);
    let d5 = vtwo_sum(d4.h, d2.h);
    let cross = vadd(d1.l, d2.l);
    let mut low = vfma(x.z, y.x, vfma(x.y, y.y, vfma(x.x, y.z, cross)));
    low = vadd(low, vadd(d4.l, d5.l));
    vnorm3(d0.h, d5.h, low)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn vsub_td(x: Vtd, y: Vtd) -> Vtd {
    let d0 = vtwo_sum(x.x, vneg(y.x));
    let d1 = vtwo_sum(x.y, vneg(y.y));
    let d3 = vtwo_sum(d0.l, d1.h);
    let z = vadd(vadd(vsub(x.z, y.z), d1.l), d3.l);
    vnorm3(d0.h, d3.h, z)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn vadd_td(x: Vtd, y: Vtd) -> Vtd {
    let d0 = vtwo_sum(x.x, y.x);
    let d1 = vtwo_sum(x.y, y.y);
    let d3 = vtwo_sum(d0.l, d1.h);
    let z = vadd(vadd(vadd(x.z, y.z), d1.l), d3.l);
    vnorm3(d0.h, d3.h, z)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn vscale(a: Vtd, s: V) -> Vtd {
    Vtd {
        x: vmul(a.x, s),
        y: vmul(a.y, s),
        z: vmul(a.z, s),
    }
}

#[inline(always)]
unsafe fn vsqrt_start(d: Vtd) -> Vtd {
    let t = vdd_sqrt(Vdd { h: d.x, l: d.y });
    Vtd {
        x: t.h,
        y: t.l,
        z: splat_d(0.0),
    }
}

#[inline(always)]
unsafe fn vsqrt_finish(y: Vtd, d: Vtd) -> Vtd {
    let res = vsub_td(d, vmul_td(y, y));
    let inv = vdiv(splat_d(0.5), y.x);
    vadd_td(y, vscale(res, inv))
}

#[inline(always)]
unsafe fn vsqrt_td(d: Vtd) -> Vtd {
    vsqrt_finish(vsqrt_start(d), d)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn split_sig(sig_lo: __m512i, sig_hi: __m512i) -> Vtd {
    let hi_i = _mm512_or_si512(_mm512_slli_epi64(sig_hi, 2), _mm512_srli_epi64(sig_lo, 62));
    let mid_i = _mm512_and_si512(_mm512_srli_epi64(sig_lo, 10), splat_i((1 << 52) - 1));
    let lo_i = _mm512_and_si512(sig_lo, splat_i(1023));
    Vtd {
        x: vmul(_mm512_cvtepu64_pd(hi_i), splat_d(SCALE_HI)),
        y: vmul(_mm512_cvtepu64_pd(mid_i), splat_d(SCALE_MID)),
        z: vmul(_mm512_cvtepu64_pd(lo_i), splat_d(SCALE_LO)),
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn all_normal(hi: __m512i) -> bool {
    let sign = _mm512_movepi64_mask(hi);
    let exp = _mm512_and_si512(_mm512_srli_epi64(hi, 48), splat_i(0x7fff));
    let sub = _mm512_cmpeq_epi64_mask(exp, _mm512_setzero_si512());
    let special = _mm512_cmpeq_epi64_mask(exp, splat_i(0x7fff));
    sign == 0 && sub == 0 && special == 0
}

/// Nonnegative values whose exponent field is zero, including zeros.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn all_subnormal(hi: __m512i) -> bool {
    let sign = _mm512_movepi64_mask(hi);
    let exp = _mm512_and_si512(_mm512_srli_epi64(hi, 48), splat_i(0x7fff));
    let live = _mm512_cmpneq_epu64_mask(exp, _mm512_setzero_si512());
    sign == 0 && live == 0
}

/// Normalize eight nonnegative subnormals the way `norm_lane` does.
/// A zero lane is reported in the mask and must not use the returned exponent.
#[inline]
#[target_feature(enable = "avx512f,avx512cd")]
unsafe fn prepare_sub(lo: __m512i, hi: __m512i) -> (__m512i, __m512i, __m512i, __mmask8) {
    let frac_hi = _mm512_and_si512(hi, splat_i(0x0000_ffff_ffff_ffff));
    let lz_hi = _mm512_lzcnt_epi64(frac_hi);
    let lz_lo = _mm512_lzcnt_epi64(lo);
    let hi_zero = _mm512_cmpeq_epi64_mask(frac_hi, _mm512_setzero_si512());
    let lo_zero = _mm512_cmpeq_epi64_mask(lo, _mm512_setzero_si512());
    let zeros = hi_zero & lo_zero;
    let lz = _mm512_mask_add_epi64(lz_hi, hi_zero, lz_lo, splat_i(64));
    let sh = _mm512_sub_epi64(lz, splat_i(15));
    let wide = _mm512_cmp_epu64_mask(sh, splat_i(64), _MM_CMPINT_NLT);
    let sh_hi = _mm512_sub_epi64(sh, splat_i(64));
    let wide_hi = _mm512_sllv_epi64(lo, sh_hi);
    let narrow_lo = _mm512_sllv_epi64(lo, sh);
    let narrow_hi = _mm512_sllv_epi64(frac_hi, sh);
    let down = _mm512_sub_epi64(splat_i(64), sh);
    let mut carried = _mm512_srlv_epi64(lo, down);
    let sh_nz = _mm512_cmpneq_epu64_mask(sh, _mm512_setzero_si512());
    carried = _mm512_maskz_mov_epi64(sh_nz, carried);
    let narrow_hi = _mm512_or_si512(narrow_hi, carried);
    let mut sig_lo = _mm512_mask_blend_epi64(wide, narrow_lo, _mm512_setzero_si512());
    let mut sig_hi = _mm512_mask_blend_epi64(wide, narrow_hi, wide_hi);
    // `-16494` is the least subnormal place, before the normalizing shift.
    let mut e = _mm512_sub_epi64(splat_i((-16494i64) as u64), sh);
    let odd = _mm512_test_epi64_mask(e, splat_i(1));
    let sig_lo2 = _mm512_slli_epi64(sig_lo, 1);
    let sig_hi2 = _mm512_or_si512(_mm512_slli_epi64(sig_hi, 1), _mm512_srli_epi64(sig_lo, 63));
    sig_lo = _mm512_mask_blend_epi64(odd, sig_lo, sig_lo2);
    sig_hi = _mm512_mask_blend_epi64(odd, sig_hi, sig_hi2);
    e = _mm512_mask_sub_epi64(e, odd, e, splat_i(1));
    (sig_lo, sig_hi, e, zeros)
}

/// Positive normals. The implicit bit is already at position 112, so the only
/// extra shift is the one that makes the exponent even.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn prepare_normal(lo: __m512i, hi: __m512i) -> (__m512i, __m512i, __m512i) {
    let sig_hi = _mm512_or_si512(
        _mm512_and_si512(hi, splat_i(0x0000_ffff_ffff_ffff)),
        splat_i(1 << 48),
    );
    let exp = _mm512_and_si512(_mm512_srli_epi64(hi, 48), splat_i(0x7fff));
    let mut e = _mm512_sub_epi64(exp, splat_i(16495));
    let odd = _mm512_test_epi64_mask(e, splat_i(1));
    let sig_lo2 = _mm512_slli_epi64(lo, 1);
    let sig_hi2 = _mm512_or_si512(_mm512_slli_epi64(sig_hi, 1), _mm512_srli_epi64(lo, 63));
    let sig_lo = _mm512_mask_blend_epi64(odd, lo, sig_lo2);
    let sig_hi = _mm512_mask_blend_epi64(odd, sig_hi, sig_hi2);
    e = _mm512_mask_sub_epi64(e, odd, e, splat_i(1));
    (sig_lo, sig_hi, e)
}

#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn add3(
    w0: &mut __m512i,
    w1: &mut __m512i,
    w2: &mut __m512i,
    mut p0: __m512i,
    mut p1: __m512i,
    mut p2: __m512i,
    neg: __mmask8,
) {
    let ones = splat_i(u64::MAX);
    p0 = _mm512_mask_xor_epi64(p0, neg, p0, ones);
    p1 = _mm512_mask_xor_epi64(p1, neg, p1, ones);
    p2 = _mm512_mask_xor_epi64(p2, neg, p2, ones);
    let mut cin = _mm512_maskz_set1_epi64(neg, 1);
    let mut step = |word: &mut __m512i, part: __m512i| {
        let s1 = _mm512_add_epi64(*word, part);
        let c1 = _mm512_cmp_epu64_mask(s1, *word, _MM_CMPINT_LT);
        let s2 = _mm512_add_epi64(s1, cin);
        let c2 = _mm512_cmp_epu64_mask(s2, s1, _MM_CMPINT_LT);
        *word = s2;
        cin = _mm512_maskz_set1_epi64(c1 | c2, 1);
    };
    step(w0, p0);
    step(w1, p1);
    step(w2, p2);
}

/// Limbs of a nonzero value whose shift `exp - 884` lies in `0..128`.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn limbs(x: V) -> (__m512i, __m512i, __mmask8, __mmask8) {
    let bits = _mm512_castpd_si512(x);
    let mut neg = _mm512_movepi64_mask(bits);
    let exp = _mm512_and_si512(_mm512_srli_epi64(bits, 52), splat_i(0x7ff));
    let alive = _mm512_cmpneq_epu64_mask(exp, _mm512_setzero_si512());
    let mant = _mm512_or_si512(
        _mm512_and_si512(bits, splat_i((1 << 52) - 1)),
        splat_i(1 << 52),
    );
    let sh = _mm512_sub_epi64(exp, splat_i(884));
    let bit = _mm512_and_si512(sh, splat_i(63));
    let mut low = _mm512_sllv_epi64(mant, bit);
    let mut high = _mm512_srlv_epi64(mant, _mm512_sub_epi64(splat_i(64), bit));
    high = _mm512_maskz_mov_epi64(_mm512_cmpneq_epu64_mask(bit, _mm512_setzero_si512()), high);
    low = _mm512_maskz_mov_epi64(alive, low);
    high = _mm512_maskz_mov_epi64(alive, high);
    neg &= alive;
    (low, high, neg, alive)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn exp_bits(x: V) -> __m512i {
    let bits = _mm512_castpd_si512(x);
    _mm512_and_si512(_mm512_srli_epi64(bits, 52), splat_i(0x7ff))
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn outside(exp: __m512i, lo: u64, hi: u64) -> __mmask8 {
    let zero = _mm512_cmpeq_epi64_mask(exp, _mm512_setzero_si512());
    let ge = _mm512_cmp_epu64_mask(exp, splat_i(lo), _MM_CMPINT_NLT);
    let le = _mm512_cmp_epu64_mask(exp, splat_i(hi), _MM_CMPINT_LE);
    let inside = ge & le;
    !zero & !inside
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn tiny_subnormal(x: V) -> __mmask8 {
    let bits = _mm512_castpd_si512(x);
    let exp = _mm512_and_si512(_mm512_srli_epi64(bits, 52), splat_i(0x7ff));
    let mant = _mm512_and_si512(bits, splat_i((1 << 52) - 1));
    _mm512_cmpeq_epi64_mask(exp, _mm512_setzero_si512())
        & _mm512_cmpneq_epu64_mask(mant, _mm512_setzero_si512())
}

/// Fixed shifts: `y.x` is in `[1, 2)`, `y.y` lands in words 1 and 2, `y.z` in words 0 and 1.
#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn pack_td(y: Vtd) -> (__m512i, __m512i, __m512i, __mmask8) {
    let bx = _mm512_castpd_si512(y.x);
    let mant = _mm512_or_si512(
        _mm512_and_si512(bx, splat_i((1 << 52) - 1)),
        splat_i(1 << 52),
    );
    let mut w0 = _mm512_setzero_si512();
    let mut w1 = _mm512_setzero_si512();
    let mut w2 = _mm512_slli_epi64(mant, 11);
    let mut bad = _mm512_cmpneq_epu64_mask(exp_bits(y.x), splat_i(1023));
    bad |= _mm512_movepi64_mask(bx);
    bad |= tiny_subnormal(y.y);
    bad |= tiny_subnormal(y.z);
    let (low, high, neg, _) = limbs(y.y);
    bad |= outside(exp_bits(y.y), 948, 1011);
    add3(
        &mut w0,
        &mut w1,
        &mut w2,
        _mm512_setzero_si512(),
        low,
        high,
        neg,
    );
    let (low, high, neg, _) = limbs(y.z);
    bad |= outside(exp_bits(y.z), 884, 947);
    add3(
        &mut w0,
        &mut w1,
        &mut w2,
        low,
        high,
        _mm512_setzero_si512(),
        neg,
    );
    let top = _mm512_test_epi64_mask(w2, splat_i(1 << 63));
    bad |= !top;
    (w0, w1, w2, bad)
}

#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn pack_root(y: Vtd, e: __m512i) -> (__m512i, __m512i, __mmask8) {
    let (frac, root_lo, root_hi, mut bad) = pack_td(y);
    let low14 = _mm512_and_si512(root_lo, splat_i((1 << 14) - 1));
    let sticky = _mm512_cmpneq_epu64_mask(low14, _mm512_setzero_si512())
        | _mm512_cmpneq_epu64_mask(frac, _mm512_setzero_si512());
    let round_bit = _mm512_and_si512(_mm512_srli_epi64(root_lo, 14), splat_i(1));
    let mut sig_lo = _mm512_or_si512(
        _mm512_srli_epi64(root_lo, 15),
        _mm512_slli_epi64(root_hi, 49),
    );
    let mut sig_hi = _mm512_srli_epi64(root_hi, 15);
    let odd_sig = _mm512_and_si512(sig_lo, splat_i(1));
    let round_up = _mm512_cmpeq_epi64_mask(round_bit, splat_i(1))
        & (sticky | _mm512_cmpeq_epi64_mask(odd_sig, splat_i(1)));
    let sig_lo_r = _mm512_mask_add_epi64(sig_lo, round_up, sig_lo, splat_i(1));
    let carry = round_up & _mm512_cmpeq_epi64_mask(sig_lo_r, _mm512_setzero_si512());
    let sig_hi_r = _mm512_mask_add_epi64(sig_hi, carry, sig_hi, splat_i(1));
    let overflow = _mm512_test_epi64_mask(sig_hi_r, splat_i(1 << 49));
    let sig_lo_s = _mm512_or_si512(
        _mm512_srli_epi64(sig_lo_r, 1),
        _mm512_slli_epi64(sig_hi_r, 63),
    );
    let sig_hi_s = _mm512_srli_epi64(sig_hi_r, 1);
    sig_lo = _mm512_mask_blend_epi64(overflow, sig_lo_r, sig_lo_s);
    sig_hi = _mm512_mask_blend_epi64(overflow, sig_hi_r, sig_hi_s);
    let frac_hi = _mm512_and_si512(sig_hi, splat_i(0x0000_ffff_ffff_ffff));
    let mut field = _mm512_add_epi64(_mm512_srai_epi64(e, 1), splat_i(16439));
    field = _mm512_mask_add_epi64(field, overflow, field, splat_i(1));
    let ohi = _mm512_or_si512(_mm512_slli_epi64(field, 48), frac_hi);
    let band = splat_i(DANGER_BAND);
    let near_lo = _mm512_cmp_epu64_mask(frac, band, _MM_CMPINT_LT);
    let wrapped = _mm512_add_epi64(frac, band);
    let near_hi = _mm512_cmp_epu64_mask(wrapped, band, _MM_CMPINT_LT);
    bad |= near_lo | near_hi;
    (sig_lo, ohi, bad)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,fma")]
unsafe fn eval_normal(lo: __m512i, hi: __m512i) -> (Vtd, __m512i) {
    let (sig_lo, sig_hi, e) = prepare_normal(lo, hi);
    (vsqrt_td(split_sig(sig_lo, sig_hi)), e)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn commit(
    out: *mut Binary128,
    src: *const Binary128,
    olo: __m512i,
    ohi: __m512i,
    bad: __mmask8,
    streaming: bool,
) {
    if bad == 0 {
        super::store8(out, olo, ohi, streaming);
        return;
    }
    let mut lo_a = [0u64; 8];
    let mut hi_a = [0u64; 8];
    _mm512_storeu_si512(lo_a.as_mut_ptr().cast(), olo);
    _mm512_storeu_si512(hi_a.as_mut_ptr().cast(), ohi);
    for lane in 0..8 {
        if bad & (1 << lane) != 0 {
            let value = arith::sqrt(*src.add(lane));
            lo_a[lane] = value.lo;
            hi_a[lane] = value.hi;
        }
    }
    super::store8(
        out,
        _mm512_loadu_si512(lo_a.as_ptr().cast()),
        _mm512_loadu_si512(hi_a.as_ptr().cast()),
        streaming,
    );
}

/// Normalize one finite nonnegative value the way `sqrt_finite` does.
fn norm_lane(lo: u64, hi: u64) -> (u64, u64, i64, bool) {
    let exp = (hi >> 48) & 0x7fff;
    let mut sig = ((hi & 0x0000_ffff_ffff_ffff) as u128) << 64 | u128::from(lo);
    if exp == 0 {
        if sig == 0 {
            return (0, 1 << 48, -112, true);
        }
        let mut lsb = -16494i32;
        let sh = sig.leading_zeros() - 15;
        sig <<= sh;
        lsb -= sh as i32;
        if lsb & 1 != 0 {
            sig <<= 1;
            lsb -= 1;
        }
        return (sig as u64, (sig >> 64) as u64, i64::from(lsb), false);
    }
    sig |= 1u128 << 112;
    let mut lsb = exp as i32 - 16383 - 112;
    if lsb & 1 != 0 {
        sig <<= 1;
        lsb -= 1;
    }
    (sig as u64, (sig >> 64) as u64, i64::from(lsb), false)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,fma")]
unsafe fn sqrt8_slow(src: *const Binary128, out: *mut Binary128, streaming: bool) {
    let (lo, hi) = super::load8(src);
    let sign = _mm512_movepi64_mask(hi);
    let exp = _mm512_and_si512(_mm512_srli_epi64(hi, 48), splat_i(0x7fff));
    let special = _mm512_cmpeq_epi64_mask(exp, splat_i(0x7fff));
    if sign != 0 || special != 0 {
        let mut lo_a = [0u64; 8];
        let mut hi_a = [0u64; 8];
        for lane in 0..8 {
            let value = arith::sqrt(*src.add(lane));
            lo_a[lane] = value.lo;
            hi_a[lane] = value.hi;
        }
        super::store8(
            out,
            _mm512_loadu_si512(lo_a.as_ptr().cast()),
            _mm512_loadu_si512(hi_a.as_ptr().cast()),
            streaming,
        );
        return;
    }
    let mut los = [0u64; 8];
    let mut his = [0u64; 8];
    _mm512_storeu_si512(los.as_mut_ptr().cast(), lo);
    _mm512_storeu_si512(his.as_mut_ptr().cast(), hi);
    let mut sig_lo = [0u64; 8];
    let mut sig_hi = [0u64; 8];
    let mut exps = [0i64; 8];
    let mut zeros = 0u8;
    for lane in 0..8 {
        let (slo, shi, e, zero) = norm_lane(los[lane], his[lane]);
        sig_lo[lane] = slo;
        sig_hi[lane] = shi;
        exps[lane] = e;
        if zero {
            zeros |= 1 << lane;
        }
    }
    let y = vsqrt_td(split_sig(
        _mm512_loadu_si512(sig_lo.as_ptr().cast()),
        _mm512_loadu_si512(sig_hi.as_ptr().cast()),
    ));
    let (olo, ohi, bad) = pack_root(y, _mm512_loadu_si512(exps.as_ptr().cast()));
    commit(out, src, olo, ohi, bad | zeros, streaming);
}

/// Square a run of subnormal chunks. `i` addresses the first chunk.
/// The returned index is the first lane that is not part of that run.
#[target_feature(enable = "avx512f,avx512dq,avx512cd,fma")]
unsafe fn sqrt_sub_run(
    a: &[Binary128],
    out: &mut [Binary128],
    mut i: usize,
    prefetch: bool,
    streaming: bool,
) -> usize {
    let n = a.len();
    let (lo0, hi0) = super::load8(a.as_ptr().add(i));
    let (slo, shi, mut e, mut zeros) = prepare_sub(lo0, hi0);
    let mut y = vsqrt_td(split_sig(slo, shi));
    loop {
        if i + 16 > n {
            let (olo, ohi, bad) = pack_root(y, e);
            commit(
                out.as_mut_ptr().add(i),
                a.as_ptr().add(i),
                olo,
                ohi,
                bad | zeros,
                streaming,
            );
            i += 8;
            break;
        }
        if prefetch && i + 64 < n {
            _mm_prefetch(a.as_ptr().add(i + 64).cast::<i8>(), _MM_HINT_T0);
        }
        let (lo1, hi1) = super::load8(a.as_ptr().add(i + 8));
        if !all_subnormal(hi1) {
            let (olo, ohi, bad) = pack_root(y, e);
            commit(
                out.as_mut_ptr().add(i),
                a.as_ptr().add(i),
                olo,
                ohi,
                bad | zeros,
                streaming,
            );
            i += 8;
            break;
        }
        let (slo1, shi1, e1, z1) = prepare_sub(lo1, hi1);
        let y1 = vsqrt_td(split_sig(slo1, shi1));
        let (olo, ohi, bad) = pack_root(y, e);
        commit(
            out.as_mut_ptr().add(i),
            a.as_ptr().add(i),
            olo,
            ohi,
            bad | zeros,
            streaming,
        );
        y = y1;
        e = e1;
        zeros = z1;
        i += 8;
    }
    i
}

#[target_feature(enable = "avx512f,avx512dq,fma")]
pub(super) unsafe fn sqrt_slice(
    a: &[Binary128],
    out: &mut [Binary128],
    prefetch: bool,
    streaming: bool,
    cd: bool,
) {
    let n = a.len();
    let mut i = 0;
    if n >= 16 {
        let (lo0, hi0) = super::load8(a.as_ptr());
        if all_normal(hi0) {
            let (mut y, mut e) = eval_normal(lo0, hi0);
            loop {
                if i + 16 > n {
                    let (olo, ohi, bad) = pack_root(y, e);
                    commit(
                        out.as_mut_ptr().add(i),
                        a.as_ptr().add(i),
                        olo,
                        ohi,
                        bad,
                        streaming,
                    );
                    i += 8;
                    break;
                }
                if prefetch && i + 64 < n {
                    _mm_prefetch(a.as_ptr().add(i + 64).cast::<i8>(), _MM_HINT_T0);
                }
                let (lo1, hi1) = super::load8(a.as_ptr().add(i + 8));
                if !all_normal(hi1) {
                    let (olo, ohi, bad) = pack_root(y, e);
                    commit(
                        out.as_mut_ptr().add(i),
                        a.as_ptr().add(i),
                        olo,
                        ohi,
                        bad,
                        streaming,
                    );
                    i += 8;
                    break;
                }
                let (y1, e1) = eval_normal(lo1, hi1);
                let (olo, ohi, bad) = pack_root(y, e);
                commit(
                    out.as_mut_ptr().add(i),
                    a.as_ptr().add(i),
                    olo,
                    ohi,
                    bad,
                    streaming,
                );
                y = y1;
                e = e1;
                i += 8;
            }
        }
    }
    while i + 8 <= n {
        if prefetch && i + 64 < n {
            _mm_prefetch(a.as_ptr().add(i + 64).cast::<i8>(), _MM_HINT_T0);
        }
        let (lo, hi) = super::load8(a.as_ptr().add(i));
        if all_normal(hi) {
            let (y, e) = eval_normal(lo, hi);
            let (olo, ohi, bad) = pack_root(y, e);
            commit(
                out.as_mut_ptr().add(i),
                a.as_ptr().add(i),
                olo,
                ohi,
                bad,
                streaming,
            );
            i += 8;
        } else if cd && all_subnormal(hi) {
            i = sqrt_sub_run(a, out, i, prefetch, streaming);
        } else {
            sqrt8_slow(a.as_ptr().add(i), out.as_mut_ptr().add(i), streaming);
            i += 8;
        }
    }
    if i < n {
        super::sqrt_avx2(&a[i..], &mut out[i..], false, streaming);
    } else if streaming {
        _mm_sfence();
    }
}

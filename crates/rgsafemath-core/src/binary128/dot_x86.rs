// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! AVX-512 product kernels for binary128.
//!
//! Unit-binade values keep a hidden bit at significand bit 112.
//! Eight columns share one broadcast row and one IFMA product.
//! Plain tiles round every fused multiply-add, in `k` order.
//! Exact tiles add the integer product and round once.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    unsafe_op_in_unsafe_fn
)]
// The IFMA kernels are chosen by runtime detection, which needs `std`.
// Without it only the scalar window helpers have callers.
#![cfg_attr(not(feature = "std"), allow(dead_code))]

use core::arch::x86_64::*;

use super::Binary128;
use super::round::{self, RoundMode, round_mag};
use super::u256::U256;

/// Unrounded unit-binade dot. Bit 0 has weight `2^-224`.
#[derive(Clone, Copy)]
pub(super) struct WideAcc {
    pub pos: [u64; 6],
    pub neg: [u64; 6],
    pub saw: bool,
}

impl WideAcc {
    const fn empty() -> Self {
        Self {
            pos: [0; 6],
            neg: [0; 6],
            saw: false,
        }
    }
}

/// True when every entry is a normal in the binade of 1, sign bit included.
pub(super) fn all_unit_binade(xs: &[Binary128]) -> bool {
    xs.iter()
        .all(|v| v.hi & 0x7fff_0000_0000_0000 == 0x3fff_0000_0000_0000)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub(super) fn ifma_ready() -> bool {
    std::is_x86_feature_detected!("avx512ifma")
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("avx512cd")
}

#[cfg(not(all(feature = "std", target_arch = "x86_64")))]
pub(super) fn ifma_ready() -> bool {
    false
}

/// Exact dot of unit-binade values. `None` when an entry is outside that binade
/// or the magnitude leaves 384 bits.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub(super) fn accum_unit(x: &[Binary128], y: &[Binary128]) -> Option<WideAcc> {
    if !ifma_ready() {
        return None;
    }
    unsafe { accum_unit_ifma(x, y) }
}

#[cfg(not(all(feature = "std", target_arch = "x86_64")))]
pub(super) fn accum_unit(_x: &[Binary128], _y: &[Binary128]) -> Option<WideAcc> {
    None
}

/// Eight exact dots. `packed` holds `k` groups of eight column entries.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub(super) fn accum_unit_packed(
    row: &[Binary128],
    packed: &[Binary128],
    k: usize,
) -> Option<[WideAcc; 8]> {
    if !ifma_ready() || packed.len() < k.saturating_mul(8) || row.len() < k {
        return None;
    }
    unsafe { accum_packed_ifma(row, packed, k) }
}

#[cfg(not(all(feature = "std", target_arch = "x86_64")))]
pub(super) fn accum_unit_packed(
    _row: &[Binary128],
    _packed: &[Binary128],
    _k: usize,
) -> Option<[WideAcc; 8]> {
    None
}

/// Plain tile. `b` is `k` groups of eight column entries.
/// `rows` holds up to four contiguous rows of length `k`.
/// Every entry is a positive normal in the binade of 1, and `k` is at most 1024.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub(super) fn tile_unit_plain(
    rows: [&[Binary128]; 4],
    b: &[Binary128],
    k: usize,
    nrows: usize,
) -> Option<[[Binary128; 8]; 4]> {
    if !ifma_ready() || k > 1024 || nrows == 0 || nrows > 4 {
        return None;
    }
    Some(unsafe { tile_unit_plain_ifma(rows, b, k, nrows) })
}

#[cfg(not(all(feature = "std", target_arch = "x86_64")))]
pub(super) fn tile_unit_plain(
    _rows: [&[Binary128]; 4],
    _b: &[Binary128],
    _k: usize,
    _nrows: usize,
) -> Option<[[Binary128; 8]; 4]> {
    None
}

/// Round a finished unit-binade window. Bit 0 has weight `2^-224`.
pub(super) fn round_wide(acc: WideAcc, mode: RoundMode) -> Binary128 {
    round_anchored(acc, -224, mode)
}

/// Round a finished window whose bit 0 has weight `2^anchor`.
pub(super) fn round_anchored(acc: WideAcc, anchor: i32, mode: RoundMode) -> Binary128 {
    if !acc.saw {
        return Binary128::ZERO;
    }
    let (sign, mag) = diff_mag(acc.pos, acc.neg);
    if mag.iter().all(|w| *w == 0) {
        return Binary128::ZERO;
    }
    let (kept, exp0, lost) = top_u256(mag, anchor);
    round_mag(sign, exp0, kept, lost, mode)
}

/// Exact dot whose product least-bits share one 384-bit window.
/// `anchor` is the weight of bit 0. `None` when a value is not a finite
/// normal or the products do not fit.
#[derive(Clone, Copy)]
pub(super) struct SpanAcc {
    pub acc: WideAcc,
    pub anchor: i32,
}

/// `ea + eb - 2 * bias - 224`, the weight of a normal product's least bit.
const PROD_LSB_BIAS: i32 = 32_990;
/// A 226-bit product shifted by this many bits still ends inside 384 bits.
const SPAN_LIMIT: i32 = 158;

#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub(super) fn accum_span(x: &[Binary128], y: &[Binary128]) -> Option<SpanAcc> {
    if !ifma_ready() {
        return None;
    }
    let n = x.len().min(y.len());
    let anchor = span_anchor(x, y, n)?;
    let acc = unsafe { accum_span_ifma(x, y, n, anchor)? };
    Some(SpanAcc { acc, anchor })
}

#[cfg(not(all(feature = "std", target_arch = "x86_64")))]
pub(super) fn accum_span(_x: &[Binary128], _y: &[Binary128]) -> Option<SpanAcc> {
    None
}

/// Eight exact dots. `packed` holds `k` groups of eight column entries.
/// Each column keeps its own anchor. `None` when any column leaves the window.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub(super) fn accum_span_packed(
    row: &[Binary128],
    packed: &[Binary128],
    k: usize,
) -> Option<[SpanAcc; 8]> {
    if !ifma_ready() {
        return None;
    }
    let anchors = span_anchors_packed(row, packed, k)?;
    unsafe { accum_span_packed_ifma(row, packed, k, anchors) }
}

#[cfg(not(all(feature = "std", target_arch = "x86_64")))]
pub(super) fn accum_span_packed(
    _row: &[Binary128],
    _packed: &[Binary128],
    _k: usize,
) -> Option<[SpanAcc; 8]> {
    None
}

fn normal_exp(v: Binary128) -> Option<i32> {
    let exp = ((v.hi >> 48) & 0x7fff) as i32;
    if exp == 0 || exp == 0x7fff {
        None
    } else {
        Some(exp)
    }
}

fn prod_lsb(a: Binary128, b: Binary128) -> Option<i32> {
    Some(normal_exp(a)? + normal_exp(b)? - PROD_LSB_BIAS)
}

fn span_anchor(x: &[Binary128], y: &[Binary128], n: usize) -> Option<i32> {
    if n == 0 {
        return None;
    }
    let mut min_l = i32::MAX;
    let mut max_l = i32::MIN;
    for i in 0..n {
        let lsb = prod_lsb(x[i], y[i])?;
        min_l = min_l.min(lsb);
        max_l = max_l.max(lsb);
        if max_l.saturating_sub(min_l) > SPAN_LIMIT {
            return None;
        }
    }
    Some(min_l)
}

/// `true` when a few lanes already show that the IFMA window cannot own the dot.
/// A `false` return still has to run the window, which rejects the rest of the vector.
pub(super) fn sample_span_exceeds(x: &[Binary128], y: &[Binary128]) -> bool {
    sample_span_above(x, y, SPAN_LIMIT)
}

/// `true` when a few lanes already leave the scalar 384-bit window.
/// The scalar window rejects a shift of 384 or more.
pub(super) fn sample_window_exceeds(x: &[Binary128], y: &[Binary128]) -> bool {
    sample_span_above(x, y, 383)
}

fn sample_span_above(x: &[Binary128], y: &[Binary128], limit: i32) -> bool {
    let n = x.len().min(y.len());
    if n == 0 {
        return true;
    }
    let mut min_l = i32::MAX;
    let mut max_l = i32::MIN;
    for i in [0, n / 3, (2 * n) / 3, n - 1] {
        let Some(lsb) = prod_lsb(x[i], y[i]) else {
            return true;
        };
        min_l = min_l.min(lsb);
        max_l = max_l.max(lsb);
        if max_l.saturating_sub(min_l) > limit {
            return true;
        }
    }
    false
}

/// Eight column-major columns of length `k`. `true` when a sample of `row`
/// already leaves one of those columns outside the IFMA window.
pub(super) fn columns_span_exceeds(row: &[Binary128], columns: &[Binary128], k: usize) -> bool {
    if k == 0 || row.len() < k || columns.len() < k.saturating_mul(8) {
        return true;
    }
    let mut min_l = [i32::MAX; 8];
    let mut max_l = [i32::MIN; 8];
    for p in [0, k / 3, (2 * k) / 3, k - 1] {
        let Some(ea) = normal_exp(row[p]) else {
            return true;
        };
        for lane in 0..8 {
            let Some(eb) = normal_exp(columns[lane * k + p]) else {
                return true;
            };
            let lsb = ea + eb - PROD_LSB_BIAS;
            min_l[lane] = min_l[lane].min(lsb);
            max_l[lane] = max_l[lane].max(lsb);
            if max_l[lane].saturating_sub(min_l[lane]) > SPAN_LIMIT {
                return true;
            }
        }
    }
    false
}

fn span_anchors_packed(row: &[Binary128], packed: &[Binary128], k: usize) -> Option<[i32; 8]> {
    if k == 0 || row.len() < k || packed.len() < k.saturating_mul(8) {
        return None;
    }
    let mut min_l = [i32::MAX; 8];
    let mut max_l = [i32::MIN; 8];
    for p in 0..k {
        let ea = normal_exp(row[p])?;
        for lane in 0..8 {
            let eb = normal_exp(packed[p * 8 + lane])?;
            let lsb = ea + eb - PROD_LSB_BIAS;
            min_l[lane] = min_l[lane].min(lsb);
            max_l[lane] = max_l[lane].max(lsb);
            if max_l[lane].saturating_sub(min_l[lane]) > SPAN_LIMIT {
                return None;
            }
        }
    }
    Some(min_l)
}

fn add_scalar_shifted(acc: &mut [u64; 6], prod: [u64; 4], shift: u32) -> bool {
    if shift > SPAN_LIMIT as u32 {
        return false;
    }
    let words = (shift / 64) as usize;
    let bits = shift % 64;
    let mut src = [0u64; 5];
    if bits == 0 {
        src[0] = prod[0];
        src[1] = prod[1];
        src[2] = prod[2];
        src[3] = prod[3];
    } else {
        let down = 64 - bits;
        src[0] = prod[0] << bits;
        src[1] = (prod[0] >> down) | (prod[1] << bits);
        src[2] = (prod[1] >> down) | (prod[2] << bits);
        src[3] = (prod[2] >> down) | (prod[3] << bits);
        src[4] = prod[3] >> down;
    }
    if words == 2 && src[4] != 0 {
        return false;
    }
    let mut carry = 0u64;
    for dest in 0..6 {
        let limb = if dest >= words && dest - words < 5 {
            src[dest - words]
        } else {
            0
        };
        let (sum, c1) = acc[dest].overflowing_add(limb);
        let (sum, c2) = sum.overflowing_add(carry);
        acc[dest] = sum;
        carry = u64::from(c1) + u64::from(c2);
    }
    carry == 0
}

fn diff_mag(pos: [u64; 6], neg: [u64; 6]) -> (u32, [u64; 6]) {
    let sign = if cmp6(pos, neg) == core::cmp::Ordering::Less {
        1
    } else {
        0
    };
    let (mag, _) = if sign == 0 {
        sub6(pos, neg)
    } else {
        sub6(neg, pos)
    };
    (sign, mag)
}

fn cmp6(a: [u64; 6], b: [u64; 6]) -> core::cmp::Ordering {
    for i in (0..6).rev() {
        match a[i].cmp(&b[i]) {
            core::cmp::Ordering::Equal => {}
            order => return order,
        }
    }
    core::cmp::Ordering::Equal
}

fn sub6(a: [u64; 6], b: [u64; 6]) -> ([u64; 6], bool) {
    let mut out = [0u64; 6];
    let mut borrow = 0u64;
    for i in 0..6 {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = u64::from(b1) + u64::from(b2);
    }
    (out, borrow != 0)
}

/// Leading 256 bits, the exponent of that word's bit 0, and a sticky tail.
fn top_u256(mag: [u64; 6], exp0: i32) -> (U256, i32, bool) {
    let msb = msb6(mag).unwrap_or(0);
    if msb <= 255 {
        return (
            U256 {
                lo: (mag[0] as u128) | ((mag[1] as u128) << 64),
                hi: (mag[2] as u128) | ((mag[3] as u128) << 64),
            },
            exp0,
            mag[4] != 0 || mag[5] != 0,
        );
    }
    let shift = msb - 255;
    let (kept, sticky) = shr6(mag, shift);
    (
        U256 {
            lo: (kept[0] as u128) | ((kept[1] as u128) << 64),
            hi: (kept[2] as u128) | ((kept[3] as u128) << 64),
        },
        exp0 + shift as i32,
        sticky || kept[4] != 0 || kept[5] != 0,
    )
}

fn msb6(mag: [u64; 6]) -> Option<u32> {
    for i in (0..6).rev() {
        if mag[i] != 0 {
            return Some(i as u32 * 64 + 63 - mag[i].leading_zeros());
        }
    }
    None
}

fn shr6(mag: [u64; 6], shift: u32) -> ([u64; 6], bool) {
    if shift == 0 {
        return (mag, false);
    }
    if shift >= 384 {
        let sticky = mag.iter().any(|word| *word != 0);
        return ([0; 6], sticky);
    }
    let words = (shift / 64) as usize;
    let bits = shift % 64;
    let mut sticky = mag[..words].iter().any(|word| *word != 0);
    if bits != 0 && mag[words] & ((1u64 << bits) - 1) != 0 {
        sticky = true;
    }
    let mut out = [0u64; 6];
    if bits == 0 {
        out[..6 - words].copy_from_slice(&mag[words..6]);
    } else {
        let down = 64 - bits;
        for i in 0..(6 - words) {
            let src = i + words;
            let lo = mag[src] >> bits;
            let hi = if src + 1 < 6 { mag[src + 1] << down } else { 0 };
            out[i] = lo | hi;
        }
    }
    (out, sticky)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512cd,avx512dq,avx512ifma")]
unsafe fn accum_unit_ifma(x: &[Binary128], y: &[Binary128]) -> Option<WideAcc> {
    let n = x.len().min(y.len());
    let mut pos = [zero8(); 6];
    let mut neg = [zero8(); 6];
    let mut i = 0;
    while i + 8 <= n {
        let (xp0, xp1, xp2, xp3, xsign, xok) = load8(x.as_ptr().add(i));
        let (yp0, yp1, yp2, yp3, ysign, yok) = load8(y.as_ptr().add(i));
        if xok != 0xff || yok != 0xff {
            return None;
        }
        let (p0, p1, p2, p3) = mul8(xp0, xp1, xp2, xp3, yp0, yp1, yp2, yp3);
        let sign = _mm512_movepi64_mask(_mm512_xor_si512(xsign, ysign));
        add_signed(&mut pos, &mut neg, p0, p1, p2, p3, sign)?;
        i += 8;
    }
    let mut acc = WideAcc::empty();
    acc.pos = fold8(pos)?;
    acc.neg = fold8(neg)?;
    acc.saw = n >= 8;
    while i < n {
        if !unit_ok(x[i]) || !unit_ok(y[i]) {
            return None;
        }
        let prod = mul_scalar(x[i], y[i]);
        let neg_prod = ((x[i].hi ^ y[i].hi) >> 63) == 1;
        if !add_scalar(if neg_prod { &mut acc.neg } else { &mut acc.pos }, prod) {
            return None;
        }
        acc.saw = true;
        i += 1;
    }
    Some(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512cd,avx512dq,avx512ifma")]
unsafe fn accum_span_ifma(
    x: &[Binary128],
    y: &[Binary128],
    n: usize,
    anchor: i32,
) -> Option<WideAcc> {
    let mut pos = [zero8(); 6];
    let mut neg = [zero8(); 6];
    let anchor_v = _mm512_set1_epi64(i64::from(anchor));
    let mut i = 0;
    while i + 8 <= n {
        let (xp0, xp1, _, _, xsign, xexp, xok) = load_normal8(x.as_ptr().add(i));
        let (yp0, yp1, _, _, ysign, yexp, yok) = load_normal8(y.as_ptr().add(i));
        if xok != 0xff || yok != 0xff {
            return None;
        }
        let (p0, p1, p2, p3) = mul8(xp0, xp1, zero8(), zero8(), yp0, yp1, zero8(), zero8());
        let sign = _mm512_movepi64_mask(_mm512_xor_si512(xsign, ysign));
        let lsb = _mm512_sub_epi64(
            _mm512_add_epi64(xexp, yexp),
            _mm512_set1_epi64(i64::from(PROD_LSB_BIAS)),
        );
        let shift = _mm512_sub_epi64(lsb, anchor_v);
        add_shifted(&mut pos, &mut neg, p0, p1, p2, p3, shift, sign)?;
        i += 8;
    }
    let mut acc = WideAcc::empty();
    acc.pos = fold8(pos)?;
    acc.neg = fold8(neg)?;
    acc.saw = i != 0;
    while i < n {
        let lsb = prod_lsb(x[i], y[i])?;
        let shift = lsb.checked_sub(anchor)?;
        if shift < 0 {
            return None;
        }
        let prod = mul_scalar(x[i], y[i]);
        let slot = if ((x[i].hi ^ y[i].hi) >> 63) == 1 {
            &mut acc.neg
        } else {
            &mut acc.pos
        };
        if !add_scalar_shifted(slot, prod, shift as u32) {
            return None;
        }
        acc.saw = true;
        i += 1;
    }
    Some(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512cd,avx512dq,avx512ifma")]
unsafe fn accum_span_packed_ifma(
    row: &[Binary128],
    packed: &[Binary128],
    k: usize,
    anchors: [i32; 8],
) -> Option<[SpanAcc; 8]> {
    let mut pos = [zero8(); 6];
    let mut neg = [zero8(); 6];
    let anchor_v = _mm512_set_epi64(
        i64::from(anchors[7]),
        i64::from(anchors[6]),
        i64::from(anchors[5]),
        i64::from(anchors[4]),
        i64::from(anchors[3]),
        i64::from(anchors[2]),
        i64::from(anchors[1]),
        i64::from(anchors[0]),
    );
    for p in 0..k {
        let (bp0, bp1, _, _, bsign, bexp, bok) = load_normal8(packed.as_ptr().add(p * 8));
        if bok != 0xff {
            return None;
        }
        let (ap0, ap1, _, _) = splat_sig(row[p]);
        let (q0, q1, q2, q3) = mul8(ap0, ap1, zero8(), zero8(), bp0, bp1, zero8(), zero8());
        let row_neg = _mm512_set1_epi64(((row[p].hi >> 63) as i64).wrapping_neg());
        let sign = _mm512_movepi64_mask(_mm512_xor_si512(bsign, row_neg));
        let aexp = _mm512_set1_epi64(i64::from(normal_exp(row[p])?));
        let lsb = _mm512_sub_epi64(
            _mm512_add_epi64(aexp, bexp),
            _mm512_set1_epi64(i64::from(PROD_LSB_BIAS)),
        );
        let shift = _mm512_sub_epi64(lsb, anchor_v);
        add_shifted(&mut pos, &mut neg, q0, q1, q2, q3, shift, sign)?;
    }
    let lanes = lanes_to_wide(pos, neg, k != 0)?;
    let mut out = [SpanAcc {
        acc: WideAcc::empty(),
        anchor: 0,
    }; 8];
    for lane in 0..8 {
        out[lane] = SpanAcc {
            acc: lanes[lane],
            anchor: anchors[lane],
        };
    }
    Some(out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn add_shifted(
    pos: &mut [__m512i; 6],
    neg: &mut [__m512i; 6],
    p0: __m512i,
    p1: __m512i,
    p2: __m512i,
    p3: __m512i,
    shift: __m512i,
    sign: __mmask8,
) -> Option<()> {
    let zero = zero8();
    let neg_shift = _mm512_movepi64_mask(shift);
    let too_far = _mm512_cmp_epu64_mask(
        _mm512_set1_epi64(i64::from(SPAN_LIMIT)),
        shift,
        _MM_CMPINT_LT,
    );
    if neg_shift != 0 || too_far != 0 {
        return None;
    }
    let bits = _mm512_and_si512(shift, _mm512_set1_epi64(63));
    let words = _mm512_srli_epi64(shift, 6);
    let inv = _mm512_and_si512(_mm512_sub_epi64(zero, bits), _mm512_set1_epi64(63));
    let nz = _mm512_cmp_epu64_mask(bits, zero, _MM_CMPINT_NE);
    let nz_mask = _mm512_maskz_mov_epi64(nz, _mm512_set1_epi64(-1));
    let s0 = _mm512_sllv_epi64(p0, bits);
    let s1 = _mm512_or_si512(
        _mm512_sllv_epi64(p1, bits),
        _mm512_and_si512(_mm512_srlv_epi64(p0, inv), nz_mask),
    );
    let s2 = _mm512_or_si512(
        _mm512_sllv_epi64(p2, bits),
        _mm512_and_si512(_mm512_srlv_epi64(p1, inv), nz_mask),
    );
    let s3 = _mm512_or_si512(
        _mm512_sllv_epi64(p3, bits),
        _mm512_and_si512(_mm512_srlv_epi64(p2, inv), nz_mask),
    );
    let s4 = _mm512_and_si512(_mm512_srlv_epi64(p3, inv), nz_mask);
    // A narrow product shifts by less than one 64-bit word.
    // Those five words already sit on word 0, so the blend is skipped.
    if _mm512_cmp_epu64_mask(words, zero, _MM_CMPINT_NE) == 0 {
        let placed = [s0, s1, s2, s3, s4, zero];
        return add_signed6(pos, neg, placed, sign);
    }
    let spilled = _mm512_cmpeq_epi64_mask(words, _mm512_set1_epi64(2))
        & _mm512_cmp_epu64_mask(s4, zero, _MM_CMPINT_NE);
    if spilled != 0 {
        return None;
    }
    let placed = place_words([s0, s1, s2, s3, s4], words);
    add_signed6(pos, neg, placed, sign)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn place_words(src: [__m512i; 5], words: __m512i) -> [__m512i; 6] {
    let zero = zero8();
    let one = _mm512_set1_epi64(1);
    let two = _mm512_set1_epi64(2);
    let m0 = _mm512_cmpeq_epi64_mask(words, zero);
    let m1 = _mm512_cmpeq_epi64_mask(words, one);
    let m2 = _mm512_cmpeq_epi64_mask(words, two);
    let mut out = [zero; 6];
    for dest in 0..6 {
        let w0 = if dest < 5 { src[dest] } else { zero };
        let w1 = if dest == 0 { zero } else { src[dest - 1] };
        let w2 = if dest < 2 { zero } else { src[dest - 2] };
        let mixed = _mm512_mask_blend_epi64(m1, _mm512_mask_blend_epi64(m2, zero, w2), w1);
        out[dest] = _mm512_mask_blend_epi64(m0, mixed, w0);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn add_signed6(
    pos: &mut [__m512i; 6],
    neg: &mut [__m512i; 6],
    src: [__m512i; 6],
    sign: __mmask8,
) -> Option<()> {
    let mut pos_src = [zero8(); 6];
    let mut neg_src = [zero8(); 6];
    for i in 0..6 {
        pos_src[i] = _mm512_maskz_mov_epi64(!sign, src[i]);
        neg_src[i] = _mm512_maskz_mov_epi64(sign, src[i]);
    }
    add_side(pos, pos_src)?;
    add_side(neg, neg_src)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn add_side(acc: &mut [__m512i; 6], src: [__m512i; 6]) -> Option<()> {
    let mut carry = zero8();
    for i in 0..6 {
        let (w, c) = adc(acc[i], src[i], carry);
        acc[i] = w;
        carry = c;
    }
    if _mm512_cmp_epu64_mask(carry, zero8(), _MM_CMPINT_NE) != 0 {
        None
    } else {
        Some(())
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn load_normal8(
    p: *const Binary128,
) -> (
    __m512i,
    __m512i,
    __m512i,
    __m512i,
    __m512i,
    __m512i,
    __mmask8,
) {
    let raw0 = _mm512_loadu_si512(p.cast::<__m512i>());
    let raw1 = _mm512_loadu_si512(p.add(4).cast::<__m512i>());
    let lo_idx = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    let hi_idx = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    let lo = _mm512_permutex2var_epi64(raw0, lo_idx, raw1);
    let hi = _mm512_permutex2var_epi64(raw0, hi_idx, raw1);
    let frac = _mm512_set1_epi64(0x0000_ffff_ffff_ffffu64 as i64);
    let hidden = _mm512_set1_epi64(1i64 << 48);
    let high = _mm512_or_si512(_mm512_and_si512(hi, frac), hidden);
    let exp = _mm512_srli_epi64(
        _mm512_and_si512(hi, _mm512_set1_epi64(0x7fff_0000_0000_0000u64 as i64)),
        48,
    );
    let zero_exp = _mm512_cmpeq_epi64_mask(exp, zero8());
    let special = _mm512_cmpeq_epi64_mask(exp, _mm512_set1_epi64(0x7fff));
    let ok = !(zero_exp | special);
    let sign = _mm512_srai_epi64(hi, 63);
    (lo, high, zero8(), zero8(), sign, exp, ok)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512cd,avx512dq,avx512ifma")]
unsafe fn accum_packed_ifma(
    row: &[Binary128],
    packed: &[Binary128],
    k: usize,
) -> Option<[WideAcc; 8]> {
    let mut pos = [zero8(); 6];
    let mut neg = [zero8(); 6];
    for p in 0..k {
        if !unit_ok(row[p]) {
            return None;
        }
        let (bp0, bp1, bp2, bp3, bsign, bok) = load8(packed.as_ptr().add(p * 8));
        if bok != 0xff {
            return None;
        }
        let (ap0, ap1, ap2, ap3) = splat_sig(row[p]);
        let (p0, p1, p2, p3) = mul8(ap0, ap1, ap2, ap3, bp0, bp1, bp2, bp3);
        let row_neg = _mm512_set1_epi64(((row[p].hi >> 63) as i64).wrapping_neg());
        let mask = _mm512_movepi64_mask(_mm512_xor_si512(bsign, row_neg));
        add_signed(&mut pos, &mut neg, p0, p1, p2, p3, mask)?;
    }
    lanes_to_wide(pos, neg, k != 0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn lanes_to_wide(pos: [__m512i; 6], neg: [__m512i; 6], saw: bool) -> Option<[WideAcc; 8]> {
    let pos_l = store6(pos);
    let neg_l = store6(neg);
    let mut out = [WideAcc::empty(); 8];
    for lane in 0..8 {
        for w in 0..6 {
            out[lane].pos[w] = pos_l[w][lane];
            out[lane].neg[w] = neg_l[w][lane];
        }
        out[lane].saw = saw;
    }
    Some(out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512cd,avx512dq,avx512ifma")]
unsafe fn tile_unit_plain_ifma(
    rows: [&[Binary128]; 4],
    b: &[Binary128],
    k: usize,
    nrows: usize,
) -> [[Binary128; 8]; 4] {
    let mut exp = [zero8(); 4];
    let mut sig0 = [zero8(); 4];
    let mut sig1 = [zero8(); 4];
    let mut live = [zero8(); 4];
    for p in 0..k {
        let (bp0, bp1, bp2, bp3, _, _) = load8(b.as_ptr().add(p * 8));
        for r in 0..nrows {
            let (ap0, ap1, ap2, ap3) = splat_sig(rows[r][p]);
            let (q0, q1, q2, q3) = mul8(ap0, ap1, ap2, ap3, bp0, bp1, bp2, bp3);
            let started = _mm512_movepi64_mask(live[r]);
            let old_e = exp[r];
            let old_s0 = sig0[r];
            let old_s1 = sig1[r];
            let (e2, s0, s1) = fma_unit(old_e, old_s0, old_s1, q0, q1, q2, q3, started);
            // A unit product is in `[1, 4)`. While the accumulator is still in
            // `[1, 2)`, a product in `[2, 4)` is the larger operand. The fast
            // add assumes the accumulator is at least as large, so those lanes
            // take the scalar fused multiply-add.
            let top = _mm512_and_si512(_mm512_srli_epi64(q3, 33), _mm512_set1_epi64(1));
            let fix = _mm512_cmpgt_epi64_mask(top, old_e) & started;
            if fix == 0 {
                exp[r] = e2;
                sig0[r] = s0;
                sig1[r] = s1;
            } else {
                let mut ee = store_u64(e2);
                let mut ss0 = store_u64(s0);
                let mut ss1 = store_u64(s1);
                let oe = store_u64(old_e);
                let os0 = store_u64(old_s0);
                let os1 = store_u64(old_s1);
                for lane in 0..8 {
                    if fix & (1u8 << lane) == 0 {
                        continue;
                    }
                    let sig = (os0[lane] as u128) | ((os1[lane] as u128) << 64);
                    let acc = round::pack_normal(0, oe[lane] as i32, sig);
                    let got = rows[r][p].fma(*b.as_ptr().add(p * 8 + lane), acc);
                    ee[lane] = (((got.hi >> 48) & 0x7fff) as i64 - 16383) as u64;
                    ss0[lane] = got.lo;
                    ss1[lane] = (got.hi & 0x0000_ffff_ffff_ffff) | (1u64 << 48);
                }
                exp[r] = _mm512_loadu_si512(ee.as_ptr().cast());
                sig0[r] = _mm512_loadu_si512(ss0.as_ptr().cast());
                sig1[r] = _mm512_loadu_si512(ss1.as_ptr().cast());
            }
            live[r] = _mm512_set1_epi64(-1);
        }
    }
    let mut out = [[Binary128::ZERO; 8]; 4];
    for r in 0..nrows {
        let e = store_u64(exp[r]);
        let a = store_u64(sig0[r]);
        let c = store_u64(sig1[r]);
        let on = store_u64(live[r]);
        for lane in 0..8 {
            if on[lane] == 0 {
                continue;
            }
            let sig = (a[lane] as u128) | ((c[lane] as u128) << 64);
            out[r][lane] = round::pack_normal(0, e[lane] as i32, sig);
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
unsafe fn fma_unit(
    exp: __m512i,
    sig0: __m512i,
    sig1: __m512i,
    p0: __m512i,
    p1: __m512i,
    p2: __m512i,
    p3: __m512i,
    started: __mmask8,
) -> (__m512i, __m512i, __m512i) {
    let first = round_unit(p0, p1, p2, p3);
    let next = add_unit(exp, sig0, sig1, p0, p1, p2, p3);
    (
        _mm512_mask_blend_epi64(started, first.0, next.0),
        _mm512_mask_blend_epi64(started, first.1, next.1),
        _mm512_mask_blend_epi64(started, first.2, next.2),
    )
}

/// Round one unit product. The leading bit sits at index 224 or 225.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
unsafe fn round_unit(
    p0: __m512i,
    p1: __m512i,
    p2: __m512i,
    p3: __m512i,
) -> (__m512i, __m512i, __m512i) {
    let bit225 = _mm512_and_si512(_mm512_srli_epi64(p3, 33), _mm512_set1_epi64(1));
    let msb = _mm512_add_epi64(_mm512_set1_epi64(224), bit225);
    let shift = _mm512_sub_epi64(msb, _mm512_set1_epi64(176));
    let (low, high, round_bit, sticky) = align_add(p0, p1, p2, p3, shift);
    finish_unit(bit225, low, high, round_bit, sticky)
}

/// Add a later unit product. `exp + 48` is the alignment, for `exp` in `0..=15`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
unsafe fn add_unit(
    exp: __m512i,
    sig0: __m512i,
    sig1: __m512i,
    p0: __m512i,
    p1: __m512i,
    p2: __m512i,
    p3: __m512i,
) -> (__m512i, __m512i, __m512i) {
    let shift = _mm512_add_epi64(exp, _mm512_set1_epi64(48));
    let (low, high, round_bit, sticky) = align_add(p0, p1, p2, p3, shift);
    let (sig0, carry) = adc(sig0, low, zero8());
    let (sig1, _) = adc(sig1, high, carry);
    // The incoming significand already holds its hidden bit in `sig1`.
    finish_unit(exp, sig0, sig1, round_bit, sticky)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn align_add(
    p0: __m512i,
    p1: __m512i,
    p2: __m512i,
    p3: __m512i,
    shift: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    let one = _mm512_set1_epi64(1);
    let sh_hi = _mm512_sub_epi64(_mm512_set1_epi64(64), shift);
    let below = _mm512_sub_epi64(shift, one);
    let low = _mm512_or_si512(_mm512_srlv_epi64(p1, shift), _mm512_sllv_epi64(p2, sh_hi));
    let high = _mm512_or_si512(_mm512_srlv_epi64(p2, shift), _mm512_sllv_epi64(p3, sh_hi));
    let round_bit = _mm512_and_si512(_mm512_srlv_epi64(p1, below), one);
    let mask = _mm512_sub_epi64(_mm512_sllv_epi64(one, below), one);
    let low_sticky = _mm512_and_si512(p1, mask);
    let sticky_m = _mm512_cmp_epu64_mask(p0, zero8(), _MM_CMPINT_NE)
        | _mm512_cmp_epu64_mask(low_sticky, zero8(), _MM_CMPINT_NE);
    let sticky = _mm512_maskz_set1_epi64(sticky_m, 1);
    (low, high, round_bit, sticky)
}

/// One renormalisation, then the tie-to-even step, then one more if the tie grew.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn finish_unit(
    exp: __m512i,
    mut sig0: __m512i,
    mut sig1: __m512i,
    mut round_bit: __m512i,
    mut sticky: __m512i,
) -> (__m512i, __m512i, __m512i) {
    let grown = _mm512_cmp_epu64_mask(sig1, _mm512_set1_epi64(1 << 49), _MM_CMPINT_NLT);
    if grown != 0 {
        let dropped = _mm512_and_si512(sig0, _mm512_set1_epi64(1));
        let (n0, n1, ne) = renorm(sig0, sig1, exp);
        sig0 = _mm512_mask_blend_epi64(grown, sig0, n0);
        sig1 = _mm512_mask_blend_epi64(grown, sig1, n1);
        let exp_b = _mm512_mask_blend_epi64(grown, exp, ne);
        let sticky_b = _mm512_or_si512(sticky, round_bit);
        sticky = _mm512_mask_blend_epi64(grown, sticky, sticky_b);
        round_bit = _mm512_mask_blend_epi64(grown, round_bit, dropped);
        return finish_round(exp_b, sig0, sig1, round_bit, sticky);
    }
    finish_round(exp, sig0, sig1, round_bit, sticky)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn finish_round(
    exp: __m512i,
    sig0: __m512i,
    sig1: __m512i,
    round_bit: __m512i,
    sticky: __m512i,
) -> (__m512i, __m512i, __m512i) {
    let odd = _mm512_and_si512(sig0, _mm512_set1_epi64(1));
    let want = _mm512_and_si512(round_bit, _mm512_or_si512(sticky, odd));
    let bump = _mm512_cmp_epu64_mask(want, zero8(), _MM_CMPINT_NE);
    let (sig0, carry) = adc(sig0, _mm512_maskz_set1_epi64(bump, 1), zero8());
    let (sig1, _) = adc(sig1, zero8(), carry);
    let grown = _mm512_cmp_epu64_mask(sig1, _mm512_set1_epi64(1 << 49), _MM_CMPINT_NLT);
    let (n0, n1, ne) = renorm(sig0, sig1, exp);
    (
        _mm512_mask_blend_epi64(grown, exp, ne),
        _mm512_mask_blend_epi64(grown, sig0, n0),
        _mm512_mask_blend_epi64(grown, sig1, n1),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn renorm(sig0: __m512i, sig1: __m512i, exp: __m512i) -> (__m512i, __m512i, __m512i) {
    let n0 = _mm512_or_si512(_mm512_srli_epi64(sig0, 1), _mm512_slli_epi64(sig1, 63));
    let n1 = _mm512_and_si512(_mm512_srli_epi64(sig1, 1), _mm512_set1_epi64((1 << 49) - 1));
    let ne = _mm512_add_epi64(exp, _mm512_set1_epi64(1));
    (n0, n1, ne)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn mul8(
    a0: __m512i,
    a1: __m512i,
    a2: __m512i,
    a3: __m512i,
    b0: __m512i,
    b1: __m512i,
    b2: __m512i,
    b3: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    // `a0`/`b0` are 64-bit low limbs. The high limb still carries the hidden bit
    // at bit 48, matching `mul_unit`.
    let (p0, p1, p2, p3) = mul_u128(a0, a1, b0, b1);
    let _ = (a2, a3, b2, b3);
    (p0, p1, p2, p3)
}

/// 64-by-64 to 128, four partials, schoolbook. This is the `mul_unit` product.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
unsafe fn mul_u128(
    alo: __m512i,
    ahi: __m512i,
    blo: __m512i,
    bhi: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    // IFMA covers 52-bit chunks. Split each 64-bit limb into 52 and the top 12.
    let mask52 = _mm512_set1_epi64((1i64 << 52) - 1);
    let a0 = _mm512_and_si512(alo, mask52);
    let a1 = _mm512_or_si512(
        _mm512_srli_epi64(alo, 52),
        _mm512_slli_epi64(
            _mm512_and_si512(ahi, _mm512_set1_epi64((1i64 << 40) - 1)),
            12,
        ),
    );
    let a2 = _mm512_and_si512(_mm512_srli_epi64(ahi, 40), _mm512_set1_epi64(0x1ff));
    let b0 = _mm512_and_si512(blo, mask52);
    let b1 = _mm512_or_si512(
        _mm512_srli_epi64(blo, 52),
        _mm512_slli_epi64(
            _mm512_and_si512(bhi, _mm512_set1_epi64((1i64 << 40) - 1)),
            12,
        ),
    );
    let b2 = _mm512_and_si512(_mm512_srli_epi64(bhi, 40), _mm512_set1_epi64(0x1ff));
    let (l0, l1, l2, l3, l4, l5) = school_52(a0, a1, a2, b0, b1, b2);
    pack_52(l0, l1, l2, l3, l4, l5)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn school_52(
    a0: __m512i,
    a1: __m512i,
    a2: __m512i,
    b0: __m512i,
    b1: __m512i,
    b2: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i, __m512i, __m512i) {
    let (p00l, p00h) = part(a0, b0);
    let (p01l, p01h) = part(a0, b1);
    let (p02l, p02h) = part(a0, b2);
    let (p10l, p10h) = part(a1, b0);
    let (p11l, p11h) = part(a1, b1);
    let (p12l, p12h) = part(a1, b2);
    let (p20l, p20h) = part(a2, b0);
    let (p21l, p21h) = part(a2, b1);
    let (p22l, p22h) = part(a2, b2);
    let l0 = p00l;
    let l1 = _mm512_add_epi64(_mm512_add_epi64(p00h, p01l), p10l);
    let l2 = add4(p01h, p10h, p11l, _mm512_add_epi64(p02l, p20l));
    let l3 = add4(p11h, p02h, p20h, _mm512_add_epi64(p12l, p21l));
    let l4 = _mm512_add_epi64(_mm512_add_epi64(p12h, p21h), p22l);
    let l5 = p22h;
    (l0, l1, l2, l3, l4, l5)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn part(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    let z = zero8();
    (
        _mm512_madd52lo_epu64(z, a, b),
        _mm512_madd52hi_epu64(z, a, b),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn add4(a: __m512i, b: __m512i, c: __m512i, d: __m512i) -> __m512i {
    _mm512_add_epi64(_mm512_add_epi64(a, b), _mm512_add_epi64(c, d))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn pack_52(
    l0: __m512i,
    l1: __m512i,
    l2: __m512i,
    l3: __m512i,
    l4: __m512i,
    l5: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    let mask = _mm512_set1_epi64((1i64 << 52) - 1);
    let d0 = _mm512_and_si512(l0, mask);
    let c = _mm512_srli_epi64(l0, 52);
    let t = _mm512_add_epi64(l1, c);
    let d1 = _mm512_and_si512(t, mask);
    let c = _mm512_srli_epi64(t, 52);
    let t = _mm512_add_epi64(l2, c);
    let d2 = _mm512_and_si512(t, mask);
    let c = _mm512_srli_epi64(t, 52);
    let t = _mm512_add_epi64(l3, c);
    let d3 = _mm512_and_si512(t, mask);
    let c = _mm512_srli_epi64(t, 52);
    let t = _mm512_add_epi64(l4, c);
    let d4 = _mm512_and_si512(t, mask);
    let c = _mm512_srli_epi64(t, 52);
    let _d5 = _mm512_add_epi64(l5, c);
    let p0 = _mm512_or_si512(d0, _mm512_slli_epi64(d1, 52));
    let p1 = _mm512_or_si512(_mm512_srli_epi64(d1, 12), _mm512_slli_epi64(d2, 40));
    let p2 = _mm512_or_si512(_mm512_srli_epi64(d2, 24), _mm512_slli_epi64(d3, 28));
    let p3 = _mm512_or_si512(_mm512_srli_epi64(d3, 36), _mm512_slli_epi64(d4, 16));
    (p0, p1, p2, p3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn adc(a: __m512i, b: __m512i, carry: __m512i) -> (__m512i, __m512i) {
    let sum1 = _mm512_add_epi64(a, b);
    let c1 = _mm512_cmp_epu64_mask(sum1, a, _MM_CMPINT_LT);
    let sum2 = _mm512_add_epi64(sum1, carry);
    let c2 = _mm512_cmp_epu64_mask(sum2, sum1, _MM_CMPINT_LT);
    let out = _mm512_add_epi64(
        _mm512_maskz_set1_epi64(c1, 1),
        _mm512_maskz_set1_epi64(c2, 1),
    );
    (sum2, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn add_signed(
    pos: &mut [__m512i; 6],
    neg: &mut [__m512i; 6],
    p0: __m512i,
    p1: __m512i,
    p2: __m512i,
    p3: __m512i,
    sign: __mmask8,
) -> Option<()> {
    let zp = _mm512_maskz_mov_epi64(!sign, p0);
    let zn = _mm512_maskz_mov_epi64(sign, p0);
    let (w, c) = adc(pos[0], zp, zero8());
    pos[0] = w;
    let mut carry = c;
    for i in 1..4 {
        let src = [p1, p2, p3][i - 1];
        let src = _mm512_maskz_mov_epi64(!sign, src);
        let (w, c) = adc(pos[i], src, carry);
        pos[i] = w;
        carry = c;
    }
    for i in 4..6 {
        let (w, c) = adc(pos[i], zero8(), carry);
        pos[i] = w;
        carry = c;
    }
    if _mm512_cmp_epu64_mask(carry, zero8(), _MM_CMPINT_NE) != 0 {
        return None;
    }
    let (w, c) = adc(neg[0], zn, zero8());
    neg[0] = w;
    carry = c;
    for i in 1..4 {
        let src = [p1, p2, p3][i - 1];
        let src = _mm512_maskz_mov_epi64(sign, src);
        let (w, c) = adc(neg[i], src, carry);
        neg[i] = w;
        carry = c;
    }
    for i in 4..6 {
        let (w, c) = adc(neg[i], zero8(), carry);
        neg[i] = w;
        carry = c;
    }
    if _mm512_cmp_epu64_mask(carry, zero8(), _MM_CMPINT_NE) != 0 {
        return None;
    }
    Some(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn fold8(v: [__m512i; 6]) -> Option<[u64; 6]> {
    let lanes = store6(v);
    let mut acc = [0u64; 6];
    for lane in 0..8 {
        let mut carry = 0u64;
        for w in 0..6 {
            let (s1, c1) = acc[w].overflowing_add(lanes[w][lane]);
            let (s2, c2) = s1.overflowing_add(carry);
            acc[w] = s2;
            carry = u64::from(c1) + u64::from(c2);
        }
        if carry != 0 {
            return None;
        }
    }
    Some(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn load8(p: *const Binary128) -> (__m512i, __m512i, __m512i, __m512i, __m512i, __mmask8) {
    let raw0 = _mm512_loadu_si512(p.cast::<__m512i>());
    let raw1 = _mm512_loadu_si512(p.add(4).cast::<__m512i>());
    let lo_idx = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    let hi_idx = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    let lo = _mm512_permutex2var_epi64(raw0, lo_idx, raw1);
    let hi = _mm512_permutex2var_epi64(raw0, hi_idx, raw1);
    let (s0, s1, s2, s3, sign, ok) = sigs_from_hi(lo, hi);
    (s0, s1, s2, s3, sign, ok)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn splat_sig(v: Binary128) -> (__m512i, __m512i, __m512i, __m512i) {
    let lo = _mm512_set1_epi64(v.lo as i64);
    let hi = _mm512_set1_epi64(v.hi as i64);
    let (s0, s1, s2, s3, _, _) = sigs_from_hi(lo, hi);
    (s0, s1, s2, s3)
}

/// Low 64 bits of the significand, then the high limb with the hidden bit at bit 48.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn sigs_from_hi(
    lo: __m512i,
    hi: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i, __m512i, __mmask8) {
    let frac = _mm512_set1_epi64(0x0000_ffff_ffff_ffffu64 as i64);
    let hidden = _mm512_set1_epi64(1i64 << 48);
    let high = _mm512_or_si512(_mm512_and_si512(hi, frac), hidden);
    let exp_bits = _mm512_and_si512(hi, _mm512_set1_epi64(0x7fff_0000_0000_0000u64 as i64));
    let unit = _mm512_set1_epi64(0x3fff_0000_0000_0000u64 as i64);
    let ok = _mm512_cmpeq_epi64_mask(exp_bits, unit);
    let sign = _mm512_srai_epi64(hi, 63);
    // The multiply uses `lo` and `high`. The extra two slots keep the call shape.
    (lo, high, zero8(), zero8(), sign, ok)
}

#[cfg(target_arch = "x86_64")]
fn unit_ok(v: Binary128) -> bool {
    v.hi & 0x7fff_0000_0000_0000 == 0x3fff_0000_0000_0000
}

#[cfg(target_arch = "x86_64")]
fn mul_scalar(a: Binary128, b: Binary128) -> [u64; 4] {
    let a1 = (a.hi & 0x0000_ffff_ffff_ffff) | (1u64 << 48);
    let b1 = (b.hi & 0x0000_ffff_ffff_ffff) | (1u64 << 48);
    let p00 = u128::from(a.lo) * u128::from(b.lo);
    let p01 = u128::from(a.lo) * u128::from(b1);
    let p10 = u128::from(a1) * u128::from(b.lo);
    let p11 = u128::from(a1) * u128::from(b1);
    let mid = (p00 >> 64) + (p01 & 0xffff_ffff_ffff_ffff) + (p10 & 0xffff_ffff_ffff_ffff);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    [p00 as u64, mid as u64, hi as u64, (hi >> 64) as u64]
}

#[cfg(target_arch = "x86_64")]
fn add_scalar(acc: &mut [u64; 6], prod: [u64; 4]) -> bool {
    let mut carry = 0u64;
    for i in 0..4 {
        let (s1, c1) = acc[i].overflowing_add(prod[i]);
        let (s2, c2) = s1.overflowing_add(carry);
        acc[i] = s2;
        carry = u64::from(c1) + u64::from(c2);
    }
    for i in 4..6 {
        let (s, c) = acc[i].overflowing_add(carry);
        acc[i] = s;
        carry = u64::from(c);
    }
    carry == 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn zero8() -> __m512i {
    _mm512_setzero_si512()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn store_u64(v: __m512i) -> [u64; 8] {
    let mut out = [0u64; 8];
    _mm512_storeu_si512(out.as_mut_ptr().cast(), v);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn store6(v: [__m512i; 6]) -> [[u64; 8]; 6] {
    let mut out = [[0u64; 8]; 6];
    for w in 0..6 {
        out[w] = store_u64(v[w]);
    }
    out
}

/// Eight finite-normal products, one broadcast row by eight columns.
/// `None` when an entry is not a finite normal.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub(super) fn tile_finite_plain(
    rows: [&[Binary128]; 4],
    b: &[Binary128],
    k: usize,
    nrows: usize,
) -> Option<[[Binary128; 8]; 4]> {
    if !ifma_ready() || nrows == 0 || nrows > 4 || b.len() < k.saturating_mul(8) {
        return None;
    }
    for r in 0..nrows {
        if rows[r].len() < k || rows[r].iter().take(k).any(|v| !is_normal(*v)) {
            return None;
        }
    }
    if b.iter().take(k * 8).any(|v| !is_normal(*v)) {
        return None;
    }
    Some(unsafe { tile_finite_ifma(rows, b, k, nrows) })
}

#[cfg(not(all(feature = "std", target_arch = "x86_64")))]
pub(super) fn tile_finite_plain(
    _rows: [&[Binary128]; 4],
    _b: &[Binary128],
    _k: usize,
    _nrows: usize,
) -> Option<[[Binary128; 8]; 4]> {
    None
}

fn is_normal(v: Binary128) -> bool {
    let exp = (v.hi >> 48) & 0x7fff;
    exp != 0 && exp != 0x7fff
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512cd,avx512dq,avx512ifma")]
unsafe fn tile_finite_ifma(
    rows: [&[Binary128]; 4],
    b: &[Binary128],
    k: usize,
    nrows: usize,
) -> [[Binary128; 8]; 4] {
    let mut acc = [LaneAcc::zero(); 4];
    for p in 0..k {
        let (bp0, bp1, bp2, bp3, bsign, bexp) = load8_normal(b.as_ptr().add(p * 8));
        for r in 0..nrows {
            let a = rows[r][p];
            let (ap0, ap1, ap2, ap3) = splat_sig(a);
            let (q0, q1, q2, q3) = mul8(ap0, ap1, ap2, ap3, bp0, bp1, bp2, bp3);
            let asign = _mm512_set1_epi64((a.hi >> 63) as i64);
            let aexp = _mm512_set1_epi64(((a.hi >> 48) & 0x7fff) as i64);
            acc[r] = add_product(acc[r], q0, q1, q2, q3, asign, aexp, bsign, bexp, a, b, p);
        }
    }
    let mut out = [[Binary128::ZERO; 8]; 4];
    for r in 0..nrows {
        out[r] = pack_lanes(acc[r]);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct LaneAcc {
    exp: __m512i,
    sig0: __m512i,
    sig1: __m512i,
    sign: __m512i,
    live: __mmask8,
    /// Lanes whose running total is no longer a finite normal.
    /// Later products on those lanes use the scalar fused multiply-add.
    scalar: __mmask8,
}

#[cfg(target_arch = "x86_64")]
impl LaneAcc {
    fn zero() -> Self {
        unsafe {
            Self {
                exp: zero8(),
                sig0: zero8(),
                sig1: zero8(),
                sign: zero8(),
                live: 0,
                scalar: 0,
            }
        }
    }
}

/// Add one normal product into eight running totals.
/// A lane whose result is not a finite normal is replaced by the scalar fma.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512cd,avx512dq,avx512ifma")]
unsafe fn add_product(
    acc: LaneAcc,
    p0: __m512i,
    p1: __m512i,
    p2: __m512i,
    p3: __m512i,
    asign: __m512i,
    aexp: __m512i,
    bsign: __m512i,
    bexp: __m512i,
    a: Binary128,
    b: &[Binary128],
    p: usize,
) -> LaneAcc {
    let one = _mm512_set1_epi64(1);
    let prod_sign = _mm512_and_si512(_mm512_xor_si512(asign, bsign), one);
    let bit225 = _mm512_and_si512(_mm512_srli_epi64(p3, 33), one);
    let prod_msb = _mm512_add_epi64(_mm512_set1_epi64(224), bit225);
    // Weight of product bit 0. `16495` is the binary128 bias plus 112.
    let prod_exp0 = _mm512_sub_epi64(_mm512_add_epi64(aexp, bexp), _mm512_set1_epi64(16495 * 2));
    let prod_top = _mm512_add_epi64(prod_exp0, prod_msb);
    let (exp, sig0, sig1, sign, bad) = combine(
        acc,
        [p0, p1, p2, p3],
        prod_exp0,
        prod_msb,
        prod_top,
        prod_sign,
    );
    let mut exp_s = store_u64(exp);
    let mut s0 = store_u64(sig0);
    let mut s1 = store_u64(sig1);
    let mut sg = store_u64(sign);
    let mut scalar = acc.scalar;
    let fix = bad | acc.scalar;
    if fix != 0 {
        let oe = store_u64(acc.exp);
        let os0 = store_u64(acc.sig0);
        let os1 = store_u64(acc.sig1);
        let osg = store_u64(acc.sign);
        for lane in 0..8 {
            if fix & (1u8 << lane) == 0 {
                continue;
            }
            let c = if acc.scalar & (1u8 << lane) != 0 {
                Binary128 {
                    lo: os0[lane],
                    hi: os1[lane],
                }
            } else if acc.live & (1u8 << lane) == 0 {
                Binary128::ZERO
            } else {
                round::pack_normal(
                    osg[lane] as u32,
                    oe[lane] as i32,
                    limb2(os0[lane], os1[lane]),
                )
            };
            let got = a.fma(*b.as_ptr().add(p * 8 + lane), c);
            if !is_normal(got) {
                s0[lane] = got.lo;
                s1[lane] = got.hi;
                scalar |= 1u8 << lane;
                continue;
            }
            exp_s[lane] = (((got.hi >> 48) & 0x7fff) as i64 - 16383) as u64;
            s0[lane] = got.lo;
            s1[lane] = (got.hi & 0x0000_ffff_ffff_ffff) | (1u64 << 48);
            sg[lane] = got.hi >> 63;
            // The total is a finite normal again. Clear the scalar bit.
            // Leaving it set makes `pack_lanes` store the hidden bit in
            // the exponent field.
            scalar &= !(1u8 << lane);
        }
    }
    LaneAcc {
        exp: _mm512_loadu_si512(exp_s.as_ptr().cast()),
        sig0: _mm512_loadu_si512(s0.as_ptr().cast()),
        sig1: _mm512_loadu_si512(s1.as_ptr().cast()),
        sign: _mm512_loadu_si512(sg.as_ptr().cast()),
        live: 0xff,
        scalar,
    }
}

fn limb2(lo: u64, hi: u64) -> u128 {
    (lo as u128) | ((hi as u128) << 64)
}

/// Combine a product with the accumulator.
/// `bad` marks lanes that are not finite normals, including a zero result.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512cd,avx512dq")]
unsafe fn combine(
    acc: LaneAcc,
    prod: [__m512i; 4],
    prod_exp0: __m512i,
    prod_msb: __m512i,
    prod_top: __m512i,
    prod_sign: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i, __mmask8) {
    let acc_msb = _mm512_set1_epi64(112);
    let acc_exp0 = _mm512_sub_epi64(acc.exp, acc_msb);
    let acc_mag = [acc.sig0, acc.sig1, zero8(), zero8()];
    let prod_ge = _mm512_cmpge_epi64_mask(prod_top, acc.exp);
    let use_prod = prod_ge | !acc.live;
    let hi_exp0 = _mm512_mask_blend_epi64(use_prod, acc_exp0, prod_exp0);
    let hi_msb = _mm512_mask_blend_epi64(use_prod, acc_msb, prod_msb);
    let hi_sign = _mm512_mask_blend_epi64(use_prod, acc.sign, prod_sign);
    let lo_exp0 = _mm512_mask_blend_epi64(use_prod, prod_exp0, acc_exp0);
    let lo_msb = _mm512_mask_blend_epi64(use_prod, prod_msb, acc_msb);
    let lo_sign = _mm512_mask_blend_epi64(use_prod, prod_sign, acc.sign);
    let mut hi = [zero8(); 4];
    let mut lo = [zero8(); 4];
    for i in 0..4 {
        hi[i] = _mm512_mask_blend_epi64(use_prod, acc_mag[i], prod[i]);
        lo[i] = _mm512_mask_blend_epi64(use_prod, prod[i], acc_mag[i]);
    }
    // Dead lanes contribute a zero addend, so the product is rounded alone.
    let lo_zero = !acc.live;
    let hi_top = _mm512_add_epi64(hi_exp0, hi_msb);
    let lo_top = _mm512_add_epi64(lo_exp0, lo_msb);
    let rel = _mm512_sub_epi64(hi_top, lo_top);
    let tiny = _mm512_cmpgt_epi64_mask(rel, _mm512_set1_epi64(250)) | lo_zero;
    let park = _mm512_sub_epi64(_mm512_set1_epi64(250), hi_msb);
    let (hi, overflow) = shl4(hi, park);
    let hi_exp0 = _mm512_sub_epi64(hi_exp0, park);
    // The smaller magnitude's leading bit lands on `250 - rel`.
    let lo_shift = _mm512_sub_epi64(_mm512_sub_epi64(_mm512_set1_epi64(250), rel), lo_msb);
    let shift_right =
        _mm512_cmpgt_epi64_mask(lo_msb, _mm512_sub_epi64(_mm512_set1_epi64(250), rel));
    let (lo_left, lo_left_over) = shl4(lo, _mm512_max_epi64(lo_shift, zero8()));
    let right_by = _mm512_sub_epi64(zero8(), lo_shift);
    let (lo_right, lo_sticky_v) = shr4(lo, right_by);
    let mut lo_m = [zero8(); 4];
    for i in 0..4 {
        lo_m[i] = _mm512_mask_blend_epi64(shift_right, lo_left[i], lo_right[i]);
    }
    let lost = overflow | lo_left_over | _mm512_cmp_epu64_mask(lo_sticky_v, zero8(), _MM_CMPINT_NE);
    let same = _mm512_cmpeq_epi64_mask(hi_sign, lo_sign);
    let (sum, carry) = add4_limbs(hi, lo_m);
    let (diff, borrow) = sub4_limbs(hi, lo_m);
    // `hi - lo` wraps when the aligned addend is larger. Negate that two's
    // complement and keep the addend's sign.
    let (neg, _neg_c) = add4_limbs(
        not4(diff),
        [_mm512_set1_epi64(1), zero8(), zero8(), zero8()],
    );
    let flip = !same & !tiny & borrow;
    let mut mag = [zero8(); 4];
    for i in 0..4 {
        let added = _mm512_mask_blend_epi64(tiny, sum[i], hi[i]);
        let subbed = _mm512_mask_blend_epi64(flip, diff[i], neg[i]);
        mag[i] = _mm512_mask_blend_epi64(same, subbed, added);
    }
    let hi_sign = _mm512_mask_blend_epi64(flip, hi_sign, lo_sign);
    let sticky_m = (!tiny & lost & shift_right) | (tiny & !lo_zero);
    // A carry out of an add means the leading bit moved to index 256.
    let carry_m = same & !tiny & carry;
    let (shifted, lost_c) = shr4(mag, _mm512_set1_epi64(1));
    for i in 0..4 {
        mag[i] = _mm512_mask_blend_epi64(carry_m, mag[i], shifted[i]);
    }
    // A carry is bit 256. After the one-bit shift it is bit 255.
    mag[3] = _mm512_mask_or_epi64(mag[3], carry_m, mag[3], _mm512_set1_epi64(1i64 << 63));
    let exp0 = _mm512_mask_add_epi64(hi_exp0, carry_m, hi_exp0, _mm512_set1_epi64(1));
    let sticky_m = sticky_m | (carry_m & _mm512_cmp_epu64_mask(lost_c, zero8(), _MM_CMPINT_NE));
    let (msb, nz) = msb4(mag);
    let zero_mag = !nz;
    // Cancellation can move the leading bit. Park it back on bit 250.
    let up = _mm512_sub_epi64(_mm512_set1_epi64(250), msb);
    let down = _mm512_sub_epi64(msb, _mm512_set1_epi64(250));
    let go_up = _mm512_cmpgt_epi64_mask(_mm512_set1_epi64(250), msb) & nz;
    let go_down = _mm512_cmpgt_epi64_mask(msb, _mm512_set1_epi64(250));
    let (up_m, up_over) = shl4(mag, _mm512_max_epi64(up, zero8()));
    let (down_m, down_lost) = shr4(mag, _mm512_max_epi64(down, zero8()));
    for i in 0..4 {
        mag[i] = _mm512_mask_blend_epi64(go_up, mag[i], up_m[i]);
        mag[i] = _mm512_mask_blend_epi64(go_down, mag[i], down_m[i]);
    }
    let exp0 = _mm512_mask_sub_epi64(exp0, go_up, exp0, _mm512_max_epi64(up, zero8()));
    let exp0 = _mm512_mask_add_epi64(exp0, go_down, exp0, _mm512_max_epi64(down, zero8()));
    let sticky_m = sticky_m
        | (go_down & _mm512_cmp_epu64_mask(down_lost, zero8(), _MM_CMPINT_NE))
        | (go_up & up_over);
    let (s0, s1, exp, sign, bad) = round_parked(mag, exp0, hi_sign, sticky_m);
    let sign = _mm512_mask_blend_epi64(zero_mag, sign, zero8());
    let bad = bad | zero_mag;
    let _ = (lo_sign, carry);
    (exp, s0, s1, sign, bad)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn round_parked(
    mag: [__m512i; 4],
    exp0: __m512i,
    sign: __m512i,
    sticky_m: __mmask8,
) -> (__m512i, __m512i, __m512i, __m512i, __mmask8) {
    // Leading bit is at index 250. A normal round bit is then at index 137.
    let msb_exp = _mm512_add_epi64(exp0, _mm512_set1_epi64(250));
    let emin = _mm512_set1_epi64(-16382);
    let emax = _mm512_set1_epi64(16383);
    let bad = _mm512_cmpgt_epi64_mask(msb_exp, emax) | _mm512_cmpgt_epi64_mask(emin, msb_exp);
    let p0 = mag[0];
    let p1 = mag[1];
    let p2 = mag[2];
    let p3 = mag[3];
    // Significand bits are mag[138..250]. Round bit is mag[137].
    let sig0 = _mm512_or_si512(_mm512_srli_epi64(p2, 10), _mm512_slli_epi64(p3, 54));
    let sig1 = _mm512_srli_epi64(p3, 10);
    let round_bit = _mm512_and_si512(_mm512_srli_epi64(p2, 9), _mm512_set1_epi64(1));
    let low = _mm512_or_si512(
        p0,
        _mm512_or_si512(p1, _mm512_and_si512(p2, _mm512_set1_epi64((1 << 9) - 1))),
    );
    let sticky = sticky_m | _mm512_cmp_epu64_mask(low, zero8(), _MM_CMPINT_NE);
    let odd = _mm512_and_si512(sig0, _mm512_set1_epi64(1));
    let want = _mm512_and_si512(
        round_bit,
        _mm512_or_si512(_mm512_maskz_set1_epi64(sticky, 1), odd),
    );
    let bump = _mm512_cmp_epu64_mask(want, zero8(), _MM_CMPINT_NE);
    let (sig0, c0) = adc(sig0, _mm512_maskz_set1_epi64(bump, 1), zero8());
    let (sig1, _) = adc(sig1, zero8(), c0);
    let grown = _mm512_cmp_epu64_mask(sig1, _mm512_set1_epi64(1 << 49), _MM_CMPINT_NLT);
    let sig0 = _mm512_mask_blend_epi64(
        grown,
        sig0,
        _mm512_or_si512(_mm512_srli_epi64(sig0, 1), _mm512_slli_epi64(sig1, 63)),
    );
    let sig1 = _mm512_mask_blend_epi64(
        grown,
        sig1,
        _mm512_and_si512(_mm512_srli_epi64(sig1, 1), _mm512_set1_epi64((1 << 49) - 1)),
    );
    let exp = _mm512_mask_add_epi64(msb_exp, grown, msb_exp, _mm512_set1_epi64(1));
    let bad = bad | _mm512_cmpgt_epi64_mask(exp, emax);
    (sig0, sig1, exp, sign, bad)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn pack_lanes(acc: LaneAcc) -> [Binary128; 8] {
    let exp = store_u64(acc.exp);
    let s0 = store_u64(acc.sig0);
    let s1 = store_u64(acc.sig1);
    let sg = store_u64(acc.sign);
    let mut out = [Binary128::ZERO; 8];
    for lane in 0..8 {
        if acc.live & (1u8 << lane) == 0 {
            continue;
        }
        if acc.scalar & (1u8 << lane) != 0 {
            out[lane] = Binary128 {
                lo: s0[lane],
                hi: s1[lane],
            };
            continue;
        }
        out[lane] =
            round::pack_normal(sg[lane] as u32, exp[lane] as i32, limb2(s0[lane], s1[lane]));
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn load8_normal(
    p: *const Binary128,
) -> (__m512i, __m512i, __m512i, __m512i, __m512i, __m512i) {
    let raw0 = _mm512_loadu_si512(p.cast::<__m512i>());
    let raw1 = _mm512_loadu_si512(p.add(4).cast::<__m512i>());
    let lo_idx = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    let hi_idx = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    let lo = _mm512_permutex2var_epi64(raw0, lo_idx, raw1);
    let hi = _mm512_permutex2var_epi64(raw0, hi_idx, raw1);
    let frac = _mm512_set1_epi64(0x0000_ffff_ffff_ffffu64 as i64);
    let high = _mm512_or_si512(_mm512_and_si512(hi, frac), _mm512_set1_epi64(1i64 << 48));
    let exp = _mm512_and_si512(_mm512_srli_epi64(hi, 48), _mm512_set1_epi64(0x7fff));
    let sign = _mm512_and_si512(_mm512_srli_epi64(hi, 63), _mm512_set1_epi64(1));
    (lo, high, zero8(), zero8(), sign, exp)
}

/// Shift each 256-bit lane left. Bits that leave bit 255 set the overflow mask.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn shl4(v: [__m512i; 4], sh: __m512i) -> ([__m512i; 4], __mmask8) {
    let bits = _mm512_and_si512(sh, _mm512_set1_epi64(63));
    let word = _mm512_srli_epi64(sh, 6);
    let (s0, s1, s2, s3, over) = shl_bits(v, bits);
    let moved = word_shl([s0, s1, s2, s3], word);
    let wide = _mm512_cmpgt_epi64_mask(word, _mm512_set1_epi64(3));
    (moved, over | wide)
}

/// Shift each 256-bit lane right. Bits that leave bit 0 are OR-ed into the sticky word.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn shr4(v: [__m512i; 4], sh: __m512i) -> ([__m512i; 4], __m512i) {
    let bits = _mm512_and_si512(sh, _mm512_set1_epi64(63));
    let word = _mm512_srli_epi64(sh, 6);
    let (s0, s1, s2, s3, sticky) = shr_bits(v, bits);
    let (moved, word_sticky) = word_shr([s0, s1, s2, s3], word);
    (moved, _mm512_or_si512(sticky, word_sticky))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn shl_bits(
    v: [__m512i; 4],
    bits: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i, __mmask8) {
    let zero_bits = _mm512_cmpeq_epi64_mask(bits, zero8());
    let comp = _mm512_sub_epi64(_mm512_set1_epi64(64), bits);
    let cross = |higher: __m512i| {
        let raw = _mm512_srlv_epi64(higher, comp);
        _mm512_maskz_mov_epi64(!zero_bits, raw)
    };
    let o0 = _mm512_sllv_epi64(v[0], bits);
    let o1 = _mm512_or_si512(_mm512_sllv_epi64(v[1], bits), cross(v[0]));
    let o2 = _mm512_or_si512(_mm512_sllv_epi64(v[2], bits), cross(v[1]));
    let o3 = _mm512_or_si512(_mm512_sllv_epi64(v[3], bits), cross(v[2]));
    let lost = cross(v[3]);
    let over = _mm512_cmp_epu64_mask(lost, zero8(), _MM_CMPINT_NE);
    (o0, o1, o2, o3, over)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn shr_bits(
    v: [__m512i; 4],
    bits: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i, __m512i) {
    let zero_bits = _mm512_cmpeq_epi64_mask(bits, zero8());
    let comp = _mm512_sub_epi64(_mm512_set1_epi64(64), bits);
    let cross = |lower: __m512i| {
        let raw = _mm512_sllv_epi64(lower, comp);
        _mm512_maskz_mov_epi64(!zero_bits, raw)
    };
    let o3 = _mm512_srlv_epi64(v[3], bits);
    let o2 = _mm512_or_si512(_mm512_srlv_epi64(v[2], bits), cross(v[3]));
    let o1 = _mm512_or_si512(_mm512_srlv_epi64(v[1], bits), cross(v[2]));
    let o0 = _mm512_or_si512(_mm512_srlv_epi64(v[0], bits), cross(v[1]));
    let mask = _mm512_sub_epi64(
        _mm512_sllv_epi64(_mm512_set1_epi64(1), bits),
        _mm512_set1_epi64(1),
    );
    let mask = _mm512_maskz_mov_epi64(!zero_bits, mask);
    let sticky = _mm512_and_si512(v[0], mask);
    (o0, o1, o2, o3, sticky)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn word_shl(v: [__m512i; 4], word: __m512i) -> [__m512i; 4] {
    let m0 = _mm512_cmpeq_epi64_mask(word, zero8());
    let m1 = _mm512_cmpeq_epi64_mask(word, _mm512_set1_epi64(1));
    let m2 = _mm512_cmpeq_epi64_mask(word, _mm512_set1_epi64(2));
    let m3 = _mm512_cmpeq_epi64_mask(word, _mm512_set1_epi64(3));
    let pick = |a, b, c, d| {
        let ab = _mm512_mask_blend_epi64(m0, b, a);
        let cd = _mm512_mask_blend_epi64(m2, d, c);
        _mm512_mask_blend_epi64(m0 | m1, cd, ab)
    };
    // word 0 keeps the limb, word 1 takes the next lower limb, and so on.
    [
        _mm512_maskz_mov_epi64(m0, v[0]),
        pick(v[1], v[0], zero8(), zero8()),
        pick(v[2], v[1], v[0], zero8()),
        {
            let ab = _mm512_mask_blend_epi64(m0, v[2], v[3]);
            let cd = _mm512_mask_blend_epi64(m2, v[0], v[1]);
            _mm512_maskz_mov_epi64(m0 | m1 | m2 | m3, _mm512_mask_blend_epi64(m0 | m1, cd, ab))
        },
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn word_shr(v: [__m512i; 4], word: __m512i) -> ([__m512i; 4], __m512i) {
    let m0 = _mm512_cmpeq_epi64_mask(word, zero8());
    let m1 = _mm512_cmpeq_epi64_mask(word, _mm512_set1_epi64(1));
    let m2 = _mm512_cmpeq_epi64_mask(word, _mm512_set1_epi64(2));
    let m3 = _mm512_cmpeq_epi64_mask(word, _mm512_set1_epi64(3));
    let keep = m0 | m1 | m2 | m3;
    let out = [
        {
            let ab = _mm512_mask_blend_epi64(m0, v[1], v[0]);
            let cd = _mm512_mask_blend_epi64(m2, v[3], v[2]);
            _mm512_maskz_mov_epi64(keep, _mm512_mask_blend_epi64(m0 | m1, cd, ab))
        },
        {
            let ab = _mm512_mask_blend_epi64(m0, v[2], v[1]);
            let c = _mm512_maskz_mov_epi64(m1, v[3]);
            _mm512_maskz_mov_epi64(keep, _mm512_mask_blend_epi64(m0 | m1, c, ab))
        },
        _mm512_mask_blend_epi64(m0, _mm512_maskz_mov_epi64(m1, v[3]), v[2]),
        _mm512_maskz_mov_epi64(m0, v[3]),
    ];
    let out1 = {
        let w0 = v[1];
        let w1 = v[2];
        let w2 = v[3];
        let low = _mm512_mask_blend_epi64(m0, w1, w0);
        _mm512_maskz_mov_epi64(m0 | m1 | m2, _mm512_mask_blend_epi64(m2, low, w2))
    };
    // `out[1]` above is replaced by `out1`. Rebuild so word 2 keeps `v[3]`.
    let out = [out[0], out1, out[2], out[3]];
    let sticky = _mm512_or_si512(
        _mm512_maskz_mov_epi64(!m0, v[0]),
        _mm512_or_si512(
            _mm512_maskz_mov_epi64(!(m0 | m1), v[1]),
            _mm512_maskz_mov_epi64(!(m0 | m1 | m2), v[2]),
        ),
    );
    (
        out,
        _mm512_or_si512(sticky, _mm512_maskz_mov_epi64(!keep, _mm512_set1_epi64(1))),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn not4(v: [__m512i; 4]) -> [__m512i; 4] {
    let ones = _mm512_set1_epi64(-1);
    [
        _mm512_xor_si512(v[0], ones),
        _mm512_xor_si512(v[1], ones),
        _mm512_xor_si512(v[2], ones),
        _mm512_xor_si512(v[3], ones),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn add4_limbs(a: [__m512i; 4], b: [__m512i; 4]) -> ([__m512i; 4], __mmask8) {
    let (w0, c) = adc(a[0], b[0], zero8());
    let (w1, c) = adc(a[1], b[1], c);
    let (w2, c) = adc(a[2], b[2], c);
    let (w3, c) = adc(a[3], b[3], c);
    (
        [w0, w1, w2, w3],
        _mm512_cmp_epu64_mask(c, zero8(), _MM_CMPINT_NE),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sub4_limbs(a: [__m512i; 4], b: [__m512i; 4]) -> ([__m512i; 4], __mmask8) {
    let (w0, br) = sbb(a[0], b[0], zero8());
    let (w1, br) = sbb(a[1], b[1], br);
    let (w2, br) = sbb(a[2], b[2], br);
    let (w3, br) = sbb(a[3], b[3], br);
    (
        [w0, w1, w2, w3],
        _mm512_cmp_epu64_mask(br, zero8(), _MM_CMPINT_NE),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sbb(a: __m512i, b: __m512i, borrow: __m512i) -> (__m512i, __m512i) {
    let d1 = _mm512_sub_epi64(a, b);
    let b1 = _mm512_cmp_epu64_mask(a, b, _MM_CMPINT_LT);
    let d2 = _mm512_sub_epi64(d1, borrow);
    let b2 = _mm512_cmp_epu64_mask(d1, borrow, _MM_CMPINT_LT);
    (
        d2,
        _mm512_add_epi64(
            _mm512_maskz_set1_epi64(b1, 1),
            _mm512_maskz_set1_epi64(b2, 1),
        ),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512cd,avx512f")]
unsafe fn msb4(v: [__m512i; 4]) -> (__m512i, __mmask8) {
    let z0 = _mm512_cmpeq_epi64_mask(v[0], zero8());
    let z1 = _mm512_cmpeq_epi64_mask(v[1], zero8());
    let z2 = _mm512_cmpeq_epi64_mask(v[2], zero8());
    let z3 = _mm512_cmpeq_epi64_mask(v[3], zero8());
    let l0 = _mm512_lzcnt_epi64(v[0]);
    let l1 = _mm512_lzcnt_epi64(v[1]);
    let l2 = _mm512_lzcnt_epi64(v[2]);
    let l3 = _mm512_lzcnt_epi64(v[3]);
    let m0 = _mm512_sub_epi64(_mm512_set1_epi64(63), l0);
    let m1 = _mm512_sub_epi64(_mm512_set1_epi64(127), l1);
    let m2 = _mm512_sub_epi64(_mm512_set1_epi64(191), l2);
    let m3 = _mm512_sub_epi64(_mm512_set1_epi64(255), l3);
    let m = _mm512_mask_blend_epi64(!z1, m0, m1);
    let m = _mm512_mask_blend_epi64(!z2, m, m2);
    let m = _mm512_mask_blend_epi64(!z3, m, m3);
    let nz = !(z0 & z1 & z2 & z3);
    (m, nz)
}

#[cfg(all(test, feature = "std", target_arch = "x86_64"))]
mod tests {
    use super::*;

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

    fn chain(row: &[Binary128], col: &[Binary128]) -> Binary128 {
        let mut acc = Binary128::ZERO;
        for i in 0..row.len() {
            acc = row[i].fma(col[i], acc);
        }
        acc
    }

    #[test]
    fn ifma_product_matches_the_integer_product() {
        if !ifma_ready() {
            return;
        }
        let a = unit(8, 1, false);
        let b = unit(8, 2, false);
        unsafe {
            let (p0, p1, p2, p3, _, ok) = load8(a.as_ptr());
            let (q0, q1, q2, q3, _, _) = load8(b.as_ptr());
            assert_eq!(ok, 0xff);
            let (r0, r1, r2, r3) = mul8(p0, p1, p2, p3, q0, q1, q2, q3);
            let g0 = store_u64(r0);
            let g1 = store_u64(r1);
            let g2 = store_u64(r2);
            let g3 = store_u64(r3);
            for lane in 0..8 {
                let expect = mul_scalar(a[lane], b[lane]);
                assert_eq!(
                    [g0[lane], g1[lane], g2[lane], g3[lane]],
                    expect,
                    "lane {lane}"
                );
            }
        }
    }

    #[test]
    fn plain_tile_matches_the_fma_chain() {
        if !ifma_ready() {
            return;
        }
        for k in [1usize, 2, 3, 7, 8, 17, 64, 128, 1024] {
            let rows = [
                unit(k, 3, false),
                unit(k, 4, false),
                unit(k, 5, false),
                unit(k, 6, false),
            ];
            let cols: Vec<Vec<Binary128>> = (0..8).map(|j| unit(k, 20 + j, false)).collect();
            let mut packed = vec![Binary128::ZERO; k * 8];
            for p in 0..k {
                for lane in 0..8 {
                    packed[p * 8 + lane] = cols[lane][p];
                }
            }
            let got = tile_unit_plain([&rows[0], &rows[1], &rows[2], &rows[3]], &packed, k, 4)
                .expect("tile");
            for r in 0..4 {
                for lane in 0..8 {
                    assert_eq!(
                        got[r][lane],
                        chain(&rows[r], &cols[lane]),
                        "k {k} r {r} c {lane}"
                    );
                }
            }
        }
    }

    #[test]
    fn finite_tile_matches_the_fma_chain() {
        if !ifma_ready() {
            return;
        }
        for (k, spread) in [(1usize, 1u64), (2, 8), (3, 16), (8, 32), (17, 32), (64, 48)] {
            let rows = [
                mixed_row(k, 3, spread),
                mixed_row(k, 4, spread),
                mixed_row(k, 5, spread),
                mixed_row(k, 6, spread),
            ];
            let cols: Vec<Vec<Binary128>> = (0..8).map(|j| mixed_row(k, 20 + j, spread)).collect();
            let mut packed = vec![Binary128::ZERO; k * 8];
            for p in 0..k {
                for lane in 0..8 {
                    packed[p * 8 + lane] = cols[lane][p];
                }
            }
            let got = tile_finite_plain([&rows[0], &rows[1], &rows[2], &rows[3]], &packed, k, 4)
                .expect("finite");
            for r in 0..4 {
                for lane in 0..8 {
                    assert_eq!(
                        got[r][lane],
                        chain(&rows[r], &cols[lane]),
                        "k {k} spread {spread} r {r} c {lane}"
                    );
                }
            }
        }
    }

    fn mixed_row(n: usize, seed: u64, spread: u64) -> Vec<Binary128> {
        let mut state = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let exp = 0x3fe0 + (state % spread.max(1));
            let mut hi = (exp << 48) | (state & 0x0000_ffff_ffff_fffe);
            if state & 0x100 != 0 {
                hi |= 1u64 << 63;
            }
            out.push(Binary128::from_bits(state.wrapping_mul(3), hi));
        }
        out
    }

    #[test]
    fn exact_unit_dot_matches_the_bins() {
        if !ifma_ready() {
            return;
        }
        for k in [1usize, 8, 9, 64, 300] {
            let x = unit(k, 11, true);
            let y = unit(k, 13, true);
            let acc = accum_unit(&x, &y).expect("unit");
            let got = round_wide(acc, RoundMode::NearestEven);
            let mut slow_pos = [0u64; 6];
            let mut slow_neg = [0u64; 6];
            for i in 0..k {
                let prod = mul_scalar(x[i], y[i]);
                let slot = if (x[i].hi ^ y[i].hi) >> 63 == 1 {
                    &mut slow_neg
                } else {
                    &mut slow_pos
                };
                assert!(add_scalar(slot, prod));
            }
            let expect = round_wide(
                WideAcc {
                    pos: slow_pos,
                    neg: slow_neg,
                    saw: true,
                },
                RoundMode::NearestEven,
            );
            assert_eq!(got, expect, "k {k}");
        }
    }
}

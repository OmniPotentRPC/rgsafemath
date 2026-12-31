// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! AVX-512 IFMA (`_mm512_madd52lo_epu64` / `_mm512_madd52hi_epu64`) exact
//! fixed-point `repro_dot` kernel for `binary64` vectors whose non-zero products
//! span at most 51 exponent bits (`~2.25e15` dynamic range).
//!
//! Computes eight exact 106-bit significand products
//! `(2^52 + f_a)(2^52 + f_b) = 2^104 + (f_a + f_b)*2^52 + f_a*f_b` in two
//! hardware IFMA instructions, shifts each lane into three radix-`2^52` digits
//! inside six ZMM accumulators (zero FP rounding, zero overflow/underflow), and
//! rounds the exact signed integer difference once to nearest-even `binary64`.

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[inline(always)]
pub(super) fn ready() -> bool {
    std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("avx512ifma")
        && std::is_x86_feature_detected!("avx512vl")
}

#[cfg(not(all(feature = "std", target_arch = "x86_64")))]
#[inline(always)]
#[allow(dead_code)]
pub(super) fn ready() -> bool {
    false
}

/// Exact single-rounded dot product via AVX-512 IFMA when all entries are
/// finite normals or zeros and all non-zero products lie within a 51-bit
/// exponent band. Returns `None` when the CPU lacks IFMA, the slice is short,
/// subnormals/specials appear, the exponent band exceeds 51 bits, or every
/// product is zero (so signed-zero rules stay on the fallback path).
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[inline]
pub(super) fn dot(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.len() < 8 || x.len() != y.len() || !ready() {
        return None;
    }
    // Safety: runtime check confirmed AVX-512F + DQ + IFMA + VL.
    unsafe { dot_ifma(x, y) }
}

#[cfg(not(all(feature = "std", target_arch = "x86_64")))]
#[inline]
pub(super) fn dot(_x: &[f64], _y: &[f64]) -> Option<f64> {
    None
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(
    enable = "avx512f",
    enable = "avx512dq",
    enable = "avx512ifma",
    enable = "avx512vl"
)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    unsafe_op_in_unsafe_fn
)]
unsafe fn dot_ifma(x: &[f64], y: &[f64]) -> Option<f64> {
    use crate::exact::round_signed;
    use core::arch::x86_64::*;

    const MASK52_U64: u64 = (1_u64 << 52) - 1;
    const DRAIN_CHUNKS: usize = 256;
    // Sentinel outside any valid normal product exponent sum (`2..=4092`).
    const UNANCHORED: u64 = 1_u64 << 20;

    #[inline(always)]
    unsafe fn hmin_epu64(v: __m512i) -> u64 {
        let mut buf = [0_u64; 8];
        _mm512_storeu_si512(buf.as_mut_ptr().cast(), v);
        let mut out = buf[0];
        for &val in &buf[1..] {
            if val < out {
                out = val;
            }
        }
        out
    }

    #[inline(always)]
    unsafe fn hmax_epu64(v: __m512i) -> u64 {
        let mut buf = [0_u64; 8];
        _mm512_storeu_si512(buf.as_mut_ptr().cast(), v);
        let mut out = buf[0];
        for &val in &buf[1..] {
            if val > out {
                out = val;
            }
        }
        out
    }

    #[cold]
    #[inline(never)]
    fn shl_384(tot: &mut [u64; 6], shift: u32) {
        debug_assert!(shift < 64);
        if shift == 0 {
            return;
        }
        let r = 64 - shift;
        for k in (1..6).rev() {
            tot[k] = (tot[k] << shift) | (tot[k - 1] >> r);
        }
        tot[0] <<= shift;
    }

    #[cold]
    #[inline(never)]
    fn shr_384(tot: &mut [u64; 6], shift: u32) {
        debug_assert!(shift < 64);
        if shift == 0 {
            return;
        }
        debug_assert_eq!(tot[0] & ((1_u64 << shift) - 1), 0);
        let l = 64 - shift;
        for k in 0..5 {
            tot[k] = (tot[k] >> shift) | (tot[k + 1] << l);
        }
        tot[5] >>= shift;
    }

    #[inline(always)]
    unsafe fn drain_zmm(z0: __m512i, z1: __m512i, z2: __m512i, tot: &mut [u64; 6]) {
        let mut b0 = [0_u64; 8];
        let mut b1 = [0_u64; 8];
        let mut b2 = [0_u64; 8];
        _mm512_storeu_si512(b0.as_mut_ptr().cast(), z0);
        _mm512_storeu_si512(b1.as_mut_ptr().cast(), z1);
        _mm512_storeu_si512(b2.as_mut_ptr().cast(), z2);

        let mut s0 = 0_u128;
        let mut s1 = 0_u128;
        let mut s2 = 0_u128;
        for k in 0..8 {
            s0 += u128::from(b0[k]);
            s1 += u128::from(b1[k]);
            s2 += u128::from(b2[k]);
        }

        let u0 = s0 & u128::from(MASK52_U64);
        s1 += s0 >> 52;
        let u1 = s1 & u128::from(MASK52_U64);
        s2 += s1 >> 52;

        // Pack u0 (bits 0..51), u1 (bits 52..103), s2 (bits 104..) into 64-bit words.
        let words = [
            (u0 as u64) | ((u1 as u64) << 52),
            ((u1 >> 12) as u64) | ((s2 as u64) << 40),
            (s2 >> 24) as u64,
            (s2 >> 88) as u64,
            0_u64,
            0_u64,
        ];
        let mut carry = 0_u128;
        for k in 0..6 {
            let sum = u128::from(tot[k]) + u128::from(words[k]) + carry;
            tot[k] = sum as u64;
            carry = sum >> 64;
        }
    }

    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();

    // O(1) 4-point pre-probe: reject wide-span (> 51 bits) or non-normal/special
    // inputs before burning speculative IFMA iterations, and pre-anchor `e_base`
    // around observed normal products so chunk 0 avoids the cold re-anchor path.
    let mut probe_min = u64::MAX;
    let mut probe_max = 0_u64;
    for idx in [0, n / 3, (2 * n) / 3, n - 1] {
        let ba = (*px.add(idx)).to_bits() & 0x7fff_ffff_ffff_ffff;
        let bb = (*py.add(idx)).to_bits() & 0x7fff_ffff_ffff_ffff;
        let ea = ba >> 52;
        let eb = bb >> 52;
        let norm_a = ea.wrapping_sub(1) < 2046;
        let norm_b = eb.wrapping_sub(1) < 2046;
        if (!norm_a && ba != 0) || (!norm_b && bb != 0) {
            return None;
        }
        if norm_a && norm_b {
            let esum = ea + eb;
            if esum < probe_min {
                probe_min = esum;
            }
            if esum > probe_max {
                probe_max = esum;
            }
        }
    }
    let mut e_base = if probe_max != 0 {
        let span = probe_max - probe_min;
        if span > 51 {
            return None;
        }
        probe_min.saturating_sub((51 - span) / 2)
    } else {
        UNANCHORED
    };

    let zero = _mm512_setzero_si512();
    let mag_mask = _mm512_set1_epi64(0x7fff_ffff_ffff_ffff_u64 as i64);
    let one = _mm512_set1_epi64(1);
    let v2046 = _mm512_set1_epi64(2046);
    let mask52 = _mm512_set1_epi64(MASK52_U64 as i64);
    let one52 = _mm512_set1_epi64((1_u64 << 52) as i64);
    let sign_bit = _mm512_set1_epi64(i64::MIN);
    let v51 = _mm512_set1_epi64(51);
    let v52 = _mm512_set1_epi64(52);

    // Single-pass speculative-anchoring IFMA accumulation:
    // anchor the 51-bit exponent window around the sampled/first active chunk
    // with half the slack below `cur_min`, and re-anchor at most 6 times on the
    // cold path whenever a later active product falls outside `[e_base, e_base + 51]`.
    let mut vmin_all = _mm512_set1_epi64(-1); // u64::MAX
    let mut vmax_all = zero;
    let mut ve_base = _mm512_set1_epi64(e_base as i64);
    let mut had_active = false;

    let mut pos0 = zero;
    let mut pos1 = zero;
    let mut pos2 = zero;
    let mut neg0 = zero;
    let mut neg1 = zero;
    let mut neg2 = zero;
    let mut pos_tot = [0_u64; 6];
    let mut neg_tot = [0_u64; 6];

    let mut chunk_count = 0usize;
    let mut i = 0usize;
    while i < n {
        let rem = n - i;
        let lane_mask: __mmask8 = if rem >= 8 {
            0xff
        } else {
            ((1_u16 << rem) - 1) as u8
        };
        let va = _mm512_castpd_si512(if rem >= 8 {
            _mm512_loadu_pd(px.add(i))
        } else {
            _mm512_maskz_loadu_pd(lane_mask, px.add(i))
        });
        let vb = _mm512_castpd_si512(if rem >= 8 {
            _mm512_loadu_pd(py.add(i))
        } else {
            _mm512_maskz_loadu_pd(lane_mask, py.add(i))
        });

        let abs_a = _mm512_and_si512(va, mag_mask);
        let abs_b = _mm512_and_si512(vb, mag_mask);
        let exp_a = _mm512_srli_epi64::<52>(abs_a);
        let exp_b = _mm512_srli_epi64::<52>(abs_b);

        let zero_a = _mm512_cmpeq_epi64_mask(abs_a, zero);
        let zero_b = _mm512_cmpeq_epi64_mask(abs_b, zero);
        let norm_a = _mm512_cmplt_epu64_mask(_mm512_sub_epi64(exp_a, one), v2046);
        let norm_b = _mm512_cmplt_epu64_mask(_mm512_sub_epi64(exp_b, one), v2046);

        let valid = (norm_a | zero_a) & (norm_b | zero_b) & lane_mask;
        if valid != lane_mask {
            return None;
        }
        let active = norm_a & norm_b & lane_mask;
        if active != 0 {
            let esum = _mm512_add_epi64(exp_a, exp_b);
            vmin_all = _mm512_mask_min_epu64(vmin_all, active, vmin_all, esum);
            vmax_all = _mm512_mask_max_epu64(vmax_all, active, vmax_all, esum);

            let mut s = _mm512_sub_epi64(esum, ve_base);
            let oob = _mm512_cmplt_epu64_mask(v51, s) & active;
            if oob != 0 {
                let cur_min = hmin_epu64(vmin_all);
                let cur_max = hmax_epu64(vmax_all);
                let span = cur_max.saturating_sub(cur_min);
                if span > 51 {
                    return None;
                }
                let slack = 51 - span;
                let new_base = cur_min.saturating_sub(slack / 2);
                if had_active {
                    if chunk_count != 0 {
                        drain_zmm(pos0, pos1, pos2, &mut pos_tot);
                        drain_zmm(neg0, neg1, neg2, &mut neg_tot);
                        pos0 = zero;
                        pos1 = zero;
                        pos2 = zero;
                        neg0 = zero;
                        neg1 = zero;
                        neg2 = zero;
                        chunk_count = 0;
                    }
                    if new_base < e_base {
                        let delta = (e_base - new_base) as u32;
                        shl_384(&mut pos_tot, delta);
                        shl_384(&mut neg_tot, delta);
                    } else if new_base > e_base {
                        let delta = (new_base - e_base) as u32;
                        shr_384(&mut pos_tot, delta);
                        shr_384(&mut neg_tot, delta);
                    }
                }
                e_base = new_base;
                ve_base = _mm512_set1_epi64(e_base as i64);
                s = _mm512_sub_epi64(esum, ve_base);
            }
            had_active = true;

            let neg_m = _mm512_test_epi64_mask(_mm512_xor_si512(va, vb), sign_bit) & active;
            let pos_m = active & !neg_m;

            let fa = _mm512_and_si512(va, mask52);
            let fb = _mm512_and_si512(vb, mask52);
            let p_lo = _mm512_madd52lo_epu64(zero, fa, fb);
            let mut p_hi = _mm512_madd52hi_epu64(zero, fa, fb);
            p_hi = _mm512_add_epi64(p_hi, _mm512_add_epi64(_mm512_add_epi64(fa, fb), one52));

            let h_lo = _mm512_and_si512(p_hi, mask52);
            let h_top = _mm512_srli_epi64::<52>(p_hi);

            let rshift = _mm512_sub_epi64(v52, s);

            let d0 = _mm512_and_si512(_mm512_sllv_epi64(p_lo, s), mask52);
            let lo_1 = _mm512_srlv_epi64(p_lo, rshift);
            let hi_1 = _mm512_and_si512(_mm512_sllv_epi64(h_lo, s), mask52);
            let d1 = _mm512_add_epi64(hi_1, lo_1);
            let hi_2 = _mm512_srlv_epi64(h_lo, rshift);
            let top_2 = _mm512_sllv_epi64(h_top, s);
            let d2 = _mm512_add_epi64(top_2, hi_2);

            pos0 = _mm512_mask_add_epi64(pos0, pos_m, pos0, d0);
            pos1 = _mm512_mask_add_epi64(pos1, pos_m, pos1, d1);
            pos2 = _mm512_mask_add_epi64(pos2, pos_m, pos2, d2);
            neg0 = _mm512_mask_add_epi64(neg0, neg_m, neg0, d0);
            neg1 = _mm512_mask_add_epi64(neg1, neg_m, neg1, d1);
            neg2 = _mm512_mask_add_epi64(neg2, neg_m, neg2, d2);

            chunk_count += 1;
            if chunk_count == DRAIN_CHUNKS {
                drain_zmm(pos0, pos1, pos2, &mut pos_tot);
                drain_zmm(neg0, neg1, neg2, &mut neg_tot);
                pos0 = zero;
                pos1 = zero;
                pos2 = zero;
                neg0 = zero;
                neg1 = zero;
                neg2 = zero;
                chunk_count = 0;
            }
        }
        i += 8;
    }

    if !had_active {
        return None;
    }

    if chunk_count != 0 {
        drain_zmm(pos0, pos1, pos2, &mut pos_tot);
        drain_zmm(neg0, neg1, neg2, &mut neg_tot);
    }

    // At least one active normal product was accumulated and every lane was
    // validated normal or zero, so exact cancellation is always +0.0 under
    // IEEE 754 round-to-nearest-even (matching ReproAcc::finalize).
    if pos_tot == neg_tot {
        return Some(0.0);
    }

    // Exact two's-complement difference `pos_tot - neg_tot` in 384 bits.
    let mut diff = [0_u64; 6];
    let mut borrow = 0_u64;
    for k in 0..6 {
        let (d1, b1) = pos_tot[k].overflowing_sub(neg_tot[k]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        diff[k] = d2;
        borrow = u64::from(b1) + u64::from(b2);
    }

    Some(round_signed(diff, (e_base as i32) - 2150))
}

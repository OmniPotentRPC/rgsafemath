// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Rank-invariant, bit-exact reproducible superaccumulator (`ReproAcc`).
//!
//! Solves parallel and distributed **rank indeterminism** (OpenMP, Rayon, MPI
//! `MPI_Allreduce`) where standard floating-point summation produces different
//! bit patterns depending on thread count, rank count, reduction-tree topology,
//! or scheduling order.
//!
//! # Mathematical Design
//!
//! Every finite IEEE 754 `binary64` number has the exact form
//! \((-1)^s \cdot m \cdot 2^e\) where \(0 \le m < 2^{53}\) and
//! \(-1074 \le e \le 971\) (covering both subnormals down to \(2^{-1074}\) and
//! normals up to \((2^{53}-1)\cdot 2^{971}\)). The entire exponent span is
//! \(971 + 53 - (-1074) = 2098\) bits.
//!
//! `ReproAcc` represents the exact mathematical sum in a fixed-size, stack-only,
//! `#[repr(C)]` signed radix-\(2^{32}\) superaccumulator of 67 `i64` limbs
//! (\(67 \times 32 = 2144 > 2098\) bits):
//! \[
//!   V = \sum_{k=0}^{66} \mathrm{bins}[k] \cdot 2^{32k - 1074}.
//! \]
//! Each `i64` limb holds a signed 32-bit digit plus 31 bits of lazy carry
//! headroom, absorbing millions of additions before a carry pass is required.
//!
//! Because integer limb addition is **strictly associative and commutative**,
//! `ReproAcc::merge` is an exact monoid homomorphism: for any permutation of
//! inputs, any thread/rank count \(P\), and any reduction tree,
//! `ReproAcc::finalize()` yields the **exact same correctly rounded `binary64`
//! bit pattern** (within \(0.5\,\mathrm{ULP}\) of the exact mathematical sum).

use crate::eft::two_prod_fma;

/// Number of signed radix-\(2^{32}\) limbs covering all finite `binary64` values.
/// \(67 \times 32 = 2144\) bits \(> 2098\) bits required for \(2^{-1074}\) to \(2^{1024}\).
pub const REPRO_LIMBS: usize = 67;

/// Minimum exponent of a finite `binary64` significand (subnormal LSB = \(2^{-1074}\)).
const MIN_EXP: i32 = -1074;

/// Carry normalization cadence: flush carries well before any `i64` limb can
/// overflow (\(\pm 2^{62}\) vs per-add limb contribution \(\le 2^{32}\)).
const NORMALIZE_INTERVAL: u32 = 1 << 20;

const FLAG_HAS_NAN: u32 = 1 << 0;
const FLAG_HAS_POS_INF: u32 = 1 << 1;
const FLAG_HAS_NEG_INF: u32 = 1 << 2;
const FLAG_HAS_POS_ZERO_OR_NONZERO: u32 = 1 << 3;
const FLAG_HAS_NEG_ZERO: u32 = 1 << 4;

/// Fixed-size, `no_std`, `#[repr(C)]` bit-exact superaccumulator (560 bytes).
///
/// Safe to transmit verbatim over MPI (`MPI_BYTE` / custom `MPI_Op`) or merge
/// across threads with `ReproAcc::merge`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ReproAcc {
    /// Signed radix-\(2^{32}\) limbs representing \(\sum_k \mathrm{bins}[k] \cdot 2^{32k - 1074}\).
    pub bins: [i64; REPRO_LIMBS],
    /// Pending unnormalized additions since the last carry pass.
    pub pending: u32,
    /// Bitmask of IEEE 754 special values observed (`NaN`, `±Inf`, `-0.0`).
    pub flags: u32,
    /// First observed NaN payload bits (for deterministic propagation).
    pub nan_bits: u64,
}

impl Default for ReproAcc {
    fn default() -> Self {
        Self::new()
    }
}

impl ReproAcc {
    /// Create a zero-initialized superaccumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            bins: [0i64; REPRO_LIMBS],
            pending: 0,
            flags: 0,
            nan_bits: 0,
        }
    }

    /// Accumulate a single `binary64` value exactly.
    #[inline]
    pub fn add(&mut self, x: f64) {
        let bits = x.to_bits();
        let exp_bits = ((bits >> 52) & 0x7ff) as u32;

        // Fast path: finite normal binary64 (exp_bits in 1..=2046).
        // Wrapping sub maps 0 -> u32::MAX and 2047 -> 2046, catching both
        // specials and zeros/subnormals in a single unsigned comparison.
        let exp_m1 = exp_bits.wrapping_sub(1);
        if exp_m1 < 2046 {
            self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
            self.add_normal_unchecked(bits, exp_m1);
            self.pending = self.pending.wrapping_add(1);
            if self.pending >= NORMALIZE_INTERVAL {
                self.normalize();
            }
            return;
        }

        let frac = bits & ((1u64 << 52) - 1);
        let neg = (bits >> 63) != 0;

        if exp_bits == 0x7ff {
            if frac != 0 {
                if (self.flags & FLAG_HAS_NAN) == 0 {
                    self.nan_bits = bits;
                }
                self.flags |= FLAG_HAS_NAN;
            } else if neg {
                self.flags |= FLAG_HAS_NEG_INF;
            } else {
                self.flags |= FLAG_HAS_POS_INF;
            }
            return;
        }

        if frac == 0 {
            if neg {
                self.flags |= FLAG_HAS_NEG_ZERO;
            } else {
                self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
            }
            return;
        }

        // Subnormal: value = (-1)^neg * frac * 2^{-1074}, bit_pos = 0 -> limb 0, shift 0.
        self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
        let lo = (frac & 0xffff_ffff) as i64;
        let mid = (frac >> 32) as i64;
        let sign_mask = (bits as i64) >> 63;
        self.bins[0] += (lo ^ sign_mask) - sign_mask;
        self.bins[1] += (mid ^ sign_mask) - sign_mask;

        self.pending = self.pending.wrapping_add(1);
        if self.pending >= NORMALIZE_INTERVAL {
            self.normalize();
        }
    }

    /// Branchless pure-64-bit exact accumulation for a finite normal `binary64`
    /// (`exp_m1 = exp_bits - 1` strictly in `0..2046`).
    #[inline(always)]
    fn add_normal_unchecked(&mut self, bits: u64, exp_m1: u32) {
        let limb = (exp_m1 >> 5) as usize; // 0..=63 => limb + 2 <= 65 < REPRO_LIMBS (67)
        let shift = exp_m1 & 31; // 0..=31
        let mant = (1u64 << 52) | (bits & 0x000f_ffff_ffff_ffff);
        // Pure 64-bit split of `(mant as u128) << shift` across 3 radix-2^32 limbs:
        // `32 - shift` is always in `1..=32` (< 64), so zero branches and zero u128!
        let lo = (mant << shift) & 0xffff_ffff;
        let upper = mant >> (32 - shift);
        let mid = upper & 0xffff_ffff;
        let hi = upper >> 32;
        let sign_mask = (bits as i64) >> 63;
        let slo = ((lo as i64) ^ sign_mask) - sign_mask;
        let smid = ((mid as i64) ^ sign_mask) - sign_mask;
        let shi = ((hi as i64) ^ sign_mask) - sign_mask;
        // Safety: exp_m1 < 2046 => limb <= 63 => limb + 2 <= 65 < REPRO_LIMBS (67).
        unsafe {
            *self.bins.get_unchecked_mut(limb) += slo;
            *self.bins.get_unchecked_mut(limb + 1) += smid;
            *self.bins.get_unchecked_mut(limb + 2) += shi;
        }
    }

    /// Accumulate an entire slice of `f64` values exactly.
    ///
    /// Uses runtime-dispatched AVX-512F (8-wide branchless unpack + same-limb
    /// vector register accumulation) or AVX2 (4-wide) on x86_64, falling back
    /// to a chunked branchless 64-bit loop on all other targets. Produces the
    /// exact same mathematical superaccumulator state bit-for-bit on every ISA.
    #[inline]
    pub fn add_slice(&mut self, xs: &[f64]) {
        if xs.is_empty() {
            return;
        }
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx512f") && xs.len() >= 16 {
                // Safety: runtime check confirmed AVX-512F.
                unsafe { self.add_slice_avx512(xs) };
                return;
            }
            if std::is_x86_feature_detected!("avx2") && xs.len() >= 8 {
                // Safety: runtime check confirmed AVX2.
                unsafe { self.add_slice_avx2(xs) };
                return;
            }
        }
        self.add_slice_scalar(xs);
    }

    /// Chunked branchless 64-bit scalar `add_slice` (hoists carry normalization
    /// out of the inner loop).
    #[inline]
    fn add_slice_scalar(&mut self, xs: &[f64]) {
        const CHUNK: usize = (NORMALIZE_INTERVAL as usize) >> 1;
        for chunk in xs.chunks(CHUNK) {
            if self.pending >= (NORMALIZE_INTERVAL >> 1) {
                self.normalize();
            }
            let mut saw_normal = false;
            for &x in chunk {
                let bits = x.to_bits();
                let exp_m1 = (((bits >> 52) & 0x7ff) as u32).wrapping_sub(1);
                if exp_m1 < 2046 {
                    saw_normal = true;
                    self.add_normal_unchecked(bits, exp_m1);
                } else {
                    self.add(x);
                }
            }
            if saw_normal {
                self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
            }
            self.pending = self.pending.saturating_add(chunk.len() as u32);
            if self.pending >= NORMALIZE_INTERVAL {
                self.normalize();
            }
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[target_feature(enable = "avx512f")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn add_slice_avx512(&mut self, xs: &[f64]) {
        use core::arch::x86_64::*;

        const CHUNK: usize = (NORMALIZE_INTERVAL as usize) >> 1;
        let v_0x7ff = _mm512_set1_epi64(0x7ff);
        let v_one = _mm512_set1_epi64(1);
        let v_2046 = _mm512_set1_epi64(2046);
        let v_31 = _mm512_set1_epi64(31);
        let v_32 = _mm512_set1_epi64(32);
        let v_frac_mask = _mm512_set1_epi64(0x000f_ffff_ffff_ffff_u64 as i64);
        let v_implicit = _mm512_set1_epi64((1u64 << 52) as i64);
        let v_mask32 = _mm512_set1_epi64(0xffff_ffff_u64 as i64);

        for chunk in xs.chunks(CHUNK) {
            if self.pending >= (NORMALIZE_INTERVAL >> 1) {
                self.normalize();
            }
            let ptr = chunk.as_ptr();
            let len = chunk.len();
            let mut i = 0usize;
            let mut saw_normal = false;

            // Same-limb vector accumulator: avoids all memory scatter and
            // horizontal reductions whenever 8 consecutive elements land in
            // the same radix-2^32 bucket (typical across scientific arrays).
            let mut cur_limb = usize::MAX;
            let mut acc_lo = _mm512_setzero_si512();
            let mut acc_mid = _mm512_setzero_si512();
            let mut acc_hi = _mm512_setzero_si512();

            let mut limbs_buf = [0i64; 8];
            let mut slo_buf = [0i64; 8];
            let mut smid_buf = [0i64; 8];
            let mut shi_buf = [0i64; 8];

            while i + 8 <= len {
                let vbits = _mm512_loadu_si512(ptr.add(i) as *const _);
                let vexp = _mm512_and_si512(_mm512_srli_epi64::<52>(vbits), v_0x7ff);
                let vexp_m1 = _mm512_sub_epi64(vexp, v_one);
                let mask_norm = _mm512_cmplt_epu64_mask(vexp_m1, v_2046);

                if mask_norm != 0xff {
                    if cur_limb != usize::MAX {
                        *self.bins.get_unchecked_mut(cur_limb) += _mm512_reduce_add_epi64(acc_lo);
                        *self.bins.get_unchecked_mut(cur_limb + 1) +=
                            _mm512_reduce_add_epi64(acc_mid);
                        *self.bins.get_unchecked_mut(cur_limb + 2) +=
                            _mm512_reduce_add_epi64(acc_hi);
                        cur_limb = usize::MAX;
                    }
                    for k in 0..8 {
                        self.add(*ptr.add(i + k));
                    }
                    i += 8;
                    continue;
                }

                saw_normal = true;
                let vlimb = _mm512_srli_epi64::<5>(vexp_m1);
                let vshift = _mm512_and_si512(vexp_m1, v_31);
                let vrshift = _mm512_sub_epi64(v_32, vshift);
                let vmant = _mm512_or_si512(_mm512_and_si512(vbits, v_frac_mask), v_implicit);
                let vlo = _mm512_and_si512(_mm512_sllv_epi64(vmant, vshift), v_mask32);
                let vupper = _mm512_srlv_epi64(vmant, vrshift);
                let vmid = _mm512_and_si512(vupper, v_mask32);
                let vhi = _mm512_srli_epi64::<32>(vupper);

                let vsign = _mm512_srai_epi64::<63>(vbits);
                let vslo = _mm512_sub_epi64(_mm512_xor_si512(vlo, vsign), vsign);
                let vsmid = _mm512_sub_epi64(_mm512_xor_si512(vmid, vsign), vsign);
                let vshi = _mm512_sub_epi64(_mm512_xor_si512(vhi, vsign), vsign);

                let vlimb0 = _mm512_broadcastq_epi64(_mm512_castsi512_si128(vlimb));
                if _mm512_cmpeq_epi64_mask(vlimb, vlimb0) == 0xff {
                    let limb0 = _mm_cvtsi128_si64(_mm512_castsi512_si128(vlimb)) as usize;
                    if limb0 == cur_limb {
                        acc_lo = _mm512_add_epi64(acc_lo, vslo);
                        acc_mid = _mm512_add_epi64(acc_mid, vsmid);
                        acc_hi = _mm512_add_epi64(acc_hi, vshi);
                    } else {
                        if cur_limb != usize::MAX {
                            *self.bins.get_unchecked_mut(cur_limb) +=
                                _mm512_reduce_add_epi64(acc_lo);
                            *self.bins.get_unchecked_mut(cur_limb + 1) +=
                                _mm512_reduce_add_epi64(acc_mid);
                            *self.bins.get_unchecked_mut(cur_limb + 2) +=
                                _mm512_reduce_add_epi64(acc_hi);
                        }
                        cur_limb = limb0;
                        acc_lo = vslo;
                        acc_mid = vsmid;
                        acc_hi = vshi;
                    }
                } else {
                    _mm512_storeu_si512(limbs_buf.as_mut_ptr() as *mut _, vlimb);
                    _mm512_storeu_si512(slo_buf.as_mut_ptr() as *mut _, vslo);
                    _mm512_storeu_si512(smid_buf.as_mut_ptr() as *mut _, vsmid);
                    _mm512_storeu_si512(shi_buf.as_mut_ptr() as *mut _, vshi);
                    for k in 0..8 {
                        let l = limbs_buf[k] as usize;
                        *self.bins.get_unchecked_mut(l) += slo_buf[k];
                        *self.bins.get_unchecked_mut(l + 1) += smid_buf[k];
                        *self.bins.get_unchecked_mut(l + 2) += shi_buf[k];
                    }
                }
                i += 8;
            }

            if cur_limb != usize::MAX {
                *self.bins.get_unchecked_mut(cur_limb) += _mm512_reduce_add_epi64(acc_lo);
                *self.bins.get_unchecked_mut(cur_limb + 1) += _mm512_reduce_add_epi64(acc_mid);
                *self.bins.get_unchecked_mut(cur_limb + 2) += _mm512_reduce_add_epi64(acc_hi);
            }
            if saw_normal {
                self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
            }
            while i < len {
                self.add(*ptr.add(i));
                i += 1;
            }
            self.pending = self.pending.saturating_add(len as u32);
            if self.pending >= NORMALIZE_INTERVAL {
                self.normalize();
            }
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn add_slice_avx2(&mut self, xs: &[f64]) {
        use core::arch::x86_64::*;

        const CHUNK: usize = (NORMALIZE_INTERVAL as usize) >> 1;
        let v_0x7ff = _mm256_set1_epi64x(0x7ff);
        let v_one = _mm256_set1_epi64x(1);
        let v_2046 = _mm256_set1_epi64x(2046);
        let v_31 = _mm256_set1_epi64x(31);
        let v_32 = _mm256_set1_epi64x(32);
        let v_zero = _mm256_setzero_si256();
        let v_frac_mask = _mm256_set1_epi64x(0x000f_ffff_ffff_ffff_u64 as i64);
        let v_implicit = _mm256_set1_epi64x((1u64 << 52) as i64);
        let v_mask32 = _mm256_set1_epi64x(0xffff_ffff_u64 as i64);

        for chunk in xs.chunks(CHUNK) {
            if self.pending >= (NORMALIZE_INTERVAL >> 1) {
                self.normalize();
            }
            let ptr = chunk.as_ptr();
            let len = chunk.len();
            let mut i = 0usize;
            let mut saw_normal = false;

            let mut limbs_buf = [0i64; 4];
            let mut slo_buf = [0i64; 4];
            let mut smid_buf = [0i64; 4];
            let mut shi_buf = [0i64; 4];

            while i + 4 <= len {
                let vbits = _mm256_loadu_si256(ptr.add(i) as *const _);
                let vexp = _mm256_and_si256(_mm256_srli_epi64::<52>(vbits), v_0x7ff);
                // All 4 lanes normal iff every vexp > 0 and every vexp < 2047.
                let gt0 = _mm256_cmpgt_epi64(vexp, v_zero);
                let lt2047 = _mm256_cmpgt_epi64(_mm256_set1_epi64x(2047), vexp);
                if _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_and_si256(gt0, lt2047))) != 0xf {
                    for k in 0..4 {
                        self.add(*ptr.add(i + k));
                    }
                    i += 4;
                    continue;
                }

                saw_normal = true;
                let vexp_m1 = _mm256_sub_epi64(vexp, v_one);
                let vlimb = _mm256_srli_epi64::<5>(vexp_m1);
                let vshift = _mm256_and_si256(vexp_m1, v_31);
                let vrshift = _mm256_sub_epi64(v_32, vshift);
                let vmant = _mm256_or_si256(_mm256_and_si256(vbits, v_frac_mask), v_implicit);
                let vlo = _mm256_and_si256(_mm256_sllv_epi64(vmant, vshift), v_mask32);
                let vupper = _mm256_srlv_epi64(vmant, vrshift);
                let vmid = _mm256_and_si256(vupper, v_mask32);
                let vhi = _mm256_srli_epi64::<32>(vupper);

                let vsign = _mm256_sub_epi64(v_zero, _mm256_srli_epi64::<63>(vbits));
                let vslo = _mm256_sub_epi64(_mm256_xor_si256(vlo, vsign), vsign);
                let vsmid = _mm256_sub_epi64(_mm256_xor_si256(vmid, vsign), vsign);
                let vshi = _mm256_sub_epi64(_mm256_xor_si256(vhi, vsign), vsign);

                let _ = v_2046;
                _mm256_storeu_si256(limbs_buf.as_mut_ptr() as *mut _, vlimb);
                _mm256_storeu_si256(slo_buf.as_mut_ptr() as *mut _, vslo);
                _mm256_storeu_si256(smid_buf.as_mut_ptr() as *mut _, vsmid);
                _mm256_storeu_si256(shi_buf.as_mut_ptr() as *mut _, vshi);
                for k in 0..4 {
                    let l = limbs_buf[k] as usize;
                    *self.bins.get_unchecked_mut(l) += slo_buf[k];
                    *self.bins.get_unchecked_mut(l + 1) += smid_buf[k];
                    *self.bins.get_unchecked_mut(l + 2) += shi_buf[k];
                }
                i += 4;
            }
            if saw_normal {
                self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
            }
            while i < len {
                self.add(*ptr.add(i));
                i += 1;
            }
            self.pending = self.pending.saturating_add(len as u32);
            if self.pending >= NORMALIZE_INTERVAL {
                self.normalize();
            }
        }
    }

    /// Accumulate a dot product slice pair `sum_i x[i] * y[i]` exactly.
    ///
    /// Uses AVX-512F 8-wide exact FMA `two_prod_fma` feeding directly into
    /// the superaccumulator on x86_64.
    #[inline]
    pub fn add_dot_slice(&mut self, x: &[f64], y: &[f64]) {
        let n = x.len().min(y.len());
        if n == 0 {
            return;
        }
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx512f") && n >= 16 {
                // Safety: runtime check confirmed AVX-512F.
                unsafe { self.add_dot_slice_avx512(&x[..n], &y[..n]) };
                return;
            }
        }
        for i in 0..n {
            self.add_prod(x[i], y[i]);
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[target_feature(enable = "avx512f")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn add_dot_slice_avx512(&mut self, x: &[f64], y: &[f64]) {
        use core::arch::x86_64::*;

        // Process in blocks of 4096 pairs -> 8192 exact terms fed into add_slice_avx512
        // from stack-resident L1 buffers (zero heap allocation, full same-limb AVX-512F speed!).
        const BLK: usize = 512;
        let mut p_buf = [0.0f64; BLK];
        let mut e_buf = [0.0f64; BLK];
        let v_0x7ff = _mm512_set1_epi64(0x7ff);
        let v_min_exp = _mm512_set1_epi64(54);
        let v_max_span = _mm512_set1_epi64(2047 - 54);
        let v_zero_pd = _mm512_setzero_pd();

        let n = x.len();
        let mut offset = 0usize;
        while offset < n {
            let chunk_n = (n - offset).min(BLK);
            let xp = x.as_ptr().add(offset);
            let yp = y.as_ptr().add(offset);
            let mut p_cnt = 0usize;
            let mut e_cnt = 0usize;
            let mut i = 0usize;

            while i + 8 <= chunk_n {
                let vx = _mm512_loadu_pd(xp.add(i));
                let vy = _mm512_loadu_pd(yp.add(i));
                let vp = _mm512_mul_pd(vx, vy);
                let vp_bits = _mm512_castpd_si512(vp);
                let vp_exp = _mm512_and_si512(_mm512_srli_epi64::<52>(vp_bits), v_0x7ff);
                // Safe exact two_prod_fma iff exp_bits(p) in [54, 2046] (neither
                // p nor e can underflow into subnormal rounding or overflow to Inf/NaN).
                let safe_mask =
                    _mm512_cmplt_epu64_mask(_mm512_sub_epi64(vp_exp, v_min_exp), v_max_span);
                if safe_mask == 0xff {
                    let ve = _mm512_fmsub_pd(vx, vy, vp);
                    _mm512_storeu_pd(p_buf.as_mut_ptr().add(p_cnt), vp);
                    p_cnt += 8;
                    if _mm512_cmp_pd_mask::<_CMP_NEQ_OQ>(ve, v_zero_pd) != 0 {
                        _mm512_storeu_pd(e_buf.as_mut_ptr().add(e_cnt), ve);
                        e_cnt += 8;
                    }
                } else {
                    for k in 0..8 {
                        self.add_prod(*xp.add(i + k), *yp.add(i + k));
                    }
                }
                i += 8;
            }
            if p_cnt > 0 {
                self.add_slice_avx512(&p_buf[..p_cnt]);
            }
            if e_cnt > 0 {
                self.add_slice_avx512(&e_buf[..e_cnt]);
            }
            while i < chunk_n {
                self.add_prod(*xp.add(i), *yp.add(i));
                i += 1;
            }
            offset += chunk_n;
        }
    }

    /// Accumulate the exact product `a * b` without intermediate rounding.
    ///
    /// Uses `two_prod_fma(a, b)` to split `a * b = p + e` exactly for normal
    /// ranges; handles special values and subnormal underflow cleanly.
    #[inline]
    pub fn add_prod(&mut self, a: f64, b: f64) {
        if !a.is_finite() || !b.is_finite() {
            self.add(a * b);
            return;
        }
        if a == 0.0 || b == 0.0 {
            self.add(a * b);
            return;
        }
        // Check for extreme exponent products that could overflow/underflow `a * b`
        // before `two_prod_fma` — scale both operands by exact powers of two if needed
        // is not needed when product stays in normal range; for normal products
        // `two_prod_fma` is exact.
        let (p, e) = two_prod_fma(a, b);
        if p.is_finite() && e.is_finite() {
            self.add(p);
            if e != 0.0 {
                self.add(e);
            }
        } else {
            self.add(p);
        }
    }

    /// Propagate signed carries across all 67 limbs so every limb lies in `[0, 2^32)`
    /// (except the top limb which carries the overall sign).
    pub fn normalize(&mut self) {
        let mut carry: i64 = 0;
        for limb in &mut self.bins[..REPRO_LIMBS - 1] {
            let v = *limb + carry;
            // Arithmetic right shift extracts floor(v / 2^32); remainder is in [0, 2^32 - 1].
            carry = v >> 32;
            *limb = v & 0xffff_ffff;
        }
        self.bins[REPRO_LIMBS - 1] += carry;
        self.pending = 0;
    }

    /// Associatively and commutatively merge `other` into `self`.
    ///
    /// Produces the exact same mathematical state regardless of merge order or
    /// reduction tree topology.
    pub fn merge(&mut self, other: &Self) {
        if (self.flags & FLAG_HAS_NAN) == 0 && (other.flags & FLAG_HAS_NAN) != 0 {
            self.nan_bits = other.nan_bits;
        }
        self.flags |= other.flags;

        // Normalize beforehand if combined pending counts could threaten i64 headroom.
        if (self.pending as u64) + (other.pending as u64) >= (NORMALIZE_INTERVAL as u64) {
            self.normalize();
        }
        for i in 0..REPRO_LIMBS {
            self.bins[i] += other.bins[i];
        }
        self.pending = self.pending.saturating_add(other.pending);
        if self.pending >= NORMALIZE_INTERVAL {
            self.normalize();
        }
    }

    /// Correctly round the exact superaccumulator value to IEEE 754 `binary64`
    /// (round-to-nearest-even).
    pub fn finalize(&self) -> f64 {
        if (self.flags & FLAG_HAS_NAN) != 0 {
            return f64::from_bits(self.nan_bits);
        }
        let has_pos_inf = (self.flags & FLAG_HAS_POS_INF) != 0;
        let has_neg_inf = (self.flags & FLAG_HAS_NEG_INF) != 0;
        if has_pos_inf && has_neg_inf {
            return f64::NAN;
        }
        if has_pos_inf {
            return f64::INFINITY;
        }
        if has_neg_inf {
            return f64::NEG_INFINITY;
        }

        let mut work = *self;
        work.normalize();

        // Determine sign from top limb (all lower limbs are in [0, 2^32 - 1]).
        let negative = work.bins[REPRO_LIMBS - 1] < 0;

        // Compute exact magnitude in unsigned 32-bit limbs `mag[0..REPRO_LIMBS]`.
        let mut mag = [0u32; REPRO_LIMBS];
        let top_extra: u64 = if !negative {
            for (dst, &src) in mag[..REPRO_LIMBS - 1]
                .iter_mut()
                .zip(work.bins[..REPRO_LIMBS - 1].iter())
            {
                *dst = src as u32;
            }
            let top = work.bins[REPRO_LIMBS - 1] as u64;
            mag[REPRO_LIMBS - 1] = (top & 0xffff_ffff) as u32;
            top >> 32
        } else {
            // Two's complement negation of the signed multi-limb integer.
            let mut borrow: i64 = 0;
            // `i` indexes both the signed bins and the unsigned magnitude.
            #[allow(clippy::needless_range_loop)]
            for i in 0..REPRO_LIMBS - 1 {
                let v = -work.bins[i] - borrow;
                if v < 0 {
                    // v is in [-2^32, -1]; add 2^32 and borrow 1
                    mag[i] = (v + (1i64 << 32)) as u32;
                    borrow = 1;
                } else {
                    mag[i] = v as u32;
                    borrow = 0;
                }
            }
            let top = (-work.bins[REPRO_LIMBS - 1] - borrow) as u64;
            mag[REPRO_LIMBS - 1] = (top & 0xffff_ffff) as u32;
            top >> 32
        };

        // Find the most significant bit of the exact magnitude.
        if top_extra > 0 {
            // Magnitude >= 2^(67*32 - 1074) = 2^1070 >> f64::MAX (~2^1024) -> overflow.
            return if negative {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }

        let mut msb_limb = None;
        for i in (0..REPRO_LIMBS).rev() {
            if mag[i] != 0 {
                msb_limb = Some(i);
                break;
            }
        }
        let Some(hi_idx) = msb_limb else {
            // Exact mathematical zero: preserve -0.0 iff every input was -0.0.
            let only_neg_zero = (self.flags & FLAG_HAS_NEG_ZERO) != 0
                && (self.flags & FLAG_HAS_POS_ZERO_OR_NONZERO) == 0;
            return if only_neg_zero { -0.0 } else { 0.0 };
        };

        let bit_in_limb = 31 - mag[hi_idx].leading_zeros() as usize;
        // Exact bit index from LSB (bit 0 corresponds to 2^{-1074}).
        let msb_bit = hi_idx * 32 + bit_in_limb;
        // True unbiased exponent of the MSB: e_msb = msb_bit - 1074.
        let e_msb = (msb_bit as i32) + MIN_EXP;

        if e_msb > 1023 {
            return if negative {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }

        // Helper to read bit `k` (0-indexed from LSB = 2^{-1074}) of `mag`.
        let get_bit = |k: usize| -> u64 {
            let l = k >> 5;
            let b = k & 31;
            if l < REPRO_LIMBS {
                ((mag[l] >> b) & 1) as u64
            } else {
                0
            }
        };

        // Helper to check if any bit strictly below `k` is nonzero (sticky bit).
        let has_sticky_below = |k: usize| -> bool {
            if k == 0 {
                return false;
            }
            let l = k >> 5;
            let b = k & 31;
            if b > 0 && (mag[l] & ((1u32 << b) - 1)) != 0 {
                return true;
            }
            for &word in &mag[..l] {
                if word != 0 {
                    return true;
                }
            }
            false
        };

        let sign_bit = if negative { 1u64 << 63 } else { 0u64 };

        if e_msb < -1022 {
            // Subnormal result (or rounds up to smallest normal 2^{-1022}).
            // Subnormal LSB is bit 0 (2^{-1074}), so bits 0..52 are exact with zero rounding!
            let mut frac: u64 = 0;
            let lo_w = mag[0] as u64;
            let hi_w = (mag[1] as u64) & ((1u64 << 20) - 1);
            frac |= lo_w | (hi_w << 32);
            // Note: because e_msb < -1022, msb_bit < 52, so frac < 2^52 and there are no
            // fractional bits below 2^{-1074}.
            return f64::from_bits(sign_bit | frac);
        }

        // Normal result: top 53 bits are bits [msb_bit - 52 ..= msb_bit].
        // Extract across at most 3 consecutive 32-bit limbs in O(1) instructions.
        let lsb_bit = msb_bit - 52;
        let l0 = lsb_bit >> 5;
        let s = (lsb_bit & 31) as u32;
        let w0 = mag[l0] as u64;
        let w1 = if l0 + 1 < REPRO_LIMBS {
            mag[l0 + 1] as u64
        } else {
            0
        };
        let w2 = if s > 11 && l0 + 2 < REPRO_LIMBS {
            mag[l0 + 2] as u64
        } else {
            0
        };
        let mut sig = ((w0 >> s) | (w1 << (32 - s)) | if s > 11 { w2 << (64 - s) } else { 0 })
            & ((1u64 << 53) - 1);

        // Round-to-nearest-even using guard bit (lsb_bit - 1) and sticky bits (< lsb_bit - 1).
        if lsb_bit > 0 {
            let guard = get_bit(lsb_bit - 1);
            let sticky = has_sticky_below(lsb_bit - 1);
            if guard == 1 && (sticky || (sig & 1) == 1) {
                sig += 1;
            }
        }

        let mut biased_exp = (e_msb + 1023) as u64;
        if sig == (1u64 << 53) {
            // Significand carried into 2^53: renormalize exponent.
            sig >>= 1;
            biased_exp += 1;
            if biased_exp >= 0x7ff {
                return if negative {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
            }
        }

        let frac = sig & ((1u64 << 52) - 1);
        f64::from_bits(sign_bit | (biased_exp << 52) | frac)
    }
}

/// Compact 9-limb window fast path for small slices (`2 <= xs.len() <= 32`).
///
/// Covers any set of finite normals (plus signed zeros) whose exponents span at
/// most 5 radix-`2^32` buckets (a dynamic range of `2^160 ~ 1.46e48`, which
/// includes essentially all molecular-dynamics reductions such as Steinhardt
/// `q_l` and CHILL+). Uses 72 bytes on the stack instead of zeroing, copying,
/// and normalizing the full 67-limb (560-byte) `ReproAcc`, while producing the
/// exact same IEEE 754 `binary64` bit pattern. Returns `None` to fall back to
/// `ReproAcc` when specials, subnormals, or > `2^160` exponent spans appear.
#[inline]
fn repro_sum_small_window(xs: &[f64]) -> Option<f64> {
    const WIN: usize = 9;
    let mut min_limb = usize::MAX;
    let mut max_limb = 0usize;
    let mut saw_pos_zero_or_nonzero = false;
    let mut saw_neg_zero = false;

    for &x in xs {
        let bits = x.to_bits();
        let exp_bits = ((bits >> 52) & 0x7ff) as u32;
        let exp_m1 = exp_bits.wrapping_sub(1);
        if exp_m1 < 2046 {
            saw_pos_zero_or_nonzero = true;
            let limb = (exp_m1 >> 5) as usize;
            if limb < min_limb {
                min_limb = limb;
            }
            if limb > max_limb {
                max_limb = limb;
            }
        } else if (bits & 0x7fff_ffff_ffff_ffff) == 0 {
            if (bits >> 63) != 0 {
                saw_neg_zero = true;
            } else {
                saw_pos_zero_or_nonzero = true;
            }
        } else {
            // NaN, Inf, or subnormal -> use full ReproAcc.
            return None;
        }
    }

    if min_limb == usize::MAX {
        // Every element was +/-0.0.
        return Some(if saw_neg_zero && !saw_pos_zero_or_nonzero {
            -0.0
        } else {
            0.0
        });
    }

    if max_limb - min_limb > WIN - 4 {
        return None;
    }

    let base = min_limb;
    let mut bins = [0i64; WIN];
    for &x in xs {
        let bits = x.to_bits();
        let exp_m1 = (((bits >> 52) & 0x7ff) as u32).wrapping_sub(1);
        if exp_m1 >= 2046 {
            continue; // +/-0.0
        }
        let rel = ((exp_m1 >> 5) as usize) - base;
        let shift = exp_m1 & 31;
        let mant = (1u64 << 52) | (bits & 0x000f_ffff_ffff_ffff);
        let lo = (mant << shift) & 0xffff_ffff;
        let upper = mant >> (32 - shift);
        let mid = upper & 0xffff_ffff;
        let hi = upper >> 32;
        let sign_mask = (bits as i64) >> 63;
        bins[rel] += ((lo as i64) ^ sign_mask) - sign_mask;
        bins[rel + 1] += ((mid as i64) ^ sign_mask) - sign_mask;
        bins[rel + 2] += ((hi as i64) ^ sign_mask) - sign_mask;
    }

    // Carry normalization across the 9 active limbs.
    let mut carry: i64 = 0;
    for limb in &mut bins[..WIN - 1] {
        let v = *limb + carry;
        carry = v >> 32;
        *limb = v & 0xffff_ffff;
    }
    bins[WIN - 1] += carry;

    let negative = bins[WIN - 1] < 0;
    let mut mag = [0u32; WIN];
    let top_extra: u64 = if !negative {
        for i in 0..WIN - 1 {
            mag[i] = bins[i] as u32;
        }
        let top = bins[WIN - 1] as u64;
        mag[WIN - 1] = (top & 0xffff_ffff) as u32;
        top >> 32
    } else {
        let mut borrow: i64 = 0;
        for i in 0..WIN - 1 {
            let v = -bins[i] - borrow;
            if v < 0 {
                mag[i] = (v + (1i64 << 32)) as u32;
                borrow = 1;
            } else {
                mag[i] = v as u32;
                borrow = 0;
            }
        }
        let top = (-bins[WIN - 1] - borrow) as u64;
        mag[WIN - 1] = (top & 0xffff_ffff) as u32;
        top >> 32
    };

    if top_extra > 0 {
        let e_top = ((base + WIN) * 32) as i32 + MIN_EXP;
        if e_top > 1023 {
            return Some(if negative {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            });
        }
        // top_extra != 0 only if magnitude carried past limb WIN-1; fall back
        // to full ReproAcc (cannot happen for xs.len() <= 32 anyway since
        // bins[WIN-1] <= 32).
        return None;
    }

    let mut hi_idx = WIN;
    for i in (0..WIN).rev() {
        if mag[i] != 0 {
            hi_idx = i;
            break;
        }
    }
    if hi_idx == WIN {
        return Some(0.0);
    }

    let bit_in_limb = 31 - mag[hi_idx].leading_zeros() as usize;
    let local_msb = hi_idx * 32 + bit_in_limb;
    let msb_bit = base * 32 + local_msb;
    let e_msb = (msb_bit as i32) + MIN_EXP;

    if e_msb > 1023 {
        return Some(if negative {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }

    let sign_bit = if negative { 1u64 << 63 } else { 0u64 };

    if e_msb < -1022 {
        // Subnormal exact representation (bits 0..52 from absolute bit 0).
        let frac = if base == 0 {
            (mag[0] as u64) | (((mag[1] as u64) & ((1u64 << 20) - 1)) << 32)
        } else {
            // base == 1, msb_bit < 52 -> bits 32..51 live in mag[0]
            ((mag[0] as u64) & ((1u64 << 20) - 1)) << 32
        };
        return Some(f64::from_bits(sign_bit | frac));
    }

    let lsb_bit = msb_bit - 52;
    let abs_base_bit = base * 32;
    if lsb_bit < abs_base_bit {
        // Nonzero bits below `base` are all zero by construction; extract
        // shifted left by `abs_base_bit - lsb_bit`.
        let zero_pad = (abs_base_bit - lsb_bit) as u32;
        let w0 = mag[0] as u64;
        let w1 = mag[1] as u64;
        let mut sig = ((w0 << zero_pad)
            | if zero_pad < 32 {
                w1 << (32 + zero_pad)
            } else {
                0
            })
            & ((1u64 << 53) - 1);
        // No guard or sticky bits below abs_base_bit since all lower limbs are 0.
        let mut biased_exp = (e_msb + 1023) as u64;
        if sig == (1u64 << 53) {
            sig >>= 1;
            biased_exp += 1;
        }
        let frac = sig & ((1u64 << 52) - 1);
        return Some(f64::from_bits(sign_bit | (biased_exp << 52) | frac));
    }

    let local_lsb = lsb_bit - abs_base_bit;
    let l0 = local_lsb >> 5;
    let s = (local_lsb & 31) as u32;
    let w0 = mag[l0] as u64;
    let w1 = if l0 + 1 < WIN { mag[l0 + 1] as u64 } else { 0 };
    let w2 = if s > 11 && l0 + 2 < WIN {
        mag[l0 + 2] as u64
    } else {
        0
    };
    let mut sig = ((w0 >> s) | (w1 << (32 - s)) | if s > 11 { w2 << (64 - s) } else { 0 })
        & ((1u64 << 53) - 1);

    if local_lsb > 0 {
        let gbit = local_lsb - 1;
        let gl = gbit >> 5;
        let gb = gbit & 31;
        let guard = ((mag[gl] >> gb) & 1) as u64;
        if guard == 1 {
            let mut sticky = gb > 0 && (mag[gl] & ((1u32 << gb) - 1)) != 0;
            if !sticky {
                for &word in &mag[..gl] {
                    if word != 0 {
                        sticky = true;
                        break;
                    }
                }
            }
            if sticky || (sig & 1) == 1 {
                sig += 1;
            }
        }
    }

    let mut biased_exp = (e_msb + 1023) as u64;
    if sig == (1u64 << 53) {
        sig >>= 1;
        biased_exp += 1;
        if biased_exp >= 0x7ff {
            return Some(if negative {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            });
        }
    }

    let frac = sig & ((1u64 << 52) - 1);
    Some(f64::from_bits(sign_bit | (biased_exp << 52) | frac))
}

/// Bit-exact, rank-invariant reproducible summation of `xs`.
///
/// Guarantees identical IEEE 754 `binary64` bits for every permutation of `xs`
/// and every parallel/MPI partition of `xs`.
#[inline]
pub fn repro_sum(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    if xs.len() == 1 {
        return xs[0];
    }
    if xs.len() <= 32
        && let Some(v) = repro_sum_small_window(xs)
    {
        return v;
    }
    let mut acc = ReproAcc::new();
    acc.add_slice(xs);
    acc.finalize()
}

/// Bit-exact, rank-invariant reproducible dot product of `x` and `y`.
#[inline]
pub fn repro_dot(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let mut acc = ReproAcc::new();
    acc.add_dot_slice(x, y);
    acc.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cert::{exact_dot_f64, exact_sum_f64};

    #[test]
    fn repro_sum_catastrophic_cancellation_exact() {
        let xs = [1e100, 1.0, -1e100, 1e-100, -1.0, 2.0e-100];
        let got = repro_sum(&xs);
        let exact = exact_sum_f64(&xs);
        assert_eq!(got.to_bits(), exact.to_bits());
        assert_eq!(got, 3.0e-100);
    }

    #[test]
    fn repro_acc_rank_and_topology_invariance() {
        // Ill-conditioned alternating multi-scale series where plain f64 & even
        // non-associative parallel trees vary wildly with rank count P.
        let mut xs = alloc::vec::Vec::with_capacity(4096);
        for i in 0..4096usize {
            let phase = (i % 7) as i32;
            let v = match phase {
                0 => 1e16 + (i as f64) * 1e-3,
                1 => -1e16,
                2 => 1e-16 * ((i as f64) + 1.0),
                3 => 3.141592653589793e8,
                4 => -3.141592653589793e8,
                5 => 2.718281828459045e-9 * ((i as f64) + 0.5),
                _ => -1.4142135623730951e-9 * ((i as f64) + 0.25),
            };
            xs.push(v);
        }

        let reference = exact_sum_f64(&xs);
        assert_eq!(repro_sum(&xs).to_bits(), reference.to_bits());

        // Simulate MPI / OpenMP reduction across P = 1, 2, 3, 4, 7, 8, 16, 32 ranks
        // with BOTH linear left-fold and binary-tree merge topologies.
        for &p in &[1usize, 2, 3, 4, 7, 8, 16, 32] {
            let chunk = xs.len().div_ceil(p);
            let mut partials: alloc::vec::Vec<ReproAcc> = xs
                .chunks(chunk)
                .map(|c| {
                    let mut a = ReproAcc::new();
                    a.add_slice(c);
                    a
                })
                .collect();

            // Reverse-order linear merge
            let mut lin = ReproAcc::new();
            for acc in partials.iter().rev() {
                lin.merge(acc);
            }
            assert_eq!(
                lin.finalize().to_bits(),
                reference.to_bits(),
                "linear reverse merge mismatch for P={p}"
            );

            // Binary-tree merge
            while partials.len() > 1 {
                let mut next = alloc::vec::Vec::new();
                let mut i = 0;
                while i + 1 < partials.len() {
                    let mut a = partials[i];
                    a.merge(&partials[i + 1]);
                    next.push(a);
                    i += 2;
                }
                if i < partials.len() {
                    next.push(partials[i]);
                }
                partials = next;
            }
            assert_eq!(
                partials[0].finalize().to_bits(),
                reference.to_bits(),
                "binary tree merge mismatch for P={p}"
            );
        }
    }

    #[test]
    fn repro_subnormals_and_specials() {
        let tiny = f64::from_bits(1); // 2^{-1074}
        assert_eq!(
            repro_sum(&[tiny, tiny, tiny]).to_bits(),
            (3.0 * tiny).to_bits()
        );
        assert_eq!(repro_sum(&[-0.0, -0.0]).to_bits(), (-0.0f64).to_bits());
        assert_eq!(repro_sum(&[-0.0, 0.0]).to_bits(), (0.0f64).to_bits());
        assert!(repro_sum(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
        assert_eq!(repro_sum(&[f64::MAX, f64::MAX]), f64::INFINITY);
        assert_eq!(repro_sum(&[f64::MAX, -f64::MAX, 42.0]), 42.0);
    }

    #[test]
    fn repro_dot_matches_exact_oracle() {
        let x = [1e15, 1.0, -1e15, 2.5, 1e-12];
        let y = [1.0, 3.0, 1.0, -1.0, 4.0];
        assert_eq!(repro_dot(&x, &y).to_bits(), exact_dot_f64(&x, &y).to_bits());
    }
}

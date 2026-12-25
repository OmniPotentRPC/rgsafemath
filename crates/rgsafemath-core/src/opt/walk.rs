// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Optional memory walks for long plain reductions.
//!
//! The serial plain kernels stay the default.
//! Each walk here is a separate choice.

use super::layout::l1_stream_elems;
use super::plain::{dot_fast, sumsq_fast};
use crate::siam::sqrt_f64;
use crate::tuned_profiles::runtime_cpu_profile;

/// How a long reduction walks memory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum MemoryWalk {
    /// One thread, no software prefetch.
    Serial = 0,
    /// One thread, software prefetch ahead of the loads.
    Prefetch = 1,
    /// Fixed chunks shared by the thread pool.
    Parallel = 2,
    /// Fixed chunks shared by the thread pool, each chunk prefetching ahead.
    ParallelPrefetch = 3,
    /// Blocks whose size comes from the L1 data cache.
    L1Blocked = 4,
    /// Non-temporal loads when the stream is aligned.
    Streaming = 5,
    /// Fixed chunks on the thread pool, each chunk using non-temporal loads.
    ParallelStreaming = 6,
}

impl MemoryWalk {
    /// Walk with the given ABI code.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Serial),
            1 => Some(Self::Prefetch),
            2 => Some(Self::Parallel),
            3 => Some(Self::ParallelPrefetch),
            4 => Some(Self::L1Blocked),
            5 => Some(Self::Streaming),
            6 => Some(Self::ParallelStreaming),
            _ => None,
        }
    }
}

/// Choice of prefetch distance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefetchDistance {
    /// Distance from the tuned CPU profile.
    Profile,
    /// Explicit distance in bytes. Zero disables prefetch.
    Bytes(u32),
}

/// Options for a memory walk.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WalkOptions {
    /// Walk to run.
    pub walk: MemoryWalk,
    /// Prefetch distance.
    pub prefetch: PrefetchDistance,
    /// Length below which a parallel walk runs the serial plain kernel.
    pub parallel_threshold: usize,
    /// Elements in one fixed chunk of a parallel walk.
    pub chunk_elems: usize,
    /// Elements in one L1 block. Zero selects the L1-sized block.
    pub l1_block_elems: usize,
}

/// Default length below which a parallel walk uses the serial plain kernel.
pub const DEFAULT_PARALLEL_THRESHOLD: usize = 1 << 16;
/// Default elements in one fixed chunk.
pub const DEFAULT_CHUNK_ELEMS: usize = 4096;

impl Default for WalkOptions {
    fn default() -> Self {
        Self {
            walk: MemoryWalk::Serial,
            prefetch: PrefetchDistance::Profile,
            parallel_threshold: DEFAULT_PARALLEL_THRESHOLD,
            chunk_elems: DEFAULT_CHUNK_ELEMS,
            l1_block_elems: 0,
        }
    }
}

impl WalkOptions {
    /// Options for one walk with the default threshold and chunk.
    #[must_use]
    pub fn new(walk: MemoryWalk) -> Self {
        Self {
            walk,
            ..Self::default()
        }
    }

    fn chunk(&self) -> usize {
        if self.chunk_elems == 0 {
            DEFAULT_CHUNK_ELEMS
        } else {
            self.chunk_elems
        }
    }

    fn block(&self) -> usize {
        if self.l1_block_elems == 0 {
            l1_stream_elems()
        } else {
            self.l1_block_elems
        }
    }

    fn prefetch_bytes(&self, dot: bool) -> usize {
        match self.prefetch {
            PrefetchDistance::Bytes(b) => b as usize,
            PrefetchDistance::Profile => {
                let profile = runtime_cpu_profile();
                if dot {
                    profile.dot2_prefetch_dist as usize
                } else {
                    profile.sum2_prefetch_dist as usize
                }
            }
        }
    }
}

/// Prefetch one cache line.
#[inline]
fn prefetch_at(ptr: *const f64, ahead: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // Safety: prefetch does not fault on x86.
        unsafe {
            _mm_prefetch::<_MM_HINT_T0>(ptr.wrapping_add(ahead) as *const i8);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ptr, ahead);
    }
}

fn sumsq_prefetch(x: &[f64], ahead: usize) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // Safety: the runtime check confirmed AVX-512F.
            return unsafe { sumsq_prefetch_avx512(x, ahead) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: the runtime check confirmed AVX2 and FMA.
            return unsafe { sumsq_prefetch_avx2(x, ahead) };
        }
    }
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut i = 0usize;
    while i + 4 <= x.len() {
        if ahead != 0 {
            prefetch_at(x.as_ptr().wrapping_add(i), ahead);
        }
        s0 += x[i] * x[i];
        s1 += x[i + 1] * x[i + 1];
        s2 += x[i + 2] * x[i + 2];
        s3 += x[i + 3] * x[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < x.len() {
        sum += x[i] * x[i];
        i += 1;
    }
    sum
}

fn dot_prefetch(x: &[f64], y: &[f64], ahead: usize) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // Safety: the runtime check confirmed AVX-512F.
            return unsafe { dot_prefetch_avx512(x, y, ahead) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: the runtime check confirmed AVX2 and FMA.
            return unsafe { dot_prefetch_avx2(x, y, ahead) };
        }
    }
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut i = 0usize;
    while i + 4 <= x.len() {
        if ahead != 0 {
            prefetch_at(x.as_ptr().wrapping_add(i), ahead);
            prefetch_at(y.as_ptr().wrapping_add(i), ahead);
        }
        s0 += x[i] * y[i];
        s1 += x[i + 1] * y[i + 1];
        s2 += x[i + 2] * y[i + 2];
        s3 += x[i + 3] * y[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < x.len() {
        sum += x[i] * y[i];
        i += 1;
    }
    sum
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn sumsq_prefetch_avx512(x: &[f64], ahead: usize) -> f64 {
    use core::arch::x86_64::{_mm512_add_pd, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_setzero_pd};
    let n = x.len();
    let ptr = x.as_ptr();
    let mut s0 = _mm512_setzero_pd();
    let mut s1 = _mm512_setzero_pd();
    let mut s2 = _mm512_setzero_pd();
    let mut s3 = _mm512_setzero_pd();
    let mut s4 = _mm512_setzero_pd();
    let mut s5 = _mm512_setzero_pd();
    let mut s6 = _mm512_setzero_pd();
    let mut s7 = _mm512_setzero_pd();
    let mut i = 0usize;
    while i + 64 <= n {
        if ahead != 0 {
            unsafe {
                let mut k = 0;
                while k < 64 {
                    prefetch_line(ptr.add(i).wrapping_add(ahead + k));
                    k += 8;
                }
            }
        }
        let a0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
        let a1 = unsafe { _mm512_loadu_pd(ptr.add(i + 8)) };
        let a2 = unsafe { _mm512_loadu_pd(ptr.add(i + 16)) };
        let a3 = unsafe { _mm512_loadu_pd(ptr.add(i + 24)) };
        let a4 = unsafe { _mm512_loadu_pd(ptr.add(i + 32)) };
        let a5 = unsafe { _mm512_loadu_pd(ptr.add(i + 40)) };
        let a6 = unsafe { _mm512_loadu_pd(ptr.add(i + 48)) };
        let a7 = unsafe { _mm512_loadu_pd(ptr.add(i + 56)) };
        s0 = _mm512_fmadd_pd(a0, a0, s0);
        s1 = _mm512_fmadd_pd(a1, a1, s1);
        s2 = _mm512_fmadd_pd(a2, a2, s2);
        s3 = _mm512_fmadd_pd(a3, a3, s3);
        s4 = _mm512_fmadd_pd(a4, a4, s4);
        s5 = _mm512_fmadd_pd(a5, a5, s5);
        s6 = _mm512_fmadd_pd(a6, a6, s6);
        s7 = _mm512_fmadd_pd(a7, a7, s7);
        i += 64;
    }
    while i + 8 <= n {
        let a0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
        s0 = _mm512_fmadd_pd(a0, a0, s0);
        i += 8;
    }
    s0 = _mm512_add_pd(s0, s1);
    s2 = _mm512_add_pd(s2, s3);
    s4 = _mm512_add_pd(s4, s5);
    s6 = _mm512_add_pd(s6, s7);
    s0 = _mm512_add_pd(s0, s2);
    s4 = _mm512_add_pd(s4, s6);
    let mut sum = unsafe { super::plain::hsum512(_mm512_add_pd(s0, s4)) };
    while i < n {
        let v = unsafe { *ptr.add(i) };
        sum = v.mul_add(v, sum);
        i += 1;
    }
    sum
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[inline]
unsafe fn prefetch_line(p: *const f64) {
    use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    unsafe { _mm_prefetch::<_MM_HINT_T0>(p as *const i8) };
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot_prefetch_avx512(x: &[f64], y: &[f64], ahead: usize) -> f64 {
    use core::arch::x86_64::{_mm512_add_pd, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_setzero_pd};
    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let mut s0 = _mm512_setzero_pd();
    let mut s1 = _mm512_setzero_pd();
    let mut s2 = _mm512_setzero_pd();
    let mut s3 = _mm512_setzero_pd();
    let mut s4 = _mm512_setzero_pd();
    let mut s5 = _mm512_setzero_pd();
    let mut s6 = _mm512_setzero_pd();
    let mut s7 = _mm512_setzero_pd();
    let mut i = 0usize;
    while i + 64 <= n {
        if ahead != 0 {
            unsafe {
                let mut k = 0;
                while k < 64 {
                    prefetch_line(px.add(i).wrapping_add(ahead + k));
                    prefetch_line(py.add(i).wrapping_add(ahead + k));
                    k += 8;
                }
            }
        }
        let a0 = unsafe { _mm512_loadu_pd(px.add(i)) };
        let a1 = unsafe { _mm512_loadu_pd(px.add(i + 8)) };
        let a2 = unsafe { _mm512_loadu_pd(px.add(i + 16)) };
        let a3 = unsafe { _mm512_loadu_pd(px.add(i + 24)) };
        let a4 = unsafe { _mm512_loadu_pd(px.add(i + 32)) };
        let a5 = unsafe { _mm512_loadu_pd(px.add(i + 40)) };
        let a6 = unsafe { _mm512_loadu_pd(px.add(i + 48)) };
        let a7 = unsafe { _mm512_loadu_pd(px.add(i + 56)) };
        s0 = _mm512_fmadd_pd(a0, unsafe { _mm512_loadu_pd(py.add(i)) }, s0);
        s1 = _mm512_fmadd_pd(a1, unsafe { _mm512_loadu_pd(py.add(i + 8)) }, s1);
        s2 = _mm512_fmadd_pd(a2, unsafe { _mm512_loadu_pd(py.add(i + 16)) }, s2);
        s3 = _mm512_fmadd_pd(a3, unsafe { _mm512_loadu_pd(py.add(i + 24)) }, s3);
        s4 = _mm512_fmadd_pd(a4, unsafe { _mm512_loadu_pd(py.add(i + 32)) }, s4);
        s5 = _mm512_fmadd_pd(a5, unsafe { _mm512_loadu_pd(py.add(i + 40)) }, s5);
        s6 = _mm512_fmadd_pd(a6, unsafe { _mm512_loadu_pd(py.add(i + 48)) }, s6);
        s7 = _mm512_fmadd_pd(a7, unsafe { _mm512_loadu_pd(py.add(i + 56)) }, s7);
        i += 64;
    }
    while i + 8 <= n {
        let a0 = unsafe { _mm512_loadu_pd(px.add(i)) };
        s0 = _mm512_fmadd_pd(a0, unsafe { _mm512_loadu_pd(py.add(i)) }, s0);
        i += 8;
    }
    s0 = _mm512_add_pd(s0, s1);
    s2 = _mm512_add_pd(s2, s3);
    s4 = _mm512_add_pd(s4, s5);
    s6 = _mm512_add_pd(s6, s7);
    s0 = _mm512_add_pd(s0, s2);
    s4 = _mm512_add_pd(s4, s6);
    let mut sum = unsafe { super::plain::hsum512(_mm512_add_pd(s0, s4)) };
    while i < n {
        let a = unsafe { *px.add(i) };
        let b = unsafe { *py.add(i) };
        sum = a.mul_add(b, sum);
        i += 1;
    }
    sum
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn sumsq_prefetch_avx2(x: &[f64], ahead: usize) -> f64 {
    use core::arch::x86_64::{_mm256_add_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_setzero_pd};
    let n = x.len();
    let ptr = x.as_ptr();
    let mut s0 = _mm256_setzero_pd();
    let mut s1 = _mm256_setzero_pd();
    let mut s2 = _mm256_setzero_pd();
    let mut s3 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 16 <= n {
        if ahead != 0 {
            unsafe {
                prefetch_line(ptr.add(i).wrapping_add(ahead));
                prefetch_line(ptr.add(i + 8).wrapping_add(ahead));
            }
        }
        let a0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
        let a1 = unsafe { _mm256_loadu_pd(ptr.add(i + 4)) };
        let a2 = unsafe { _mm256_loadu_pd(ptr.add(i + 8)) };
        let a3 = unsafe { _mm256_loadu_pd(ptr.add(i + 12)) };
        s0 = _mm256_fmadd_pd(a0, a0, s0);
        s1 = _mm256_fmadd_pd(a1, a1, s1);
        s2 = _mm256_fmadd_pd(a2, a2, s2);
        s3 = _mm256_fmadd_pd(a3, a3, s3);
        i += 16;
    }
    while i + 4 <= n {
        let a0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
        s0 = _mm256_fmadd_pd(a0, a0, s0);
        i += 4;
    }
    s0 = _mm256_add_pd(s0, s1);
    s2 = _mm256_add_pd(s2, s3);
    let mut sum = unsafe { super::plain::hsum256(_mm256_add_pd(s0, s2)) };
    while i < n {
        let v = unsafe { *ptr.add(i) };
        sum = v.mul_add(v, sum);
        i += 1;
    }
    sum
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_prefetch_avx2(x: &[f64], y: &[f64], ahead: usize) -> f64 {
    use core::arch::x86_64::{_mm256_add_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_setzero_pd};
    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let mut s0 = _mm256_setzero_pd();
    let mut s1 = _mm256_setzero_pd();
    let mut s2 = _mm256_setzero_pd();
    let mut s3 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 16 <= n {
        if ahead != 0 {
            unsafe {
                prefetch_line(px.add(i).wrapping_add(ahead));
                prefetch_line(px.add(i + 8).wrapping_add(ahead));
                prefetch_line(py.add(i).wrapping_add(ahead));
                prefetch_line(py.add(i + 8).wrapping_add(ahead));
            }
        }
        let a0 = unsafe { _mm256_loadu_pd(px.add(i)) };
        let a1 = unsafe { _mm256_loadu_pd(px.add(i + 4)) };
        let a2 = unsafe { _mm256_loadu_pd(px.add(i + 8)) };
        let a3 = unsafe { _mm256_loadu_pd(px.add(i + 12)) };
        s0 = _mm256_fmadd_pd(a0, unsafe { _mm256_loadu_pd(py.add(i)) }, s0);
        s1 = _mm256_fmadd_pd(a1, unsafe { _mm256_loadu_pd(py.add(i + 4)) }, s1);
        s2 = _mm256_fmadd_pd(a2, unsafe { _mm256_loadu_pd(py.add(i + 8)) }, s2);
        s3 = _mm256_fmadd_pd(a3, unsafe { _mm256_loadu_pd(py.add(i + 12)) }, s3);
        i += 16;
    }
    while i + 4 <= n {
        let a0 = unsafe { _mm256_loadu_pd(px.add(i)) };
        s0 = _mm256_fmadd_pd(a0, unsafe { _mm256_loadu_pd(py.add(i)) }, s0);
        i += 4;
    }
    s0 = _mm256_add_pd(s0, s1);
    s2 = _mm256_add_pd(s2, s3);
    let mut sum = unsafe { super::plain::hsum256(_mm256_add_pd(s0, s2)) };
    while i < n {
        let a = unsafe { *px.add(i) };
        let b = unsafe { *py.add(i) };
        sum = a.mul_add(b, sum);
        i += 1;
    }
    sum
}

/// Sum of squares with non-temporal loads when the stream is aligned.
///
/// The bits are those of [`sumsq_fast`], so a CPU with AVX-512F never takes the body for AVX2.
fn sumsq_stream(x: &[f64]) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        let aligned = |bytes| x.as_ptr().addr().is_multiple_of(bytes);
        if std::is_x86_feature_detected!("avx512f") {
            if aligned(64) {
                // Safety: the CPU has AVX-512F, and the pointer is 64-byte aligned.
                return unsafe { sumsq_stream_avx512(x) };
            }
        } else if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && aligned(32)
        {
            // Safety: the CPU has AVX2 and FMA, and the pointer is 32-byte aligned.
            return unsafe { sumsq_stream_avx2(x) };
        }
    }
    sumsq_fast(x)
}

/// Dot product with non-temporal loads when both streams are aligned.
///
/// The bits are those of [`dot_fast`], so a CPU with AVX-512F never takes the body for AVX2.
fn dot_stream(x: &[f64], y: &[f64]) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        let aligned = |bytes| {
            let [x, y] = [x, y].map(|values| values.as_ptr().addr());
            x.is_multiple_of(bytes) && y.is_multiple_of(bytes)
        };
        if std::is_x86_feature_detected!("avx512f") {
            if aligned(64) {
                // Safety: the CPU has AVX-512F, and both pointers are 64-byte aligned.
                return unsafe { dot_stream_avx512(x, y) };
            }
        } else if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && aligned(32)
        {
            // Safety: the CPU has AVX2 and FMA, and both pointers are 32-byte aligned.
            return unsafe { dot_stream_avx2(x, y) };
        }
    }
    dot_fast(x, y)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn sumsq_stream_avx512(x: &[f64]) -> f64 {
    use core::arch::x86_64::{
        _mm512_add_pd, _mm512_castsi512_pd, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_setzero_pd,
        _mm512_stream_load_si512,
    };
    let n = x.len();
    let ptr = x.as_ptr();
    let mut s0 = _mm512_setzero_pd();
    let mut s1 = _mm512_setzero_pd();
    let mut s2 = _mm512_setzero_pd();
    let mut s3 = _mm512_setzero_pd();
    let mut s4 = _mm512_setzero_pd();
    let mut s5 = _mm512_setzero_pd();
    let mut s6 = _mm512_setzero_pd();
    let mut s7 = _mm512_setzero_pd();
    let mut i = 0usize;
    while i + 64 <= n {
        let a0 = _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(ptr.add(i) as *const _) });
        let a1 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(ptr.add(i + 8) as *const _) });
        let a2 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(ptr.add(i + 16) as *const _) });
        let a3 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(ptr.add(i + 24) as *const _) });
        let a4 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(ptr.add(i + 32) as *const _) });
        let a5 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(ptr.add(i + 40) as *const _) });
        let a6 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(ptr.add(i + 48) as *const _) });
        let a7 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(ptr.add(i + 56) as *const _) });
        s0 = _mm512_fmadd_pd(a0, a0, s0);
        s1 = _mm512_fmadd_pd(a1, a1, s1);
        s2 = _mm512_fmadd_pd(a2, a2, s2);
        s3 = _mm512_fmadd_pd(a3, a3, s3);
        s4 = _mm512_fmadd_pd(a4, a4, s4);
        s5 = _mm512_fmadd_pd(a5, a5, s5);
        s6 = _mm512_fmadd_pd(a6, a6, s6);
        s7 = _mm512_fmadd_pd(a7, a7, s7);
        i += 64;
    }
    while i + 8 <= n {
        let a0 = unsafe { _mm512_loadu_pd(ptr.add(i)) };
        s0 = _mm512_fmadd_pd(a0, a0, s0);
        i += 8;
    }
    s0 = _mm512_add_pd(s0, s1);
    s2 = _mm512_add_pd(s2, s3);
    s4 = _mm512_add_pd(s4, s5);
    s6 = _mm512_add_pd(s6, s7);
    s0 = _mm512_add_pd(s0, s2);
    s4 = _mm512_add_pd(s4, s6);
    let mut sum = unsafe { super::plain::hsum512(_mm512_add_pd(s0, s4)) };
    while i < n {
        let v = unsafe { *ptr.add(i) };
        sum = v.mul_add(v, sum);
        i += 1;
    }
    sum
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot_stream_avx512(x: &[f64], y: &[f64]) -> f64 {
    use core::arch::x86_64::{
        _mm512_add_pd, _mm512_castsi512_pd, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_setzero_pd,
        _mm512_stream_load_si512,
    };
    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let mut s0 = _mm512_setzero_pd();
    let mut s1 = _mm512_setzero_pd();
    let mut s2 = _mm512_setzero_pd();
    let mut s3 = _mm512_setzero_pd();
    let mut s4 = _mm512_setzero_pd();
    let mut s5 = _mm512_setzero_pd();
    let mut s6 = _mm512_setzero_pd();
    let mut s7 = _mm512_setzero_pd();
    let mut i = 0usize;
    while i + 64 <= n {
        let a0 = _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(px.add(i) as *const _) });
        let a1 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(px.add(i + 8) as *const _) });
        let a2 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(px.add(i + 16) as *const _) });
        let a3 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(px.add(i + 24) as *const _) });
        let a4 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(px.add(i + 32) as *const _) });
        let a5 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(px.add(i + 40) as *const _) });
        let a6 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(px.add(i + 48) as *const _) });
        let a7 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(px.add(i + 56) as *const _) });
        let b0 = _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(py.add(i) as *const _) });
        let b1 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(py.add(i + 8) as *const _) });
        let b2 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(py.add(i + 16) as *const _) });
        let b3 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(py.add(i + 24) as *const _) });
        let b4 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(py.add(i + 32) as *const _) });
        let b5 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(py.add(i + 40) as *const _) });
        let b6 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(py.add(i + 48) as *const _) });
        let b7 =
            _mm512_castsi512_pd(unsafe { _mm512_stream_load_si512(py.add(i + 56) as *const _) });
        s0 = _mm512_fmadd_pd(a0, b0, s0);
        s1 = _mm512_fmadd_pd(a1, b1, s1);
        s2 = _mm512_fmadd_pd(a2, b2, s2);
        s3 = _mm512_fmadd_pd(a3, b3, s3);
        s4 = _mm512_fmadd_pd(a4, b4, s4);
        s5 = _mm512_fmadd_pd(a5, b5, s5);
        s6 = _mm512_fmadd_pd(a6, b6, s6);
        s7 = _mm512_fmadd_pd(a7, b7, s7);
        i += 64;
    }
    while i + 8 <= n {
        let a0 = unsafe { _mm512_loadu_pd(px.add(i)) };
        s0 = _mm512_fmadd_pd(a0, unsafe { _mm512_loadu_pd(py.add(i)) }, s0);
        i += 8;
    }
    s0 = _mm512_add_pd(s0, s1);
    s2 = _mm512_add_pd(s2, s3);
    s4 = _mm512_add_pd(s4, s5);
    s6 = _mm512_add_pd(s6, s7);
    s0 = _mm512_add_pd(s0, s2);
    s4 = _mm512_add_pd(s4, s6);
    let mut sum = unsafe { super::plain::hsum512(_mm512_add_pd(s0, s4)) };
    while i < n {
        let a = unsafe { *px.add(i) };
        let b = unsafe { *py.add(i) };
        sum = a.mul_add(b, sum);
        i += 1;
    }
    sum
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn sumsq_stream_avx2(x: &[f64]) -> f64 {
    use core::arch::x86_64::{
        _mm256_add_pd, _mm256_castsi256_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_setzero_pd,
        _mm256_stream_load_si256,
    };
    let n = x.len();
    let ptr = x.as_ptr();
    let mut s0 = _mm256_setzero_pd();
    let mut s1 = _mm256_setzero_pd();
    let mut s2 = _mm256_setzero_pd();
    let mut s3 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 16 <= n {
        let a0 = _mm256_castsi256_pd(unsafe { _mm256_stream_load_si256(ptr.add(i) as *const _) });
        let a1 =
            _mm256_castsi256_pd(unsafe { _mm256_stream_load_si256(ptr.add(i + 4) as *const _) });
        let a2 =
            _mm256_castsi256_pd(unsafe { _mm256_stream_load_si256(ptr.add(i + 8) as *const _) });
        let a3 =
            _mm256_castsi256_pd(unsafe { _mm256_stream_load_si256(ptr.add(i + 12) as *const _) });
        s0 = _mm256_fmadd_pd(a0, a0, s0);
        s1 = _mm256_fmadd_pd(a1, a1, s1);
        s2 = _mm256_fmadd_pd(a2, a2, s2);
        s3 = _mm256_fmadd_pd(a3, a3, s3);
        i += 16;
    }
    while i + 4 <= n {
        let a0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
        s0 = _mm256_fmadd_pd(a0, a0, s0);
        i += 4;
    }
    s0 = _mm256_add_pd(s0, s1);
    s2 = _mm256_add_pd(s2, s3);
    let mut sum = unsafe { super::plain::hsum256(_mm256_add_pd(s0, s2)) };
    while i < n {
        let v = unsafe { *ptr.add(i) };
        sum = v.mul_add(v, sum);
        i += 1;
    }
    sum
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_stream_avx2(x: &[f64], y: &[f64]) -> f64 {
    use core::arch::x86_64::{
        _mm256_add_pd, _mm256_castsi256_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_setzero_pd,
        _mm256_stream_load_si256,
    };
    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let mut s0 = _mm256_setzero_pd();
    let mut s1 = _mm256_setzero_pd();
    let mut s2 = _mm256_setzero_pd();
    let mut s3 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 16 <= n {
        let a0 = _mm256_castsi256_pd(unsafe { _mm256_stream_load_si256(px.add(i) as *const _) });
        let a1 =
            _mm256_castsi256_pd(unsafe { _mm256_stream_load_si256(px.add(i + 4) as *const _) });
        let a2 =
            _mm256_castsi256_pd(unsafe { _mm256_stream_load_si256(px.add(i + 8) as *const _) });
        let a3 =
            _mm256_castsi256_pd(unsafe { _mm256_stream_load_si256(px.add(i + 12) as *const _) });
        let b0 = _mm256_castsi256_pd(unsafe { _mm256_stream_load_si256(py.add(i) as *const _) });
        let b1 =
            _mm256_castsi256_pd(unsafe { _mm256_stream_load_si256(py.add(i + 4) as *const _) });
        let b2 =
            _mm256_castsi256_pd(unsafe { _mm256_stream_load_si256(py.add(i + 8) as *const _) });
        let b3 =
            _mm256_castsi256_pd(unsafe { _mm256_stream_load_si256(py.add(i + 12) as *const _) });
        s0 = _mm256_fmadd_pd(a0, b0, s0);
        s1 = _mm256_fmadd_pd(a1, b1, s1);
        s2 = _mm256_fmadd_pd(a2, b2, s2);
        s3 = _mm256_fmadd_pd(a3, b3, s3);
        i += 16;
    }
    while i + 4 <= n {
        let a0 = unsafe { _mm256_loadu_pd(px.add(i)) };
        s0 = _mm256_fmadd_pd(a0, unsafe { _mm256_loadu_pd(py.add(i)) }, s0);
        i += 4;
    }
    s0 = _mm256_add_pd(s0, s1);
    s2 = _mm256_add_pd(s2, s3);
    let mut sum = unsafe { super::plain::hsum256(_mm256_add_pd(s0, s2)) };
    while i < n {
        let a = unsafe { *px.add(i) };
        let b = unsafe { *py.add(i) };
        sum = a.mul_add(b, sum);
        i += 1;
    }
    sum
}

/// Sum of squares of one chunk with the chosen serial body.
fn chunk_sumsq(x: &[f64], walk: MemoryWalk, ahead: usize) -> f64 {
    match walk {
        MemoryWalk::Prefetch | MemoryWalk::ParallelPrefetch => sumsq_prefetch(x, ahead),
        MemoryWalk::Streaming | MemoryWalk::ParallelStreaming => sumsq_stream(x),
        _ => sumsq_fast(x),
    }
}

fn chunk_dot(x: &[f64], y: &[f64], walk: MemoryWalk, ahead: usize) -> f64 {
    match walk {
        MemoryWalk::Prefetch | MemoryWalk::ParallelPrefetch => dot_prefetch(x, y, ahead),
        MemoryWalk::Streaming | MemoryWalk::ParallelStreaming => dot_stream(x, y),
        _ => dot_fast(x, y),
    }
}

/// Combine chunk partials in chunk order.
fn combine(partials: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for &p in partials {
        sum += p;
    }
    sum
}

fn chunk_count(n: usize, chunk: usize) -> usize {
    n.div_ceil(chunk)
}

/// Optional long plain norm under a memory walk.
///
/// Below `parallel_threshold` a parallel walk returns the serial plain norm.
/// At or above that length the chunks are reduced separately and combined in
/// chunk order.
#[must_use]
pub fn norm2_plain_walk(x: &[f64], opts: WalkOptions) -> f64 {
    let n = x.len();
    match opts.walk {
        MemoryWalk::Serial => super::plain::norm2_plain(x),
        MemoryWalk::Prefetch => {
            let ahead = opts.prefetch_bytes(false).div_ceil(8);
            let sum = chunk_sumsq(x, MemoryWalk::Prefetch, ahead);
            if super::plain::norm_sum_in_window(sum, n) {
                return sqrt_f64(sum);
            }
            super::plain::norm2_plain(x)
        }
        MemoryWalk::Streaming => {
            let sum = chunk_sumsq(x, MemoryWalk::Streaming, 0);
            if super::plain::norm_sum_in_window(sum, n) {
                return sqrt_f64(sum);
            }
            super::plain::norm2_plain(x)
        }
        MemoryWalk::L1Blocked => {
            let block = opts.block();
            let mut sum = 0.0_f64;
            let mut i = 0usize;
            let mut first = true;
            while i < n {
                let end = (i + block).min(n);
                let part = sumsq_fast(&x[i..end]);
                if first {
                    sum = part;
                    first = false;
                } else {
                    sum += part;
                }
                i = end;
            }
            if n == 0 {
                return 0.0;
            }
            if super::plain::norm_sum_in_window(sum, n) {
                return sqrt_f64(sum);
            }
            super::plain::norm2_plain(x)
        }
        MemoryWalk::Parallel | MemoryWalk::ParallelPrefetch | MemoryWalk::ParallelStreaming => {
            if n < opts.parallel_threshold {
                return super::plain::norm2_plain(x);
            }
            let chunk = opts.chunk();
            let ahead = if opts.walk == MemoryWalk::ParallelPrefetch {
                opts.prefetch_bytes(false).div_ceil(8)
            } else {
                0
            };
            let count = chunk_count(n, chunk);
            let mut partials = alloc::vec![0.0_f64; count];
            fill_sumsq_partials(x, chunk, opts.walk, ahead, &mut partials);
            let sum = combine(&partials);
            if super::plain::norm_sum_in_window(sum, n) {
                return sqrt_f64(sum);
            }
            super::plain::norm2_plain(x)
        }
    }
}

fn fill_sumsq_partials(
    x: &[f64],
    chunk: usize,
    walk: MemoryWalk,
    ahead: usize,
    partials: &mut [f64],
) {
    #[cfg(feature = "par")]
    {
        use rayon::prelude::*;
        partials.par_iter_mut().enumerate().for_each(|(k, slot)| {
            let start = k * chunk;
            let end = (start + chunk).min(x.len());
            *slot = chunk_sumsq(&x[start..end], walk, ahead);
        });
    }
    #[cfg(not(feature = "par"))]
    {
        for (k, slot) in partials.iter_mut().enumerate() {
            let start = k * chunk;
            let end = (start + chunk).min(x.len());
            *slot = chunk_sumsq(&x[start..end], walk, ahead);
        }
    }
}

/// Optional long plain dot under a memory walk.
///
/// Below `parallel_threshold` a parallel walk returns the serial plain dot.
///
/// # Panics
///
/// Panics when the slices have different lengths.
#[must_use]
pub fn dot_plain_walk(x: &[f64], y: &[f64], opts: WalkOptions) -> f64 {
    assert_eq!(x.len(), y.len(), "dot_plain_walk: slice lengths differ");
    let n = x.len();
    match opts.walk {
        MemoryWalk::Serial => super::plain::dot_plain_simd(x, y),
        MemoryWalk::Prefetch => {
            let ahead = opts.prefetch_bytes(true).div_ceil(8);
            let sum = chunk_dot(x, y, MemoryWalk::Prefetch, ahead);
            if super::plain::dot_sum_in_window(sum) {
                return sum;
            }
            super::plain::dot_plain_simd(x, y)
        }
        MemoryWalk::Streaming => {
            let sum = chunk_dot(x, y, MemoryWalk::Streaming, 0);
            if super::plain::dot_sum_in_window(sum) {
                return sum;
            }
            super::plain::dot_plain_simd(x, y)
        }
        MemoryWalk::L1Blocked => {
            let block = opts.block();
            let mut sum = 0.0_f64;
            let mut i = 0usize;
            let mut first = true;
            while i < n {
                let end = (i + block).min(n);
                let part = dot_fast(&x[i..end], &y[i..end]);
                if first {
                    sum = part;
                    first = false;
                } else {
                    sum += part;
                }
                i = end;
            }
            if n == 0 {
                return 0.0;
            }
            if super::plain::dot_sum_in_window(sum) {
                return sum;
            }
            super::plain::dot_plain_simd(x, y)
        }
        MemoryWalk::Parallel | MemoryWalk::ParallelPrefetch | MemoryWalk::ParallelStreaming => {
            if n < opts.parallel_threshold {
                return super::plain::dot_plain_simd(x, y);
            }
            let chunk = opts.chunk();
            let ahead = if opts.walk == MemoryWalk::ParallelPrefetch {
                opts.prefetch_bytes(true).div_ceil(8)
            } else {
                0
            };
            let count = chunk_count(n, chunk);
            let mut partials = alloc::vec![0.0_f64; count];
            fill_dot_partials(x, y, chunk, opts.walk, ahead, &mut partials);
            let sum = combine(&partials);
            if super::plain::dot_sum_in_window(sum) {
                return sum;
            }
            super::plain::dot_plain_simd(x, y)
        }
    }
}

fn fill_dot_partials(
    x: &[f64],
    y: &[f64],
    chunk: usize,
    walk: MemoryWalk,
    ahead: usize,
    partials: &mut [f64],
) {
    #[cfg(feature = "par")]
    {
        use rayon::prelude::*;
        partials.par_iter_mut().enumerate().for_each(|(k, slot)| {
            let start = k * chunk;
            let end = (start + chunk).min(x.len());
            *slot = chunk_dot(&x[start..end], &y[start..end], walk, ahead);
        });
    }
    #[cfg(not(feature = "par"))]
    {
        for (k, slot) in partials.iter_mut().enumerate() {
            let start = k * chunk;
            let end = (start + chunk).min(x.len());
            *slot = chunk_dot(&x[start..end], &y[start..end], walk, ahead);
        }
    }
}

/// Optional parallel long plain norm.
///
/// Fixed chunks are reduced with the long SIMD body and combined in chunk
/// order.
#[must_use]
pub fn norm2_plain_par(x: &[f64], parallel_threshold: usize) -> f64 {
    let opts = WalkOptions {
        walk: MemoryWalk::Parallel,
        parallel_threshold,
        ..WalkOptions::default()
    };
    norm2_plain_walk(x, opts)
}

/// Optional parallel long plain dot.
#[must_use]
pub fn dot_plain_par(x: &[f64], y: &[f64], parallel_threshold: usize) -> f64 {
    let opts = WalkOptions {
        walk: MemoryWalk::Parallel,
        parallel_threshold,
        ..WalkOptions::default()
    };
    dot_plain_walk(x, y, opts)
}

/// Optional masked-tail norm for lengths 9 through 31.
///
/// The tail lanes of a masked AVX-512 load enter the same accumulator as the
/// full vectors, so the association differs from the scalar tail of
/// `norm2_plain`.
#[must_use]
pub fn norm2_plain_masked(x: &[f64]) -> f64 {
    let n = x.len();
    if !(9..=31).contains(&n) || n.is_multiple_of(8) {
        return super::plain::norm2_plain(x);
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // Safety: the runtime check confirmed AVX-512F.
            let sum = unsafe { sumsq_masked_avx512(x) };
            if super::plain::norm_sum_in_window(sum, n) {
                return sqrt_f64(sum);
            }
        }
    }
    super::plain::norm2_plain(x)
}

/// Optional masked-tail dot for lengths 9 through 31.
///
/// # Panics
///
/// Panics when the slices have different lengths.
#[must_use]
pub fn dot_plain_masked(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "dot_plain_masked: slice lengths differ");
    let n = x.len();
    if !(9..=31).contains(&n) || n.is_multiple_of(8) {
        return super::plain::dot_plain_simd(x, y);
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // Safety: the runtime check confirmed AVX-512F.
            let sum = unsafe { dot_masked_avx512(x, y) };
            if super::plain::dot_sum_in_window(sum) {
                return sum;
            }
        }
    }
    super::plain::dot_plain_simd(x, y)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn tail_mask(rem: usize) -> u8 {
    ((1u16 << rem) - 1) as u8
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn sumsq_masked_avx512(x: &[f64]) -> f64 {
    use core::arch::x86_64::{
        _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_maskz_loadu_pd, _mm512_setzero_pd,
    };
    let n = x.len();
    let ptr = x.as_ptr();
    let mut s0 = _mm512_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= n {
        let a = unsafe { _mm512_loadu_pd(ptr.add(i)) };
        s0 = _mm512_fmadd_pd(a, a, s0);
        i += 8;
    }
    if i < n {
        let mask = tail_mask(n - i);
        let a = unsafe { _mm512_maskz_loadu_pd(mask, ptr.add(i)) };
        s0 = _mm512_fmadd_pd(a, a, s0);
    }
    unsafe { super::plain::hsum512(s0) }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot_masked_avx512(x: &[f64], y: &[f64]) -> f64 {
    use core::arch::x86_64::{
        _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_maskz_loadu_pd, _mm512_setzero_pd,
    };
    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_ptr();
    let mut s0 = _mm512_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= n {
        let a = unsafe { _mm512_loadu_pd(px.add(i)) };
        let b = unsafe { _mm512_loadu_pd(py.add(i)) };
        s0 = _mm512_fmadd_pd(a, b, s0);
        i += 8;
    }
    if i < n {
        let mask = tail_mask(n - i);
        let a = unsafe { _mm512_maskz_loadu_pd(mask, px.add(i)) };
        let b = unsafe { _mm512_maskz_loadu_pd(mask, py.add(i)) };
        s0 = _mm512_fmadd_pd(a, b, s0);
    }
    unsafe { super::plain::hsum512(s0) }
}

/// Optional unguarded length-3 norm.
///
/// The square sum is not checked against the normal band.
/// The bits differ from `norm2_plain` outside that band.
#[must_use]
pub fn norm2_plain_unguarded3(x: [f64; 3]) -> f64 {
    sqrt_f64(x[0] * x[0] + x[1] * x[1] + x[2] * x[2])
}

/// Optional unguarded length-3 dot.
///
/// The product sum is not checked against the normal band.
/// The bits differ from `dot_plain_simd` outside that band.
#[must_use]
pub fn dot_plain_unguarded3(x: [f64; 3], y: [f64; 3]) -> f64 {
    let sum = (x[0] * y[0] + x[1] * y[1]) + x[2] * y[2];
    if sum == 0.0 { 0.0 } else { sum }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn rel(a: f64, b: f64) -> f64 {
        if a.to_bits() == b.to_bits() {
            return 0.0;
        }
        let scale = a.abs().max(b.abs());
        if scale == 0.0 {
            return (a - b).abs();
        }
        (a - b).abs() / scale
    }

    fn sample(n: usize) -> (Vec<f64>, Vec<f64>) {
        let mut x = vec![0.0; n];
        let mut y = vec![0.0; n];
        for i in 0..n {
            x[i] = ((i % 11) as f64 - 5.0) * 0.25;
            y[i] = ((i % 7) as f64 - 3.0) * 0.5;
        }
        (x, y)
    }

    #[test]
    fn walks_agree_with_serial_within_tolerance() {
        let (x, y) = sample(20_000);
        let nref = super::super::plain::norm2_plain(&x);
        let dref = super::super::plain::dot_plain_simd(&x, &y);
        for walk in [
            MemoryWalk::Serial,
            MemoryWalk::Prefetch,
            MemoryWalk::Parallel,
            MemoryWalk::ParallelPrefetch,
            MemoryWalk::L1Blocked,
            MemoryWalk::Streaming,
            MemoryWalk::ParallelStreaming,
        ] {
            let opts = WalkOptions {
                walk,
                parallel_threshold: 0,
                ..WalkOptions::default()
            };
            let n = norm2_plain_walk(&x, opts);
            let d = dot_plain_walk(&x, &y, opts);
            assert!(rel(n, nref) < 1e-12, "{walk:?} {n} {nref}");
            assert!(rel(d, dref) < 1e-12, "{walk:?} {d} {dref}");
        }
    }

    #[test]
    fn prefetch_and_streaming_keep_serial_long_bits() {
        let (x, y) = sample(4096);
        let nref = super::super::plain::norm2_plain(&x);
        let dref = super::super::plain::dot_plain_simd(&x, &y);
        for walk in [MemoryWalk::Prefetch, MemoryWalk::Streaming] {
            let opts = WalkOptions::new(walk);
            assert_eq!(norm2_plain_walk(&x, opts).to_bits(), nref.to_bits());
            assert_eq!(dot_plain_walk(&x, &y, opts).to_bits(), dref.to_bits());
        }
    }

    #[test]
    fn streaming_bits_do_not_depend_on_the_address() {
        let opts = WalkOptions::new(MemoryWalk::Streaming);
        let mut room = vec![0.0; 2 * 1008 + 8];
        // Both vectors start at each of the eight places in a cache line.
        for start in 0..8 {
            for i in 0..1000 {
                room[start + i] = 1.0 / (i + 3) as f64;
                room[start + 1008 + i] = 1.0 / (2 * i + 7) as f64;
            }
            let (x, y) = room[start..].split_at(1008);
            let (x, y) = (&x[..1000], &y[..1000]);
            assert_eq!(
                norm2_plain_walk(x, opts).to_bits(),
                super::super::plain::norm2_plain(x).to_bits(),
                "from place {start}"
            );
            assert_eq!(
                dot_plain_walk(x, y, opts).to_bits(),
                super::super::plain::dot_plain_simd(x, y).to_bits(),
                "from place {start}"
            );
        }
    }

    #[test]
    fn parallel_below_threshold_is_serial() {
        let (x, y) = sample(100);
        let opts = WalkOptions {
            walk: MemoryWalk::Parallel,
            parallel_threshold: 1000,
            ..WalkOptions::default()
        };
        assert_eq!(
            norm2_plain_walk(&x, opts).to_bits(),
            super::super::plain::norm2_plain(&x).to_bits()
        );
        assert_eq!(
            dot_plain_walk(&x, &y, opts).to_bits(),
            super::super::plain::dot_plain_simd(&x, &y).to_bits()
        );
    }

    #[cfg(feature = "par")]
    #[test]
    fn parallel_bits_do_not_depend_on_thread_count() {
        let (x, y) = sample(50_000);
        for walk in [
            MemoryWalk::Parallel,
            MemoryWalk::ParallelPrefetch,
            MemoryWalk::ParallelStreaming,
        ] {
            let opts = WalkOptions {
                walk,
                parallel_threshold: 0,
                ..WalkOptions::default()
            };
            let mut bits = Vec::new();
            for threads in [1usize, 2, 4] {
                let got = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| (norm2_plain_walk(&x, opts), dot_plain_walk(&x, &y, opts)));
                bits.push((got.0.to_bits(), got.1.to_bits()));
            }
            assert_eq!(bits[0], bits[1], "{walk:?}");
            assert_eq!(bits[0], bits[2], "{walk:?}");
        }
    }

    #[test]
    fn masked_and_unguarded_stay_near_serial() {
        let (x, y) = sample(13);
        assert!(rel(norm2_plain_masked(&x), super::super::plain::norm2_plain(&x)) < 1e-12);
        assert!(
            rel(
                dot_plain_masked(&x, &y),
                super::super::plain::dot_plain_simd(&x, &y)
            ) < 1e-12
        );
        let a = [0.5, -1.0, 2.0];
        let b = [1.5, 0.25, -0.75];
        assert_eq!(
            norm2_plain_unguarded3(a).to_bits(),
            super::super::plain::norm2_plain(&a).to_bits()
        );
        assert_eq!(
            dot_plain_unguarded3(a, b).to_bits(),
            super::super::plain::dot_plain_simd(&a, &b).to_bits()
        );
    }
}

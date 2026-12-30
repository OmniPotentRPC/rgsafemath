// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Optional memory walks for long plain reductions.
//!
//! The serial plain kernels stay the default.
//! Each walk here is a separate choice.

use super::layout::l1_stream_elems;
use super::plain::{Products, dot_from, dot_plain_simd, norm_from, norm2_plain};
use crate::shared::for_rows;
use crate::siam::{ldexp_f64, sqrt_f64};
use crate::tuned_profiles::runtime_cpu_profile;
use alloc::vec;

/// How a long reduction walks memory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum MemoryWalk {
    /// One thread, no software prefetch.
    Serial = 0,
    /// One thread, software prefetch ahead of the loads. The bits are those of
    /// [`Self::Serial`].
    Prefetch = 1,
    /// Fixed chunks shared by the thread pool.
    Parallel = 2,
    /// Fixed chunks shared by the thread pool, each chunk prefetching ahead.
    ParallelPrefetch = 3,
    /// Blocks whose size comes from the L1 data cache.
    L1Blocked = 4,
    /// The same as [`Self::Serial`]. Loads that pass the caches exist only for
    /// memory of devices.
    Streaming = 5,
    /// The same as [`Self::Parallel`], for the reason of [`Self::Streaming`].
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

/// The plain sum of products under a walk, or nothing if the walk is that of the serial kernel.
fn walk_sum(x: &[f64], y: Option<&[f64]>, opts: WalkOptions) -> Option<f64> {
    let ahead = match opts.walk {
        MemoryWalk::Prefetch | MemoryWalk::ParallelPrefetch => {
            opts.prefetch_bytes(y.is_some()).div_ceil(8)
        }
        _ => 0,
    };
    // Nanoseconds for a number, if threads can share the chunks.
    let (chunk, ns) = match opts.walk {
        MemoryWalk::Serial | MemoryWalk::Streaming => return None,
        MemoryWalk::Prefetch => return Some(Products { x, y, ahead }.sum()),
        MemoryWalk::L1Blocked => (opts.block(), 0.0),
        _ if x.len() < opts.parallel_threshold => return None,
        _ if y.is_some() => (opts.chunk(), 0.2),
        _ => (opts.chunk(), 0.1),
    };
    let mut sums = vec![0.0; x.len().div_ceil(chunk)];
    for_rows(
        &mut sums,
        1,
        x.len() as f64 * ns,
        || (),
        |_, k, sum| {
            let part = k * chunk..x.len().min((k + 1) * chunk);
            sum[0] = Products {
                x: &x[part.clone()],
                y: y.map(|y| &y[part]),
                ahead,
            }
            .sum();
        },
    );
    // The order of the chunks, so that threads do not change a bit.
    let mut sum = 0.0;
    for part in sums {
        sum += part;
    }
    Some(sum)
}

/// Optional long plain norm under a memory walk.
///
/// Below `parallel_threshold` a parallel walk returns the serial plain norm.
/// At or above that length the chunks are reduced separately and combined in
/// chunk order.
#[must_use]
pub fn norm2_plain_walk(x: &[f64], opts: WalkOptions) -> f64 {
    let Some(sum) = walk_sum(x, None, opts) else {
        return norm2_plain(x);
    };
    let (norm, exponent) = norm_from(x, sum);
    ldexp_f64(norm, exponent)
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
    match walk_sum(x, Some(y), opts) {
        Some(sum) => dot_from(x, y, sum),
        None => dot_plain_simd(x, y),
    }
}

/// Optional parallel long plain norm.
///
/// Fixed chunks are reduced with the long SIMD body and combined in chunk
/// order.
#[must_use]
pub fn norm2_plain_par(x: &[f64], parallel_threshold: usize) -> f64 {
    let opts = WalkOptions {
        parallel_threshold,
        ..WalkOptions::new(MemoryWalk::Parallel)
    };
    norm2_plain_walk(x, opts)
}

/// Optional parallel long plain dot.
#[must_use]
pub fn dot_plain_par(x: &[f64], y: &[f64], parallel_threshold: usize) -> f64 {
    let opts = WalkOptions {
        parallel_threshold,
        ..WalkOptions::new(MemoryWalk::Parallel)
    };
    dot_plain_walk(x, y, opts)
}

/// The same as [`norm2_plain`], which takes the last numbers of a slice in one
/// masked step itself.
#[must_use]
pub fn norm2_plain_masked(x: &[f64]) -> f64 {
    norm2_plain(x)
}

/// The same as [`dot_plain_simd`], which takes the last numbers of both slices
/// in one masked step itself.
///
/// # Panics
///
/// Panics when the slices have different lengths.
#[must_use]
pub fn dot_plain_masked(x: &[f64], y: &[f64]) -> f64 {
    dot_plain_simd(x, y)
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

    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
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

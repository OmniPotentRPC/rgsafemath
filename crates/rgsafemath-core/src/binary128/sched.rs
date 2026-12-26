// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Exact index splits. A thread owns only the elements in its half-open range.
//! The count is not rounded up to a SIMD width. Without the `par` feature the
//! work stays on the calling thread.
//! A short split also stays on the calling thread, on the same ranges.

use alloc::vec::Vec;

/// How many threads actually run. `requested == 0` means one thread.
/// The `par` feature is what allows a request above one to spawn.
pub(super) fn thread_count(requested: u32, n: usize) -> usize {
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    {
        let want = if requested == 0 {
            1
        } else {
            requested as usize
        };
        want.clamp(1, n.max(1))
    }
    #[cfg(any(not(feature = "par"), target_arch = "wasm32"))]
    {
        let _ = (requested, n);
        1
    }
}

/// Contiguous ranges covering `0..n`. The first `n % threads` ranges are one
/// element longer. There is no padding.
pub(super) fn ranges(n: usize, threads: usize) -> Vec<(usize, usize)> {
    let threads = threads.max(1).min(n.max(1));
    let base = n / threads;
    let extra = n % threads;
    let mut out = Vec::with_capacity(threads);
    let mut start = 0;
    for i in 0..threads {
        let len = base + usize::from(i < extra);
        out.push((start, start + len));
        start += len;
    }
    out
}

/// Split `items` into the row ranges of `rows` records of `width` elements.
/// Each invocation owns its mutable rows and no other.
pub(super) fn for_rows(
    rows: usize,
    width: usize,
    requested: u32,
    items: &mut [super::Binary128],
    body: impl Fn(usize, usize, &mut [super::Binary128]) + Sync,
) {
    let parts = ranges(rows, thread_count(requested, rows));
    if parts.len() <= 1 {
        let (lo, hi) = parts.first().copied().unwrap_or((0, rows));
        let start = lo.saturating_mul(width);
        let end = hi.saturating_mul(width).min(items.len());
        body(lo, hi, &mut items[start..end]);
        return;
    }
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    {
        let mut rest = items;
        let mut slices = Vec::with_capacity(parts.len());
        for (lo, hi) in &parts {
            let len = hi.saturating_sub(*lo).saturating_mul(width);
            let (head, tail) = rest.split_at_mut(len);
            slices.push((*lo, *hi, head));
            rest = tail;
        }
        let cpus = allowed_cpus();
        let body = &body;
        let cpus = &cpus;
        rayon::in_place_scope(|scope| {
            let mut slices = slices.into_iter().enumerate();
            let first = slices.next();
            for (i, (lo, hi, rows)) in slices {
                scope.spawn(move |_| {
                    let saved = pin_to(worker_cpu(cpus, i));
                    body(lo, hi, rows);
                    restore(saved);
                });
            }
            if let Some((i, (lo, hi, rows))) = first {
                let saved = pin_to(worker_cpu(cpus, i));
                body(lo, hi, rows);
                restore(saved);
            }
        });
    }
    #[cfg(any(not(feature = "par"), target_arch = "wasm32"))]
    {
        for (lo, hi) in parts {
            let start = lo.saturating_mul(width);
            let end = hi.saturating_mul(width).min(items.len());
            body(lo, hi, &mut items[start..end]);
        }
    }
}

/// Elements each worker of a reduction owns before the pool is woken.
/// Below this share the calling thread walks the same ranges.
const REDUCTION_SHARE: usize = 4096;

/// Elements each worker of an elementwise slice owns before the pool is woken.
/// Below this share the calling thread keeps the slice.
/// Four workers through 16384 elements were slower than that caller.
const SLICE_SHARE: usize = 32768;

/// Square root is heavy enough that four workers pay off at 16384 elements.
/// 512 elements stay on the caller: four workers lose to one thread there.
const SQRT_SHARE: usize = 4096;

/// `share == 0` selects `fallback`. Any other value is the caller's floor.
fn share_floor(share: u32, fallback: usize) -> usize {
    if share == 0 { fallback } else { share as usize }
}

/// Thread request for an elementwise slice.
/// A short slice returns one so the caller does not wake the pool.
pub(super) fn element_threads(n: usize, requested: u32, share: u32) -> u32 {
    split_threads(n, requested, share, SLICE_SHARE)
}

/// Square-root request. The built-in floor is lower than the other slices.
pub(super) fn sqrt_threads(n: usize, requested: u32, share: u32) -> u32 {
    split_threads(n, requested, share, SQRT_SHARE)
}

fn split_threads(n: usize, requested: u32, share: u32, fallback: usize) -> u32 {
    let threads = thread_count(requested, n);
    let floor = share_floor(share, fallback);
    if threads <= 1 || n < threads.saturating_mul(floor) {
        1
    } else {
        requested
    }
}

/// Run `f` on each range. One thread calls `f` directly. Several threads use
/// the pool, so the split is the one in [`ranges`] and not a larger pool.
pub(super) fn run<T: Send>(
    n: usize,
    requested: u32,
    share: u32,
    f: impl Fn(usize, usize) -> T + Sync,
) -> Vec<T> {
    let threads = thread_count(requested, n);
    let parts = ranges(n, threads);
    if parts.len() <= 1 {
        let (lo, hi) = parts.first().copied().unwrap_or((0, 0));
        return alloc::vec![f(lo, hi)];
    }
    // A short reduction costs less on the calling thread than a wake of the
    // pool. The ranges stay the ones the workers would have owned, so the
    // partial results combine in the same order.
    let floor = share_floor(share, REDUCTION_SHARE);
    if n < threads.saturating_mul(floor) {
        return parts.into_iter().map(|(lo, hi)| f(lo, hi)).collect();
    }
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    {
        let cpus = allowed_cpus();
        let f = &f;
        let cpus = &cpus;
        let mut slots: Vec<Option<T>> = (0..parts.len()).map(|_| None).collect();
        rayon::in_place_scope(|scope| {
            let mut slots = slots.iter_mut().enumerate();
            let first = slots.next();
            for (i, slot) in slots {
                let (lo, hi) = parts[i];
                scope.spawn(move |_| {
                    let saved = pin_to(worker_cpu(cpus, i));
                    *slot = Some(f(lo, hi));
                    restore(saved);
                });
            }
            if let Some((i, slot)) = first {
                let (lo, hi) = parts[i];
                let saved = pin_to(worker_cpu(cpus, i));
                *slot = Some(f(lo, hi));
                restore(saved);
            }
        });
        let out: Vec<T> = slots.into_iter().flatten().collect();
        debug_assert_eq!(out.len(), parts.len());
        out
    }
    #[cfg(any(not(feature = "par"), target_arch = "wasm32"))]
    {
        parts.into_iter().map(|(lo, hi)| f(lo, hi)).collect()
    }
}

/// Worker i takes allowed CPU i, wrapping when workers outnumber CPUs.
#[cfg(all(feature = "par", not(target_arch = "wasm32")))]
fn worker_cpu(cpus: &[usize], i: usize) -> Option<usize> {
    if cpus.is_empty() {
        None
    } else {
        Some(cpus[i % cpus.len()])
    }
}

/// CPUs the process is allowed to run on, in ascending order.
///
/// The calling thread's own mask can be one CPU when OpenMP has bound that
/// thread. The union of every thread in this process keeps the CPUs those
/// threads still hold.
#[cfg(all(feature = "par", not(target_arch = "wasm32")))]
fn allowed_cpus() -> Vec<usize> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        static CACHED: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
        CACHED
            .get_or_init(|| {
                let Some(mut mask) = affinity() else {
                    return Vec::new();
                };
                if let Ok(tasks) = std::fs::read_dir("/proc/self/task") {
                    for task in tasks.flatten() {
                        let name = task.file_name();
                        let Some(tid) = name.to_str().and_then(|t| t.parse::<u64>().ok()) else {
                            continue;
                        };
                        if let Some(other) = thread_affinity(tid) {
                            for (slot, byte) in mask.iter_mut().zip(other.iter()) {
                                *slot |= *byte;
                            }
                        }
                    }
                }
                let mut cpus = Vec::new();
                for (index, byte) in mask.iter().enumerate() {
                    for bit in 0..8 {
                        if byte & (1 << bit) != 0 {
                            cpus.push(index * 8 + bit);
                        }
                    }
                }
                cpus
            })
            .clone()
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        Vec::new()
    }
}

/// Affinity mask of one thread in this process.
#[cfg(all(feature = "par", target_os = "linux", target_arch = "x86_64"))]
fn thread_affinity(tid: u64) -> Option<[u8; 128]> {
    let mut mask = [0u8; 128];
    let rc: i64;
    unsafe {
        core::arch::asm!(
            "syscall",
            in("rax") 204u64,
            in("rdi") tid,
            in("rsi") mask.len(),
            in("rdx") mask.as_mut_ptr(),
            lateout("rax") rc,
            clobber_abi("system"),
        );
    }
    if rc <= 0 || rc as usize > mask.len() {
        None
    } else {
        Some(mask)
    }
}

/// Keep one Linux x86_64 worker on one allowed CPU.
/// The returned mask is the worker's mask before this pin.
#[cfg(all(feature = "par", not(target_arch = "wasm32")))]
fn pin_to(cpu: Option<usize>) -> Option<[u8; 128]> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Some(cpu) = cpu {
        let saved = affinity();
        let mut mask = [0u8; 128];
        mask[cpu / 8] |= 1 << (cpu % 8);
        set_affinity(&mask);
        return saved;
    }
    let _ = cpu;
    None
}

/// Put back the mask this worker had before [`pin_to`].
#[cfg(all(feature = "par", not(target_arch = "wasm32")))]
fn restore(saved: Option<[u8; 128]>) {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Some(mask) = saved {
        set_affinity(&mask);
    }
    let _ = saved;
}

#[cfg(all(feature = "par", target_os = "linux", target_arch = "x86_64"))]
fn affinity() -> Option<[u8; 128]> {
    let mut mask = [0u8; 128];
    let rc: i64;
    unsafe {
        core::arch::asm!(
            "syscall",
            in("rax") 204u64,
            in("rdi") 0u64,
            in("rsi") mask.len(),
            in("rdx") mask.as_mut_ptr(),
            lateout("rax") rc,
            clobber_abi("system"),
        );
    }
    if rc <= 0 || rc as usize > mask.len() {
        None
    } else {
        Some(mask)
    }
}

#[cfg(all(feature = "par", target_os = "linux", target_arch = "x86_64"))]
fn set_affinity(mask: &[u8; 128]) {
    unsafe {
        core::arch::asm!(
            "syscall",
            in("rax") 203u64,
            in("rdi") 0u64,
            in("rsi") mask.len(),
            in("rdx") mask.as_ptr(),
            lateout("rax") _,
            clobber_abi("system"),
        );
    }
}

#[cfg(all(test, feature = "par", target_os = "linux", target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn allowed_cpus_keeps_a_positive_affinity_length() {
        let cpus = allowed_cpus();
        assert!(!cpus.is_empty());
        let mask = affinity().expect("sched_getaffinity");
        for (index, byte) in mask.iter().enumerate() {
            for bit in 0..8 {
                if byte & (1 << bit) != 0 {
                    assert!(cpus.contains(&(index * 8 + bit)));
                }
            }
        }
        assert!(cpus.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn parallel_rows_pin_each_worker_to_one_cpu() {
        let cpus = allowed_cpus();
        if cpus.len() < 2 {
            return;
        }
        let mut rows = alloc::vec![super::super::Binary128::ONE; 4];
        let seen = std::sync::Mutex::new(Vec::new());
        for_rows(4, 1, 4, &mut rows, |lo, _hi, _row| {
            let mask = affinity().expect("sched_getaffinity");
            let mut count = 0usize;
            for byte in mask {
                count += byte.count_ones() as usize;
            }
            seen.lock().unwrap().push((lo, count));
        });
        let seen = seen.into_inner().unwrap();
        assert_eq!(seen.len(), 4);
        for (lo, count) in seen {
            assert_eq!(count, 1, "row {lo}");
        }
    }
}

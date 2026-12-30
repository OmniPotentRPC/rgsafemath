// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Loops that use host threads when this build can start one.
//!
//! Native `par` builds call Rayon. An Emscripten build with atomics calls
//! `std::thread` when a second thread actually starts. Every other build,
//! including `wasm32-unknown-unknown` and the Pyodide side module, runs the
//! same loop on the calling thread.

#[cfg(all(feature = "par", not(target_arch = "wasm32")))]
fn worker_count() -> usize {
    rayon::current_num_threads().max(1)
}

#[cfg(all(feature = "par", target_os = "emscripten", target_feature = "atomics"))]
fn worker_count() -> usize {
    // Four threads total: the caller plus three extras. A larger count makes
    // `exact` ask for more workers than the strict Emscripten pool has, and
    // `pthread_create` then blocks in `futex_wait`.
    const POOL: usize = 4;
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        let spawned = match std::thread::Builder::new()
            .name("rgsafemath-probe".into())
            .spawn(|| ())
        {
            Ok(handle) => handle.join().is_ok(),
            Err(_) => false,
        };
        if spawned { POOL } else { 1 }
    })
}

#[cfg(not(any(
    all(feature = "par", not(target_arch = "wasm32")),
    all(feature = "par", target_os = "emscripten", target_feature = "atomics")
)))]
fn worker_count() -> usize {
    1
}

/// `body(index, chunk)` over `data.chunks_mut(chunk)`.
///
/// Rayon is used only when this process has more than one worker. The chunks
/// are the same ones the sequential loop would visit. The shared row loop is
/// the production caller of threads, so this helper stays for its own tests.
#[allow(dead_code)]
pub(crate) fn for_indexed_chunks_mut<T: Send>(
    data: &mut [T],
    chunk: usize,
    want_parallel: bool,
    body: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    let chunk = chunk.max(1);
    if data.is_empty() {
        return;
    }
    let workers = if want_parallel { worker_count() } else { 1 };
    if workers <= 1 {
        for (i, part) in data.chunks_mut(chunk).enumerate() {
            body(i, part);
        }
    } else {
        #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
        {
            use rayon::prelude::*;
            data.par_chunks_mut(chunk)
                .enumerate()
                .for_each(|(i, part)| body(i, part));
        }
        #[cfg(all(feature = "par", target_os = "emscripten", target_feature = "atomics"))]
        {
            scope_chunks(data, chunk, workers, &body);
        }
    }
}

/// Starts `work` and does not wait for it.
///
/// Native `par` builds use Rayon. Emscripten with atomics uses `std::thread`
/// and does not join that thread. At most three of those threads run at once.
/// Every other build starts nothing.
#[allow(dead_code)]
#[cfg(feature = "par")]
pub(crate) fn spawn_detached(work: impl FnOnce() + Send + 'static) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        rayon::spawn(work);
        true
    }
    #[cfg(all(target_os = "emscripten", target_feature = "atomics"))]
    {
        use std::sync::atomic::{AtomicUsize, Ordering};
        // The strict pool is four threads, and the caller is one of them.
        // A spawn past that cap starts a Node worker that cannot reserve its
        // code range. The caller keeps the loop when this returns false.
        static LIVE: AtomicUsize = AtomicUsize::new(0);
        const CAP: usize = 3;
        let reserved = loop {
            let now = LIVE.load(Ordering::Relaxed);
            if now >= CAP {
                break false;
            }
            if LIVE
                .compare_exchange_weak(now, now + 1, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                break true;
            }
        };
        if !reserved {
            let _ = work;
            return false;
        }
        let spawned = std::thread::Builder::new()
            .name("rgsafemath".into())
            .spawn(move || {
                struct Release;
                impl Drop for Release {
                    fn drop(&mut self) {
                        LIVE.fetch_sub(1, Ordering::Release);
                    }
                }
                let _release = Release;
                work();
            });
        if spawned.is_err() {
            LIVE.fetch_sub(1, Ordering::Release);
        }
        spawned.is_ok()
    }
    #[cfg(not(any(
        not(target_arch = "wasm32"),
        all(target_os = "emscripten", target_feature = "atomics")
    )))]
    {
        let _ = work;
        false
    }
}

/// Run `work` on `threads` workers. The caller already decided `threads > 1`.
///
/// The shared loop starts helpers with [`spawn_detached`] and does not join a
/// thread that has not entered. This join remains for a caller that wants it.
#[allow(dead_code)]
#[cfg(feature = "par")]
pub(crate) fn join_workers(threads: usize, work: impl Fn() + Sync + Send) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        rayon::in_place_scope(|scope| {
            for _ in 1..threads {
                scope.spawn(|_| work());
            }
            work();
        });
    }
    #[cfg(all(target_os = "emscripten", target_feature = "atomics"))]
    {
        emscripten_call(threads, work);
    }
    #[cfg(not(any(
        not(target_arch = "wasm32"),
        all(target_os = "emscripten", target_feature = "atomics")
    )))]
    {
        let _ = threads;
        work();
    }
}

#[cfg(all(feature = "par", target_os = "emscripten", target_feature = "atomics"))]
fn scope_chunks<T: Send>(
    data: &mut [T],
    chunk: usize,
    workers: usize,
    body: &(impl Fn(usize, &mut [T]) + Sync + Send),
) {
    struct Range {
        index: usize,
        start: usize,
        len: usize,
    }
    let mut ranges = Vec::new();
    let mut rest = 0usize;
    let mut index = 0usize;
    let mut left = workers.max(1);
    let len = data.len();
    while rest < len && left > 0 {
        let chunks_left = (len - rest).div_ceil(chunk);
        let take_chunks = chunks_left.div_ceil(left);
        let take = (take_chunks * chunk).min(len - rest);
        ranges.push(Range {
            index,
            start: rest,
            len: take,
        });
        index += take_chunks;
        rest += take;
        left -= 1;
    }
    if ranges.is_empty() {
        return;
    }
    let base = data.as_mut_ptr() as usize;
    let ranges_ptr = ranges.as_ptr() as usize;
    let n = ranges.len();
    let next = std::sync::atomic::AtomicUsize::new(0);
    emscripten_call(workers, || {
        let ranges = unsafe { std::slice::from_raw_parts(ranges_ptr as *const Range, n) };
        let base = base as *mut T;
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if i >= n {
                break;
            }
            let range = &ranges[i];
            let slice = unsafe { std::slice::from_raw_parts_mut(base.add(range.start), range.len) };
            for (j, part) in slice.chunks_mut(chunk).enumerate() {
                body(range.index + j, part);
            }
        }
    });
}

#[cfg(all(feature = "par", target_os = "emscripten", target_feature = "atomics"))]
thread_local! {
    static EMSCRIPTEN_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// At most three extra threads, joined before return. A nested call runs inline.
///
/// The pointer is valid until the handles are joined. A failed `pthread_create`
/// runs no further extra threads, so a strict pool cannot grow or block.
/// `EMSCRIPTEN_DEPTH` is one static so a nested closure sees the caller's depth.
#[cfg(all(feature = "par", target_os = "emscripten", target_feature = "atomics"))]
fn emscripten_call<F: Fn() + Sync>(threads: usize, work: F) {
    use std::thread::JoinHandle;

    if threads <= 1 || EMSCRIPTEN_DEPTH.with(|depth| depth.get()) > 0 {
        work();
        return;
    }
    unsafe fn trampoline<F: Fn()>(ptr: *const ()) {
        unsafe { (&*ptr.cast::<F>())() };
    }
    struct JoinAll(Vec<JoinHandle<()>>);
    impl Drop for JoinAll {
        fn drop(&mut self) {
            for handle in self.0.drain(..) {
                let _ = handle.join();
            }
        }
    }
    struct DepthReset;
    impl Drop for DepthReset {
        fn drop(&mut self) {
            EMSCRIPTEN_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
        }
    }
    let _depth = DepthReset;
    EMSCRIPTEN_DEPTH.with(|depth| depth.set(depth.get() + 1));
    let extras = (threads - 1).min(3);
    let addr = std::ptr::from_ref(&work).cast::<()>() as usize;
    let mut handles = Vec::with_capacity(extras);
    for _ in 0..extras {
        let addr = addr;
        match std::thread::Builder::new()
            .name("rgsafemath".into())
            .spawn(move || {
                EMSCRIPTEN_DEPTH.with(|depth| depth.set(1));
                unsafe { trampoline::<F>(addr as *const ()) };
            }) {
            Ok(handle) => handles.push(handle),
            Err(_) => break,
        }
    }
    let _joined = JoinAll(handles);
    work();
}

/// Threads this build will start, including the caller. One when `par` is off.
pub fn parallel_workers() -> usize {
    worker_count()
}

#[cfg(feature = "par")]
pub(crate) fn worker_threads() -> usize {
    worker_count()
}

#[cfg(test)]
mod tests {
    use super::for_indexed_chunks_mut;

    #[test]
    fn indexed_chunks_keep_order_when_parallelism_is_off() {
        let mut data = [0u32; 5];
        for_indexed_chunks_mut(&mut data, 2, false, |index, part| {
            for slot in part {
                *slot = index as u32;
            }
        });
        assert_eq!(data, [0, 0, 1, 1, 2]);
    }

    #[cfg(feature = "par")]
    #[test]
    fn shared_rows_keep_exact_sum_and_dot_bits() {
        let large = 2.0_f64.powi(53);
        let tiny = f64::from_bits(1);
        let y = [1.0, 0.5, 1.0, 0.5, 0.5];
        let values = |i: usize| [large, i as f64, -large, tiny, tiny];
        let expected: Vec<_> = (0..257)
            .map(|i| {
                let x = values(i);
                [
                    crate::exact_sum_f64(&x).to_bits(),
                    crate::exact_dot_f64(&x, &y).to_bits(),
                ]
            })
            .collect();
        for workers in [1, 2, 4] {
            let mut got = vec![[0_u64; 2]; expected.len()];
            crate::shared::for_rows_on(
                workers,
                &mut got,
                1,
                || (),
                |(), i, row| {
                    let x = values(i);
                    row[0] = [
                        crate::repro_sum(&x).to_bits(),
                        crate::repro_dot(&x, &y).to_bits(),
                    ];
                },
            );
            assert_eq!(got, expected, "row budget {workers}");
        }
    }

    #[cfg(all(feature = "par", target_os = "emscripten", target_feature = "atomics"))]
    #[test]
    fn emscripten_par_uses_more_than_one_worker() {
        assert!(super::worker_threads() > 1);
        for workers in [1, 2, 4] {
            let ids = std::sync::Mutex::new(std::collections::HashSet::new());
            super::join_workers(workers, || {
                ids.lock().unwrap().insert(std::thread::current().id());
            });
            assert_eq!(ids.into_inner().unwrap().len(), workers);
        }
        let mut data = vec![0u32; 8];
        for_indexed_chunks_mut(&mut data, 1, true, |index, part| {
            part[0] = index as u32;
        });
        assert_eq!(data, [0, 1, 2, 3, 4, 5, 6, 7]);
    }
}

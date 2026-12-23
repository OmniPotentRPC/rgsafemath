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
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        let host = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let spawned = match std::thread::Builder::new()
            .name("rgsafemath-probe".into())
            .spawn(|| ())
        {
            Ok(handle) => handle.join().is_ok(),
            Err(_) => false,
        };
        if spawned { host.max(2) } else { 1 }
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
/// are the same ones the sequential loop would visit.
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
        return;
    }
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

/// Run `work` on `threads` workers. The caller already decided `threads > 1`.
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
        std::thread::scope(|scope| {
            for _ in 1..threads {
                scope.spawn(|| work());
            }
            work();
        });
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
    let mut rest = data;
    let mut slices = Vec::new();
    let mut index = 0usize;
    let mut left = workers.max(1);
    while !rest.is_empty() && left > 0 {
        let chunks_left = rest.len().div_ceil(chunk);
        let take_chunks = chunks_left.div_ceil(left);
        let take = (take_chunks * chunk).min(rest.len());
        let (mine, tail) = rest.split_at_mut(take);
        slices.push((index, mine));
        index += take_chunks;
        rest = tail;
        left -= 1;
    }
    let Some((last_index, last)) = slices.pop() else {
        return;
    };
    std::thread::scope(|scope| {
        for (index, mine) in slices {
            scope.spawn(move || {
                for (j, part) in mine.chunks_mut(chunk).enumerate() {
                    body(index + j, part);
                }
            });
        }
        for (j, part) in last.chunks_mut(chunk).enumerate() {
            body(last_index + j, part);
        }
    });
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

    #[cfg(all(feature = "par", target_os = "emscripten", target_feature = "atomics"))]
    #[test]
    fn emscripten_par_uses_more_than_one_worker() {
        assert!(super::worker_threads() > 1);
        let mut data = vec![0u32; 8];
        for_indexed_chunks_mut(&mut data, 1, true, |index, part| {
            part[0] = index as u32;
        });
        assert_eq!(data, [0, 1, 2, 3, 4, 5, 6, 7]);
    }
}

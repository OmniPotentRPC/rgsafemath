// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Loops that threads of the rayon pool join while they run.
//!
//! The calling thread starts at once, and each thread takes some of the remaining tasks until
//! there are none. The caller waits for the threads that have joined, but not for one that has
//! yet to wake up. A thread that comes too late finds the loop closed and leaves. The threads of
//! the pool can therefore be asleep, busy, or gone, as they are in a forked child process.

#[cfg(feature = "par")]
use core::sync::atomic::AtomicUsize;
#[cfg(feature = "par")]
use place::update;

#[cfg(feature = "par")]
mod place;
#[cfg(all(feature = "par", not(target_arch = "wasm32")))]
mod team;

/// What [`place`] shares between threads. A model of all its interleavings has other types.
#[cfg(feature = "par")]
mod sync {
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) use core::hint::spin_loop;
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) use core::sync::atomic::AtomicPtr;
    pub(super) use core::sync::atomic::{AtomicUsize, Ordering};
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) use std::sync::{Condvar, Mutex};

    /// A thread waits so many turns for others before it goes to sleep.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) const TURNS: usize = 200;
}

/// Expected time in nanoseconds from which threads of the pool share a loop. A sleeping thread
/// takes a few microseconds to wake up on a desktop, and about twenty on a server. The unit
/// tests share much shorter loops.
#[cfg(feature = "par")]
const SHARED_NS: f64 = if cfg!(test) { 2e3 } else { 4e4 };

/// Expected time for each thread of a shared loop. Several threads wake up together and take
/// hardly longer than one, so this is much less than [`SHARED_NS`].
#[cfg(feature = "par")]
const THREAD_NS: f64 = if cfg!(test) { 1e3 } else { 5e3 };

/// Expected time for the shortest part of a loop, so that threads do not take parts more often
/// than their caches can pass the counter on.
#[cfg(feature = "par")]
const PART_NS: f64 = if cfg!(test) { 0.0 } else { 1e3 };

/// Threads for a loop that is expected to take `ns` nanoseconds.
pub(crate) fn threads(ns: f64) -> usize {
    #[cfg(feature = "par")]
    if ns >= SHARED_NS {
        return crate::parallel::worker_threads().min((ns / THREAD_NS) as usize);
    }
    #[cfg(not(feature = "par"))]
    let _ = ns;
    1
}

/// Runs `row` on every `n` elements of `out`. `ns` is the time in nanoseconds that all of them
/// are expected to take, and threads of the pool share a loop that is long enough. Each of them
/// makes scratch of its own with `init`.
pub(crate) fn for_rows<T: Send, S>(
    out: &mut [T],
    n: usize,
    ns: f64,
    init: impl Fn() -> S + Sync,
    row: impl Fn(&mut S, usize, &mut [T]) + Sync,
) {
    if out.is_empty() {
        return;
    }
    #[cfg(feature = "par")]
    {
        let (len, rows) = (out.len(), out.len().div_ceil(n));
        let threads = threads(ns).min(rows);
        if threads > 1 {
            let least = (rows as f64 * (PART_NS / ns)) as usize;
            let out = Out(out.as_mut_ptr());
            for_each(threads, rows, least, init, |scratch, i| {
                // Safety: row `i` is a part of `out`, and it is the task of one thread.
                row(scratch, i, unsafe { out.part(i * n, n.min(len - i * n)) });
            });
            return;
        }
    }
    #[cfg(not(feature = "par"))]
    let _ = ns;
    let mut scratch = init();
    for (i, r) in out.chunks_mut(n).enumerate() {
        row(&mut scratch, i, r);
    }
}

/// Runs `task` for every number below `count` on as many as `threads` threads. Each of them
/// makes scratch of its own with `init`, and takes at least `least` tasks at a time while there
/// are so many.
#[cfg(feature = "par")]
pub(crate) fn for_each<S>(
    threads: usize,
    count: usize,
    least: usize,
    init: impl Fn() -> S + Sync,
    task: impl Fn(&mut S, usize) + Sync,
) {
    let next = Line(AtomicUsize::new(0));
    // Part of the tasks that are left. The last parts are short, so all threads end together,
    // also when some of them are slower or have come late.
    let end = |first: usize| {
        let left = count - first;
        first + left.div_ceil(2 * threads).max(least).min(left)
    };
    let work = || {
        let mut scratch = None;
        while let Some(first) = update(&next.0, |first| (first < count).then(|| end(first))) {
            let scratch = scratch.get_or_insert_with(&init);
            (first..end(first)).for_each(|i| task(scratch, i));
        }
    };
    if threads > 1 && count > 1 {
        // Emscripten joins the extras. A detached spawn fills the strict
        // pool and the next pthread_create waits forever.
        #[cfg(all(target_os = "emscripten", target_feature = "atomics"))]
        {
            use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
            use std::sync::{Mutex, PoisonError};
            let panic = Mutex::new(None);
            crate::parallel::join_workers(threads.min(count), &|| {
                if let Err(payload) = catch_unwind(AssertUnwindSafe(&work)) {
                    *panic.lock().unwrap_or_else(PoisonError::into_inner) = Some(payload);
                }
            });
            if let Some(payload) = panic.lock().unwrap_or_else(PoisonError::into_inner).take() {
                resume_unwind(payload);
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            team::run(threads.min(count) - 1, &work);
        }
        #[cfg(all(
            target_arch = "wasm32",
            not(all(target_os = "emscripten", target_feature = "atomics"))
        ))]
        {
            work();
        }
    } else {
        work();
    }
}

/// An output that threads write in parts.
#[cfg(feature = "par")]
pub(crate) struct Out<T>(pub(crate) *mut T);

// Safety: [`Out::part`] is the only use, and its caller keeps the parts apart.
#[cfg(feature = "par")]
unsafe impl<T: Send> Sync for Out<T> {}

#[cfg(feature = "par")]
impl<T> Out<T> {
    /// The `len` elements from `at` on.
    ///
    /// # Safety
    /// They are inside the output, and nobody else uses them.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn part(&self, at: usize, len: usize) -> &mut [T] {
        unsafe { core::slice::from_raw_parts_mut(self.0.add(at), len) }
    }
}

/// A counter that shares its cache line with nothing else. Two lines are fetched together.
#[cfg(feature = "par")]
#[repr(align(128))]
struct Line(AtomicUsize);

#[cfg(all(test, feature = "par"))]
mod tests {
    use super::*;
    #[cfg(not(target_arch = "wasm32"))]
    use alloc::{sync::Arc, vec, vec::Vec};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    #[cfg(not(target_arch = "wasm32"))]
    use std::sync::{Barrier, mpsc};
    use std::time::Duration;

    /// Long enough for every thread of the pool.
    const LONG: f64 = 1e9;

    #[test]
    fn every_row_runs_once_with_its_own_index() {
        for len in [1, 2, 7, 64, 65, 1000, 4099] {
            for n in [1, 3, 8, 5000] {
                let mut out = vec![0_usize; len];
                for_rows(
                    &mut out,
                    n,
                    LONG,
                    || 0_usize,
                    |seen, i, row| {
                        *seen += 1;
                        assert_eq!(row.len(), n.min(len - i * n));
                        row.iter_mut().for_each(|x| *x += i + 1);
                    },
                );
                assert!(out.iter().enumerate().all(|(at, &x)| x == at / n + 1));
            }
        }
    }

    /// The pool is as good as gone while each of its threads waits for this test.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_loop_ends_while_all_threads_of_the_pool_are_busy() {
        let count = rayon::current_num_threads();
        let (started, release) = (
            Arc::new(Barrier::new(count + 1)),
            Arc::new(Barrier::new(count + 1)),
        );
        for _ in 0..count {
            let (started, release) = (Arc::clone(&started), Arc::clone(&release));
            rayon::spawn(move || {
                started.wait();
                release.wait();
            });
        }
        started.wait();
        let (done, result) = mpsc::channel();
        std::thread::spawn(move || {
            let mut out = vec![0; 1000];
            for_rows(&mut out, 1, LONG, || (), |(), i, row| row[0] = i);
            done.send(out).unwrap();
        });
        let result = result.recv_timeout(Duration::from_secs(20));
        release.wait();
        assert_eq!(
            result.expect("the loop waits"),
            (0..1000).collect::<Vec<_>>()
        );
    }

    #[cfg(panic = "unwind")]
    #[test]
    fn a_panic_of_any_thread_ends_the_loop() {
        for bad in 0..64 {
            let mut out = vec![0; 64];
            let result = catch_unwind(AssertUnwindSafe(|| {
                for_rows(
                    &mut out,
                    1,
                    LONG,
                    || (),
                    |(), i, row| {
                        assert!(i != bad, "row {i}");
                        std::thread::sleep(Duration::from_micros(20));
                        row[0] = i;
                    },
                );
            }));
            let panic = result.expect_err("a row has panicked");
            let text = panic.downcast_ref::<alloc::string::String>().unwrap();
            assert_eq!(*text, alloc::format!("row {bad}"));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn loops_nest_in_the_jobs_of_the_pool() {
        let mut out = vec![0_usize; 32 * 500];
        rayon::scope(|scope| {
            for (at, out) in out.chunks_mut(500).enumerate() {
                scope.spawn(move |_| {
                    for_rows(out, 1, LONG, || (), |(), i, row| row[0] = at * 500 + i);
                });
            }
        });
        assert!(out.iter().enumerate().all(|(at, &x)| x == at));
    }
}

// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Loops that threads of the rayon pool join while they run.
//!
//! The calling thread starts at once, and each thread takes some of the remaining tasks until
//! there are none. The caller waits for the threads that have joined, but not for one that has
//! yet to wake up. A thread that comes too late finds the loop closed and leaves. The threads of
//! the pool can therefore be asleep, busy, or gone, as they are in a forked child process.
//! They take the floating-point environment of the calling thread.

#[cfg(feature = "par")]
use crate::environment::Environment;
#[cfg(feature = "par")]
use core::ops::Range;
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

/// Expected time in nanoseconds from which a loop wakes up threads of the pool. That takes them a
/// few microseconds on a desktop, and about twenty on a server. Threads that are awake share
/// shorter loops, too. The limits of the unit tests are much lower.
#[cfg(all(feature = "par", not(target_arch = "wasm32")))]
const WAKE_NS: f64 = if cfg!(test) { 2e3 } else { 4e4 };

/// Expected time for each thread that a loop wakes up. It costs the calling thread a few
/// microseconds to do so.
#[cfg(all(feature = "par", not(target_arch = "wasm32")))]
const WOKEN_NS: f64 = if cfg!(test) { 1e3 } else { 1e4 };

/// Expected time for each thread of a shared loop.
#[cfg(feature = "par")]
const THREAD_NS: f64 = if cfg!(test) { 1e3 } else { 5e3 };

/// Expected time for the shortest part of a loop, so that threads do not take parts more often
/// than their caches can pass the counter on.
#[cfg(feature = "par")]
const PART_NS: f64 = if cfg!(test) { 0.0 } else { 1e3 };

/// Threads for a loop that is expected to take `ns` nanoseconds.
pub(crate) fn threads(ns: f64) -> usize {
    #[cfg(feature = "par")]
    if ns >= 2.0 * THREAD_NS {
        let cap = crate::parallel::worker_threads();
        #[cfg(not(target_arch = "wasm32"))]
        let most = if ns < WAKE_NS {
            (1 + team::awake()).min(cap)
        } else {
            cap
        };
        #[cfg(target_arch = "wasm32")]
        let most = cap;
        return most.min((ns / THREAD_NS) as usize);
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
    share(threads(ns), ns, out, n, init, each_row(n, row));
}

/// [`for_rows`] with `most` threads at most. Every row is worth a part of its own.
pub(crate) fn for_rows_on<T: Send, S>(
    most: usize,
    out: &mut [T],
    n: usize,
    init: impl Fn() -> S + Sync,
    row: impl Fn(&mut S, usize, &mut [T]) + Sync,
) {
    let ns = f64::INFINITY;
    share(threads(ns).min(most), ns, out, n, init, each_row(n, row));
}

fn each_row<T, S>(
    n: usize,
    row: impl Fn(&mut S, usize, &mut [T]) + Sync,
) -> impl Fn(&mut S, usize, &mut [T]) + Sync {
    move |scratch, first, part| {
        for (i, out) in part.chunks_mut(n).enumerate() {
            row(scratch, first + i, out);
        }
    }
}

/// Runs `map` on parts of `out`, with the index where each of them begins. All parts but the last
/// have a multiple of `n` elements. `ns` is the expected time of all of them.
pub(crate) fn for_parts<T: Send>(
    out: &mut [T],
    n: usize,
    ns: f64,
    map: impl Fn(usize, &mut [T]) + Sync,
) {
    let map = |(): &mut (), first: usize, part: &mut [T]| map(first * n, part);
    share(threads(ns), ns, out, n, || (), map);
}

/// [`for_parts`] for a function of numbers that takes an unknown time. The calling thread
/// measures it on the first of them.
pub(crate) fn for_numbers(out: &mut [f64], map: impl Fn(usize, &mut [f64]) + Sync) {
    // They take much longer than a look at the clock.
    #[cfg(feature = "par")]
    const FIRST: usize = 128;
    #[cfg(feature = "par")]
    if out.len() >= 32 * FIRST && threads(f64::INFINITY) > 1 {
        let start = std::time::Instant::now();
        let (first, rest) = out.split_at_mut(FIRST);
        map(0, first);
        let ns = start.elapsed().as_nanos() as f64 * (rest.len() as f64 / FIRST as f64);
        return for_parts(rest, FIRST / 2, ns, |at, part| map(FIRST + at, part));
    }
    map(0, out);
}

/// Runs `body` on matching parts of `xs` and `out`. An element is expected to take `ns`
/// nanoseconds.
///
/// # Panics
/// If the slices differ in length.
pub(crate) fn for_pairs<T: Sync, U: Send>(
    xs: &[T],
    out: &mut [U],
    ns: f64,
    body: impl Fn(&[T], &mut [U]) + Sync,
) {
    assert_eq!(xs.len(), out.len(), "slice lengths differ");
    let ns = ns * xs.len() as f64;
    for_parts(out, 64, ns, |at, out| body(&xs[at..][..out.len()], out));
}

/// Runs `work` on parts of `out` that have whole rows of `n` elements, with the index of the
/// first row.
fn share<T: Send, S>(
    threads: usize,
    ns: f64,
    out: &mut [T],
    n: usize,
    init: impl Fn() -> S + Sync,
    work: impl Fn(&mut S, usize, &mut [T]) + Sync,
) {
    if out.is_empty() {
        return;
    }
    #[cfg(feature = "par")]
    {
        let (len, rows) = (out.len(), out.len().div_ceil(n));
        let threads = threads.min(rows);
        if threads > 1 {
            let least = (rows as f64 * (PART_NS / ns)) as usize;
            // Part of the rows that are left. The last parts are short, so all threads end
            // together, also when some of them are slower or have come late.
            let end = |first: usize| {
                let left = rows - first;
                first + left.div_ceil(2 * threads).max(least).min(left)
            };
            let take = |first: usize| (first < rows).then(|| end(first));
            let next = Line(AtomicUsize::new(0));
            let out = Shared(out.as_mut_ptr());
            let environment = Environment::current();
            let work = || {
                let mut scratch = None;
                while let Some(first) = update(&next.0, take) {
                    let part = first * n..(end(first) * n).min(len);
                    // Safety: the counter gives these rows to this thread alone.
                    let part = unsafe { out.part(part) };
                    work(scratch.get_or_insert_with(&init), first, part);
                }
            };
            // A row gives the same result on every thread.
            let work = || environment.run(work);
            // Emscripten joins the extras. A detached spawn fills the strict
            // pool and the next pthread_create waits forever.
            #[cfg(all(target_os = "emscripten", target_feature = "atomics"))]
            {
                use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
                use std::sync::{Mutex, PoisonError};
                let panic = Mutex::new(None);
                crate::parallel::join_workers(threads, &|| {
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
                let woken = if ns < WAKE_NS {
                    0
                } else {
                    (ns / WOKEN_NS) as usize
                };
                team::run(threads - 1, woken, &work);
            }
            #[cfg(all(
                target_arch = "wasm32",
                not(all(target_os = "emscripten", target_feature = "atomics"))
            ))]
            {
                work();
            }
            return;
        }
    }
    #[cfg(not(feature = "par"))]
    let _ = (threads, ns, n);
    work(&mut init(), 0, out);
}

/// The output of a loop, which its threads write in parts.
#[cfg(feature = "par")]
struct Shared<T>(*mut T);

// Safety: a thread gets elements to write with [`Shared::part`] only, and nobody else has them.
#[cfg(feature = "par")]
unsafe impl<T: Send> Sync for Shared<T> {}

#[cfg(feature = "par")]
impl<T> Shared<T> {
    /// # Safety
    /// The elements exist, and nobody else uses them.
    #[allow(clippy::mut_from_ref)]
    unsafe fn part(&self, part: Range<usize>) -> &mut [T] {
        unsafe { core::slice::from_raw_parts_mut(self.0.add(part.start), part.len()) }
    }
}

/// A counter that shares its cache line with nothing else. Two lines are fetched together.
#[cfg(feature = "par")]
#[repr(align(128))]
struct Line(AtomicUsize);

#[cfg(all(test, feature = "par"))]
mod tests {
    use super::*;
    use alloc::vec;
    #[cfg(not(target_arch = "wasm32"))]
    use alloc::{sync::Arc, vec::Vec};
    #[cfg(panic = "unwind")]
    use std::panic::{AssertUnwindSafe, catch_unwind};
    #[cfg(not(target_arch = "wasm32"))]
    use std::sync::{Barrier, mpsc};
    #[cfg(any(not(target_arch = "wasm32"), panic = "unwind"))]
    use std::time::Duration;
    #[cfg(all(unix, not(target_arch = "wasm32")))]
    use std::time::Instant;

    /// Long enough for every thread of the pool.
    const LONG: f64 = 1e9;

    /// The threads of the pool round as the calling one does.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn rows_run_in_the_environment_of_the_caller() {
        use core::hint::black_box;
        let third = |i: usize| (black_box(i as f64 - 63.5) / black_box(3.0)).to_bits();
        let wrong = crate::environment::tests::in_every_rounding(|| {
            let mut out = [0; 128];
            for_rows_on(
                usize::MAX,
                &mut out,
                1,
                || (),
                |(): &mut (), i, out| {
                    // Every thread of the pool gets a row.
                    std::thread::sleep(Duration::from_micros(200));
                    out[0] = third(i);
                },
            );
            (0..128).filter(|&i| out[i] != third(i)).count()
        });
        for (name, count) in wrong {
            assert_eq!(count, 0, "{name}");
        }
    }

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

    #[test]
    fn parts_cover_the_output_once() {
        for len in [0, 1, 64, 4095, 4096, 10_003] {
            let mut out = vec![0.0; len];
            let map = |at: usize, part: &mut [f64]| {
                assert!(
                    at.is_multiple_of(64)
                        && (part.len().is_multiple_of(64) || at + part.len() == len)
                );
                for (i, x) in part.iter_mut().enumerate() {
                    *x += (at + i + 1) as f64;
                }
            };
            for_parts(&mut out, 64, LONG, map);
            for_numbers(&mut out, map);
            assert!(
                out.iter()
                    .enumerate()
                    .all(|(at, &x)| x == 2.0 * (at + 1) as f64)
            );
        }
    }

    /// Threads stay awake between the loops of some callers, come late to those of others, and
    /// belong to different pools.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn loops_of_several_callers_do_not_mix() {
        let rounds = if cfg!(miri) { 10 } else { 3000 };
        let caller = |seed: usize| {
            for round in 0..rounds {
                let (len, n) = (1 + (31 * seed + 7 * round) % 97, 1 + round % 3);
                let mut out = vec![0; len];
                for_rows(&mut out, n, LONG, || (), |(), i, row| row.fill(round + i));
                assert!(out.iter().enumerate().all(|(at, &x)| x == round + at / n));
                if round % 100 == 0 {
                    std::thread::sleep(Duration::from_micros(200));
                }
            }
        };
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build();
        std::thread::scope(|scope| {
            for seed in 0..4 {
                scope.spawn(move || caller(seed));
            }
            pool.unwrap().install(|| caller(4));
        });
    }

    /// A child has none of the threads that its parent has started.
    #[cfg(all(unix, not(target_arch = "wasm32")))]
    #[cfg_attr(miri, ignore = "a process cannot fork there")]
    #[test]
    fn a_loop_ends_in_a_forked_child() {
        const NO_WAIT: i32 = 1;
        const KILL: i32 = 9;
        unsafe extern "C" {
            fn fork() -> i32;
            fn waitpid(child: i32, status: *mut i32, options: i32) -> i32;
            fn kill(child: i32, signal: i32) -> i32;
            fn _exit(status: i32) -> !;
        }
        let mut out = vec![0; 1000];
        let mut runs = |times: usize| {
            for_rows(&mut out, 1, LONG, || (), |(), i, row| row[0] += i);
            out.iter().enumerate().all(|(i, &x)| x == times * i)
        };
        assert!(runs(1));
        // Safety: the loop neither allocates nor waits for a lock, so the child can run it.
        let child = unsafe { fork() };
        if child == 0 {
            unsafe { _exit(i32::from(!runs(2))) };
        }
        assert!(child > 0);
        let (start, mut status) = (Instant::now(), 0);
        while unsafe { waitpid(child, &mut status, NO_WAIT) } == 0 {
            if start.elapsed() > Duration::from_secs(20) {
                unsafe { kill(child, KILL) };
                unsafe { waitpid(child, &mut status, 0) };
                panic!("the loop of the child does not end");
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(status, 0);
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

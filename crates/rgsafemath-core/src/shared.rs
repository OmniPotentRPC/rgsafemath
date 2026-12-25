// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Loops that threads of the rayon pool join while they run.
//!
//! The calling thread starts at once, and each thread takes some of the remaining rows until
//! there are none. The caller waits for the threads that have joined, but not for one that has
//! yet to wake up. A thread that comes too late finds the loop closed and leaves. The threads of
//! the pool can therefore be asleep, busy, or gone, as they are in a forked child process.

/// Expected time in nanoseconds from which threads of the pool share a loop. A sleeping thread
/// takes a few microseconds to wake up on a desktop, and up to about a hundred on a server. The
/// unit tests share much shorter loops.
#[cfg(feature = "par")]
const SHARED_NS: f64 = if cfg!(test) { 2e3 } else { 4e4 };

/// Expected time for each thread of a shared loop. Several threads wake up together and take
/// hardly longer than one, so this is much less than [`SHARED_NS`].
#[cfg(feature = "par")]
const THREAD_NS: f64 = if cfg!(test) { 1e3 } else { 5e3 };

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
        use std::sync::{Mutex, PoisonError};
        let rows = out.len().div_ceil(n);
        let threads = threads(ns).min(rows);
        if threads > 1 {
            let some = rows.div_ceil(8 * threads);
            let parts = Mutex::new(out.chunks_mut(some * n).enumerate());
            let run_rows = || {
                let mut scratch = None;
                loop {
                    let part = parts.lock().unwrap_or_else(PoisonError::into_inner).next();
                    let Some((at, part)) = part else { return };
                    let scratch = scratch.get_or_insert_with(&init);
                    for (i, r) in part.chunks_mut(n).enumerate() {
                        row(scratch, at * some + i, r);
                    }
                }
            };
            // Emscripten joins the extras. A detached spawn fills the strict
            // pool and the next pthread_create waits forever.
            #[cfg(all(target_os = "emscripten", target_feature = "atomics"))]
            {
                use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
                let panic = Mutex::new(None);
                crate::parallel::join_workers(threads, &|| {
                    if let Err(payload) = catch_unwind(AssertUnwindSafe(&run_rows)) {
                        *panic.lock().unwrap_or_else(PoisonError::into_inner) = Some(payload);
                    }
                });
                if let Some(payload) = panic.lock().unwrap_or_else(PoisonError::into_inner).take() {
                    resume_unwind(payload);
                }
            }
            #[cfg(not(all(target_os = "emscripten", target_feature = "atomics")))]
            {
                team::run(threads - 1, &run_rows);
            }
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

#[cfg(all(
    feature = "par",
    not(all(target_os = "emscripten", target_feature = "atomics"))
))]
mod team {
    use crate::environment::in_default;
    use alloc::{boxed::Box, sync::Arc};
    use core::any::Any;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
    use std::sync::{Mutex, PoisonError};
    use std::thread::{self, Thread};

    type Panic = Box<dyn Any + Send>;

    /// Set in [`Team::inside`] when no further helper may join.
    const CLOSED: usize = 1;
    /// A helper in [`Team::inside`].
    const HELPER: usize = 2;

    /// The calling thread waits so many turns for the last helpers before it goes to sleep. They
    /// have less than one part of the loop left.
    const TURNS: usize = 200;

    /// Jobs that wait in the pools and have not found out whether their loop is still open. A
    /// pool without a free thread leaves them there, so there is a limit.
    static WAITING: AtomicUsize = AtomicUsize::new(0);
    const MOST_WAITING: usize = 4096;

    /// Replaces `count` with `next` of it, and tells whether there was one.
    fn update(count: &AtomicUsize, next: impl Fn(usize) -> Option<usize>) -> bool {
        let mut now = count.load(Ordering::Relaxed);
        while let Some(new) = next(now) {
            match count.compare_exchange_weak(now, new, Ordering::Acquire, Ordering::Relaxed) {
                Ok(_) => return true,
                Err(other) => now = other,
            }
        }
        false
    }

    /// The threads of a loop.
    struct Team {
        /// The `&W` of the calling thread, which is borrowed until the loop is closed and the
        /// last helper has left.
        work: *const (),
        /// Calls it.
        call: unsafe fn(*const ()),
        /// [`HELPER`] for every helper that has joined and has not left, and [`CLOSED`].
        inside: AtomicUsize,
        /// Helpers that nobody has asked for yet.
        wanted: AtomicUsize,
        caller: Thread,
        panic: Mutex<Option<Panic>>,
    }

    // Safety: `work` points to a `Sync` value, and the other fields can be shared.
    unsafe impl Send for Team {}
    unsafe impl Sync for Team {}

    impl Team {
        /// Asks for two more helpers. Each of them asks for two again, so that no thread spends
        /// much time on waking up others.
        fn ask(self: &Arc<Self>) {
            for _ in 0..2 {
                let closed = self.inside.load(Ordering::Relaxed) & CLOSED != 0;
                if closed || !update(&self.wanted, |wanted| wanted.checked_sub(1)) {
                    return;
                }
                if WAITING.fetch_add(1, Ordering::Relaxed) >= MOST_WAITING {
                    WAITING.fetch_sub(1, Ordering::Relaxed);
                    return;
                }
                let team = Arc::clone(self);
                let started = crate::parallel::spawn_detached(move || {
                    WAITING.fetch_sub(1, Ordering::Relaxed);
                    team.help();
                });
                if !started {
                    WAITING.fetch_sub(1, Ordering::Relaxed);
                }
            }
        }

        /// Joins the calling thread unless it is done.
        fn help(self: Arc<Self>) {
            if !update(&self.inside, |inside| {
                (inside & CLOSED == 0).then_some(inside + HELPER)
            }) {
                return;
            }
            let done = catch_unwind(AssertUnwindSafe(|| {
                self.ask();
                // The thread can have the environment of the one that has started the pool.
                // Safety: the calling thread keeps `work` until this helper has left.
                in_default(|| unsafe { (self.call)(self.work) });
            }));
            if let Err(panic) = done {
                *self.panic.lock().unwrap_or_else(PoisonError::into_inner) = Some(panic);
            }
            if self.inside.fetch_sub(HELPER, Ordering::Release) == HELPER | CLOSED {
                self.caller.unpark();
            }
        }

        /// Lets nobody else in, and waits until all helpers have left.
        fn close(&self) {
            self.inside.fetch_or(CLOSED, Ordering::Relaxed);
            let mut turns = 0;
            while self.inside.load(Ordering::Acquire) != CLOSED {
                if turns < TURNS {
                    turns += 1;
                    core::hint::spin_loop();
                } else {
                    thread::park();
                }
            }
        }
    }

    /// Closes the loop, also when the calling thread panics.
    struct Close<'a>(&'a Team);

    impl Drop for Close<'_> {
        fn drop(&mut self) {
            self.0.close();
        }
    }

    /// Runs `work` on this thread, and on as many as `helpers` threads of the pool that join in
    /// before it returns. `work` returns when nothing is left to do.
    pub(super) fn run<W: Fn() + Sync>(helpers: usize, work: &W) {
        unsafe fn call<W: Fn()>(work: *const ()) {
            // Safety: `run` made the pointer from a `&W`, and [`Team::help`] keeps to its
            // lifetime.
            unsafe { (*work.cast::<W>())() }
        }
        let team = Arc::new(Team {
            work: core::ptr::from_ref(work).cast(),
            call: call::<W>,
            inside: AtomicUsize::new(0),
            wanted: AtomicUsize::new(helpers),
            caller: thread::current(),
            panic: Mutex::new(None),
        });
        let close = Close(&team);
        team.ask();
        work();
        drop(close);
        let panic = team
            .panic
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(panic) = panic {
            resume_unwind(panic);
        }
    }
}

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

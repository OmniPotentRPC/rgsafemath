// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Loops that threads of the rayon pool join while they run.
//!
//! The calling thread starts at once, and each thread takes some of the remaining rows until
//! there are none. The caller waits for the threads that have joined, but not for one that has
//! yet to wake up. A thread that comes too late finds the loop closed and leaves. The threads of
//! the pool can therefore be asleep, busy, or gone, as they are in a forked child process.

#[cfg(feature = "par")]
use core::sync::atomic::Ordering;

/// Expected time in nanoseconds from which threads of the pool can share a loop. The unit tests
/// share much shorter loops.
#[cfg(feature = "par")]
const SHARED_NS: f64 = if cfg!(test) { 2e3 } else { 4e4 };

/// What the loops of this process have shown so far.
#[cfg(feature = "par")]
static WAKE_UP: WakeUp = WakeUp::new();

/// How many nanoseconds pass until the first thread of the pool joins a loop.
///
/// A sleeping thread takes a few microseconds to wake up on a desktop, and up to about a hundred
/// on a server or in a virtual machine. One that is awake needs hardly any time, and one that is
/// busy may never come.
#[cfg(feature = "par")]
struct WakeUp(core::sync::atomic::AtomicU32);

#[cfg(feature = "par")]
impl WakeUp {
    /// The part of a loop that may pass before a thread joins.
    const PART: f64 = 0.25;
    /// A loop never counts for more. It says little about sleeping threads if all of them are
    /// busy, and it can take very long then.
    const MOST: u32 = 100_000;

    /// Any loop of [`SHARED_NS`] is shared at first.
    const fn new() -> Self {
        Self(core::sync::atomic::AtomicU32::new(
            (WakeUp::PART * SHARED_NS) as u32,
        ))
    }

    /// Whether threads are likely to join early in a loop that takes `ns` nanoseconds.
    fn pays_for(&self, ns: f64) -> bool {
        let wake_up = self.0.load(Ordering::Relaxed);
        let pays = WakeUp::PART * ns >= f64::from(wake_up);
        if !pays {
            // The estimate shrinks with every loop that is not shared because of it. So one of
            // many such loops tries again.
            let less = wake_up - wake_up / 256;
            self.0.store(less, Ordering::Relaxed);
        }
        pays
    }

    /// Learns that the first thread `came` after `ns` nanoseconds, or that none came in this time.
    fn learn(&self, ns: u128, came: bool) {
        let ns = ns.min(u128::from(Self::MOST)) as u32;
        let wake_up = self.0.load(Ordering::Relaxed);
        if !came && ns <= wake_up {
            return;
        }
        // The loops of several threads can overwrite what the others have learned.
        let better = (3 * wake_up + ns) / 4;
        self.0.store(better, Ordering::Relaxed);
    }
}

/// Expected time for each thread of a shared loop. Several threads wake up together and take
/// hardly longer than one, so this is much less than [`SHARED_NS`].
#[cfg(feature = "par")]
const THREAD_NS: f64 = if cfg!(test) { 1e3 } else { 5e3 };

/// Threads for a loop that is expected to take `ns` nanoseconds.
pub(crate) fn threads(ns: f64) -> usize {
    #[cfg(feature = "par")]
    if ns >= SHARED_NS {
        let threads = rayon::current_num_threads().min((ns / THREAD_NS) as usize);
        // The unit tests share all of these loops.
        if threads > 1 && (cfg!(test) || WAKE_UP.pays_for(ns)) {
            return threads;
        }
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
            team::run(threads - 1, &WAKE_UP, &|| {
                let mut scratch = None;
                loop {
                    let part = parts.lock().unwrap_or_else(PoisonError::into_inner).next();
                    let Some((at, part)) = part else { return };
                    let scratch = scratch.get_or_insert_with(&init);
                    for (i, r) in part.chunks_mut(n).enumerate() {
                        row(scratch, at * some + i, r);
                    }
                }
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

#[cfg(feature = "par")]
mod team {
    use crate::environment::in_default;
    use alloc::{boxed::Box, sync::Arc};
    use core::any::Any;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
    use std::sync::{Mutex, OnceLock, PoisonError};
    use std::thread::{self, Thread};
    use std::time::Instant;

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
        /// When the first helper has joined.
        joined: OnceLock<Instant>,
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
                rayon::spawn(move || {
                    WAITING.fetch_sub(1, Ordering::Relaxed);
                    team.help();
                });
            }
        }

        /// Joins the calling thread unless it is done.
        fn help(self: Arc<Self>) {
            if !update(&self.inside, |inside| {
                (inside & CLOSED == 0).then_some(inside + HELPER)
            }) {
                return;
            }
            self.joined.get_or_init(Instant::now);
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
    ///
    /// Tells `wake_up` how long the first of them took.
    pub(super) fn run<W: Fn() + Sync>(helpers: usize, wake_up: &super::WakeUp, work: &W) {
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
            joined: OnceLock::new(),
            panic: Mutex::new(None),
        });
        let started = Instant::now();
        let close = Close(&team);
        team.ask();
        work();
        drop(close);
        let joined = team.joined.get().copied();
        let until = joined.unwrap_or_else(Instant::now);
        let ns = until.saturating_duration_since(started).as_nanos();
        wake_up.learn(ns, joined.is_some());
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
    use alloc::{sync::Arc, vec, vec::Vec};
    use std::panic::{AssertUnwindSafe, catch_unwind};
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

    #[test]
    fn short_loops_are_shared_only_while_threads_come_early() {
        let ns = 10.0 * SHARED_NS;
        let late = ns as u128;
        let wake_up = WakeUp::new();
        let alone = || (0..1000).take_while(|_| !wake_up.pays_for(ns)).count();
        assert!(wake_up.pays_for(SHARED_NS));

        // A single late thread keeps a few loops to themselves, and many of them do so for long.
        wake_up.learn(late, true);
        assert!((1..50).contains(&alone()));
        (0..20).for_each(|_| wake_up.learn(late, false));
        assert!((200..500).contains(&alone()));

        // That none came during a short loop says nothing.
        (0..20).for_each(|_| wake_up.learn(late, true));
        (0..20).for_each(|_| wake_up.learn(1, false));
        assert!(!wake_up.pays_for(ns));
        (0..20).for_each(|_| wake_up.learn(1, true));
        assert!(wake_up.pays_for(SHARED_NS));

        // Threads always join long loops.
        (0..100).for_each(|_| wake_up.learn(u128::MAX, false));
        let longest = f64::from(WakeUp::MOST) / WakeUp::PART;
        assert!(wake_up.pays_for(longest) && !wake_up.pays_for(0.9 * longest));
    }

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

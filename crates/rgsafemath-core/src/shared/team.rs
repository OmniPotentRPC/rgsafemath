// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! How threads of the rayon pool come to a loop.
//!
//! The loop asks the pool for helpers, and that wakes up threads that sleep. A helper that sees
//! one loop after another stays awake for a while when it is done, and helps with the next loop
//! without being asked.

use super::Line;
use super::place::{Place, Seat, Work, update};
use super::sync::{AtomicPtr, AtomicUsize, Condvar, Mutex, Ordering};
use crate::environment::in_default;
use core::cell::Cell;
use core::sync::atomic::AtomicU32;
use std::panic::resume_unwind;
use std::thread;
use std::time::{Duration, Instant};

/// A place for each bit of a mask. A loop that finds none of them free runs on its own thread.
static PLACES: [Place; usize::BITS as usize] = [const {
    Place {
        state: AtomicUsize::new(0),
        work: AtomicPtr::new(core::ptr::null_mut()),
        panic: Mutex::new(None),
        wake: Condvar::new(),
    }
}; usize::BITS as usize];

/// The places that have a leader.
static TAKEN: Line = Line(AtomicUsize::new(0));
/// The places whose leader is outside of any pool. Their helpers are threads of the global pool.
static OPEN: Line = Line(AtomicUsize::new(0));
/// One for each [`Awake`].
static AWAKE: Line = Line(AtomicUsize::new(0));
/// How long a thread stays awake after a loop. On a server it takes up to half of it to wake up.
const STAY: Duration = Duration::from_micros(50);
/// How long a thread stays with loops that follow each other, until it looks for other jobs of
/// the pool.
const TURN: Duration = Duration::from_millis(1);

thread_local! {
    /// When this thread has last been done with a loop.
    static LAST: Cell<Option<Instant>> = const { Cell::new(None) };
}

/// Jobs that wait in the pools and have not found out whether their loop is still open. A pool
/// without a free thread leaves them there, so there is a limit.
static WAITING: Line = Line(AtomicUsize::new(0));
const MOST_WAITING: usize = 4096;

/// As many threads as one thread wakes up before the first of them can take over.
const CALLS: usize = 8;

/// A loop that wants helpers.
#[derive(Clone, Copy)]
struct Call {
    place: usize,
    global: bool,
    began: Instant,
}

/// Threads that come to a loop of this thread without being asked.
pub(super) fn awake() -> usize {
    if rayon::current_thread_index().is_none() {
        AWAKE.0.load(Ordering::Relaxed)
    } else {
        0
    }
}

/// Runs `work` on this thread, and on as many as `helpers` threads of the pool that come before
/// it returns. It wakes up `woken` of them at most.
pub(super) fn run(helpers: usize, woken: usize, work: &Work<'_>) {
    let lowest_free = |taken: usize| Some(taken | taken.checked_add(1)?);
    let Some(taken) = update(&TAKEN.0, lowest_free) else {
        return work();
    };
    let place = taken.trailing_ones() as usize;
    let global = rayon::current_thread_index().is_none();
    let done = PLACES[place].lead(helpers, work, || {
        let mut helpers = helpers;
        if global {
            OPEN.0.fetch_or(1 << place, Ordering::SeqCst);
            // These come without being asked. One that goes looks at `OPEN` once more.
            helpers = helpers.saturating_sub(AWAKE.0.load(Ordering::SeqCst));
        }
        let asked = helpers.min(woken);
        if asked > 0 && (!global || global_pool_lives()) {
            let call = Call {
                place,
                global,
                began: Instant::now(),
            };
            call.ask(asked);
        }
        work();
    });
    if global {
        OPEN.0.fetch_and(!(1 << place), Ordering::Relaxed);
    }
    TAKEN.0.fetch_and(!(1 << place), Ordering::Release);
    if let Err(panic) = done {
        resume_unwind(panic);
    }
}

/// Whether this process is the one that has started the global pool. A forked child has none of
/// its threads, and a lock that one of them held stays locked there.
fn global_pool_lives() -> bool {
    static OWNER: AtomicU32 = AtomicU32::new(0);
    let this = std::process::id();
    let owner = OWNER.compare_exchange(0, this, Ordering::Relaxed, Ordering::Relaxed);
    owner.map_or_else(|owner| owner == this, |_| true)
}

impl Call {
    /// Asks the pool for `count` helpers.
    fn ask(self, count: usize) {
        let jobs = count.min(CALLS);
        for i in 0..jobs {
            if WAITING.0.fetch_add(1, Ordering::Relaxed) >= MOST_WAITING {
                WAITING.0.fetch_sub(1, Ordering::Relaxed);
                return;
            }
            // Each helper asks for its share of the others.
            let others = (count + i) / jobs - 1;
            rayon::spawn(move || self.answer(others));
        }
    }

    /// Helps if the loop is still open.
    fn answer(self, others: usize) {
        WAITING.0.fetch_sub(1, Ordering::Relaxed);
        let last = LAST.get().filter(|_| self.global);
        let soon = last.is_some_and(|last| self.began.saturating_duration_since(last) < STAY);
        let stay = || soon.then(Awake::new);
        let awake = match PLACES[self.place].sit() {
            Some(seat) => seat.help(|work| {
                self.ask(others);
                // The thread can have the environment of the one that has started the pool.
                in_default(work);
                stay()
            }),
            None => Some(stay()),
        };
        let last = awake.flatten().map_or_else(Instant::now, Awake::stay);
        LAST.set(Some(last));
    }
}

/// A thread of the global pool that comes to the next loop without being asked. It is so before
/// it leaves a loop, so that the leader knows when it begins another one.
struct Awake;

impl Awake {
    fn new() -> Self {
        AWAKE.0.fetch_add(1, Ordering::SeqCst);
        Self
    }

    /// Helps with each loop that begins within [`STAY`] after the last one, and returns when that
    /// has ended.
    fn stay(self) -> Instant {
        let mut last = Instant::now();
        let turn = last + TURN;
        let mut awake = Some(self);
        while let Some(this) = awake {
            let mut seat = sit();
            while seat.is_none() && last.elapsed() < STAY {
                // Another program can need this CPU.
                thread::yield_now();
                seat = sit();
            }
            drop(this);
            // The leader of a loop that has begun meanwhile counts on this thread.
            let Some(seat) = seat.or_else(sit) else {
                break;
            };
            let help = seat.help(|work| {
                in_default(work);
                (last < turn).then(Self::new)
            });
            awake = help.flatten();
            last = Instant::now();
        }
        last
    }
}

impl Drop for Awake {
    fn drop(&mut self) {
        AWAKE.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A seat in any loop whose leader is outside of the pools.
fn sit() -> Option<Seat<'static>> {
    let mut open = OPEN.0.load(Ordering::SeqCst);
    while open != 0 {
        let seat = PLACES[open.trailing_zeros() as usize].sit();
        if seat.is_some() {
            return seat;
        }
        open &= open - 1;
    }
    None
}

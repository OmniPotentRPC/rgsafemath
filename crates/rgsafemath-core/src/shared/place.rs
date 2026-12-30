// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! A place where threads run a loop together.
//!
//! The thread that leads the loop opens the place with some free seats, and other threads sit
//! down while there are any. When nothing is left to do, the free seats go away, and the leader
//! waits for the threads that sit. It does not wait for one that has yet to come.
//!
//! A place lasts longer than any loop. A thread that comes too late can therefore still look at
//! it, and one that has left can still wake up the leader.

#[cfg(not(target_arch = "wasm32"))]
use super::sync::{AtomicPtr, Condvar, Mutex, TURNS, spin_loop};
use super::sync::{AtomicUsize, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use alloc::boxed::Box;
#[cfg(not(target_arch = "wasm32"))]
use core::any::Any;
#[cfg(not(target_arch = "wasm32"))]
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::PoisonError;

/// What each thread runs. It returns when nothing is left to do.
#[cfg(not(target_arch = "wasm32"))]
pub(super) type Work<'a> = dyn Fn() + Sync + 'a;
#[cfg(not(target_arch = "wasm32"))]
pub(super) type Panic = Box<dyn Any + Send>;

/// One thread that sits, in [`Place::state`].
#[cfg(not(target_arch = "wasm32"))]
const SITS: usize = 1;
#[cfg(not(target_arch = "wasm32"))]
const SITTING: usize = FREE - SITS;
/// One free seat.
#[cfg(not(target_arch = "wasm32"))]
const FREE: usize = 1 << (usize::BITS / 4);
#[cfg(not(target_arch = "wasm32"))]
const ALL_FREE: usize = ASLEEP - FREE;
/// The leader sleeps until the last thread has left.
#[cfg(not(target_arch = "wasm32"))]
const ASLEEP: usize = 1 << (usize::BITS / 2);
/// A thread has left a panic.
#[cfg(not(target_arch = "wasm32"))]
const PANICKED: usize = ASLEEP << 1;

/// Replaces `value` with `next` of it, and returns what it was. `None` leaves it as it is.
pub(super) fn update(value: &AtomicUsize, next: impl Fn(usize) -> Option<usize>) -> Option<usize> {
    let mut now = value.load(Ordering::Relaxed);
    loop {
        match value.compare_exchange_weak(now, next(now)?, Ordering::Acquire, Ordering::Relaxed) {
            Ok(_) => return Some(now),
            Err(other) => now = other,
        }
    }
}

/// The alignment keeps two loops out of each other's cache lines.
#[cfg(not(target_arch = "wasm32"))]
#[repr(align(128))]
pub(super) struct Place {
    pub(super) state: AtomicUsize,
    /// The work of the leader, which is borrowed until the last thread has left.
    pub(super) work: AtomicPtr<&'static Work<'static>>,
    pub(super) panic: Mutex<Option<Panic>>,
    pub(super) wake: Condvar,
}

#[cfg(not(target_arch = "wasm32"))]
impl Place {
    /// Runs `lead` on this thread. Meanwhile as many as `seats` other threads can sit down and
    /// run `work`. Returns when all of them have left, with the panic of any thread.
    ///
    /// One thread at a time leads at a place.
    pub(super) fn lead(
        &self,
        seats: usize,
        work: &Work<'_>,
        lead: impl FnOnce(),
    ) -> Result<(), Panic> {
        // Safety: only the lifetime changes. Nobody sits when this function returns, and it does
        // not unwind.
        let mut work: &'static Work<'static> = unsafe { core::mem::transmute(work) };
        self.work.store(&raw mut work, Ordering::Relaxed);
        self.state
            .store(seats.min(SITTING) * FREE, Ordering::Release);
        let done = catch_unwind(AssertUnwindSafe(lead));

        let mut state = self.state.fetch_and(!ALL_FREE, Ordering::Acquire);
        let mut turns = 0;
        while state & SITTING != 0 && turns < TURNS {
            turns += 1;
            spin_loop();
            state = self.state.load(Ordering::Acquire);
        }
        if state & SITTING != 0 {
            let mut lock = self.panic.lock().unwrap_or_else(PoisonError::into_inner);
            state = self.state.fetch_or(ASLEEP, Ordering::Acquire);
            while state & SITTING != 0 {
                lock = self.wake.wait(lock).unwrap_or_else(PoisonError::into_inner);
                state = self.state.load(Ordering::Acquire);
            }
        }
        if state & PANICKED != 0 {
            let mut lock = self.panic.lock().unwrap_or_else(PoisonError::into_inner);
            return done.and(lock.take().map_or(Ok(()), Err));
        }
        done
    }

    /// Takes a free seat if there is one.
    pub(super) fn sit(&self) -> Option<Seat<'_>> {
        update(&self.state, |state| {
            (state & ALL_FREE != 0).then(|| state - FREE + SITS)
        })
        .map(|_| Seat(self))
    }
}

/// A thread that sits at a place. The leader waits until it has helped.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub(super) struct Seat<'a>(&'a Place);

#[cfg(not(target_arch = "wasm32"))]
impl Seat<'_> {
    /// Hands the work to `run`, and leaves. Returns nothing after a panic, which the leader gets.
    pub(super) fn help<R>(self, run: impl FnOnce(&Work<'_>) -> R) -> Option<R> {
        let Self(place) = self;
        // Safety: the leader keeps the work until this thread has left.
        let work = unsafe { *place.work.load(Ordering::Relaxed) };
        let done = catch_unwind(AssertUnwindSafe(|| run(work)));
        let done = done.map_err(|panic| {
            *place.panic.lock().unwrap_or_else(PoisonError::into_inner) = Some(panic);
            place.state.fetch_or(PANICKED, Ordering::Relaxed);
        });
        // Nothing is left to do, so nobody else has to come.
        if place.state.load(Ordering::Relaxed) & ALL_FREE != 0 {
            place.state.fetch_and(!ALL_FREE, Ordering::Relaxed);
        }
        let state = place.state.fetch_sub(SITS, Ordering::Release);
        if state & ASLEEP != 0 && state & SITTING == SITS {
            // The leader has the lock from its last look at the state until it sleeps.
            drop(place.panic.lock().unwrap_or_else(PoisonError::into_inner));
            place.wake.notify_one();
        }
        done.ok()
    }
}

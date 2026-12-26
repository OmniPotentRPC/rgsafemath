// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! A leader and its helpers at one place, in every order in which their steps can happen.
//!
//! The source is that of the library. Only its atomics and locks come from loom, which also
//! lets a relaxed load return each value that the memory model allows. It fails if two threads
//! can meet at a [`UnsafeCell`], or if one of them does not see what the other has written.

extern crate alloc;

#[path = "../../../crates/rgsafemath-core/src/shared/place.rs"]
mod place;

mod sync {
    pub(super) use loom::hint::spin_loop;
    pub(super) use loom::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
    pub(super) use loom::sync::{Condvar, Mutex};

    pub(super) const TURNS: usize = 1;
}

use loom::cell::UnsafeCell;
use loom::thread::{self, JoinHandle};
use place::{Panic, Place, update};
use std::panic::resume_unwind;
use std::sync::Arc;
use sync::{AtomicPtr, AtomicUsize, Condvar, Mutex};

const TASKS: usize = 2;

/// A loop on the stack of its leader. Nobody else may look at it when the leader is back.
struct Loop {
    alive: UnsafeCell<bool>,
    next: AtomicUsize,
    runs: [UnsafeCell<usize>; TASKS],
}

// Safety: loom checks each access to the cells.
unsafe impl Sync for Loop {}

impl Loop {
    fn new() -> Self {
        Self {
            alive: UnsafeCell::new(true),
            next: AtomicUsize::new(0),
            runs: [(); TASKS].map(|()| UnsafeCell::new(0)),
        }
    }

    fn work(&self) {
        self.alive.with(|alive| assert!(unsafe { *alive }));
        while let Some(i) = update(&self.next, |i| (i < TASKS).then_some(i + 1)) {
            self.runs[i].with_mut(|runs| unsafe { *runs += 1 });
        }
        self.alive.with(|alive| assert!(unsafe { *alive }));
    }

    /// Leads this loop at `place`.
    fn lead(self, place: &Place, seats: usize) -> Result<(), Panic> {
        let work = || self.work();
        let done = place.lead(seats, &work, work);
        self.alive.with_mut(|alive| unsafe { *alive = false });
        for runs in &self.runs {
            runs.with(|runs| assert_eq!(unsafe { *runs }, 1));
        }
        done
    }
}

fn place() -> Arc<Place> {
    Arc::new(Place {
        state: AtomicUsize::new(0),
        work: AtomicPtr::new(core::ptr::null_mut()),
        panic: Mutex::new(None),
        wake: Condvar::new(),
    })
}

/// A thread that looks for a seat once, at any time. Returns whether there was one.
fn helper(place: &Arc<Place>, panics: bool) -> JoinHandle<bool> {
    let place = Arc::clone(place);
    thread::spawn(move || {
        let Some(seat) = place.sit() else {
            return false;
        };
        let done = seat.help(|work| {
            work();
            if panics {
                resume_unwind(Box::new("a helper"));
            }
        });
        assert_eq!(done.is_none(), panics);
        true
    })
}

#[test]
fn every_task_runs_once_while_helpers_come_and_go() {
    // Three threads have too many orders. These are all in which at most three times one of
    // them stops in the middle of its work.
    let mut model = loom::model::Builder::new();
    model.preemption_bound = Some(3);
    for seats in 0..=2 {
        model.check(move || {
            let place = place();
            let helpers = [helper(&place, false), helper(&place, false)];
            assert!(Loop::new().lead(&place, seats).is_ok());
            let sat = helpers.map(|helper| usize::from(helper.join().unwrap()));
            assert!(sat.iter().sum::<usize>() <= seats);
        });
    }
}

#[test]
fn a_late_helper_finds_the_next_loop_at_the_same_place() {
    loom::model(|| {
        let place = place();
        let helper = helper(&place, false);
        assert!(Loop::new().lead(&place, 1).is_ok());
        assert!(Loop::new().lead(&place, 1).is_ok());
        helper.join().unwrap();
    });
}

#[test]
fn a_panic_reaches_the_leader_of_its_loop_and_no_other() {
    loom::model(|| {
        let place = place();
        let helper = helper(&place, true);
        let panics = [(); 2].map(|()| Loop::new().lead(&place, 1).is_err());
        let sat = helper.join().unwrap();
        assert_eq!(
            panics.iter().filter(|&&panic| panic).count(),
            usize::from(sat)
        );
    });
}

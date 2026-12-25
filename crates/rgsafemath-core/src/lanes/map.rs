// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The way of a [`Kernel`] through a slice, for every kind of vectors.
//!
//! An instruction set has a function of its own around [`map_vectors`] and one around [`finish`].
//! Everything here becomes a part of these two, because only they have its instructions.

use core::mem::MaybeUninit;

use super::{Kernel, Lanes, Pair};

/// Reads `len` numbers from the first pointer and writes to each of the others.
///
/// # Safety
/// The pointers are valid for `len` numbers. The first one may be equal to one of the others.
/// Apart from that, the memory behind them does not overlap.
pub(super) type Map<const OUT: usize> = unsafe fn(*const f64, [*mut f64; OUT], usize);

/// Lanes that lie next to each other in memory.
pub(super) trait Vector: Lanes {
    const WIDTH: usize;
    /// Reads `n` numbers, `1 <= n <= WIDTH`. The other lanes repeat the first one.
    unsafe fn load(p: *const f64, n: usize) -> Self;
    /// Writes the first `n` lanes.
    unsafe fn store(self, p: *mut f64, n: usize);
    /// Bit `i` is set for a lane `i` without a sign.
    fn positive(self) -> u32;
    /// Calls [`finish`] for pairs of these vectors.
    ///
    /// It stays a call. In the loop of [`map_vectors`], its code would slow down that of
    /// [`Kernel::quick`].
    ///
    /// # Safety
    /// As for [`map_vectors`].
    unsafe fn finish<F: Kernel<OUT>, const OUT: usize>(open: &mut Open, outs: [*mut f64; OUT]);
}

/// Reads and writes whole pairs only, `n == WIDTH`.
impl<V: Vector> Vector for Pair<V> {
    const WIDTH: usize = 2 * V::WIDTH;
    #[inline(always)]
    unsafe fn load(p: *const f64, _: usize) -> Self {
        unsafe { Self(V::load(p, V::WIDTH), V::load(p.add(V::WIDTH), V::WIDTH)) }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f64, _: usize) {
        unsafe {
            self.0.store(p, V::WIDTH);
            self.1.store(p.add(V::WIDTH), V::WIDTH);
        }
    }
    #[inline(always)]
    fn positive(self) -> u32 {
        self.0.positive() | self.1.positive() << V::WIDTH
    }
    #[inline(always)]
    unsafe fn finish<F: Kernel<OUT>, const OUT: usize>(open: &mut Open, outs: [*mut f64; OUT]) {
        unsafe { V::finish::<F, OUT>(open, outs) }
    }
}

/// Runs [`Kernel::quick`] on four vectors at a time, and [`finish`] on the arguments that it
/// leaves open.
///
/// # Safety
/// As for [`Map`]. The CPU has the instructions of `V`.
#[inline(always)]
pub(super) unsafe fn map_vectors<V: Vector, F: Kernel<OUT>, const OUT: usize>(
    xs: *const f64,
    outs: [*mut f64; OUT],
    len: usize,
) {
    let mut open = Open::new();
    let mut i = 0;
    unsafe {
        while len - i >= 4 * V::WIDTH {
            some::<Pair<Pair<V>>, F, OUT>(xs, outs, i, 4 * V::WIDTH, &mut open);
            i += 4 * V::WIDTH;
        }
        while i < len {
            let n = if len - i < V::WIDTH {
                len - i
            } else {
                V::WIDTH
            };
            some::<V, F, OUT>(xs, outs, i, n, &mut open);
            i += n;
        }
        if open.count > 0 {
            V::finish::<F, OUT>(&mut open, outs);
        }
    }
}

/// The `n <= V::WIDTH` numbers from `i` on.
///
/// # Safety
/// As for [`map_vectors`].
#[inline(always)]
unsafe fn some<V: Vector, F: Kernel<OUT>, const OUT: usize>(
    xs: *const f64,
    outs: [*mut f64; OUT],
    i: usize,
    n: usize,
    open: &mut Open,
) {
    unsafe {
        let x = V::load(xs.add(i), n);
        let (ys, done) = F::quick(x);
        store(ys, outs, i, n);
        if !done.all_negative() {
            open.add(x, done.positive() & (u32::MAX >> (32 - n)), i);
            if open.count >= Open::MANY {
                V::finish::<F, OUT>(open, outs);
            }
        }
    }
}

/// Arguments that wait for [`finish`], and their places in the slice.
pub(super) struct Open {
    count: usize,
    xs: [MaybeUninit<f64>; Self::ROOM],
    places: [MaybeUninit<usize>; Self::ROOM],
}

impl Open {
    const MANY: usize = 64;
    /// One call of [`Open::add`] brings up to 32 numbers, and [`finish`] fills up a pair of
    /// vectors.
    const ROOM: usize = Self::MANY + 48;

    #[inline(always)]
    fn new() -> Self {
        Self {
            count: 0,
            xs: [const { MaybeUninit::uninit() }; Self::ROOM],
            places: [const { MaybeUninit::uninit() }; Self::ROOM],
        }
    }

    /// Adds the lanes of `x` that `lanes` has a bit for. Lane 0 is at `i` in the slice.
    ///
    /// # Safety
    /// The CPU has the instructions of `V`.
    #[inline(always)]
    unsafe fn add<V: Vector>(&mut self, x: V, mut lanes: u32, i: usize) {
        let mut all = [0.0; 32];
        unsafe { x.store(all.as_mut_ptr(), V::WIDTH) };
        while lanes != 0 {
            let lane = lanes.trailing_zeros() as usize;
            self.xs[self.count].write(all[lane]);
            self.places[self.count].write(i + lane);
            self.count += 1;
            lanes &= lanes - 1;
        }
    }
}

/// Computes the results for the numbers in `open` with [`Kernel::full`], or else with
/// [`Kernel::scalar`], and empties it.
///
/// # Safety
/// As for [`map_vectors`].
#[inline(always)]
pub(super) unsafe fn finish<V: Vector, F: Kernel<OUT>, const OUT: usize>(
    open: &mut Open,
    outs: [*mut f64; OUT],
) {
    let count = open.count;
    open.count = 0;
    // Safety: the first `count` numbers and places are there.
    unsafe {
        let last = open.xs[count - 1];
        open.xs[count..][..V::WIDTH].fill(last);
        let xs: *const f64 = open.xs.as_ptr().cast();
        let places: *const usize = open.places.as_ptr().cast();
        let mut k = 0;
        while k < count {
            let (ys, done) = F::full(V::load(xs.add(k), V::WIDTH));
            let mut results = [[0.0; 16]; OUT];
            let mut o = 0;
            while o < OUT {
                ys[o].store(results[o].as_mut_ptr(), V::WIDTH);
                o += 1;
            }
            let still_open = done.positive();
            let n = if count - k < V::WIDTH {
                count - k
            } else {
                V::WIDTH
            };
            for lane in 0..n {
                let place = *places.add(k + lane);
                if still_open >> lane & 1 == 1 {
                    write_scalar::<F, OUT>(*xs.add(k + lane), outs, place);
                } else {
                    for (out, y) in outs.iter().zip(&results) {
                        *out.add(place) = y[lane];
                    }
                }
            }
            k += V::WIDTH;
        }
    }
}

/// # Safety
/// `place` is in the slices that `outs` point to.
#[cold]
#[inline(never)]
unsafe fn write_scalar<F: Kernel<OUT>, const OUT: usize>(
    x: f64,
    outs: [*mut f64; OUT],
    place: usize,
) {
    for (out, y) in outs.into_iter().zip(F::scalar(x)) {
        unsafe { *out.add(place) = y };
    }
}

/// Writes the first `n` lanes of each output from index `i` on.
///
/// # Safety
/// As for [`some`].
#[inline(always)]
unsafe fn store<V: Vector, const OUT: usize>(
    ys: [V; OUT],
    outs: [*mut f64; OUT],
    i: usize,
    n: usize,
) {
    let mut o = 0;
    while o < OUT {
        unsafe { ys[o].store(outs[o].add(i), n) };
        o += 1;
    }
}

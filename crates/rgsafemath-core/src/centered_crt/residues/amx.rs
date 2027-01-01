// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Products of tiles with the matrix instructions of a CPU (Intel AMX).
//!
//! The registers for them hold 8 KiB for each thread. Linux saves them only for a process that has
//! asked for that, so the first large product asks. From then on, all threads of the process can
//! use them, also those that start later, and so can the children that it forks. Linux refuses if
//! a thread has an alternate signal stack that is too small for the larger frame, and other
//! systems and some sandboxes do not know the request. The vector instructions do the work then.
//! After the permission, Linux takes no alternate signal stack any more that is too small.
//!
//! One register holds a marker that no other product has, in any thread or signal handler. It is
//! loaded before the sums and stored after them. If it has changed, the system has not kept the
//! tiles. The caller gets no sums then and computes them with vector instructions, and the process
//! uses no tiles any more.

use super::{Blank, LANES, Line, Tile};
use core::arch::asm;
use core::arch::x86_64::{__cpuid_count, _rdtsc, _xgetbv};
use core::cell::Cell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// Nobody has looked yet.
const UNKNOWN: u8 = 0;
/// There are no tiles, or this process may not use them.
const NONE: u8 = 1;
/// The CPU has tiles, and nobody has asked for them.
const POSSIBLE: u8 = 2;
const ALLOWED: u8 = 3;
/// The system has not kept the tiles of a thread, so nobody uses them any more.
const LOST: u8 = 4;

/// What this process knows about its tiles. Every thread that looks for itself comes to the same
/// answer, so the order of the accesses does not matter. Nothing replaces [`LOST`].
static STATE: AtomicU8 = AtomicU8::new(UNKNOWN);

/// Whether the CPU has tiles of 16 lines and the system can save them. This asks for nothing.
pub(super) fn is_possible() -> bool {
    let mut state = STATE.load(Ordering::Relaxed);
    if state == UNKNOWN {
        state = if detect() { POSSIBLE } else { NONE };
        // Another thread can have asked in the meantime.
        let known = STATE.compare_exchange(UNKNOWN, state, Ordering::Relaxed, Ordering::Relaxed);
        state = known.err().unwrap_or(state);
    }
    state != NONE && state != LOST
}

/// Whether this thread can use tiles. The first call asks the system for them.
pub(super) fn is_allowed() -> bool {
    if is_possible() && STATE.load(Ordering::Relaxed) == POSSIBLE {
        let state = if request() { ALLOWED } else { NONE };
        // Another thread can have asked and lost its tiles in the meantime.
        let _ = STATE.compare_exchange(POSSIBLE, state, Ordering::Relaxed, Ordering::Relaxed);
    }
    STATE.load(Ordering::Relaxed) == ALLOWED
}

fn detect() -> bool {
    if !std::is_x86_feature_detected!("xsave") {
        return false;
    }
    // Rust made the function for `cpuid` safe in a later version.
    #[allow(unused_unsafe)]
    // Safety: every x86-64 CPU has the instruction.
    let cpuid = |leaf, part| unsafe { __cpuid_count(leaf, part) };
    if cpuid(0, 0).eax < 0x1d {
        return false;
    }
    // The CPU has tiles (bit 24) and products of bytes in them (bit 25).
    let has_products = cpuid(7, 0).edx >> 24 & 3 == 3;
    // The first palette: 1024 bytes for each of 8 registers, and 64 bytes in each of 16 rows.
    let palette = cpuid(0x1d, 1);
    let sizes = [palette.eax >> 16, palette.ebx, palette.ecx & 0xffff];
    // The system has turned on both parts of the registers.
    // Safety: the CPU has `xsave`, and the macro has checked that the system uses it.
    has_products && sizes == [1024, 8 << 16 | 64, 16] && unsafe { enabled() } >> 17 & 3 == 3
}

/// The parts of the registers that the system saves.
///
/// # Safety
/// The CPU and the system must have `xsave`.
#[target_feature(enable = "xsave")]
unsafe fn enabled() -> u64 {
    // Safety: see above.
    unsafe { _xgetbv(0) }
}

/// Asks Linux to save the contents of the tiles.
fn request() -> bool {
    const ARCH_PRCTL: u64 = 158;
    const REQUEST_PERMISSION: u64 = 0x1023;
    const TILE_DATA: u64 = 18;
    let answer: u64;
    // Safety: this system call reads no memory, and it returns with an error number where Linux
    // does not know the request.
    unsafe {
        asm!(
            "syscall",
            inlateout("rax") ARCH_PRCTL => answer,
            in("rdi") REQUEST_PERMISSION,
            in("rsi") TILE_DATA,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack),
        );
    }
    answer == 0
}

/// Bytes from one line of a tile to the next one.
const STRIDE: usize = size_of::<Line>();

/// The registers of this thread, set up for whole tiles and the marker.
pub(super) struct Registers {
    /// What no other value of this type has. The number differs in the threads of a process and in
    /// the signal handlers that interrupt them, and the time in the processes on a CPU.
    owner: [u64; 2],
    /// Products so far.
    products: Cell<u64>,
}

/// What the last register holds during a product.
type Marker = [u64; STRIDE / 8];

/// Space for up to four tiles of sums.
#[repr(C, align(64))]
struct Sums<const N: usize>([Blank; N]);

#[repr(C, align(64))]
struct Config([u8; 64]);

/// Seven registers with 16 rows of 64 bytes, and one with a single row for the marker.
static WHOLE_TILES: Config = {
    let mut config = [0; 64];
    // The palette.
    config[0] = 1;
    let mut register = 0;
    while register < 8 {
        config[16 + 2 * register] = STRIDE as u8;
        config[48 + register] = if register == 7 { 1 } else { LANES as u8 };
        register += 1;
    }
    Config(config)
};

impl Registers {
    /// Nothing if this thread cannot use tiles.
    pub(super) fn new() -> Option<Self> {
        if !is_allowed() {
            return None;
        }
        // Safety: the CPU has tiles, and this process may use them.
        unsafe {
            asm!(
                "ldtilecfg [{config}]",
                config = in(reg) &raw const WHOLE_TILES,
                out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _,
                out("tmm4") _, out("tmm5") _, out("tmm6") _, out("tmm7") _,
                options(nostack, readonly, preserves_flags),
            );
        }
        static OWNERS: AtomicU64 = AtomicU64::new(0);
        Some(Self {
            // Safety: every x86-64 CPU has the instruction.
            owner: [OWNERS.fetch_add(1, Ordering::Relaxed), unsafe { _rdtsc() }],
            products: Cell::new(0),
        })
    }

    /// A marker for the next product. It is never zero, as the count starts at one.
    fn marker(&self) -> Marker {
        let count = self.products.get() + 1;
        self.products.set(count);
        let [number, time] = self.owner;
        [number, time, count, !count, number, time, count, !count]
    }

    fn is_kept(before: &Marker, after: &Marker) -> bool {
        #[cfg(test)]
        let after = &tests::changed(*after);
        let kept = before == after;
        if !kept {
            STATE.store(LOST, Ordering::Relaxed);
        }
        kept
    }

    /// Adds the products of a panel of `A` and a group of `B` to their sums, for as many tiles as
    /// both have. The numbers of `a` have no sign, and those of `b` have one. The sums start from
    /// zero if this is the `first` call for them, which fills their tile.
    ///
    /// The result is false if the system has lost tiles. The sums stay as they are then, or have no
    /// meaning after the first call.
    #[must_use]
    pub(super) fn add_one(&self, a: &[Tile], b: &[Tile], sums: &mut Blank, first: bool) -> bool {
        let depth = a.len();
        assert!(depth != 0 && b.len() == depth);
        let mut new = Sums([[MaybeUninit::uninit(); LANES]]);
        let marker = self.marker();
        let mut after: Marker = [0; STRIDE / 8];
        let to = if first {
            sums.as_mut_ptr()
        } else {
            new.0[0].as_mut_ptr()
        };
        // Safety: `self` has set up the registers. Each load and each store touches the 16 lines of
        // one tile or the one line of a marker, and the pointers move over `depth` tiles.
        unsafe {
            asm!(
                "tileloadd tmm7, [{marker} + {stride}]",
                "tilezero tmm0",
                "test {first:e}, {first:e}",
                "jnz 2f",
                "tileloadd tmm0, [{sums} + {stride}]",
                "2:",
                "tileloadd tmm4, [{a} + {stride}]",
                "tileloadd tmm6, [{b} + {stride}]",
                "tdpbusd tmm0, tmm4, tmm6",
                "add {a}, {tile}",
                "add {b}, {tile}",
                "dec {depth}",
                "jnz 2b",
                "tilestored [{to} + {stride}], tmm0",
                "tilestored [{after} + {stride}], tmm7",
                first = in(reg) u32::from(first),
                a = inout(reg) a.as_ptr() => _,
                b = inout(reg) b.as_ptr() => _,
                sums = in(reg) sums.as_ptr(),
                to = in(reg) to,
                marker = in(reg) &raw const marker,
                after = in(reg) &raw mut after,
                depth = inout(reg) depth => _,
                stride = in(reg) STRIDE,
                tile = const size_of::<Tile>(),
                out("tmm0") _, out("tmm4") _, out("tmm6") _, out("tmm7") _,
                options(nostack),
            );
        }
        let kept = Self::is_kept(&marker, &after);
        if kept && !first {
            [*sums] = new.0;
        }
        kept
    }

    /// The same for two panels and two groups. `sums` has those of the first panel first.
    #[must_use]
    pub(super) fn add_four(
        &self,
        a: [&[Tile]; 2],
        b: [&[Tile]; 2],
        mut sums: [&mut Blank; 4],
        first: bool,
    ) -> bool {
        let depth = a[0].len();
        assert!(depth != 0 && [a[1], b[0], b[1]].iter().all(|tiles| tiles.len() == depth));
        let mut new = Sums([[MaybeUninit::uninit(); LANES]; 4]);
        let marker = self.marker();
        let mut after: Marker = [0; STRIDE / 8];
        // In memory, because there are not enough registers for all addresses.
        let mut places = [[core::ptr::null_mut(); 2]; 4];
        for ((place, sums), new) in places.iter_mut().zip(&mut sums).zip(&mut new.0) {
            let from = sums.as_mut_ptr();
            *place = [from, if first { from } else { new.as_mut_ptr() }];
        }
        // Safety: as in `add_one`.
        unsafe {
            asm!(
                "tileloadd tmm7, [{marker} + {stride}]",
                "tilezero tmm0",
                "tilezero tmm1",
                "tilezero tmm2",
                "tilezero tmm3",
                "test {at:e}, {at:e}",
                "jnz 2f",
                "mov {at}, [{places}]",
                "tileloadd tmm0, [{at} + {stride}]",
                "mov {at}, [{places} + 16]",
                "tileloadd tmm1, [{at} + {stride}]",
                "mov {at}, [{places} + 32]",
                "tileloadd tmm2, [{at} + {stride}]",
                "mov {at}, [{places} + 48]",
                "tileloadd tmm3, [{at} + {stride}]",
                "2:",
                "tileloadd tmm4, [{a0} + {stride}]",
                "tileloadd tmm6, [{b0} + {stride}]",
                "tdpbusd tmm0, tmm4, tmm6",
                "tileloadd tmm5, [{a1} + {stride}]",
                "tdpbusd tmm2, tmm5, tmm6",
                "tileloadd tmm6, [{b1} + {stride}]",
                "tdpbusd tmm1, tmm4, tmm6",
                "tdpbusd tmm3, tmm5, tmm6",
                "add {a0}, {tile}",
                "add {a1}, {tile}",
                "add {b0}, {tile}",
                "add {b1}, {tile}",
                "dec {depth}",
                "jnz 2b",
                "mov {at}, [{places} + 8]",
                "tilestored [{at} + {stride}], tmm0",
                "mov {at}, [{places} + 24]",
                "tilestored [{at} + {stride}], tmm1",
                "mov {at}, [{places} + 40]",
                "tilestored [{at} + {stride}], tmm2",
                "mov {at}, [{places} + 56]",
                "tilestored [{at} + {stride}], tmm3",
                "tilestored [{after} + {stride}], tmm7",
                at = inout(reg) u64::from(first) => _,
                places = in(reg) &raw const places,
                a0 = inout(reg) a[0].as_ptr() => _,
                a1 = inout(reg) a[1].as_ptr() => _,
                b0 = inout(reg) b[0].as_ptr() => _,
                b1 = inout(reg) b[1].as_ptr() => _,
                marker = in(reg) &raw const marker,
                after = in(reg) &raw mut after,
                depth = inout(reg) depth => _,
                stride = in(reg) STRIDE,
                tile = const size_of::<Tile>(),
                out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _,
                out("tmm4") _, out("tmm5") _, out("tmm6") _, out("tmm7") _,
                options(nostack),
            );
        }
        let kept = Self::is_kept(&marker, &after);
        if kept && !first {
            for (sums, new) in sums.into_iter().zip(new.0) {
                *sums = new;
            }
        }
        kept
    }
}

impl Drop for Registers {
    /// Empties the registers, so that the system has less to save for this thread.
    fn drop(&mut self) {
        // Safety: the CPU has tiles.
        unsafe {
            asm!(
                "tilerelease",
                out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _,
                out("tmm4") _, out("tmm5") _, out("tmm6") _, out("tmm7") _,
                options(nostack, nomem, preserves_flags),
            );
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::filled;
    use super::*;
    use alloc::vec::Vec;
    use core::ffi::{c_int, c_ulong};
    use core::sync::atomic::{AtomicBool, AtomicUsize};
    use std::collections::BTreeSet;
    use std::os::unix::thread::JoinHandleExt;
    use std::sync::{Arc, Barrier, OnceLock};
    use std::thread;
    use std::time::Duration;

    unsafe extern "C" {
        fn fork() -> c_int;
        fn waitpid(child: c_int, status: *mut c_int, options: c_int) -> c_int;
        fn _exit(status: c_int) -> !;
        fn signal(number: c_int, handler: usize) -> usize;
        fn pthread_kill(thread: c_ulong, number: c_int) -> c_int;
        fn sched_getaffinity(process: c_int, size: usize, set: *mut [u64; 16]) -> c_int;
        fn sched_setaffinity(process: c_int, size: usize, set: *const [u64; 16]) -> c_int;
    }

    std::thread_local! {
        /// The product of this thread, counted down, that seems to lose its tiles.
        static LOSE: Cell<Option<usize>> = const { Cell::new(None) };
    }

    /// A marker after a product, which is wrong if [`LOSE`] asks for that.
    pub(super) fn changed(mut marker: Marker) -> Marker {
        LOSE.with(|lose| {
            if lose.get() == Some(0) {
                marker[0] ^= 1;
            }
            lose.set(lose.get().and_then(|left| left.checked_sub(1)));
        });
        marker
    }

    /// Runs `work`, in which the product after `skip` others seems to lose its tiles.
    pub(in super::super) fn losing<T>(skip: usize, work: impl FnOnce() -> T) -> T {
        is_allowed_again();
        LOSE.set(Some(skip));
        let out = work();
        if LOSE.replace(None).is_none() && skip == 0 {
            std::eprintln!("AMX marker changed on the first tile product");
        }
        out
    }

    /// Whether this thread can use tiles, also after the system has lost some. The tests go on, so
    /// that they come across many losses.
    fn is_allowed_again() -> bool {
        let _ = STATE.compare_exchange(LOST, ALLOWED, Ordering::Relaxed, Ordering::Relaxed);
        is_allowed()
    }

    /// Two panels, two groups, and the sums of their products.
    struct Case {
        a: [Vec<Tile>; 2],
        b: [Vec<Tile>; 2],
        sums: [[[i32; LANES]; LANES]; 4],
    }

    impl Case {
        /// Random tiles, `depth` of them for each panel and each group.
        fn new(depth: usize) -> Self {
            let mut state = 1_u32;
            let mut line = || {
                Line([0; LANES].map(|_| {
                    state = state.wrapping_mul(0x915f_77f5).wrapping_add(1);
                    state ^ state >> 16
                }))
            };
            let mut tiles = || (0..depth).map(|_| [0; LANES].map(|_| line())).collect();
            let (a, b): ([Vec<Tile>; 2], [Vec<Tile>; 2]) = ([tiles(), tiles()], [tiles(), tiles()]);
            let mut sums = [[[0; LANES]; LANES]; 4];
            for (at, sums) in sums.iter_mut().enumerate() {
                for (a, b) in a[at / 2].iter().zip(&b[at % 2]) {
                    for (a, sums) in a.iter().zip(sums.iter_mut()) {
                        for (x, b) in a.0.iter().zip(b) {
                            for (y, sum) in b.0.iter().zip(sums.iter_mut()) {
                                for (&x, &y) in x.to_le_bytes().iter().zip(&y.to_le_bytes()) {
                                    *sum += i32::from(x) * i32::from(y as i8);
                                }
                            }
                        }
                    }
                }
            }
            Self { a, b, sums }
        }

        /// Whether tiles have `times` the right sums.
        fn is_right(&self, tiles: &[Blank; 4], times: i32) -> bool {
            // Safety: the first products have filled them.
            let tiles = unsafe { filled(tiles) };
            tiles.iter().zip(&self.sums).all(|(tile, sums)| {
                let mut lines = tile.iter().zip(sums);
                lines.all(|(line, sums)| {
                    line.0.iter().zip(sums).all(|(&x, y)| x as i32 == y * times)
                })
            })
        }

        /// Whether the registers of this thread give the right sums, or none if they lose their
        /// tiles. This may run at any time.
        fn holds(&self) -> bool {
            let Some(registers) = Registers::new() else {
                return true;
            };
            let ([a0, a1], [b0, b1]) = (&self.a, &self.b);
            let mut right = true;
            let mut tiles = [[MaybeUninit::uninit(); LANES]; 4];
            let mut times = 0;
            while times < 2 && registers.add_four([a0, a1], [b0, b1], tiles.each_mut(), times == 0)
            {
                times += 1;
            }
            right &= times == 0 || self.is_right(&tiles, times);
            let mut tiles = [[MaybeUninit::uninit(); LANES]; 4];
            let pairs = [(a0, b0), (a0, b1), (a1, b0), (a1, b1)];
            let mut times = 0;
            while times < 2
                && pairs
                    .iter()
                    .zip(&mut tiles)
                    .all(|((a, b), sums)| registers.add_one(a, b, sums, times == 0))
            {
                times += 1;
                right &= self.is_right(&tiles, times);
            }
            right
        }
    }

    #[test]
    fn tiles_have_the_right_sums() {
        for depth in [1, 2, 9] {
            is_allowed_again();
            assert!(Case::new(depth).holds(), "{depth}");
        }
    }

    #[test]
    fn lost_tiles_leave_the_sums() {
        let case = Case::new(3);
        for skip in 0..=6 {
            assert!(losing(skip, || case.holds()), "{skip}");
        }
    }

    #[test]
    fn every_product_has_its_own_marker() {
        if !is_allowed_again() {
            return;
        }
        let markers = || {
            let some = (0..100).filter_map(|_| {
                is_allowed_again();
                let registers = Registers::new()?;
                Some([registers.marker(), registers.marker()])
            });
            some.flatten().collect::<Vec<_>>()
        };
        let all: Vec<_> = thread::scope(|scope| {
            let threads = [(); 4].map(|()| scope.spawn(markers));
            threads
                .into_iter()
                .flat_map(|thread| thread.join().unwrap())
                .collect()
        });
        assert!(all.iter().all(|marker| *marker != [0; STRIDE / 8]));
        assert_eq!(all.iter().collect::<BTreeSet<_>>().len(), all.len());
    }

    #[test]
    fn threads_can_share_a_cpu() {
        if !is_allowed_again() {
            return;
        }
        let mut cpus = [0; 16];
        // Safety: both calls touch only the set, and the threads end with this test.
        let size = unsafe { sched_getaffinity(0, size_of_val(&cpus), &raw mut cpus) };
        assert!(size > 0 || cpus != [0; 16]);
        let word = cpus.iter().position(|&word| word != 0).unwrap();
        let mut one = [0; 16];
        one[word] = 1 << cpus[word].trailing_zeros();
        let both = &Barrier::new(2);
        let work = move |depth| {
            // Safety: as above.
            assert_eq!(
                unsafe { sched_setaffinity(0, size_of_val(&one), &raw const one) },
                0
            );
            let case = Case::new(depth);
            both.wait();
            // Long enough for the system to switch between the threads many times.
            for _ in 0..1000 {
                is_allowed_again();
                assert!(case.holds());
            }
        };
        thread::scope(|scope| {
            for depth in [400, 700] {
                scope.spawn(move || work(depth));
            }
        });
    }

    /// What the handler of a signal multiplies.
    static OTHER: OnceLock<Case> = OnceLock::new();
    static HANDLED: AtomicUsize = AtomicUsize::new(0);
    static WRONG: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn handler(_: c_int) {
        is_allowed_again();
        if !OTHER.get().is_some_and(Case::holds) {
            WRONG.fetch_add(1, Ordering::Relaxed);
        }
        // The interrupted thread must not take these tiles for its own.
        is_allowed_again();
        if let (Some(case), Some(registers)) = (OTHER.get(), Registers::new()) {
            let mut tile = [MaybeUninit::uninit(); LANES];
            let _ = registers.add_one(&case.a[0], &case.b[0], &mut tile, true);
            core::mem::forget(registers);
        }
        HANDLED.fetch_add(1, Ordering::Relaxed);
    }

    #[test]
    fn signals_can_interrupt_products() {
        const NUMBER: c_int = 10;
        static DONE: AtomicBool = AtomicBool::new(false);
        if !is_allowed_again() {
            return;
        }
        OTHER.get_or_init(|| Case::new(3));
        // Safety: the handler does nothing that must not happen at some time.
        unsafe { signal(NUMBER, handler as extern "C" fn(c_int) as usize) };
        let started = Arc::new(Barrier::new(2));
        let ready = started.clone();
        let worker = thread::spawn(move || {
            let case = Case::new(100);
            let mut right = true;
            started.wait();
            while !DONE.load(Ordering::Relaxed) {
                is_allowed_again();
                right &= case.holds();
            }
            right
        });
        ready.wait();
        for sent in 1..=1000 {
            // Safety: the thread runs until `DONE` is set.
            assert_eq!(unsafe { pthread_kill(worker.as_pthread_t(), NUMBER) }, 0);
            while HANDLED.load(Ordering::Relaxed) < sent {
                thread::yield_now();
            }
            // The next one comes at another place of a product.
            thread::sleep(Duration::from_micros(sent as u64 % 50));
        }
        DONE.store(true, Ordering::Relaxed);
        assert!(worker.join().unwrap());
        assert_eq!(WRONG.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn forked_children_and_older_threads_have_tiles() {
        let started = Barrier::new(2);
        let case = Case::new(5);
        thread::scope(|scope| {
            let older = scope.spawn(|| {
                started.wait();
                case.holds()
            });
            is_allowed_again();
            // Safety: the child only multiplies, for which it needs no lock and no more memory.
            let child = unsafe { fork() };
            if child == 0 {
                let right = case.holds();
                // Safety: nothing else runs in the child.
                unsafe { _exit(c_int::from(!right)) };
            }
            started.wait();
            assert!(older.join().unwrap());
            let mut status = -1;
            // Safety: `status` lives longer than the call.
            assert!(child > 0 && unsafe { waitpid(child, &raw mut status, 0) } == child);
            assert_eq!(status, 0);
        });
    }
}

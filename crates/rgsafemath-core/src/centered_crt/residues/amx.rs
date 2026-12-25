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
//! No function that this library does not control runs while the registers hold tiles. A signal
//! handler finds them empty, and the interrupted thread gets its tiles back.

use super::{Blank, LANES, Line, Tile};
use core::arch::asm;
use core::arch::x86_64::{__cpuid_count, _xgetbv};
use core::sync::atomic::{AtomicU8, Ordering};

/// Nobody has looked yet.
const UNKNOWN: u8 = 0;
/// There are no tiles, or this process may not use them.
const NONE: u8 = 1;
/// The CPU has tiles, and nobody has asked for them.
const POSSIBLE: u8 = 2;
const ALLOWED: u8 = 3;

/// What this process knows about its tiles. Every thread that looks for itself comes to the same
/// answer, so the order of the accesses does not matter.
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
    state != NONE
}

/// Whether this thread can use tiles. The first call asks the system for them.
pub(super) fn is_allowed() -> bool {
    if is_possible() && STATE.load(Ordering::Relaxed) == POSSIBLE {
        let state = if request() { ALLOWED } else { NONE };
        STATE.store(state, Ordering::Relaxed);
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

/// The registers of this thread, set up for whole tiles.
pub(super) struct Registers(());

#[repr(C, align(64))]
struct Config([u8; 64]);

/// Eight registers with 16 rows of 64 bytes.
static WHOLE_TILES: Config = {
    let mut config = [0; 64];
    // The palette.
    config[0] = 1;
    let mut register = 0;
    while register < 8 {
        config[16 + 2 * register] = STRIDE as u8;
        config[48 + register] = LANES as u8;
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
        Some(Self(()))
    }

    /// Adds the products of a panel of `A` and a group of `B` to their sums, for as many tiles as
    /// both have. The numbers of `a` have no sign, and those of `b` have one. The sums start from
    /// zero if this is the `first` call for them, which fills their tile.
    pub(super) fn add_one(&self, a: &[Tile], b: &[Tile], sums: &mut Blank, first: bool) {
        let depth = a.len();
        assert!(depth != 0 && b.len() == depth);
        // Safety: `self` has set up the registers. Each load and each store touches the 16 lines of
        // one tile, and the pointers move over `depth` of them.
        unsafe {
            asm!(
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
                "tilestored [{sums} + {stride}], tmm0",
                first = in(reg) u32::from(first),
                a = inout(reg) a.as_ptr() => _,
                b = inout(reg) b.as_ptr() => _,
                sums = in(reg) sums,
                depth = inout(reg) depth => _,
                stride = in(reg) STRIDE,
                tile = const size_of::<Tile>(),
                out("tmm0") _, out("tmm4") _, out("tmm6") _,
                options(nostack),
            );
        }
    }

    /// The same for two panels and two groups. `sums` has those of the first panel first.
    pub(super) fn add_four(
        &self,
        a: [&[Tile]; 2],
        b: [&[Tile]; 2],
        sums: [&mut Blank; 4],
        first: bool,
    ) {
        let depth = a[0].len();
        assert!(depth != 0 && [a[1], b[0], b[1]].iter().all(|tiles| tiles.len() == depth));
        let [s0, s1, s2, s3] = sums.map(core::ptr::from_mut);
        // Safety: as in `add_one`.
        unsafe {
            asm!(
                "tilezero tmm0",
                "tilezero tmm1",
                "tilezero tmm2",
                "tilezero tmm3",
                "test {first:e}, {first:e}",
                "jnz 2f",
                "tileloadd tmm0, [{s0} + {stride}]",
                "tileloadd tmm1, [{s1} + {stride}]",
                "tileloadd tmm2, [{s2} + {stride}]",
                "tileloadd tmm3, [{s3} + {stride}]",
                "2:",
                "tileloadd tmm4, [{a0} + {stride}]",
                "tileloadd tmm6, [{b0} + {stride}]",
                "tdpbusd tmm0, tmm4, tmm6",
                "tileloadd tmm7, [{b1} + {stride}]",
                "tdpbusd tmm1, tmm4, tmm7",
                "tileloadd tmm5, [{a1} + {stride}]",
                "tdpbusd tmm2, tmm5, tmm6",
                "tdpbusd tmm3, tmm5, tmm7",
                "add {a0}, {tile}",
                "add {a1}, {tile}",
                "add {b0}, {tile}",
                "add {b1}, {tile}",
                "dec {depth}",
                "jnz 2b",
                "tilestored [{s0} + {stride}], tmm0",
                "tilestored [{s1} + {stride}], tmm1",
                "tilestored [{s2} + {stride}], tmm2",
                "tilestored [{s3} + {stride}], tmm3",
                first = in(reg) u32::from(first),
                a0 = inout(reg) a[0].as_ptr() => _,
                a1 = inout(reg) a[1].as_ptr() => _,
                b0 = inout(reg) b[0].as_ptr() => _,
                b1 = inout(reg) b[1].as_ptr() => _,
                s0 = in(reg) s0,
                s1 = in(reg) s1,
                s2 = in(reg) s2,
                s3 = in(reg) s3,
                depth = inout(reg) depth => _,
                stride = in(reg) STRIDE,
                tile = const size_of::<Tile>(),
                out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _,
                out("tmm4") _, out("tmm5") _, out("tmm6") _, out("tmm7") _,
                options(nostack),
            );
        }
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
mod tests {
    use super::super::filled;
    use super::*;
    use alloc::vec::Vec;
    use core::ffi::{c_int, c_ulong};
    use core::mem::MaybeUninit;
    use core::sync::atomic::{AtomicBool, AtomicUsize};
    use std::os::unix::thread::JoinHandleExt;
    use std::sync::{Barrier, OnceLock};
    use std::thread;

    unsafe extern "C" {
        fn fork() -> c_int;
        fn waitpid(child: c_int, status: *mut c_int, options: c_int) -> c_int;
        fn _exit(status: c_int) -> !;
        fn signal(number: c_int, handler: usize) -> usize;
        fn pthread_kill(thread: c_ulong, number: c_int) -> c_int;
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

        /// Whether the registers of this thread give the right sums. This may run at any time.
        fn holds(&self) -> bool {
            let Some(registers) = Registers::new() else {
                return false;
            };
            let ([a0, a1], [b0, b1]) = (&self.a, &self.b);
            let mut right = true;
            let mut tiles = [[MaybeUninit::uninit(); LANES]; 4];
            for times in 1..=2 {
                registers.add_four([a0, a1], [b0, b1], tiles.each_mut(), times == 1);
                right &= self.is_right(&tiles, times);
            }
            let mut tiles = [[MaybeUninit::uninit(); LANES]; 4];
            for times in 1..=2 {
                for ((a, b), sums) in [(a0, b0), (a0, b1), (a1, b0), (a1, b1)]
                    .into_iter()
                    .zip(&mut tiles)
                {
                    registers.add_one(a, b, sums, times == 1);
                }
                right &= self.is_right(&tiles, times);
            }
            right
        }
    }

    #[test]
    fn tiles_have_the_right_sums() {
        for depth in [1, 2, 9] {
            assert!(!is_allowed() || Case::new(depth).holds(), "{depth}");
        }
    }

    /// What the handler of a signal multiplies.
    static OTHER: OnceLock<Case> = OnceLock::new();
    static HANDLED: AtomicUsize = AtomicUsize::new(0);
    static WRONG: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn handler(_: c_int) {
        if !OTHER.get().is_some_and(Case::holds) {
            WRONG.fetch_add(1, Ordering::Relaxed);
        }
        HANDLED.fetch_add(1, Ordering::Relaxed);
    }

    #[test]
    fn signals_can_interrupt_products() {
        const NUMBER: c_int = 10;
        static DONE: AtomicBool = AtomicBool::new(false);
        if !is_allowed() {
            return;
        }
        OTHER.get_or_init(|| Case::new(3));
        // Safety: the handler does nothing that must not happen at some time.
        unsafe { signal(NUMBER, handler as extern "C" fn(c_int) as usize) };
        let worker = thread::spawn(|| {
            let case = Case::new(100);
            let mut right = true;
            while !DONE.load(Ordering::Relaxed) {
                right &= case.holds();
            }
            right
        });
        for sent in 1..=1000 {
            // Safety: the thread runs until `DONE` is set.
            assert_eq!(unsafe { pthread_kill(worker.as_pthread_t(), NUMBER) }, 0);
            while HANDLED.load(Ordering::Relaxed) < sent {
                thread::yield_now();
            }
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
                !is_allowed() || case.holds()
            });
            let allowed = is_allowed();
            // Safety: the child only multiplies, for which it needs no lock and no more memory.
            let child = unsafe { fork() };
            if child == 0 {
                let right = !allowed || case.holds();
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

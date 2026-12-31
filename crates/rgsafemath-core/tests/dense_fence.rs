// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The plain dense routines on operands that lie against pages without access.
//!
//! Every operand has a mapping of its own. A page without access lies after its last
//! number in one pass and before its first number in the other, so a read or a write of
//! one number outside an operand ends the process, and a handler names the call that did
//! it. Operands of small integers make every result exact, so each result is compared
//! with that of the same call on operands in ordinary vectors.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

use core::ffi::{c_int, c_long, c_void};
use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use rgsafemath_core::dense::{
    GemmTuning, GemvTuning, Op, Uplo, asum, asum_raw, axpy, axpy_raw, dot, dot_raw, gemm_raw_with,
    gemv_raw_with, nrm2, nrm2_raw, scal, scal_raw, sum, sum_raw, syrk_raw,
};

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn sysconf(name: c_int) -> c_long;
    fn signal(signum: c_int, handler: extern "C" fn(c_int)) -> usize;
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    fn _exit(status: c_int) -> !;
}

// The values of Linux on x86-64 and on AArch64.
const PROT_NONE: c_int = 0;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_PRIVATE: c_int = 0x02;
const MAP_ANONYMOUS: c_int = 0x20;
const SC_PAGESIZE: c_int = 30;
const SIGBUS: c_int = 7;
const SIGSEGV: c_int = 11;

const OPS: [Op; 2] = [Op::NoTrans, Op::Trans];
const TRIANGLES: [Uplo; 2] = [Uplo::Upper, Uplo::Lower];

/// Pairs of `alpha` and `beta`: a result that is stored, one that is added to, and one
/// that is scaled first.
const SCALES: [(f64, f64); 3] = [(1.0, 0.0), (-2.0, 1.0), (3.0, -1.0)];

/// Pairs of the steps of two vectors.
const STEPS: [(isize, isize); 6] = [(1, 1), (2, 1), (1, 3), (-1, 1), (1, -2), (-3, -2)];

/// The kernels of the matrix product: the default choice, small packed blocks through the
/// assembly tile and through the tiles in Rust, and operands where they lie.
const GEMM_TUNINGS: [GemmTuning; 6] = [
    GemmTuning::DEFAULT,
    GemmTuning {
        kc: 5,
        mc: 24,
        nc: 8,
        unpacked: 0,
        asm: true,
        avx512: true,
    },
    GemmTuning {
        kc: 7,
        mc: 48,
        nc: 16,
        unpacked: 0,
        asm: false,
        avx512: true,
    },
    GemmTuning {
        kc: 256,
        mc: 288,
        nc: 4096,
        unpacked: usize::MAX,
        asm: false,
        avx512: true,
    },
    GemmTuning {
        kc: 5,
        mc: 24,
        nc: 8,
        unpacked: 0,
        asm: true,
        avx512: false,
    },
    GemmTuning {
        kc: 256,
        mc: 288,
        nc: 4096,
        unpacked: usize::MAX,
        asm: true,
        avx512: false,
    },
];

/// The kernels of `A * x`: the default choice, strips for every shape with 1, 5 and the
/// most columns in a pass, and the column kernels for every shape.
const GEMV_TUNINGS: [GemvTuning; 5] = [
    GemvTuning::DEFAULT,
    GemvTuning {
        strip_rows: usize::MAX,
        block_cols: 1,
    },
    GemvTuning {
        strip_rows: usize::MAX,
        block_cols: 5,
    },
    GemvTuning {
        strip_rows: usize::MAX,
        block_cols: usize::MAX,
    },
    GemvTuning {
        strip_rows: 0,
        block_cols: 0,
    },
];

/// The call in progress, for the handler.
static LABEL: [AtomicU8; 192] = [const { AtomicU8::new(0) }; 192];
static LABEL_LEN: AtomicUsize = AtomicUsize::new(0);

/// The tests of this file share the label, so they run one after the other.
static SERIAL: Mutex<()> = Mutex::new(());

/// Keeps `label` as the call in progress.
fn note(label: &str) {
    let bytes = label.as_bytes();
    let len = bytes.len().min(LABEL.len());
    for (slot, &byte) in LABEL.iter().zip(&bytes[..len]) {
        slot.store(byte, Ordering::Relaxed);
    }
    LABEL_LEN.store(len, Ordering::Relaxed);
}

/// Names the call in progress on the standard error stream and ends the process.
extern "C" fn fault(_signal: c_int) {
    const HEAD: &[u8] = b"dense_fence: a number outside an operand was touched in ";
    let mut text = [0_u8; 256];
    let len = LABEL_LEN.load(Ordering::Relaxed).min(LABEL.len());
    text[..HEAD.len()].copy_from_slice(HEAD);
    for (out, slot) in text[HEAD.len()..].iter_mut().zip(&LABEL[..len]) {
        *out = slot.load(Ordering::Relaxed);
    }
    text[HEAD.len() + len] = b'\n';
    // SAFETY: a signal handler may call `write` and `_exit`, and `text` holds the bytes.
    unsafe {
        write(2, text.as_ptr().cast(), HEAD.len() + len + 1);
        _exit(70);
    }
}

/// Takes the turn of one test and installs the handler.
fn serial() -> MutexGuard<'static, ()> {
    let turn = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    // SAFETY: `fault` calls only what a signal handler may call.
    unsafe {
        signal(SIGSEGV, fault);
        signal(SIGBUS, fault);
    }
    turn
}

/// The size of a page of memory.
fn page_size() -> usize {
    // SAFETY: `sysconf` reads a constant of the system.
    let size = unsafe { sysconf(SC_PAGESIZE) };
    assert!(size > 0, "sysconf(_SC_PAGESIZE) failed");
    size as usize
}

/// Numbers in a mapping of their own, between two pages without access.
struct Fenced {
    base: *mut c_void,
    bytes: usize,
    first: *mut f64,
    len: usize,
}

impl Fenced {
    /// Room for `len` numbers. With `at_end` a page without access starts after the last
    /// number, and otherwise one ends before the first number.
    fn new(len: usize, at_end: bool) -> Self {
        let page = page_size();
        let inner = (len * 8).div_ceil(page).max(1) * page;
        let bytes = inner + 2 * page;
        // SAFETY: an anonymous mapping at an address that the kernel picks.
        let base = unsafe {
            mmap(
                core::ptr::null_mut(),
                bytes,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert!(base.addr() != usize::MAX, "mmap failed");
        // SAFETY: the first and the last page of the mapping.
        let fenced = unsafe {
            mprotect(base, page, PROT_NONE) == 0
                && mprotect(base.byte_add(page + inner), page, PROT_NONE) == 0
        };
        assert!(fenced, "mprotect failed");
        let offset = if at_end { page + inner - len * 8 } else { page };
        // SAFETY: the offset lies inside the mapping, at a multiple of 8 bytes from its
        // start, which a page aligns.
        let first = unsafe { base.byte_add(offset).cast::<f64>() };
        Self {
            base,
            bytes,
            first,
            len,
        }
    }

    /// A copy of `values` between the fences.
    fn with(values: &[f64], at_end: bool) -> Self {
        let mut fenced = Self::new(values.len(), at_end);
        fenced.numbers_mut().copy_from_slice(values);
        fenced
    }

    fn numbers(&self) -> &[f64] {
        // SAFETY: the mapping holds `len` readable numbers at `first`.
        unsafe { core::slice::from_raw_parts(self.first, self.len) }
    }

    fn numbers_mut(&mut self) -> &mut [f64] {
        // SAFETY: the mapping holds `len` writable numbers at `first`, and the borrow of
        // `self` is unique.
        unsafe { core::slice::from_raw_parts_mut(self.first, self.len) }
    }
}

impl Drop for Fenced {
    fn drop(&mut self) {
        // SAFETY: the mapping belongs to this value, and no borrow of it is left.
        unsafe { munmap(self.base, self.bytes) };
    }
}

/// Which side of each operand the page without access lies on.
fn side(at_end: bool) -> &'static str {
    if at_end {
        "with a fence after each operand"
    } else {
        "with a fence before each operand"
    }
}

fn same_bits(got: &[f64], want: &[f64]) -> bool {
    got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .all(|(a, b)| a.to_bits() == b.to_bits())
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// An integer in `[-7, 7]` as a double.
    fn small(&mut self) -> f64 {
        ((self.next() % 15) as i64 - 7) as f64
    }
}

/// The buffer of a vector of `n` elements at a step of `inc`, which ends with the last
/// element of either end, and the index of element 0.
fn laid(n: usize, inc: isize, rng: &mut SplitMix64) -> (Vec<f64>, usize) {
    let len = if n == 0 {
        0
    } else {
        (n - 1) * inc.unsigned_abs() + 1
    };
    let data: Vec<f64> = (0..len).map(|_| rng.small()).collect();
    let first = if inc < 0 && len > 0 { len - 1 } else { 0 };
    (data, first)
}

/// The stored matrix behind a `rows` by `cols` operand `op(X)`, with `extra` more than its
/// row count as the leading dimension. The buffer ends with the last entry.
fn matrix(
    op: Op,
    rows: usize,
    cols: usize,
    extra: usize,
    rng: &mut SplitMix64,
) -> (Vec<f64>, usize) {
    let (stored_rows, stored_cols) = match op {
        Op::NoTrans => (rows, cols),
        Op::Trans => (cols, rows),
    };
    let ld = stored_rows + extra;
    let data = (0..ld * (stored_cols - 1) + stored_rows)
        .map(|_| rng.small())
        .collect();
    (data, ld)
}

#[test]
fn the_level_1_kernels_stay_inside_their_vectors() {
    let _turn = serial();
    let mut rng = SplitMix64(0xfe9c_0001);
    let lengths = (0..=72).chain([127, 128, 129, 255, 256, 257, 300, 511, 512, 513, 520]);
    for n in lengths {
        for (incx, incy) in STEPS {
            let (x, x0) = laid(n, incx, &mut rng);
            let (y, y0) = laid(n, incy, &mut rng);
            let mut updated = y.clone();
            let mut scaled = x.clone();
            // SAFETY: `laid` sized each buffer for `n` elements at its step, with element 0
            // at the index that it returned.
            let want = unsafe {
                let xp = x.as_ptr().add(x0);
                axpy_raw(n, 2.0, xp, incx, updated.as_mut_ptr().add(y0), incy);
                scal_raw(n, -3.0, scaled.as_mut_ptr().add(x0), incx);
                [
                    dot_raw(n, xp, incx, y.as_ptr().add(y0), incy),
                    sum_raw(n, xp, incx),
                    asum_raw(n, xp, incx),
                    nrm2_raw(n, xp, incx),
                ]
            };
            for at_end in [true, false] {
                let label = format!(
                    "the level 1 kernels at n = {n}, steps {incx} and {incy}, {}",
                    side(at_end)
                );
                note(&label);
                let fx = Fenced::with(&x, at_end);
                let fy = Fenced::with(&y, at_end);
                let fs = Fenced::with(&x, at_end);
                // SAFETY: as above, for the copies between the fences.
                let got = unsafe {
                    let xp = fx.first.cast_const().add(x0);
                    let yp = fy.first.add(y0);
                    let reductions = [
                        dot_raw(n, xp, incx, yp, incy),
                        sum_raw(n, xp, incx),
                        asum_raw(n, xp, incx),
                        nrm2_raw(n, xp, incx),
                    ];
                    axpy_raw(n, 2.0, xp, incx, yp, incy);
                    scal_raw(n, -3.0, fs.first.add(x0), incx);
                    reductions
                };
                assert!(same_bits(&got, &want), "{label}: a reduction differs");
                assert!(same_bits(fy.numbers(), &updated), "{label}: axpy differs");
                assert!(same_bits(fs.numbers(), &scaled), "{label}: scal differs");
            }
        }
    }
}

#[test]
fn the_level_1_slices_stay_inside_their_vectors() {
    let _turn = serial();
    let mut rng = SplitMix64(0xfe9c_0005);
    for n in (0..=72).chain([127, 128, 129, 255, 256, 257, 300, 520]) {
        let (x, _) = laid(n, 1, &mut rng);
        let (y, _) = laid(n, 1, &mut rng);
        let mut updated = y.clone();
        let mut scaled = x.clone();
        let want = [dot(&x, &y), sum(&x), asum(&x), nrm2(&x)];
        axpy(2.0, &x, &mut updated);
        scal(-3.0, &mut scaled);
        for at_end in [true, false] {
            let label = format!("the level 1 slices at n = {n}, {}", side(at_end));
            note(&label);
            let fx = Fenced::with(&x, at_end);
            let mut fy = Fenced::with(&y, at_end);
            let mut fs = Fenced::with(&x, at_end);
            let got = [
                dot(fx.numbers(), fy.numbers()),
                sum(fx.numbers()),
                asum(fx.numbers()),
                nrm2(fx.numbers()),
            ];
            axpy(2.0, fx.numbers(), fy.numbers_mut());
            scal(-3.0, fs.numbers_mut());
            assert!(same_bits(&got, &want), "{label}: a reduction differs");
            assert!(same_bits(fy.numbers(), &updated), "{label}: axpy differs");
            assert!(same_bits(fs.numbers(), &scaled), "{label}: scal differs");
        }
    }
}

#[test]
fn the_matrix_vector_product_stays_inside_its_operands() {
    let _turn = serial();
    let mut rng = SplitMix64(0xfe9c_0002);
    for m in [1, 7, 8, 9, 63, 64, 65, 73, 130] {
        for n in [1, 2, 5, 8, 9, 17] {
            for extra in [0, 3] {
                let (a, lda) = matrix(Op::NoTrans, m, n, extra, &mut rng);
                for op in OPS {
                    let (len_x, len_y) = match op {
                        Op::NoTrans => (n, m),
                        Op::Trans => (m, n),
                    };
                    // The tuning acts on `A * x` alone.
                    let tunings = match op {
                        Op::NoTrans => &GEMV_TUNINGS[..],
                        Op::Trans => &GEMV_TUNINGS[..1],
                    };
                    for (incx, incy) in [(1, 1), (2, 3), (-1, -2)] {
                        let (x, x0) = laid(len_x, incx, &mut rng);
                        let (y, y0) = laid(len_y, incy, &mut rng);
                        for at_end in [true, false] {
                            let fa = Fenced::with(&a, at_end);
                            let fx = Fenced::with(&x, at_end);
                            let mut fy = Fenced::with(&y, at_end);
                            for tuning in tunings {
                                for (alpha, beta) in SCALES {
                                    let label = format!(
                                        "gemv {op:?} {m}x{n}, leading dimension {lda}, steps \
                                         {incx} and {incy}, alpha {alpha}, beta {beta}, \
                                         {tuning:?}, {}",
                                        side(at_end)
                                    );
                                    note(&label);
                                    let mut want = y.clone();
                                    fy.numbers_mut().copy_from_slice(&y);
                                    // SAFETY: `matrix` and `laid` sized the buffers for this
                                    // shape and these steps, and the fenced copies hold the
                                    // same numbers at the same indices.
                                    unsafe {
                                        gemv_raw_with(
                                            tuning,
                                            op,
                                            m,
                                            n,
                                            alpha,
                                            a.as_ptr(),
                                            lda,
                                            x.as_ptr().add(x0),
                                            incx,
                                            beta,
                                            want.as_mut_ptr().add(y0),
                                            incy,
                                        );
                                        gemv_raw_with(
                                            tuning,
                                            op,
                                            m,
                                            n,
                                            alpha,
                                            fa.first,
                                            lda,
                                            fx.first.cast_const().add(x0),
                                            incx,
                                            beta,
                                            fy.first.add(y0),
                                            incy,
                                        );
                                    }
                                    assert!(same_bits(fy.numbers(), &want), "{label}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn the_matrix_product_stays_inside_its_operands() {
    let _turn = serial();
    let mut rng = SplitMix64(0xfe9c_0003);
    for m in [1, 7, 8, 9, 23, 24, 25, 50] {
        for n in [1, 3, 8, 9, 17] {
            for k in [1, 5, 9] {
                for op_a in OPS {
                    for op_b in OPS {
                        for extra in [0, 2] {
                            let (a, lda) = matrix(op_a, m, k, extra, &mut rng);
                            let (b, ldb) = matrix(op_b, k, n, extra, &mut rng);
                            let (c, ldc) = matrix(Op::NoTrans, m, n, extra, &mut rng);
                            for at_end in [true, false] {
                                let fa = Fenced::with(&a, at_end);
                                let fb = Fenced::with(&b, at_end);
                                let mut fc = Fenced::with(&c, at_end);
                                for tuning in &GEMM_TUNINGS {
                                    for (alpha, beta) in SCALES {
                                        let label = format!(
                                            "gemm {op_a:?} {op_b:?} {m}x{n}x{k}, leading \
                                             dimensions {lda}, {ldb} and {ldc}, alpha {alpha}, \
                                             beta {beta}, {tuning:?}, {}",
                                            side(at_end)
                                        );
                                        note(&label);
                                        let mut want = c.clone();
                                        fc.numbers_mut().copy_from_slice(&c);
                                        // SAFETY: `matrix` sized the three buffers for
                                        // these shapes and leading dimensions, and the
                                        // fenced copies hold the same numbers.
                                        unsafe {
                                            gemm_raw_with(
                                                tuning,
                                                op_a,
                                                op_b,
                                                m,
                                                n,
                                                k,
                                                alpha,
                                                a.as_ptr(),
                                                lda,
                                                b.as_ptr(),
                                                ldb,
                                                beta,
                                                want.as_mut_ptr(),
                                                ldc,
                                            );
                                            gemm_raw_with(
                                                tuning, op_a, op_b, m, n, k, alpha, fa.first, lda,
                                                fb.first, ldb, beta, fc.first, ldc,
                                            );
                                        }
                                        assert!(same_bits(fc.numbers(), &want), "{label}");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn the_rank_k_update_stays_inside_its_operands() {
    let _turn = serial();
    let mut rng = SplitMix64(0xfe9c_0004);
    for n in [1, 7, 9, 24, 33, 70] {
        for k in [1, 5, 12] {
            for op in OPS {
                for extra in [0, 2] {
                    let (a, lda) = matrix(op, n, k, extra, &mut rng);
                    let (c, ldc) = matrix(Op::NoTrans, n, n, extra, &mut rng);
                    for uplo in TRIANGLES {
                        for at_end in [true, false] {
                            let fa = Fenced::with(&a, at_end);
                            let mut fc = Fenced::with(&c, at_end);
                            for (alpha, beta) in SCALES {
                                let label = format!(
                                    "syrk {uplo:?} {op:?} {n}x{k}, leading dimensions {lda} and \
                                     {ldc}, alpha {alpha}, beta {beta}, {}",
                                    side(at_end)
                                );
                                note(&label);
                                let mut want = c.clone();
                                fc.numbers_mut().copy_from_slice(&c);
                                // SAFETY: `matrix` sized both buffers for these shapes and
                                // leading dimensions, and the fenced copies hold the same
                                // numbers.
                                unsafe {
                                    syrk_raw(
                                        uplo,
                                        op,
                                        n,
                                        k,
                                        alpha,
                                        a.as_ptr(),
                                        lda,
                                        beta,
                                        want.as_mut_ptr(),
                                        ldc,
                                    );
                                    syrk_raw(
                                        uplo, op, n, k, alpha, fa.first, lda, beta, fc.first, ldc,
                                    );
                                }
                                assert!(same_bits(fc.numbers(), &want), "{label}");
                            }
                        }
                    }
                }
            }
        }
    }
}

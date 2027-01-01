// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Every function with a buffer, called with each buffer next to a page that nobody may touch.
//!
//! An access outside of a buffer and a write to an input end the process with a signal. A null or
//! misaligned pointer is refused and leaves the outputs as they are. An output over another
//! buffer is refused too, or gives the results of separate buffers.

use super::binary128::*;
use super::ordered::*;
use super::*;
use core::ffi::{c_char, c_int, c_long, c_void};
use core::ptr::{self, null, null_mut};
use core::slice;
use core::sync::atomic::{AtomicPtr, AtomicUsize, Ordering::Relaxed};
use rgsafemath_core::binary128::{Binary128, Binary128Opts};
use std::sync::{Mutex, PoisonError};

unsafe extern "C" {
    fn mmap(
        address: *mut c_void,
        len: usize,
        protection: c_int,
        flags: c_int,
        file: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn mprotect(address: *mut c_void, len: usize, protection: c_int) -> c_int;
    fn munmap(address: *mut c_void, len: usize) -> c_int;
    fn sysconf(name: c_int) -> c_long;
    fn signal(number: c_int, handler: Option<unsafe extern "C" fn(c_int)>) -> *mut c_void;
    fn write(file: c_int, bytes: *const c_void, len: usize) -> isize;
}

const CLOSED: c_int = 0;
const READ: c_int = 1;
const WRITE: c_int = 2;
const PRIVATE_ANONYMOUS: c_int = 0x22;
const PAGE_SIZE: c_int = 30;
/// Illegal instruction, abort, bus error, access to a closed page, and the end of a time limit.
const SIGNALS: [c_int; 5] = [4, 6, 7, 11, 15];

/// The closed page that a buffer touches.
#[derive(Clone, Copy)]
enum Side {
    Start,
    End,
}

/// A buffer between two closed pages.
struct Pages {
    map: *mut u8,
    map_len: usize,
    start: *mut u8,
    len: usize,
}

impl Pages {
    fn new(contents: &[u8], side: Side, protection: c_int) -> Self {
        let page = unsafe { sysconf(PAGE_SIZE) } as usize;
        let open = contents.len().next_multiple_of(page);
        let map_len = open + 2 * page;
        let map = unsafe { mmap(null_mut(), map_len, CLOSED, PRIVATE_ANONYMOUS, -1, 0) };
        assert_ne!(map.addr(), usize::MAX, "no memory");
        let map = map.cast::<u8>();
        let first = unsafe { map.add(page) };
        let protect = |protection| {
            if open > 0 {
                assert_eq!(unsafe { mprotect(first.cast(), open, protection) }, 0);
            }
        };
        let start = match side {
            Side::Start => first,
            Side::End => unsafe { first.add(open - contents.len()) },
        };
        protect(READ | WRITE);
        unsafe { ptr::copy_nonoverlapping(contents.as_ptr(), start, contents.len()) };
        protect(protection);
        Self {
            map,
            map_len,
            start,
            len: contents.len(),
        }
    }

    fn contents(&self) -> Vec<u8> {
        unsafe { slice::from_raw_parts(self.start, self.len) }.to_vec()
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        unsafe { munmap(self.map.cast(), self.map_len) };
    }
}

/// What a function does with a buffer.
#[derive(Clone, Copy, PartialEq)]
enum Access {
    Read,
    Change,
    Write,
}

#[derive(Clone)]
struct Buffer {
    contents: Vec<u8>,
    align: usize,
    access: Access,
    optional: bool,
    /// The function documents that this output may lie over an input.
    over_inputs: bool,
}

impl Buffer {
    fn new(contents: Vec<u8>, align: usize, access: Access) -> Self {
        Self {
            contents,
            align,
            access,
            optional: false,
            over_inputs: false,
        }
    }

    /// The caller can leave out this buffer with a null pointer.
    fn or_null(self) -> Self {
        Self {
            optional: true,
            ..self
        }
    }

    fn over_inputs(self) -> Self {
        Self {
            over_inputs: true,
            ..self
        }
    }
}

fn bytes_of<T: Copy>(values: &[T]) -> Vec<u8> {
    unsafe { slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }.to_vec()
}

/// A buffer that the function reads.
fn input<T: Copy>(values: &[T]) -> Buffer {
    Buffer::new(bytes_of(values), align_of::<T>(), Access::Read)
}

/// A buffer that the function reads and writes.
fn change<T: Copy>(values: &[T]) -> Buffer {
    Buffer::new(bytes_of(values), align_of::<T>(), Access::Change)
}

/// A buffer that the function writes. It holds a pattern before the call.
fn output<T>(len: usize) -> Buffer {
    let contents = vec![0x5a; len * size_of::<T>()];
    Buffer::new(contents, align_of::<T>(), Access::Write)
}

type Call<'a> = &'a dyn Fn(&[*mut u8]) -> u64;
/// What a call returned, and the contents of all buffers after it.
type Outcome = (u64, Vec<Vec<u8>>);

fn run(buffers: &[Buffer], side: Side, call: Call, change: impl Fn(&mut [*mut u8])) -> Outcome {
    let places: Vec<Pages> = buffers
        .iter()
        .map(|buffer| {
            let protection = match buffer.access {
                Access::Read => READ,
                Access::Change | Access::Write => READ | WRITE,
            };
            Pages::new(&buffer.contents, side, protection)
        })
        .collect();
    let mut pointers: Vec<*mut u8> = places.iter().map(|place| place.start).collect();
    change(&mut pointers);
    let reply = call(&pointers);
    (reply, places.iter().map(Pages::contents).collect())
}

/// Name of the function that runs.
static NAME: AtomicPtr<u8> = AtomicPtr::new(null_mut());
static NAME_LEN: AtomicUsize = AtomicUsize::new(0);
static TURN: Mutex<()> = Mutex::new(());

/// Prints the name of the function that runs, and lets the signal end the process.
unsafe extern "C" fn name_the_function(number: c_int) {
    let end = b" ends with a signal\n";
    unsafe {
        write(2, NAME.load(Relaxed).cast(), NAME_LEN.load(Relaxed));
        write(2, end.as_ptr().cast(), end.len());
        signal(number, None);
    }
}

/// Runs `work` while no other test runs a function, so that a signal belongs to `name`.
fn alone<T>(name: &'static str, work: impl FnOnce() -> T) -> T {
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    NAME.store(name.as_ptr().cast_mut(), Relaxed);
    NAME_LEN.store(name.len(), Relaxed);
    for number in SIGNALS {
        unsafe { signal(number, Some(name_the_function)) };
    }
    work()
}

/// What a function with a status returns for a buffer that it cannot use.
const STATUS: u64 = RGSAFEMATH_ERR_INVALID_ARG as u64;
/// The same for a function that returns nothing or an integer.
const NOTHING: u64 = 0;

/// Checks a function and gives what it returns for good buffers.
fn check_any(name: &'static str, refused: u64, buffers: &[Buffer], call: Call) -> u64 {
    alone(name, || {
        let good = run(buffers, Side::End, call, |_| {});
        assert_eq!(run(buffers, Side::Start, call, |_| {}), good, "{name}");
        let before = buffers.iter().map(|b| b.contents.clone()).collect();
        let refusal: Outcome = (refused, before);
        for (i, buffer) in buffers.iter().enumerate() {
            if buffer.contents.is_empty() {
                continue;
            }
            let null = run(buffers, Side::End, call, |p| p[i] = null_mut());
            if buffer.optional {
                assert_eq!(null.0, good.0, "{name}: no buffer {i}");
            } else {
                assert_eq!(null, refusal, "{name}: buffer {i} is null");
            }
            if buffer.align > 1 {
                let odd = run(buffers, Side::End, call, |p| p[i] = p[i].wrapping_add(1));
                assert_eq!(odd, refusal, "{name}: buffer {i} is misaligned");
            }
            for k in 0..buffers.len() {
                if k != i && buffer.access != Access::Read {
                    check_overlap(name, refused, buffers, call, [i, k]);
                }
            }
        }
        good.0
    })
}

/// Calls the function with output `i` over the start, and over the end of buffer `k`.
fn check_overlap(name: &str, refused: u64, buffers: &[Buffer], call: Call, [i, k]: [usize; 2]) {
    let (out, other) = (&buffers[i], &buffers[k]);
    let shared = out.align.max(other.align);
    if out.contents.len() < shared || other.contents.len() < shared {
        return;
    }
    for offset in [0, other.contents.len() - shared] {
        if offset % out.align != 0 {
            continue;
        }
        let mut both = other.contents.clone();
        if let Some(rest) = out.contents.get(both.len() - offset..) {
            both.extend_from_slice(rest);
        }
        let region = Pages::new(&both, Side::End, READ | WRITE);
        let (reply, mut after) = run(buffers, Side::End, call, |p| {
            p[k] = region.start;
            p[i] = region.start.wrapping_add(offset);
        });
        let place = format!("{name}: buffer {i} lies over buffer {k} from byte {offset}");
        let over = region.contents();
        let allowed = out.over_inputs && other.access == Access::Read;
        if reply == refused && over == both && !allowed {
            for (after, buffer) in after.iter().zip(buffers) {
                assert_eq!(after, &buffer.contents, "{place}");
            }
            continue;
        }
        assert!(other.access == Access::Read, "{place}");
        // The results are those of separate buffers with the same contents.
        let bytes = offset..offset + out.contents.len();
        let mut apart = buffers.to_vec();
        apart[i].contents = both[bytes.clone()].to_vec();
        after[i] = over[bytes].to_vec();
        let expected = run(&apart, Side::End, call, |_| {});
        assert_eq!((reply, after), expected, "{place}");
    }
}

/// Checks a function that returns a status.
fn check(name: &'static str, buffers: &[Buffer], call: impl Fn(&[*mut u8]) -> i32) {
    let status = check_any(name, STATUS, buffers, &|p| call(p) as u64);
    assert_eq!(status, 0, "{name}");
}

/// Checks a function that returns nothing.
fn check_void(name: &'static str, buffers: &[Buffer], call: impl Fn(&[*mut u8])) {
    check_any(name, NOTHING, buffers, &|p| {
        call(p);
        0
    });
}

/// Checks a function that returns a number, which is NaN for a buffer that it cannot use.
fn check_value(name: &'static str, buffers: &[Buffer], call: impl Fn(&[*mut u8]) -> f64) {
    check_any(name, f64::NAN.to_bits(), buffers, &|p| call(p).to_bits());
}

/// Checks a call that ends with the error `code` after a look at the values of its inputs.
fn check_error(
    name: &'static str,
    code: i32,
    buffers: &[Buffer],
    call: impl Fn(&[*mut u8]) -> i32,
) {
    alone(name, || {
        let before: Vec<Vec<u8>> = buffers.iter().map(|b| b.contents.clone()).collect();
        let after = run(buffers, Side::End, &|p| call(p) as u64, |_| {});
        assert_eq!(after, (code as u64, before), "{name}");
    });
}

/// Lengths around the widths of the vectors and of the blocks, and one for several threads.
fn lengths() -> impl Iterator<Item = usize> {
    (0..=34).chain([63, 64, 65, 127, 128, 129, 130, 255, 257, 1000, 9001])
}

/// Values of both signs.
fn reals(n: usize) -> Vec<f64> {
    let sign = |i: usize| if i % 3 == 1 { -1.0 } else { 1.0 };
    (0..n).map(|i| sign(i) * (0.3 + 0.7 * i as f64)).collect()
}

/// Finite numbers in both formats of 16 bits.
fn halves(n: usize) -> Vec<u16> {
    (0..n).map(|i| 0x3c00 + (i % 512) as u16).collect()
}

fn quads(n: usize) -> Vec<Binary128> {
    let value = |i: usize| Binary128::from_f64(1.1 + 0.3 * i as f64);
    (0..n).map(value).collect()
}

/// Symmetric matrix with a dominant diagonal.
fn symmetric(n: usize) -> Vec<f64> {
    let entry = |at: usize| {
        let (i, j) = (at / n, at % n);
        if i == j {
            n as f64 + 1.0
        } else {
            1.0 / (1 + i + j) as f64
        }
    };
    (0..n * n).map(entry).collect()
}

fn diagonal(n: usize, value: impl Fn(usize) -> f64) -> Vec<f64> {
    let entry = |at: usize| {
        if at / n == at % n { value(at / n) } else { 0.0 }
    };
    (0..n * n).map(entry).collect()
}

/// The first `m` unit vectors with `n` entries, one behind the other.
fn unit_vectors(n: usize, m: usize) -> Vec<f64> {
    let entry = |at: usize| f64::from(at / n == at % n);
    (0..n * m).map(entry).collect()
}

/// Shapes `m x k` times `k x n`.
const SHAPES: [[usize; 3]; 12] = [
    [0, 0, 0],
    [0, 3, 2],
    [2, 0, 3],
    [4, 3, 0],
    [1, 1, 1],
    [1, 9, 1],
    [3, 5, 7],
    [8, 8, 8],
    [9, 17, 5],
    [2, 70, 3],
    [33, 2, 18],
    [17, 16, 33],
];

#[test]
fn slices() {
    type Slice = unsafe extern "C" fn(*const f64, *mut f64, usize) -> i32;
    type Pair = unsafe extern "C" fn(*const f64, *const f64, *mut f64, usize) -> i32;
    let slices: [(&str, Slice); 26] = [
        ("exp_slice", rgsafemath_exp_slice),
        ("log1mexp_slice", rgsafemath_log1mexp_slice),
        ("sigmoid_slice", rgsafemath_sigmoid_slice),
        ("log_sigmoid_slice", rgsafemath_log_sigmoid_slice),
        ("expm1_slice", rgsafemath_expm1_slice),
        ("expm1_slice_parallel", rgsafemath_expm1_slice_parallel),
        ("ln_slice", rgsafemath_ln_slice),
        ("ln1p_slice", rgsafemath_ln1p_slice),
        ("ln1p_slice_parallel", rgsafemath_ln1p_slice_parallel),
        ("atan_slice", rgsafemath_atan_slice),
        ("atan_slice_parallel", rgsafemath_atan_slice_parallel),
        ("asin_slice", rgsafemath_asin_slice),
        ("asin_slice_parallel", rgsafemath_asin_slice_parallel),
        ("acos_slice", rgsafemath_acos_slice),
        ("acos_slice_parallel", rgsafemath_acos_slice_parallel),
        ("erf_slice", rgsafemath_erf_slice),
        ("erf_slice_parallel", rgsafemath_erf_slice_parallel),
        ("erfc_slice", rgsafemath_erfc_slice),
        ("erfc_slice_parallel", rgsafemath_erfc_slice_parallel),
        ("ln_fast_slice", rgsafemath_ln_fast_slice),
        ("erfcx_slice", rgsafemath_erfcx_slice),
        (
            "erfcx_deriv_certified_slice",
            rgsafemath_erfcx_deriv_certified_slice,
        ),
        ("phi1_slice", rgsafemath_phi1_slice),
        ("phi2_slice", rgsafemath_phi2_slice),
        ("sinpi_slice", rgsafemath_sinpi_slice),
        ("cospi_slice", rgsafemath_cospi_slice),
    ];
    let pairs: [(&str, Pair); 3] = [
        ("atan2_slice", rgsafemath_atan2_slice),
        ("atan2_slice_parallel", rgsafemath_atan2_slice_parallel),
        ("erfcx_deriv_slice", rgsafemath_erfcx_deriv_slice),
    ];
    for n in lengths() {
        let xs = reals(n);
        let ys: Vec<f64> = xs.iter().map(|x| 0.5 - 0.25 * x).collect();
        let out = output::<f64>(n).over_inputs();
        for (name, f) in slices {
            check(name, &[input(&xs), out.clone()], |p| unsafe {
                f(p[0].cast(), p[1].cast(), n)
            });
        }
        for (name, f) in pairs {
            let buffers = [input(&xs), input(&ys), out.clone()];
            check(name, &buffers, |p| unsafe {
                f(p[0].cast(), p[1].cast(), p[2].cast(), n)
            });
        }
        let buffers = [input(&xs), out.clone(), out.clone()];
        check_void("sincospi_slice", &buffers, |p| unsafe {
            rgsafemath_sincospi_slice(p[0].cast(), n, p[1].cast(), p[2].cast());
        });
    }
}

#[test]
fn values_of_vectors() {
    type One = unsafe extern "C" fn(*const f64, usize) -> f64;
    type Two = unsafe extern "C" fn(*const f64, *const f64, usize) -> f64;
    type OneHalf = unsafe extern "C" fn(*const u16, usize) -> f64;
    type TwoHalf = unsafe extern "C" fn(*const u16, *const u16, usize) -> f64;
    let one: [(&str, One); 10] = [
        ("sum2", rgsafemath_sum2),
        ("mean2", rgsafemath_mean2),
        ("sum2_seq", rgsafemath_sum2_seq),
        ("repro_sum", rgsafemath_repro_sum),
        ("one_minus_sum", rgsafemath_one_minus_sum),
        ("log_sum_exp", rgsafemath_log_sum_exp_certified),
        ("blue_norm2", rgsafemath_blue_norm2),
        ("norm2_plain", rgsafemath_norm2_plain),
        ("norm2_plain_masked", rgsafemath_norm2_plain_masked),
        ("fast_acc_sum", rgsafemath_fast_acc_sum),
    ];
    let two: [(&str, Two); 9] = [
        ("dot2", rgsafemath_dot2),
        ("dot2_seq", rgsafemath_dot2_seq),
        ("dot2_dekker", rgsafemath_dot2_dekker),
        ("dot_plain_simd", rgsafemath_dot_plain_simd),
        ("dot_plain_masked", rgsafemath_dot_plain_masked),
        ("repro_dot", rgsafemath_repro_dot),
        ("angle_rad", rgsafemath_angle_rad),
        ("angle_rad_plain", rgsafemath_angle_rad_plain),
        ("acute_angle_rad", rgsafemath_acute_angle_rad),
    ];
    let one_half: [(&str, OneHalf); 4] = [
        ("sum_f16", rgsafemath_sum_f16),
        ("sum_bf16", rgsafemath_sum_bf16),
        ("repro_sum_f16", rgsafemath_repro_sum_f16),
        ("repro_sum_bf16", rgsafemath_repro_sum_bf16),
    ];
    let two_half: [(&str, TwoHalf); 2] = [
        ("dot_f16", rgsafemath_dot_f16),
        ("dot_bf16", rgsafemath_dot_bf16),
    ];
    for n in lengths() {
        let (x, y) = (input(&reals(n)), input(&reals(n + 1)[1..]));
        let xy = [x.clone(), y];
        let x = [x];
        for (name, f) in one {
            check_value(name, &x, |p| unsafe { f(p[0].cast(), n) });
        }
        check_value("mean2_by", &x, |p| unsafe {
            rgsafemath_mean2_by(p[0].cast(), n, n as f64)
        });
        for (name, f) in two {
            check_value(name, &xy, |p| unsafe { f(p[0].cast(), p[1].cast(), n) });
        }
        for k in [2, 3, 5] {
            check_value("sum_k", &x, |p| unsafe {
                rgsafemath_sum_k(p[0].cast(), n, k)
            });
            check_value("dot_k", &xy, |p| unsafe {
                rgsafemath_dot_k(p[0].cast(), p[1].cast(), n, k)
            });
        }
        for block in [0, 1, 7, 1 << 20] {
            check_value("fab_sum", &x, |p| unsafe {
                rgsafemath_fab_sum(p[0].cast(), n, block)
            });
        }
        check_value("comp_horner", &x, |p| unsafe {
            rgsafemath_comp_horner(p[0].cast(), n, 0.99)
        });
        check_value("comp_clenshaw", &x, |p| unsafe {
            rgsafemath_comp_clenshaw(p[0].cast(), n, 0.99, null_mut())
        });
        let small = reals(n.min(2000));
        check_any("exact_sum_sign", NOTHING, &[input(&small)], &|p| unsafe {
            rgsafemath_exact_sum_sign(p[0].cast(), small.len()) as u64
        });
        let (a, b) = (input(&halves(n)), input(&halves(n + 1)[1..]));
        let ab = [a.clone(), b];
        let a = [a];
        for (name, f) in one_half {
            check_value(name, &a, |p| unsafe { f(p[0].cast(), n) });
        }
        for (name, f) in two_half {
            check_value(name, &ab, |p| unsafe { f(p[0].cast(), p[1].cast(), n) });
        }
    }
    let (x, y) = (input(&reals(3)), input(&[1.0, 2.0, 3.0]));
    check_value("norm2_plain_unguarded3", slice::from_ref(&x), |p| unsafe {
        rgsafemath_norm2_plain_unguarded3(p[0].cast())
    });
    check_value("dot_plain_unguarded3", &[x, y], |p| unsafe {
        rgsafemath_dot_plain_unguarded3(p[0].cast(), p[1].cast())
    });
}

#[test]
fn memory_walks() {
    for n in lengths() {
        let (x, y) = (input(&reals(n)), input(&reals(n + 1)[1..]));
        for walk in 0..7 {
            // Walk and prefetch bytes, the profile flag, and three sizes in elements.
            let options = [walk | 640 << 32, walk % 2, 100, 33, 48_u64];
            let options_at = options.as_ptr().cast();
            check_value("norm2_plain_walk", slice::from_ref(&x), |p| unsafe {
                rgsafemath_norm2_plain_walk(p[0].cast(), n, options_at)
            });
            check_value("dot_plain_walk", &[x.clone(), y.clone()], |p| unsafe {
                rgsafemath_dot_plain_walk(p[0].cast(), p[1].cast(), n, options_at)
            });
        }
        // Without options the walk is the serial one.
        let serial = input(&[0_u64; 5]).or_null();
        check_value(
            "norm2_plain_walk",
            &[x.clone(), serial.clone()],
            |p| unsafe { rgsafemath_norm2_plain_walk(p[0].cast(), n, p[1].cast()) },
        );
        check_value("dot_plain_walk", &[x, y, serial], |p| unsafe {
            rgsafemath_dot_plain_walk(p[0].cast(), p[1].cast(), n, p[2].cast())
        });
    }
}

#[test]
fn several_results_of_vectors() {
    type Three =
        unsafe extern "C" fn(*const f64, *const f64, usize, *mut f64, *mut f64, *mut f64) -> i32;
    let three: [(&str, Three); 4] = [
        ("fused_norm_dot", rgsafemath_fused_norm_dot),
        (
            "fused_norm_dot_parallel",
            rgsafemath_fused_norm_dot_parallel,
        ),
        ("angle_rad_with_norms", rgsafemath_angle_rad_with_norms),
        (
            "acute_angle_rad_with_norms",
            rgsafemath_acute_angle_rad_with_norms,
        ),
    ];
    let one = || output::<f64>(1);
    for n in lengths() {
        let (x, y) = (input(&reals(n)), input(&reals(n + 1)[1..]));
        for (name, f) in three {
            let buffers = [x.clone(), y.clone(), one(), one(), one()];
            check(name, &buffers, |p| unsafe {
                f(
                    p[0].cast(),
                    p[1].cast(),
                    n,
                    p[2].cast(),
                    p[3].cast(),
                    p[4].cast(),
                )
            });
        }
        let buffers = [x.clone(), y.clone(), one(), one().or_null()];
        check("ozaki2_dot", &buffers, |p| unsafe {
            rgsafemath_ozaki2_dot(p[0].cast(), p[1].cast(), n, p[2].cast(), p[3].cast())
        });
        check("welford", &[x.clone(), one(), one()], |p| unsafe {
            rgsafemath_welford_variance_pop(p[0].cast(), n, p[1].cast(), p[2].cast())
        });
        check_any("place_local", NOTHING, &[change(&reals(n))], &|p| unsafe {
            rgsafemath_place_local(p[0].cast(), n) as u64
        });
    }
    check("solve_quadratic_real", &[one(), one()], |p| unsafe {
        rgsafemath_solve_quadratic_real(1.0, -5.0, 6.0, p[0].cast(), p[1].cast())
    });
    check("robust_complex_div", &[one(), one()], |p| unsafe {
        rgsafemath_robust_complex_div(1.0, 2.0, 3.0, 4.0, p[0].cast(), p[1].cast())
    });
    check("safe_givens", &[one(), one(), one()], |p| unsafe {
        rgsafemath_safe_givens(3.0, 4.0, p[0].cast(), p[1].cast(), p[2].cast())
    });
}

/// These functions skip an output that they cannot write, and write none if both are the same.
#[test]
fn pairs_of_results() {
    type Pair<'a> = &'a dyn Fn(*mut f64, *mut f64);
    let calls: [(&str, Pair); 5] = [
        ("sincospi", &|a, b| unsafe {
            rgsafemath_sincospi(0.3, a, b);
        }),
        ("sinhc_pair", &|a, b| unsafe {
            rgsafemath_sinhc_pair(0.3, a, b);
        }),
        ("beta_inc", &|a, b| unsafe {
            rgsafemath_beta_inc_certified(2.0, 3.0, 0.3, 0.7, a, b);
        }),
        ("beta_quantile", &|a, b| unsafe {
            rgsafemath_beta_quantile_certified(2.0, 3.0, 0.3, 0.7, a, b);
        }),
        ("gamma_inc", &|a, b| unsafe {
            rgsafemath_gamma_inc_certified(2.0, 3.0, a, b);
        }),
    ];
    let buffers = [output::<f64>(1), output::<f64>(1)];
    let untouched = &buffers[0].contents;
    for (name, call) in calls {
        let call: Call = &|p| {
            call(p[0].cast(), p[1].cast());
            0
        };
        alone(name, || {
            let good = run(&buffers, Side::End, call, |_| {}).1;
            assert!(good[0] != *untouched && good[1] != *untouched, "{name}");
            assert_eq!(run(&buffers, Side::Start, call, |_| {}).1, good, "{name}");
            for i in [0, 1] {
                for place in [0, 1] {
                    let after = run(&buffers, Side::End, call, |p| {
                        p[i] = [null_mut(), p[i].wrapping_add(1)][place];
                    });
                    assert_eq!(after.1[i], *untouched, "{name}");
                    assert_eq!(after.1[1 - i], good[1 - i], "{name}");
                }
            }
            let same = run(&buffers, Side::End, call, |p| p[0] = p[1]).1;
            assert!(same.iter().all(|value| value == untouched), "{name}");
        });
    }
}

#[test]
fn frame_rotation() {
    let h = [0.5, 2.0, 0.0, -1.0, 0.25, 0.0, 0.0, 0.0, 1.5];
    for side in [1.0, -1.0] {
        let lambda = output::<f64>(1).or_null();
        let buffers = [input(&h.map(|x| side * x)), output::<f64>(9), lambda];
        check("frame_kabsch_rotation", &buffers, |p| unsafe {
            rgsafemath_frame_kabsch_rotation(p[0].cast(), p[1].cast(), p[2].cast())
        });
    }
}

#[test]
fn accumulators() {
    let empty = rgsafemath_repro_acc_init();
    let mut filled = empty;
    unsafe { rgsafemath_repro_acc_add_slice(&mut filled, reals(40).as_ptr(), 40) };
    let acc = [change(&[filled])];
    check_void("repro_acc_add", &acc, |p| unsafe {
        rgsafemath_repro_acc_add(p[0].cast(), 1.25);
    });
    check_void("repro_acc_add_prod", &acc, |p| unsafe {
        rgsafemath_repro_acc_add_prod(p[0].cast(), 1.25, 1e-30);
    });
    let buffers = [change(&[filled]), input(&[filled])];
    check_void("repro_acc_merge", &buffers, |p| unsafe {
        rgsafemath_repro_acc_merge(p[0].cast(), p[1].cast());
    });
    check_value("repro_acc_finalize", &[input(&[filled])], |p| unsafe {
        rgsafemath_repro_acc_finalize(p[0].cast())
    });
    for n in lengths() {
        let buffers = [change(&[empty]), input(&reals(n))];
        check_void("repro_acc_add_slice", &buffers, |p| unsafe {
            rgsafemath_repro_acc_add_slice(p[0].cast(), p[1].cast(), n);
        });
    }
    let sum = [change(&[1.0, 1e-20])];
    check_void("sum2_add", &sum, |p| unsafe {
        rgsafemath_sum2_add(p[0].cast(), 3.0);
    });
    check_void("sum2_add_prod", &sum, |p| unsafe {
        rgsafemath_sum2_add_prod(p[0].cast(), 3.0, 0.1);
    });
    let other = RgsafemathSum2 {
        sum: 2.0,
        comp: 1e-17,
    };
    check_void("sum2_merge", &sum, |p| unsafe {
        rgsafemath_sum2_merge(p[0].cast(), other);
    });
}

#[test]
fn dense_products() {
    type Gemv = unsafe extern "C" fn(*const f64, usize, usize, *const f64, *mut f64) -> i32;
    type Gemm = unsafe extern "C" fn(*const f64, *const f64, usize, usize, usize, *mut f64) -> i32;
    type HalfGemm =
        unsafe extern "C" fn(*const u16, *const u16, usize, usize, usize, *mut f64) -> i32;
    let gemv: [(&str, Gemv); 2] = [
        ("gemv_dot2", rgsafemath_gemv_dot2),
        ("gemv_dot2_cm", rgsafemath_gemv_dot2_cm),
    ];
    let gemm: [(&str, Gemm); 2] = [
        ("gemm_dot2", rgsafemath_gemm_dot2),
        ("gemm_dot2_cm", rgsafemath_gemm_dot2_cm),
    ];
    let half: [(&str, HalfGemm); 2] = [
        ("gemm_f16", rgsafemath_gemm_f16),
        ("gemm_bf16", rgsafemath_gemm_bf16),
    ];
    // A product without an entry returns before it looks at a buffer.
    for [m, k, _] in SHAPES.into_iter().filter(|[m, ..]| *m > 0) {
        for (name, f) in gemv {
            let buffers = [input(&reals(m * k)), input(&reals(k)), output::<f64>(m)];
            check(name, &buffers, |p| unsafe {
                f(p[0].cast(), m, k, p[1].cast(), p[2].cast())
            });
        }
    }
    for [m, k, n] in SHAPES.into_iter().filter(|[m, _, n]| m * n > 0) {
        let (a, b) = (input(&reals(m * k)), input(&reals(k * n)));
        let out = output::<f64>(m * n);
        for (name, f) in gemm {
            let buffers = [a.clone(), b.clone(), out.clone()];
            check(name, &buffers, |p| unsafe {
                f(p[0].cast(), p[1].cast(), m, k, n, p[2].cast())
            });
        }
        for (name, f) in half {
            let buffers = [input(&halves(m * k)), input(&halves(k * n)), out.clone()];
            check(name, &buffers, |p| unsafe {
                f(p[0].cast(), p[1].cast(), m, k, n, p[2].cast())
            });
        }
        type Ozaki = unsafe extern "C" fn(
            *const f64,
            *const f64,
            usize,
            usize,
            usize,
            *mut f64,
            *mut f64,
        ) -> i32;
        let ozaki: [(&str, Ozaki); 2] = [
            ("ozaki2_gemm", rgsafemath_ozaki2_gemm),
            ("ozaki2_gemm_cm", rgsafemath_ozaki2_gemm_cm),
        ];
        for (name, f) in ozaki {
            let buffers = [a.clone(), b.clone(), out.clone(), out.clone().or_null()];
            check(name, &buffers, |p| unsafe {
                f(p[0].cast(), p[1].cast(), m, k, n, p[2].cast(), p[3].cast())
            });
        }
    }
    for [rows, cols, _] in SHAPES {
        let (x, y) = (input(&reals(rows * cols)), input(&reals(rows * cols)));
        let out = output::<f64>(rows);
        check("blue_norm2_rows", &[x.clone(), out.clone()], |p| unsafe {
            rgsafemath_blue_norm2_rows(p[0].cast(), rows, cols, p[1].cast())
        });
        check(
            "dot2_rows",
            &[x.clone(), y.clone(), out.clone()],
            |p| unsafe { rgsafemath_dot2_rows(p[0].cast(), p[1].cast(), rows, cols, p[2].cast()) },
        );
        check("repro_dot_rows", &[x.clone(), y, out.clone()], |p| unsafe {
            rgsafemath_repro_dot_rows(p[0].cast(), p[1].cast(), rows, cols, p[2].cast())
        });
        check("sum2_rows", &[x.clone(), out.clone()], |p| unsafe {
            rgsafemath_sum2_rows(p[0].cast(), rows, cols, p[1].cast())
        });
        check("mean2_rows", &[x.clone(), out.clone()], |p| unsafe {
            rgsafemath_mean2_rows(p[0].cast(), rows, cols, p[1].cast())
        });
        check("log_sum_exp_rows", &[x.clone(), out], |p| unsafe {
            rgsafemath_log_sum_exp_rows(p[0].cast(), rows, cols, p[1].cast())
        });
        check(
            "log_softmax_rows",
            &[x, output::<f64>(rows * cols)],
            |p| unsafe { rgsafemath_log_softmax_rows(p[0].cast(), rows, cols, p[1].cast()) },
        );
    }
}

#[test]
fn plain_products() {
    for [m, k, n] in SHAPES.into_iter().filter(|[m, _, n]| m * n > 0) {
        for flags in 0..4 {
            let (trans_a, trans_b) = (flags & 1, flags >> 1);
            let (lda, ldb) = ([m, k][trans_a].max(1), [k, n][trans_b].max(1));
            let buffers = [
                input(&reals(m * k)),
                input(&reals(k * n)),
                change(&reals(m * n)),
            ];
            check("gemm_plain", &buffers, |p| unsafe {
                let (a, b, c) = (p[0].cast(), p[1].cast(), p[2].cast());
                let (trans_a, trans_b) = (trans_a as u32, trans_b as u32);
                rgsafemath_gemm_plain(trans_a, trans_b, m, n, k, 0.5, a, lda, b, ldb, 2.0, c, m)
            });
        }
    }
}

#[test]
fn exact_products() {
    type Residual = unsafe extern "C" fn(
        *const f64,
        *const f64,
        *const f64,
        usize,
        usize,
        usize,
        *mut f64,
    ) -> i32;
    type Product =
        unsafe extern "C" fn(*const f64, *const f64, usize, usize, usize, u32, *mut f64) -> i32;
    let residuals: [(&str, Residual); 2] = [
        ("gemm_exact_residual", rgsafemath_gemm_exact_residual),
        ("gemm_exact_residual_cm", rgsafemath_gemm_exact_residual_cm),
    ];
    let products: [(&str, Product); 2] = [
        ("exact_gemm", rgsafemath_exact_gemm),
        ("exact_gemm_cm", rgsafemath_exact_gemm_cm),
    ];
    for [m, k, n] in SHAPES {
        // The second set of factors has too wide a range for a product of residues.
        for wide in [1.0, 1e290] {
            let (mut a, mut b) = (reals(m * k), reals(k * n));
            a.iter_mut().step_by(5).for_each(|x| *x *= wide);
            b.iter_mut().step_by(7).for_each(|x| *x /= wide);
            let c = reals(m * n);
            let out = output::<f64>(m * n);
            for (name, f) in residuals {
                let call = |p: &[*mut u8]| unsafe {
                    f(p[0].cast(), p[1].cast(), p[2].cast(), m, k, n, p[3].cast())
                };
                let buffers = [input(&a), input(&b), input(&c), out.clone()];
                check(name, &buffers, call);
                // A value that is not finite in one of the inputs.
                for i in 0..3 {
                    let mut inputs = [a.clone(), b.clone(), c.clone()];
                    let Some(last) = inputs[i].last_mut() else {
                        continue;
                    };
                    *last = f64::NAN;
                    let [a, b, c] = inputs.map(|values| input(&values));
                    let buffers = [a, b, c, out.clone()];
                    check_error(name, RGSAFEMATH_ERR_INVALID_ARG, &buffers, call);
                }
            }
            for (name, f) in products {
                for backend in 0..5 {
                    let call = |p: &[*mut u8]| unsafe {
                        f(p[0].cast(), p[1].cast(), m, k, n, backend, p[2].cast())
                    };
                    check(name, &[input(&a), input(&b), out.clone()], call);
                    for i in 0..2 {
                        let mut inputs = [a.clone(), b.clone()];
                        let Some(last) = inputs[i].last_mut() else {
                            continue;
                        };
                        *last = f64::INFINITY;
                        let [a, b] = inputs.map(|values| input(&values));
                        let buffers = [a, b, out.clone()];
                        check_error(name, RGSAFEMATH_ERR_INVALID_ARG, &buffers, call);
                    }
                }
            }
        }
    }
}

#[test]
fn integer_products_and_residues() {
    for [m, k, n] in SHAPES {
        let integers =
            |len: usize| -> Vec<i64> { (0..len as i64).map(|i| i * i * 977 - 40_000).collect() };
        for mode in 0..6 {
            let buffers = [
                input(&integers(m * k)),
                input(&integers(k * n)),
                output::<i64>(m * n),
                output::<u64>(m * n),
                output::<usize>(1),
            ];
            check("centered_crt_gemm_i64", &buffers, |p| unsafe {
                rgsafemath_centered_crt_gemm_i64(
                    p[0].cast(),
                    p[1].cast(),
                    m,
                    k,
                    n,
                    mode,
                    p[2].cast(),
                    p[3].cast(),
                    p[4].cast(),
                )
            });
        }
        let (a, b) = (reals(m * k), reals(k * n));
        for low_byte in [0, 1] {
            // The call without buffers tells the number of channels.
            let (mut channels, mut exponent, mut covered) = (0, 0, 0);
            let status = unsafe {
                rgsafemath_output_lattice_pack_residues(
                    a.as_ptr(),
                    b.as_ptr(),
                    m,
                    k,
                    n,
                    low_byte,
                    null_mut(),
                    0,
                    null_mut(),
                    0,
                    &mut channels,
                    &mut exponent,
                    &mut covered,
                )
            };
            assert_eq!((status, covered), (RGSAFEMATH_OK, 1));
            let len = channels * m * n;
            let (mut packed, mut moduli) = (vec![0_u8; len], vec![0_u16; channels]);
            let buffers = [
                input(&a),
                input(&b),
                output::<u8>(len).or_null(),
                output::<u16>(channels).or_null(),
                output::<usize>(1),
                output::<i32>(1).or_null(),
                output::<i32>(1).or_null(),
            ];
            check("output_lattice_pack_residues", &buffers, |p| unsafe {
                rgsafemath_output_lattice_pack_residues(
                    p[0].cast(),
                    p[1].cast(),
                    m,
                    k,
                    n,
                    low_byte,
                    p[2].cast(),
                    len,
                    p[3].cast(),
                    channels,
                    p[4].cast(),
                    p[5].cast(),
                    p[6].cast(),
                )
            });
            let status = unsafe {
                rgsafemath_output_lattice_pack_residues(
                    a.as_ptr(),
                    b.as_ptr(),
                    m,
                    k,
                    n,
                    low_byte,
                    packed.as_mut_ptr(),
                    len,
                    moduli.as_mut_ptr(),
                    channels,
                    &mut channels,
                    null_mut(),
                    null_mut(),
                )
            };
            assert_eq!(status, RGSAFEMATH_OK);
            let buffers = [input(&moduli), input(&packed), output::<f64>(m * n)];
            check("output_lattice_finalize", &buffers, |p| unsafe {
                rgsafemath_output_lattice_finalize_from_residues(
                    p[0].cast(),
                    channels,
                    p[1].cast(),
                    m,
                    n,
                    exponent,
                    p[2].cast(),
                )
            });
        }
    }
    for n in lengths() {
        let residues: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
        for modulus in [251, 256] {
            let buffers = [change(&residues), input(&residues)];
            check_void("output_lattice_mod_add_inplace", &buffers, |p| unsafe {
                rgsafemath_output_lattice_mod_add_inplace(p[0], p[1], n, modulus);
            });
        }
    }
    for [rows, cols, _] in SHAPES {
        if cols == 0 {
            continue;
        }
        type Gram<T> = unsafe extern "C" fn(*const u16, usize, usize, *mut T, *mut T) -> i32;
        let integer: [(&str, Gram<u64>); 2] = [
            ("gram_upper_u64", rgsafemath_gram_upper_u64),
            ("gram_upper_ozaki_ii", rgsafemath_gram_upper_ozaki_ii),
        ];
        let buffers = [
            input(&halves(rows * cols)),
            output::<u64>(cols * cols),
            output::<u64>(cols),
        ];
        for (name, f) in integer {
            check(name, &buffers, |p| unsafe {
                f(p[0].cast(), rows, cols, p[1].cast(), p[2].cast())
            });
        }
        check("gram_upper_f64_simd", &buffers, |p| unsafe {
            rgsafemath_gram_upper_f64_simd(p[0].cast(), rows, cols, p[1].cast(), p[2].cast())
        });
    }
}

#[test]
fn sparse_residuals() {
    for [rows, cols, rhs] in SHAPES {
        if rows * rhs == 0 {
            continue;
        }
        let per_row = cols.min(3);
        let ends: Vec<usize> = (0..=rows).map(|row| row * per_row).collect();
        let nnz = rows * per_row;
        let columns: Vec<usize> = (0..nnz).map(|i| i * 5 % cols.max(1)).collect();
        let r = output::<f64>(rows * rhs);
        let buffers = [
            input(&ends),
            input(&columns),
            input(&reals(nnz)),
            input(&reals(cols * rhs)),
            input(&reals(rows * rhs)),
            r.clone(),
            r.or_null(),
        ];
        check("csr_dot2_residual", &buffers, |p| unsafe {
            rgsafemath_csr_dot2_residual(
                p[0].cast(),
                p[1].cast(),
                p[2].cast(),
                nnz,
                p[3].cast(),
                p[4].cast(),
                rows,
                cols,
                rhs,
                p[5].cast(),
                p[6].cast(),
            )
        });
    }
}

#[test]
fn posteriors() {
    type Posterior = unsafe extern "C" fn(
        *const f64,
        *const f64,
        *const f64,
        *const f64,
        *const f64,
        usize,
        usize,
        f64,
        f64,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut u8,
    ) -> i32;
    type Refinement = unsafe extern "C" fn(
        *const f64,
        *const f64,
        *const f64,
        *const f64,
        *const f64,
        f64,
        f64,
        usize,
        usize,
        usize,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut usize,
        *mut usize,
        *mut i32,
    ) -> i32;
    let posteriors: [(&str, Posterior); 2] = [
        ("goal_cert_gp_posterior", rgsafemath_goal_cert_gp_posterior),
        (
            "goal_cert_gp_posterior_cm",
            rgsafemath_goal_cert_gp_posterior_cm,
        ),
    ];
    let refinements: [(&str, Refinement); 2] = [
        ("goal_cert_pcg_refine", rgsafemath_goal_cert_pcg_refine),
        (
            "goal_cert_pcg_refine_cm",
            rgsafemath_goal_cert_pcg_refine_cm,
        ),
    ];
    for (n, rhs) in [(1, 2), (3, 2), (5, 4), (9, 3)] {
        let q = rhs - 1;
        let bound = || output::<f64>(q);
        let matrix = input(&symmetric(n));
        let (noise, prior) = (input(&vec![0.25; n]), input(&vec![2.0; q]));
        let b = input(&reals(n * rhs));
        for (name, f) in posteriors {
            let buffers = [
                matrix.clone(),
                b.clone(),
                input(&vec![0.125; n * rhs]),
                noise.clone(),
                prior.clone(),
                bound(),
                bound(),
                bound(),
                bound(),
                bound(),
                output::<u8>(q).or_null(),
            ];
            check(name, &buffers, |p| unsafe {
                f(
                    p[0].cast(),
                    p[1].cast(),
                    p[2].cast(),
                    p[3].cast(),
                    p[4].cast(),
                    n,
                    rhs,
                    1e-3,
                    1e-3,
                    p[5].cast(),
                    p[6].cast(),
                    p[7].cast(),
                    p[8].cast(),
                    p[9].cast(),
                    p[10],
                )
            });
        }
        for (name, f) in refinements {
            let buffers = [
                matrix.clone(),
                noise.clone(),
                input(&diagonal(n, |_| (n as f64 + 1.0).sqrt())),
                b.clone(),
                prior.clone(),
                bound(),
                bound(),
                bound(),
                bound(),
                bound(),
                output::<usize>(1),
                output::<usize>(1),
                output::<i32>(1),
            ];
            check(name, &buffers, |p| unsafe {
                f(
                    p[0].cast(),
                    p[1].cast(),
                    p[2].cast(),
                    p[3].cast(),
                    p[4].cast(),
                    1e-3,
                    1e-3,
                    4,
                    n,
                    rhs,
                    p[5].cast(),
                    p[6].cast(),
                    p[7].cast(),
                    p[8].cast(),
                    p[9].cast(),
                    p[10].cast(),
                    p[11].cast(),
                    p[12].cast(),
                )
            });
        }
    }
}

#[test]
fn small_factorizations() {
    for (m, n) in [(1, 1), (4, 3), (3, 4), (9, 9), (17, 2)] {
        type Ruiz =
            unsafe extern "C" fn(*mut f64, usize, usize, usize, f64, *mut f64, *mut f64) -> i32;
        let ruiz: [(&str, Ruiz); 2] = [
            ("ruiz_equilibrate", rgsafemath_ruiz_equilibrate),
            ("ruiz_equilibrate_cm", rgsafemath_ruiz_equilibrate_cm),
        ];
        for (name, f) in ruiz {
            let buffers = [change(&reals(m * n)), output::<f64>(m), output::<f64>(n)];
            check(name, &buffers, |p| unsafe {
                f(p[0].cast(), m, n, 5, 1e-3, p[1].cast(), p[2].cast())
            });
        }
        let buffers = [
            input(&reals(m * n)),
            input(&reals(m * 2)),
            output::<f64>(n.min(2)),
        ];
        check("subspace_angles_rad", &buffers, |p| unsafe {
            rgsafemath_subspace_angles_rad(p[0].cast(), p[1].cast(), m, n, 2, p[2].cast())
        });
        check_any(
            "mgs2_reorthogonalize",
            NOTHING,
            &[change(&reals(m * n))],
            &|p| unsafe { rgsafemath_mgs2_reorthogonalize(p[0].cast(), m, n) as u64 },
        );
    }
}

#[test]
fn symmetric_eigenproblems() {
    let one = || output::<f64>(1);
    let count = || output::<usize>(1);
    for (n, m) in [(0, 0), (1, 1), (4, 2), (6, 6), (10, 3)] {
        let a = input(&diagonal(n, |i| i as f64 + 1.0));
        let b = input(&diagonal(n, |_| 1.0));
        let values: Vec<f64> = (1..=m).map(|i| i as f64).collect();
        let vectors = unit_vectors(n, m);
        type Residual = unsafe extern "C" fn(
            *const f64,
            *const f64,
            *const f64,
            *const f64,
            usize,
            usize,
            *mut f64,
        ) -> i32;
        let residuals: [(&str, Residual); 2] = [
            ("sym_gev_exact_residual", rgsafemath_sym_gev_exact_residual),
            (
                "sym_gev_exact_residual_cm",
                rgsafemath_sym_gev_exact_residual_cm,
            ),
        ];
        for (name, f) in residuals {
            let buffers = [
                a.clone(),
                b.clone(),
                input(&reals(n * m)),
                input(&values),
                output::<f64>(n * m),
            ];
            check(name, &buffers, |p| unsafe {
                f(
                    p[0].cast(),
                    p[1].cast(),
                    p[2].cast(),
                    p[3].cast(),
                    n,
                    m,
                    p[4].cast(),
                )
            });
        }
        if n == 0 {
            continue;
        }
        let buffers = [a.clone(), b.clone(), input(&reals(n)), one(), one(), one()];
        check("sym_gev_exact_rayleigh", &buffers, |p| unsafe {
            rgsafemath_sym_gev_exact_rayleigh(
                p[0].cast(),
                p[1].cast(),
                p[2].cast(),
                n,
                p[3].cast(),
                p[4].cast(),
                p[5].cast(),
            )
        });
        let buffers = [b.clone(), change(&vectors), one()];
        check("sym_gev_b_orthonormalize_cm", &buffers, |p| unsafe {
            rgsafemath_sym_gev_b_orthonormalize_cm(p[0].cast(), p[1].cast(), n, m, p[2].cast())
        });
        let bounds = || output::<f64>(m).or_null();
        let buffers = [
            a.clone(),
            b.clone(),
            change(&vectors),
            change(&values),
            bounds(),
            bounds(),
            one().or_null(),
            count().or_null(),
        ];
        check("sym_gev_subset_refine_cm", &buffers, |p| unsafe {
            rgsafemath_sym_gev_subset_refine_cm(
                p[0].cast(),
                p[1].cast(),
                p[2].cast(),
                p[3].cast(),
                n,
                m,
                3,
                1e-12,
                p[4].cast(),
                p[5].cast(),
                p[6].cast(),
                p[7].cast(),
            )
        });
        if n % 2 == 0 {
            let half = n / 2;
            let unit = input(&diagonal(half, |_| 1.0));
            let buffers = [
                a.clone(),
                unit.clone(),
                unit,
                input(&vec![1.0; half]),
                change(&vectors),
                change(&values),
                bounds(),
                bounds(),
                one().or_null(),
                count().or_null(),
            ];
            check("sym_gev_subset_refine_block2_cm", &buffers, |p| unsafe {
                rgsafemath_sym_gev_subset_refine_block2_cm(
                    p[0].cast(),
                    p[1].cast(),
                    p[2].cast(),
                    p[3].cast(),
                    p[4].cast(),
                    p[5].cast(),
                    half,
                    m,
                    3,
                    1e-12,
                    p[6].cast(),
                    p[7].cast(),
                    p[8].cast(),
                    p[9].cast(),
                )
            });
        }
        let all: Vec<f64> = (1..=n).map(|i| i as f64).collect();
        let bounds = || output::<f64>(n).or_null();
        let buffers = [
            a.clone(),
            b.clone(),
            change(&unit_vectors(n, n)),
            change(&all),
            bounds(),
            bounds(),
            one().or_null(),
            count().or_null(),
        ];
        check("ogita_aishima_sygev_refine_cm", &buffers, |p| unsafe {
            rgsafemath_ogita_aishima_sygev_refine_cm(
                p[0].cast(),
                p[1].cast(),
                p[2].cast(),
                p[3].cast(),
                n,
                3,
                1e-12,
                p[4].cast(),
                p[5].cast(),
                p[6].cast(),
                p[7].cast(),
            )
        });
        let buffers = [
            a,
            input(&reals(n * m)),
            change(&vec![0.0; n * m]),
            one().or_null(),
            count().or_null(),
        ];
        check("spd_solve_refine_cm", &buffers, |p| unsafe {
            rgsafemath_spd_solve_refine_cm(
                p[0].cast(),
                p[1].cast(),
                p[2].cast(),
                n,
                m,
                20,
                1e-10,
                p[3].cast(),
                p[4].cast(),
            )
        });
    }
}

#[test]
fn cholesky_factors() {
    type Solve =
        unsafe extern "C" fn(*const RgsafemathSpdFactor, *const f64, *mut f64, usize, i32) -> i32;
    let solves: [(&str, Solve); 3] = [
        ("spd_factor_forward", rgsafemath_spd_factor_forward),
        ("spd_factor_backward", rgsafemath_spd_factor_backward),
        ("spd_factor_solve", rgsafemath_spd_factor_solve),
    ];
    for n in [0, 1, 2, 7, 8, 9, 31, 64, 70] {
        for order in [0, 1] {
            let a = symmetric(n);
            // A handle has another address in each run. The factor is copied and freed at once.
            let buffers = [input(&a), input(&[0.0, 1.0]), output::<f64>(n * n)];
            check("spd_factor_new", &buffers, |p| {
                let mut factor = null_mut();
                let (none, no_value) = (null_mut(), null_mut());
                let (a, shifts) = (p[0].cast(), p[1].cast());
                let status = unsafe {
                    rgsafemath_spd_factor_new(a, n, order, shifts, 2, &mut factor, none, no_value)
                };
                if status != RGSAFEMATH_OK {
                    assert!(factor.is_null());
                    return status;
                }
                let status = unsafe { rgsafemath_spd_factor_lower(factor, p[2].cast(), order) };
                unsafe { rgsafemath_spd_factor_free(factor) };
                status
            });
            // All entries are positive, so each triangle of them is a factor.
            let packed = n * (n + 1) / 2;
            let buffers = [input(&a), output::<f64>(n * n)];
            check("spd_factor_from_lower", &buffers, |p| {
                let (mut factor, none) = (null_mut(), null_mut());
                let status = unsafe {
                    let l = p[0].cast();
                    rgsafemath_spd_factor_from_lower(l, n, order, &mut factor, none, null_mut())
                };
                if status != RGSAFEMATH_OK {
                    assert!(factor.is_null());
                    return status;
                }
                let status = unsafe { rgsafemath_spd_factor_lower(factor, p[1].cast(), order) };
                unsafe { rgsafemath_spd_factor_free(factor) };
                status
            });
            let buffers = [input(&a[..packed]), output::<f64>(packed)];
            check("spd_factor_from_lower_packed", &buffers, |p| {
                let (mut factor, none) = (null_mut(), null_mut());
                let status = unsafe {
                    let l = p[0].cast();
                    rgsafemath_spd_factor_from_lower_packed(l, n, &mut factor, none, null_mut())
                };
                if status != RGSAFEMATH_OK {
                    assert!(factor.is_null());
                    return status;
                }
                let status = unsafe { rgsafemath_spd_factor_lower_packed(factor, p[1].cast()) };
                unsafe { rgsafemath_spd_factor_free(factor) };
                status
            });
            check(
                "proves_positive_definite",
                &[input(&a), output::<i32>(1)],
                |p| unsafe {
                    rgsafemath_proves_positive_definite(p[0].cast(), n, order, 0.5, p[1].cast())
                },
            );
            let floor = vec![0.1; n];
            check(
                "proves_noise_floor",
                &[input(&a), input(&floor), output::<i32>(1)],
                |p| unsafe {
                    rgsafemath_proves_noise_floor(p[0].cast(), n, order, p[1].cast(), p[2].cast())
                },
            );
            let mut factor = null_mut();
            let (none, no_value) = (null_mut(), null_mut());
            let status = unsafe {
                rgsafemath_spd_factor_new(
                    a.as_ptr(),
                    n,
                    order,
                    null(),
                    0,
                    &mut factor,
                    none,
                    no_value,
                )
            };
            assert_eq!(status, RGSAFEMATH_OK);
            let square = [output::<f64>(n * n)];
            check("spd_factor_inverse", &square, |p| unsafe {
                rgsafemath_spd_factor_inverse(factor, p[0].cast())
            });
            for rhs in [0, 1, 3, 9] {
                let buffers = [input(&reals(n * rhs)), output::<f64>(n * rhs).over_inputs()];
                for (name, f) in solves {
                    check(name, &buffers, |p| unsafe {
                        f(factor, p[0].cast(), p[1].cast(), rhs, order)
                    });
                }
            }
            unsafe { rgsafemath_spd_factor_free(factor) };
        }
    }
    // The second pivot is negative.
    let buffers = [
        output::<*mut RgsafemathSpdFactor>(1),
        output::<usize>(1).or_null(),
        output::<f64>(1).or_null(),
        input(&[1.0, 2.0, 2.0, 1.0]),
        input(&[0.0, 0.5]),
    ];
    let status = check_any("spd_factor_new", STATUS, &buffers, &|p| unsafe {
        let handle = p[0].cast::<usize>();
        let usable = !handle.is_null() && handle.is_aligned();
        let before = if usable { handle.read() } else { 0 };
        let (a, shifts) = (p[3].cast(), p[4].cast());
        let (column, value) = (p[1].cast(), p[2].cast());
        let status = rgsafemath_spd_factor_new(a, 2, 0, shifts, 2, p[0].cast(), column, value);
        if usable {
            // The handle is null after every error. The old bytes take its place again.
            assert_eq!(handle.read(), 0);
            handle.write(before);
        }
        status as u64
    });
    assert_eq!(status, RGSAFEMATH_ERR_PIVOT as u64);
}

#[test]
fn tensors() {
    let tensor = |data: *mut u8, shape: *mut u8, ndim: i32, code: u8, bits: u8| DLTensor {
        data: data.cast(),
        device: DLDevice {
            device_type: K_DL_CPU,
            device_id: 0,
        },
        ndim,
        dtype: DLDataType {
            code,
            bits,
            lanes: 1,
        },
        shape: shape.cast(),
        strides: null_mut(),
        byte_offset: 0,
    };
    type Reduce = unsafe extern "C" fn(*const DLTensor, *mut f64) -> i32;
    type Dot = unsafe extern "C" fn(*const DLTensor, *const DLTensor, *mut f64) -> i32;
    let reductions: [(&str, Reduce); 2] = [
        ("dlpack_sum2", rgsafemath_dlpack_sum2),
        ("dlpack_repro_sum", rgsafemath_dlpack_repro_sum),
    ];
    let dots: [(&str, Dot); 2] = [
        ("dlpack_dot2", rgsafemath_dlpack_dot2),
        ("dlpack_repro_dot", rgsafemath_dlpack_repro_dot),
    ];
    for n in lengths() {
        let singles: Vec<f32> = reals(n).iter().map(|&x| x as f32).collect();
        let kinds = [
            (K_DL_FLOAT, 64, input(&reals(n))),
            (K_DL_FLOAT, 32, input(&singles)),
            (K_DL_FLOAT, 16, input(&halves(n))),
            (K_DL_BFLOAT, 16, input(&halves(n))),
        ];
        let shape = input(&[n as i64]);
        for (code, bits, values) in kinds {
            for (name, f) in reductions {
                let buffers = [values.clone(), shape.clone(), output::<f64>(1)];
                check(name, &buffers, |p| {
                    let t = tensor(p[0], p[1], 1, code, bits);
                    unsafe { f(&t, p[2].cast()) }
                });
            }
            for (name, f) in dots {
                let buffers = [
                    values.clone(),
                    values.clone(),
                    shape.clone(),
                    output::<f64>(1),
                ];
                check(name, &buffers, |p| {
                    let (x, y) = (
                        tensor(p[0], p[2], 1, code, bits),
                        tensor(p[1], p[2], 1, code, bits),
                    );
                    unsafe { f(&x, &y, p[3].cast()) }
                });
            }
        }
    }
    for [m, k, n] in SHAPES {
        if m * n == 0 {
            continue;
        }
        let shape = |rows: usize, cols: usize| input(&[rows as i64, cols as i64]);
        let buffers = [
            input(&reals(m * k)),
            shape(m, k),
            input(&reals(k * n)),
            shape(k, n),
            output::<f64>(m * n),
            output::<f64>(m * n).or_null(),
        ];
        check("dlpack_ozaki2_gemm", &buffers, |p| {
            let a = tensor(p[0], p[1], 2, K_DL_FLOAT, 64);
            let b = tensor(p[2], p[3], 2, K_DL_FLOAT, 64);
            unsafe { rgsafemath_dlpack_ozaki2_gemm(&a, &b, p[4].cast(), p[5].cast()) }
        });
    }
}

#[test]
fn hardware_topology() {
    let place = [output::<RgsafemathHardwareTopology>(1)];
    check("hardware_topology", &place, |p| unsafe {
        let status = rgsafemath_hardware_topology(p[0].cast());
        if status == RGSAFEMATH_OK {
            // Bytes between the fields have no value.
            ptr::write_bytes(p[0], 0, size_of::<RgsafemathHardwareTopology>());
        }
        status
    });
}

/// Bytes of a grid layout: the dimension, the order and the vector, the extents, and the tiles.
fn layout(dim: u64, order: u64, vector: u64, extent: [u64; 3], tile: u64) -> [u64; 8] {
    let [x, y, z] = extent;
    [dim | order << 32, vector, x, y, z, tile, tile, tile]
}

#[test]
fn grids() {
    for dim in [2, 3] {
        for order in 0..5 {
            for vector in 0..3 {
                for (extent, tile) in [([5, 7, 3], 0), ([9, 9, 9], 0), ([8, 8, 8], 4)] {
                    grid(&layout(dim, order, vector, extent, tile), vector, extent);
                }
            }
        }
    }
}

fn grid(layout: &[u64; 8], vector: u64, extent: [u64; 3]) {
    let len = unsafe { rgsafemath_grid_scalars(layout.as_ptr().cast()) };
    if len == 0 {
        return;
    }
    let dim = layout[0] as u32 as usize;
    let cells: u64 = extent[..dim].iter().product();
    // A vector has three components in a grid of two dimensions too.
    let components = if vector == 0 { 1 } else { 3 };
    let layout = input(layout);
    let rows = reals(cells as usize * components);
    let buffers = [layout.clone(), input(&rows), output::<f64>(len)];
    check("grid_from_row_major", &buffers, |p| unsafe {
        rgsafemath_grid_from_row_major(p[0].cast(), p[1].cast(), rows.len(), p[2].cast(), len)
    });
    let stored = input(&reals(len));
    let buffers = [layout.clone(), stored.clone(), output::<f64>(rows.len())];
    check("grid_to_row_major", &buffers, |p| unsafe {
        rgsafemath_grid_to_row_major(p[0].cast(), p[1].cast(), len, p[2].cast(), rows.len())
    });
    check(
        "grid_index",
        &[layout.clone(), output::<u64>(1)],
        |p| unsafe { rgsafemath_grid_index(p[0].cast(), 1, 2, 0, p[1].cast()) },
    );
    check(
        "grid_cell",
        &[layout.clone(), output::<u64>(3)],
        |p| unsafe { rgsafemath_grid_cell(p[0].cast(), 3, p[1].cast()) },
    );
    for boundary in [0, 1] {
        let table =
            unsafe { rgsafemath_grid_neighbors_new(layout.contents.as_ptr().cast(), boundary) };
        let buffers = [layout.clone(), stored.clone(), output::<f64>(len)];
        for parallel in [0, 1] {
            check("grid_stencil", &buffers, |p| unsafe {
                rgsafemath_grid_stencil(
                    p[0].cast(),
                    p[1].cast(),
                    p[2].cast(),
                    len,
                    boundary,
                    parallel,
                )
            });
        }
        for body in 0..12 {
            for (memory, threads, steps) in [(0, 0, 0), (1, 1, 1), (2, 0, 3), (2, 1, 2)] {
                // Body and memory, threads and prefetch, chunk, threshold, table and steps.
                let options = [body | memory << 32, threads | 256 << 32, 16, 0, steps << 32];
                stencils(&buffers, table, len, boundary, &options);
            }
        }
        unsafe { rgsafemath_grid_neighbors_free(table) };
    }
}

/// Both stencils with options, unless the layout has no such body.
fn stencils(
    buffers: &[Buffer; 3],
    table: *mut rgsafemath_grid_neighbors_t,
    len: usize,
    boundary: u32,
    options: &[u64; 5],
) {
    let [layout, src, dst] = buffers.clone();
    let options = input(options).or_null();
    let with = |p: &[*mut u8]| unsafe {
        rgsafemath_grid_stencil_with(
            p[0].cast(),
            p[1].cast(),
            p[2].cast(),
            len,
            boundary,
            p[3].cast(),
        )
    };
    let buffers = [layout, src.clone(), dst.clone(), options.clone()];
    if run(&buffers, Side::End, &|p| with(p) as u64, |_| {}).0 == 0 {
        check("grid_stencil_with", &buffers, with);
    }
    if table.is_null() {
        return;
    }
    let prepared = |p: &[*mut u8]| unsafe {
        rgsafemath_grid_neighbors_stencil(table, p[0].cast(), p[1].cast(), len, p[2].cast())
    };
    let buffers = [src, dst, options];
    if run(&buffers, Side::End, &|p| prepared(p) as u64, |_| {}).0 == 0 {
        check("grid_neighbors_stencil", &buffers, prepared);
    }
}

/// Rounding, accumulation, blocking, instruction set, prefetch and streaming of binary128.
fn binary128_options() -> impl Iterator<Item = Binary128Opts> {
    (0..6 * 3 * 3 * 2).map(|code: u32| Binary128Opts {
        arith: code / 6 % 3,
        accumulate: code / 18 % 3,
        block: code / 54 % 2,
        threads: 1 + code % 2,
        tier: code % 6,
        prefetch: code / 6 % 2,
        streaming: code / 18 % 2,
        share: 1,
    })
}

#[test]
fn binary128_slices() {
    type Pair = unsafe extern "C" fn(
        *const Binary128,
        *const Binary128,
        *mut Binary128,
        usize,
        *const Binary128Opts,
    ) -> i32;
    let pairs: [(&str, Pair); 4] = [
        ("binary128_add_slice", rgsafemath_binary128_add_slice),
        ("binary128_sub_slice", rgsafemath_binary128_sub_slice),
        ("binary128_mul_slice", rgsafemath_binary128_mul_slice),
        ("binary128_div_slice", rgsafemath_binary128_div_slice),
    ];
    for options in binary128_options().filter(|o| o.accumulate == 0) {
        let options = input(&[options]).or_null();
        for n in (0..=18).chain([31, 33, 65]) {
            let (a, b, c) = (
                input(&quads(n)),
                input(&quads(n + 1)[1..]),
                input(&quads(n + 2)[2..]),
            );
            let out = output::<Binary128>(n).over_inputs();
            for (name, f) in pairs {
                let buffers = [a.clone(), b.clone(), out.clone(), options.clone()];
                check(name, &buffers, |p| unsafe {
                    f(p[0].cast(), p[1].cast(), p[2].cast(), n, p[3].cast())
                });
            }
            let buffers = [a.clone(), out.clone(), options.clone()];
            check("binary128_sqrt_slice", &buffers, |p| unsafe {
                rgsafemath_binary128_sqrt_slice(p[0].cast(), p[1].cast(), n, p[2].cast())
            });
            let buffers = [a, b, c, out, options.clone()];
            check("binary128_fma_slice", &buffers, |p| unsafe {
                rgsafemath_binary128_fma_slice(
                    p[0].cast(),
                    p[1].cast(),
                    p[2].cast(),
                    p[3].cast(),
                    n,
                    p[4].cast(),
                )
            });
        }
    }
}

#[test]
fn binary128_reductions() {
    let one = || output::<Binary128>(1);
    for options in binary128_options() {
        let options = input(&[options]).or_null();
        for n in (0..=18).chain([31, 33, 65, 130]) {
            let (x, y) = (input(&quads(n)), input(&quads(n + 1)[1..]));
            let buffers = [x.clone(), options.clone(), one()];
            check("binary128_sum", &buffers, |p| unsafe {
                rgsafemath_binary128_sum(p[0].cast(), n, p[1].cast(), p[2].cast())
            });
            check("binary128_norm2", &buffers, |p| unsafe {
                rgsafemath_binary128_norm2(p[0].cast(), n, p[1].cast(), p[2].cast())
            });
            let buffers = [x, y, options.clone(), one()];
            check("binary128_dot", &buffers, |p| unsafe {
                rgsafemath_binary128_dot(p[0].cast(), p[1].cast(), n, p[2].cast(), p[3].cast())
            });
        }
    }
}

#[test]
fn binary128_products() {
    for options in binary128_options() {
        let options = input(&[options]).or_null();
        for [m, k, n] in SHAPES {
            let (a, b) = (input(&quads(m * k)), input(&quads(k * n)));
            let buffers = [
                a.clone(),
                input(&quads(k)),
                output::<Binary128>(m),
                options.clone(),
            ];
            check("binary128_gemv", &buffers, |p| unsafe {
                rgsafemath_binary128_gemv(p[0].cast(), m, k, p[1].cast(), p[2].cast(), p[3].cast())
            });
            let buffers = [a, b, output::<Binary128>(m * n), options.clone()];
            check("binary128_gemm", &buffers, |p| unsafe {
                rgsafemath_binary128_gemm(
                    p[0].cast(),
                    p[1].cast(),
                    p[2].cast(),
                    m,
                    n,
                    k,
                    p[3].cast(),
                )
            });
        }
    }
}

#[test]
fn binary128_values() {
    let (x, one) = (
        || input(&[Binary128::from_f64(41.5)]),
        || output::<Binary128>(1).over_inputs(),
    );
    type Pair = unsafe extern "C" fn(*const Binary128, *const Binary128, *mut Binary128) -> i32;
    let pairs: [(&str, Pair); 4] = [
        ("binary128_add", rgsafemath_binary128_add),
        ("binary128_sub", rgsafemath_binary128_sub),
        ("binary128_mul", rgsafemath_binary128_mul),
        ("binary128_div", rgsafemath_binary128_div),
    ];
    for (name, f) in pairs {
        check(name, &[x(), x(), one()], |p| unsafe {
            f(p[0].cast(), p[1].cast(), p[2].cast())
        });
    }
    check("binary128_sqrt", &[x(), one()], |p| unsafe {
        rgsafemath_binary128_sqrt(p[0].cast(), p[1].cast())
    });
    check("binary128_fma", &[x(), x(), x(), one()], |p| unsafe {
        rgsafemath_binary128_fma(p[0].cast(), p[1].cast(), p[2].cast(), p[3].cast())
    });
    check("binary128_from_f64", &[one()], |p| unsafe {
        rgsafemath_binary128_from_f64(1.5, p[0].cast())
    });
    check("binary128_from_f32", &[one()], |p| unsafe {
        rgsafemath_binary128_from_f32(1.5, p[0].cast())
    });
    check("binary128_from_f16", &[one()], |p| unsafe {
        rgsafemath_binary128_from_f16(0x3c01, p[0].cast())
    });
    check("binary128_from_bf16", &[one()], |p| unsafe {
        rgsafemath_binary128_from_bf16(0x3c01, p[0].cast())
    });
    check("binary128_from_i64", &[one()], |p| unsafe {
        rgsafemath_binary128_from_i64(-5, p[0].cast())
    });
    check("binary128_from_u64", &[one()], |p| unsafe {
        rgsafemath_binary128_from_u64(5, p[0].cast())
    });
    check("binary128_from_i128", &[one()], |p| unsafe {
        rgsafemath_binary128_from_i128(5, 7, p[0].cast())
    });
    check("binary128_to_f64", &[x(), output::<f64>(1)], |p| unsafe {
        rgsafemath_binary128_to_f64(p[0].cast(), p[1].cast())
    });
    check("binary128_to_f32", &[x(), output::<f32>(1)], |p| unsafe {
        rgsafemath_binary128_to_f32(p[0].cast(), p[1].cast())
    });
    check("binary128_to_f16", &[x(), output::<u16>(1)], |p| unsafe {
        rgsafemath_binary128_to_f16(p[0].cast(), p[1].cast())
    });
    check("binary128_to_bf16", &[x(), output::<u16>(1)], |p| unsafe {
        rgsafemath_binary128_to_bf16(p[0].cast(), p[1].cast())
    });
    check("binary128_to_i64", &[x(), output::<i64>(1)], |p| unsafe {
        rgsafemath_binary128_to_i64(p[0].cast(), p[1].cast())
    });
    check("binary128_to_u64", &[x(), output::<u64>(1)], |p| unsafe {
        rgsafemath_binary128_to_u64(p[0].cast(), p[1].cast())
    });
    let halves = [x(), output::<u64>(1), output::<u64>(1)];
    check("binary128_to_i128", &halves, |p| unsafe {
        rgsafemath_binary128_to_i128(p[0].cast(), p[1].cast(), p[2].cast())
    });
    // A value without an integer leaves the output as it is.
    let huge = input(&[Binary128::from_f64(1e300)]);
    let buffers = [huge.clone(), output::<i64>(1)];
    check_error(
        "binary128_to_i64",
        RGSAFEMATH_ERR_RANGE,
        &buffers,
        |p| unsafe { rgsafemath_binary128_to_i64(p[0].cast(), p[1].cast()) },
    );
    let buffers = [huge, output::<u64>(1), output::<u64>(1)];
    check_error(
        "binary128_to_i128",
        RGSAFEMATH_ERR_RANGE,
        &buffers,
        |p| unsafe { rgsafemath_binary128_to_i128(p[0].cast(), p[1].cast(), p[2].cast()) },
    );
}

#[test]
fn binary128_texts() {
    type Format = unsafe extern "C" fn(*const Binary128, *mut c_char, usize, *mut usize) -> i32;
    let formats: [(&str, Format); 2] = [
        ("binary128_format_hex", rgsafemath_binary128_format_hex),
        (
            "binary128_format_decimal",
            rgsafemath_binary128_format_decimal,
        ),
    ];
    let value = Binary128::from_f64(-1.0 / 3.0);
    for (name, f) in formats {
        let mut len = 0;
        assert_eq!(unsafe { f(&value, null_mut(), 0, &mut len) }, RGSAFEMATH_OK);
        let count = || output::<usize>(1).or_null();
        let buffers = [input(&[value]), output::<u8>(len + 1), count()];
        // The length is known before the text turns out to have no place.
        alone(name, || {
            let call: Call =
                &|p| unsafe { f(p[0].cast(), p[1].cast(), len + 1, p[2].cast()) as u64 };
            let good = run(&buffers, Side::End, call, |_| {});
            assert_eq!(run(&buffers, Side::Start, call, |_| {}), good);
            assert_eq!((good.0, good.1[1][len]), (0, 0));
            assert_eq!(good.1[2], bytes_of(&[len]));
            for i in [0, 1] {
                assert_eq!(run(&buffers, Side::End, call, |p| p[i] = null_mut()).0, 1);
            }
            let none = run(&buffers, Side::End, call, |p| p[2] = null_mut());
            assert_eq!((none.0, &none.1[1]), (0, &good.1[1]));
            let short: Call = &|p| unsafe { f(p[0].cast(), p[1].cast(), len, p[2].cast()) as u64 };
            let after = run(&buffers, Side::End, short, |_| {});
            assert_eq!(after.0, RGSAFEMATH_ERR_SHAPE as u64);
            assert_eq!(after.1[1], buffers[1].contents);
        });
        // The text gives the value again.
        let mut text = vec![0_u8; len + 1];
        let status = unsafe { f(&value, text.as_mut_ptr().cast(), len + 1, null_mut()) };
        assert_eq!(status, RGSAFEMATH_OK);
        let buffers = [input(&text), output::<Binary128>(1)];
        check("binary128_parse", &buffers, |p| unsafe {
            rgsafemath_binary128_parse(p[0].cast(), p[1].cast())
        });
        let mut back = Binary128::ZERO;
        let status = unsafe { rgsafemath_binary128_parse(text.as_ptr().cast(), &mut back) };
        assert_eq!((status, back), (RGSAFEMATH_OK, value));
    }
}

/// Numbers of a generator with 64 bits of state.
fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let z = (*state ^ (*state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// No text ends the process.
#[test]
fn binary128_parses_any_text() {
    let parts: [&[u8]; 24] = [
        b"0",
        b"1",
        b"9",
        b"5",
        b"00000000",
        b"99999999",
        b".",
        b"e",
        b"E",
        b"p",
        b"P",
        b"0x",
        b"0X",
        b"a",
        b"f",
        b"+",
        b"-",
        b" ",
        b"nan",
        b"inf",
        b"infinity",
        b"\xc3\xa9",
        b"_",
        b"1844674407370955161618446744073709551616",
    ];
    let mut state = 1;
    alone("binary128_parse", || {
        for _ in 0..200_000 {
            let mut text = Vec::new();
            for _ in 0..random(&mut state) % 12 {
                text.extend_from_slice(parts[random(&mut state) as usize % parts.len()]);
            }
            text.push(0);
            let mut out = Binary128::TWO;
            let status = unsafe { rgsafemath_binary128_parse(text.as_ptr().cast(), &mut out) };
            assert!(status == RGSAFEMATH_OK || out == Binary128::TWO);
        }
    });
}

#[test]
fn ordered_states() {
    let new = || rgsafemath_ordered_new(7, 5000, 0);
    let bits = |n: usize| -> Vec<u64> { reals(n).iter().map(|x| x.to_bits()).collect() };
    for n in [0, 1, 2, 3, 31, 64, 100, 1000] {
        let data = bits(n);
        // Each run fills a state of its own and returns a value that names it.
        check_any(
            "ordered_push_span_bits",
            STATUS,
            &[input(&data)],
            &|p| unsafe {
                let state = new();
                let status = rgsafemath_ordered_push_span_bits(state, 9, p[0].cast(), n);
                let size = rgsafemath_ordered_wire_size(state);
                rgsafemath_ordered_free(state);
                if status == 0 {
                    size as u64 + 1000
                } else {
                    status as u64
                }
            },
        );
    }
    let state = new();
    let data = bits(100);
    let status = unsafe { rgsafemath_ordered_push_span_bits(state, 9, data.as_ptr(), 100) };
    assert_eq!(status, 0);
    let len = unsafe { rgsafemath_ordered_wire_size(state) };
    let mut wire = vec![0_u8; len];
    assert_eq!(
        unsafe { rgsafemath_ordered_write_wire(state, wire.as_mut_ptr(), len) },
        0
    );
    check_any("ordered_write_wire", 6, &[output::<u8>(len)], &|p| unsafe {
        rgsafemath_ordered_write_wire(state, p[0], len) as u64
    });
    let from_wire: Call = &|p| unsafe {
        let copy = rgsafemath_ordered_from_wire(p[0], len);
        let size = rgsafemath_ordered_wire_size(copy);
        rgsafemath_ordered_free(copy);
        size as u64
    };
    check_any("ordered_from_wire", NOTHING, &[input(&wire)], from_wire);
    // Missing values give an error, and the place for the sum keeps its contents.
    check_error("ordered_finish_bits", 5, &[output::<u64>(1)], |p| unsafe {
        rgsafemath_ordered_finish_bits(state, p[0].cast())
    });
    let full = rgsafemath_ordered_new(7, 0, 0);
    check("ordered_finish_bits", &[output::<u64>(1)], |p| unsafe {
        rgsafemath_ordered_finish_bits(full, p[0].cast())
    });
    // No bytes end the process, whatever is damaged.
    alone("ordered_from_wire", || {
        let mut random_state = 2;
        for _ in 0..20_000 {
            let mut bytes = wire.clone();
            for _ in 0..random(&mut random_state) % 4 {
                let at = random(&mut random_state) as usize % len;
                bytes[at] = random(&mut random_state) as u8;
            }
            bytes.truncate(random(&mut random_state) as usize % (2 * len));
            let copy = unsafe { rgsafemath_ordered_from_wire(bytes.as_ptr(), bytes.len()) };
            let mut sum = 0;
            unsafe {
                rgsafemath_ordered_finish_bits(copy, &mut sum);
                rgsafemath_ordered_merge(copy, state);
                rgsafemath_ordered_free(copy);
            }
        }
    });
    unsafe {
        rgsafemath_ordered_free(full);
        rgsafemath_ordered_free(state);
    }
}

/// Sizes of zero, small ones, and sizes with products and byte counts that overflow.
const SIZES: [usize; 6] = [0, 1, 3, 1 << 31, 1 << 62, usize::MAX];

/// Calls a function with null pointers for all buffers and with every choice of sizes. It returns
/// one of the codes of the header at once, and never reads or allocates.
fn check_sizes<const N: usize>(name: &'static str, call: impl Fn([usize; N]) -> i32) {
    alone(name, || {
        for code in 0..SIZES.len().pow(N as u32) {
            let mut rest = code;
            let sizes = [(); N].map(|()| {
                let size = SIZES[rest % SIZES.len()];
                rest /= SIZES.len();
                size
            });
            let status = call(sizes);
            assert!((0..=5).contains(&status), "{name} {sizes:?}: {status}");
        }
    });
}

#[test]
fn sizes_without_buffers() {
    let (x, u, w) = (null::<f64>(), null::<u16>(), null::<Binary128>());
    let (out, bits) = (null_mut::<f64>(), null_mut::<u64>());
    let (mut count, mut count2, mut flag) = (0_usize, 0_usize, 0_i32);
    let (count, count2, flag): (*mut usize, *mut usize, *mut i32) =
        (&mut count, &mut count2, &mut flag);
    let (mut slot, mut slot2, mut slot3) = (0.0, 0.0, 0.0);
    let (slot, slot2, slot3): (*mut f64, *mut f64, *mut f64) = (&mut slot, &mut slot2, &mut slot3);
    let mut quad = Binary128::ZERO;
    let quad: *mut Binary128 = &mut quad;
    let none = null();
    unsafe {
        check_sizes("exp_slice", |[n]| rgsafemath_exp_slice(x, out, n));
        check_sizes("log1mexp_slice", |[n]| rgsafemath_log1mexp_slice(x, out, n));
        check_sizes("sigmoid_slice", |[n]| rgsafemath_sigmoid_slice(x, out, n));
        check_sizes("log_sigmoid_slice", |[n]| {
            rgsafemath_log_sigmoid_slice(x, out, n)
        });
        check_sizes("erf_slice_parallel", |[n]| {
            rgsafemath_erf_slice_parallel(x, out, n)
        });
        check_sizes("gemv_dot2", |[m, k]| rgsafemath_gemv_dot2(x, m, k, x, out));
        check_sizes("gemv_dot2_cm", |[m, k]| {
            rgsafemath_gemv_dot2_cm(x, m, k, x, out)
        });
        check_sizes("gemm_dot2", |[m, k, n]| {
            rgsafemath_gemm_dot2(x, x, m, k, n, out)
        });
        check_sizes("gemm_dot2_cm", |[m, k, n]| {
            rgsafemath_gemm_dot2_cm(x, x, m, k, n, out)
        });
        check_sizes("gemm_plain", |[m, k, n]| {
            let (lda, ldb, ldc) = (m.max(1), k.max(1), m.max(1));
            rgsafemath_gemm_plain(0, 0, m, n, k, 1.0, x, lda, x, ldb, 0.0, out, ldc)
        });
        check_sizes("gemm_f16", |[m, k, n]| {
            rgsafemath_gemm_f16(u, u, m, k, n, out)
        });
        check_sizes("gemm_exact_residual", |[m, k, n]| {
            rgsafemath_gemm_exact_residual(x, x, x, m, k, n, out)
        });
        check_sizes("gemm_exact_residual_cm", |[m, k, n]| {
            rgsafemath_gemm_exact_residual_cm(x, x, x, m, k, n, out)
        });
        for backend in 0..5 {
            check_sizes("exact_gemm", |[m, k, n]| {
                rgsafemath_exact_gemm(x, x, m, k, n, backend, out)
            });
            check_sizes("exact_gemm_cm", |[m, k, n]| {
                rgsafemath_exact_gemm_cm(x, x, m, k, n, backend, out)
            });
        }
        for mode in 0..6 {
            check_sizes("centered_crt_gemm_i64", |[m, k, n]| {
                let (high, integers) = (null_mut(), null());
                rgsafemath_centered_crt_gemm_i64(
                    integers, integers, m, k, n, mode, high, bits, count,
                )
            });
        }
        check_sizes("output_lattice_pack_residues", |[m, k, n]| {
            let (packed, moduli) = (null_mut(), null_mut());
            rgsafemath_output_lattice_pack_residues(
                x, x, m, k, n, 0, packed, 0, moduli, 0, count, flag, flag,
            )
        });
        check_sizes("output_lattice_finalize", |[channels, m, n]| {
            rgsafemath_output_lattice_finalize_from_residues(u, channels, null(), m, n, 0, out)
        });
        check_sizes("goal_cert_gp_posterior", |[n, m]| {
            rgsafemath_goal_cert_gp_posterior(
                x,
                x,
                x,
                x,
                x,
                n,
                m,
                0.1,
                0.1,
                out,
                out,
                out,
                out,
                out,
                null_mut(),
            )
        });
        check_sizes("goal_cert_pcg_refine", |[n, m]| {
            rgsafemath_goal_cert_pcg_refine(
                x, x, x, x, x, 0.1, 0.1, 3, n, m, out, out, out, out, out, count, count2, flag,
            )
        });
        check_sizes("csr_dot2_residual", |[nnz, m, cols, rhs]| {
            rgsafemath_csr_dot2_residual(none, none, x, nnz, x, x, m, cols, rhs, out, out)
        });
        check_sizes("ozaki2_gemm", |[m, k, n]| {
            rgsafemath_ozaki2_gemm(x, x, m, k, n, out, out)
        });
        check_sizes("gram_upper_u64", |[rows, cols]| {
            rgsafemath_gram_upper_u64(u, rows, cols, bits, bits)
        });
        check_sizes("gram_upper_f64_simd", |[rows, cols]| {
            rgsafemath_gram_upper_f64_simd(u, rows, cols, out, out)
        });
        check_sizes("gram_upper_ozaki_ii", |[rows, cols]| {
            rgsafemath_gram_upper_ozaki_ii(u, rows, cols, bits, bits)
        });
        check_sizes("blue_norm2_rows", |[rows, cols]| {
            rgsafemath_blue_norm2_rows(x, rows, cols, out)
        });
        check_sizes("dot2_rows", |[rows, cols]| {
            rgsafemath_dot2_rows(x, x, rows, cols, out)
        });
        check_sizes("repro_dot_rows", |[rows, cols]| {
            rgsafemath_repro_dot_rows(x, x, rows, cols, out)
        });
        check_sizes("sum2_rows", |[rows, cols]| {
            rgsafemath_sum2_rows(x, rows, cols, out)
        });
        check_sizes("mean2_rows", |[rows, cols]| {
            rgsafemath_mean2_rows(x, rows, cols, out)
        });
        check_sizes("log_sum_exp_rows", |[rows, cols]| {
            rgsafemath_log_sum_exp_rows(x, rows, cols, out)
        });
        check_sizes("log_softmax_rows", |[rows, cols]| {
            rgsafemath_log_softmax_rows(x, rows, cols, out)
        });
        check_sizes("subspace_angles_rad", |[m, a, b]| {
            rgsafemath_subspace_angles_rad(x, x, m, a, b, out)
        });
        check_sizes("ruiz_equilibrate", |[m, n]| {
            rgsafemath_ruiz_equilibrate(out, m, n, 3, 0.1, out, out)
        });
        check_sizes("mgs2_reorthogonalize", |[m, k]| {
            rgsafemath_mgs2_reorthogonalize(out, m, k) as i32
        });
        check_sizes("sym_gev_exact_residual", |[n, m]| {
            rgsafemath_sym_gev_exact_residual(x, x, x, x, n, m, out)
        });
        check_sizes("sym_gev_exact_residual_cm", |[n, m]| {
            rgsafemath_sym_gev_exact_residual_cm(x, x, x, x, n, m, out)
        });
        check_sizes("sym_gev_exact_rayleigh", |[n]| {
            rgsafemath_sym_gev_exact_rayleigh(x, x, x, n, slot, slot2, slot3).min(2)
        });
        check_sizes("sym_gev_b_orthonormalize_cm", |[n, m]| {
            rgsafemath_sym_gev_b_orthonormalize_cm(x, out, n, m, slot)
        });
        check_sizes("sym_gev_subset_refine_cm", |[n, m]| {
            let none = null_mut();
            rgsafemath_sym_gev_subset_refine_cm(x, x, out, out, n, m, 3, 0.1, out, out, out, none)
        });
        check_sizes("sym_gev_subset_refine_block2_cm", |[half, m]| {
            let none = null_mut();
            rgsafemath_sym_gev_subset_refine_block2_cm(
                x, x, x, x, out, out, half, m, 3, 0.1, out, out, out, none,
            )
        });
        check_sizes("ogita_aishima_sygev_refine_cm", |[n]| {
            let none = null_mut();
            rgsafemath_ogita_aishima_sygev_refine_cm(x, x, out, out, n, 3, 0.1, out, out, out, none)
        });
        check_sizes("spd_solve_refine_cm", |[n, rhs]| {
            rgsafemath_spd_solve_refine_cm(x, x, out, n, rhs, 3, 0.1, out, null_mut())
        });
        check_sizes("spd_factor_new", |[n, shifts]| {
            let mut factor = null_mut();
            let none = null_mut();
            let status =
                rgsafemath_spd_factor_new(x, n, 0, x, shifts, &mut factor, none, null_mut());
            rgsafemath_spd_factor_free(factor);
            status
        });
        check_sizes("spd_factor_from_lower", |[n]| {
            let (mut factor, none) = (null_mut(), null_mut());
            let status = rgsafemath_spd_factor_from_lower(x, n, 0, &mut factor, none, null_mut());
            rgsafemath_spd_factor_free(factor);
            status
        });
        check_sizes("spd_factor_from_lower_packed", |[n]| {
            let (mut factor, none) = (null_mut(), null_mut());
            let status =
                rgsafemath_spd_factor_from_lower_packed(x, n, &mut factor, none, null_mut());
            rgsafemath_spd_factor_free(factor);
            status
        });
        check_sizes("proves_positive_definite", |[n]| {
            rgsafemath_proves_positive_definite(x, n, 0, 0.0, flag)
        });
        check_sizes("proves_noise_floor", |[n]| {
            rgsafemath_proves_noise_floor(x, n, 0, x, flag)
        });
        check_sizes("proves_noise_floor_packed", |[n]| {
            rgsafemath_proves_noise_floor_packed(x, n, x, flag)
        });
        check_sizes("binary128_sum", |[n]| {
            rgsafemath_binary128_sum(w, n, null(), quad)
        });
        check_sizes("binary128_gemv", |[m, k]| {
            rgsafemath_binary128_gemv(w, m, k, w, null_mut(), null())
        });
        check_sizes("binary128_gemm", |[m, n, k]| {
            rgsafemath_binary128_gemm(w, w, null_mut(), m, n, k, null())
        });
    }
}

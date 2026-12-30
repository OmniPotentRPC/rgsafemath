// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Plain level 1 kernels: sums over vectors and updates of vectors.
//!
//! A sum runs in several partial sums side by side, so a core adds or multiply-adds at the
//! rate of its units and not at the rate of one chain. The last numbers of a vector go
//! through one operation in place of a loop: a masked one in a sum, and in an update one
//! register that ends at the last number. The partial sums depend on the length, on whether
//! the vectors are contiguous and on the instruction set, never on an address.

use crate::siam::{frexp_exp, ldexp_f64, sqrt_f64};

/// Partial sums of the kernels without instruction-set extensions.
const LANES: usize = 8;

/// The sum of eight partial sums, in a fixed tree.
#[inline(always)]
fn fold(acc: [f64; LANES]) -> f64 {
    ((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7]))
}

fn dot_portable(x: &[f64], y: &[f64]) -> f64 {
    let mut acc = [0.0_f64; LANES];
    let (xs, x_rest) = x.as_chunks::<LANES>();
    let (ys, y_rest) = y.as_chunks::<LANES>();
    for (xc, yc) in xs.iter().zip(ys) {
        for ((sum, &a), &b) in acc.iter_mut().zip(xc).zip(yc) {
            *sum += a * b;
        }
    }
    for ((sum, &a), &b) in acc.iter_mut().zip(x_rest).zip(y_rest) {
        *sum += a * b;
    }
    fold(acc)
}

fn sum_portable(x: &[f64]) -> f64 {
    let mut acc = [0.0_f64; LANES];
    let (xs, rest) = x.as_chunks::<LANES>();
    for xc in xs {
        for (sum, &a) in acc.iter_mut().zip(xc) {
            *sum += a;
        }
    }
    for (sum, &a) in acc.iter_mut().zip(rest) {
        *sum += a;
    }
    fold(acc)
}

/// The sum of the squares of the numbers of `x`.
fn squares_portable(x: &[f64]) -> f64 {
    let mut acc = [0.0_f64; LANES];
    let (xs, rest) = x.as_chunks::<LANES>();
    for xc in xs {
        for (sum, &a) in acc.iter_mut().zip(xc) {
            *sum += a * a;
        }
    }
    for (sum, &a) in acc.iter_mut().zip(rest) {
        *sum += a * a;
    }
    fold(acc)
}

fn asum_portable(x: &[f64]) -> f64 {
    let mut acc = [0.0_f64; LANES];
    let (xs, rest) = x.as_chunks::<LANES>();
    for xc in xs {
        for (sum, &a) in acc.iter_mut().zip(xc) {
            *sum += a.abs();
        }
    }
    for (sum, &a) in acc.iter_mut().zip(rest) {
        *sum += a.abs();
    }
    fold(acc)
}

/// The sum of the products `x[i] * y[i]`.
///
/// A sum that is zero is `+0`, also when every product is a negative number too small to
/// represent. With `u = 2^-53` and `g = n u / (1 - n u)` the error of the sum is at most
/// `g` times the sum of the `|x[i] * y[i]|`, while no product falls below the normal
/// numbers.
///
/// # Panics
///
/// When the lengths differ.
pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "dense::dot: the lengths differ");
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has AVX-512F and both slices hold `x.len()` numbers.
            return unsafe { avx512::dot(x.as_ptr(), y.as_ptr(), x.len()) };
        }
    }
    dot_portable(x, y)
}

/// [`dot`] by address: the sum of the products `x[i * incx] * y[i * incy]` for `i < n`.
///
/// # Safety
///
/// The numbers at `x + i * incx` and at `y + i * incy` are readable for `i < n`.
pub unsafe fn dot_raw(n: usize, x: *const f64, incx: isize, y: *const f64, incy: isize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    if incx == 1 && incy == 1 {
        // SAFETY: both vectors are contiguous and hold `n` readable numbers.
        return unsafe {
            dot(
                core::slice::from_raw_parts(x, n),
                core::slice::from_raw_parts(y, n),
            )
        };
    }
    let mut acc = [0.0_f64; LANES];
    for i in 0..n {
        // SAFETY: the caller makes element `i` of both vectors readable.
        let (a, b) = unsafe {
            (
                *x.wrapping_offset(i as isize * incx),
                *y.wrapping_offset(i as isize * incy),
            )
        };
        acc[i % LANES] += a * b;
    }
    fold(acc)
}

/// The sum of the numbers of `x`.
///
/// The sum starts from `+0`, so it is never `-0`.
pub fn sum(x: &[f64]) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has AVX-512F and the slice holds `x.len()` numbers.
            return unsafe { avx512::sum(x.as_ptr(), x.len()) };
        }
    }
    sum_portable(x)
}

/// [`sum`] by address: the sum of `x[i * incx]` for `i < n`.
///
/// # Safety
///
/// The numbers at `x + i * incx` are readable for `i < n`.
pub unsafe fn sum_raw(n: usize, x: *const f64, incx: isize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    if incx == 1 {
        // SAFETY: the vector is contiguous and holds `n` readable numbers.
        return sum(unsafe { core::slice::from_raw_parts(x, n) });
    }
    let mut acc = [0.0_f64; LANES];
    for i in 0..n {
        // SAFETY: the caller makes element `i` readable.
        acc[i % LANES] += unsafe { *x.wrapping_offset(i as isize * incx) };
    }
    fold(acc)
}

/// The sum of the magnitudes of the numbers of `x`.
pub fn asum(x: &[f64]) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has AVX-512F and the slice holds `x.len()` numbers.
            return unsafe { avx512::asum(x.as_ptr(), x.len()) };
        }
    }
    asum_portable(x)
}

/// [`asum`] by address: the sum of `|x[i * incx]|` for `i < n`.
///
/// # Safety
///
/// The numbers at `x + i * incx` are readable for `i < n`.
pub unsafe fn asum_raw(n: usize, x: *const f64, incx: isize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    if incx == 1 {
        // SAFETY: the vector is contiguous and holds `n` readable numbers.
        return asum(unsafe { core::slice::from_raw_parts(x, n) });
    }
    let mut acc = [0.0_f64; LANES];
    for i in 0..n {
        // SAFETY: the caller makes element `i` readable.
        acc[i % LANES] += unsafe { *x.wrapping_offset(i as isize * incx) }.abs();
    }
    fold(acc)
}

/// `2^-900`. A sum of squares from here up lost nothing to underflow: a square below the
/// normal numbers is off by at most `2^-1075`, and `n` of those are below `2^-1011`.
const SQUARES_LOW: f64 = f64::from_bits((1023 - 900) << 52);

/// Numbers of one run of [`nrm2_raw`] at a step other than 1.
const RUN: usize = 256;

/// The Euclidean norm of `x`.
///
/// The result neither overflows nor underflows while the norm itself is representable.
///
/// On a CPU with AVX-512 a vector whose sum of squares lies in `[2^-900, f64::MAX]` takes
/// one pass: the plain sum of the squares, then its square root. A square passes at most
/// `n / 64 + 8` rounded additions, so with `u = 2^-53` the error of the norm is at most
/// `(n / 128 + 6) u` times the norm. Every other vector, among them those with a NaN or an
/// infinity, goes to [`crate::norm2_plain`], which scales the numbers first.
///
/// The one pass squares the numbers as they are. It therefore raises the overflow or the
/// underflow flag for some vectors whose norm is representable, which the reference BLAS
/// does not. The result is the same either way.
pub fn nrm2(x: &[f64]) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has AVX-512F and the slice holds `x.len()` numbers.
            let squares = unsafe { avx512::sumsq(x.as_ptr(), x.len()) };
            // A sum that overflowed is an infinity and a sum over a NaN is a NaN. Neither
            // lies in the range.
            if (SQUARES_LOW..=f64::MAX).contains(&squares) {
                return squares.sqrt();
            }
        }
    }
    crate::norm2_plain(x)
}

/// The plain sum of the squares of the numbers of `x`, with the kernel of this CPU.
fn squares(x: &[f64]) -> f64 {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has AVX-512F and the slice holds `x.len()` numbers.
            return unsafe { avx512::sumsq(x.as_ptr(), x.len()) };
        }
    }
    squares_portable(x)
}

/// The Euclidean norm of the numbers `x[i * incx]` for `i < n` through squares of numbers
/// that a power of two scaled: for a vector whose plain sum of squares left the range.
///
/// # Safety
///
/// The numbers at `x + i * incx` are readable for `i < n`.
unsafe fn nrm2_scaled(n: usize, x: *const f64, incx: isize) -> f64 {
    // SAFETY: the caller makes element `i` readable for `i < n`.
    let at = |i: usize| unsafe { *x.wrapping_offset(i as isize * incx) };
    let mut largest = 0.0_f64;
    let mut nan = false;
    for i in 0..n {
        let magnitude = at(i).abs();
        nan |= magnitude.is_nan();
        if magnitude > largest {
            largest = magnitude;
        }
    }
    if nan {
        return f64::NAN;
    }
    if largest.is_infinite() {
        return f64::INFINITY;
    }
    if largest == 0.0 {
        return 0.0;
    }
    // The largest scaled magnitude lies in `[1/2, 1)`, so the sum of the scaled squares
    // lies in `[1/4, n)`.
    let exp = frexp_exp(largest);
    let mut acc = [0.0_f64; LANES];
    for i in 0..n {
        let scaled = ldexp_f64(at(i), -exp);
        acc[i % LANES] += scaled * scaled;
    }
    ldexp_f64(sqrt_f64(fold(acc)), exp)
}

/// [`nrm2`] by address: the Euclidean norm of the numbers `x[i * incx]` for `i < n`.
///
/// At a step other than 1 the numbers pass through a buffer on the stack, 256 at a time.
/// The plain sums of the squares of these runs are added in turn, and a total in
/// `[2^-900, f64::MAX]` gives the norm by one square root. With `u = 2^-53` its error is
/// then at most `(n / 128 + 6) u` times the norm on a CPU with AVX-512 and at most
/// `(n / 512 + 19) u` times the norm on any other.
///
/// Every other vector takes a second pass, which scales the numbers by a power of two
/// before it squares them. The result then neither overflows nor underflows while the norm
/// itself is representable. A NaN among the numbers gives a NaN, and an infinity without a
/// NaN gives `+Inf`.
///
/// # Safety
///
/// The numbers at `x + i * incx` are readable for `i < n`.
pub unsafe fn nrm2_raw(n: usize, x: *const f64, incx: isize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    if incx == 1 {
        // SAFETY: the vector is contiguous and holds `n` readable numbers.
        return nrm2(unsafe { core::slice::from_raw_parts(x, n) });
    }
    // Each run is written before it is read, so the buffer starts without a pass over
    // it.
    let mut buffer = core::mem::MaybeUninit::<[f64; RUN]>::uninit();
    let run = buffer.as_mut_ptr().cast::<f64>();
    let mut total = 0.0_f64;
    let mut done = 0;
    while done < n {
        let len = (n - done).min(RUN);
        // SAFETY: the caller makes elements `done .. done + len` readable, `len` is at
        // most `RUN`, and the slice covers the `len` numbers that the loop wrote.
        total += unsafe {
            for t in 0..len {
                run.add(t)
                    .write(*x.wrapping_offset((done + t) as isize * incx));
            }
            squares(core::slice::from_raw_parts(run, len))
        };
        done += len;
    }
    // A total that overflowed is an infinity and a total over a NaN is a NaN. Neither lies
    // in the range.
    if (SQUARES_LOW..=f64::MAX).contains(&total) {
        return sqrt_f64(total);
    }
    // SAFETY: the caller makes every element readable.
    unsafe { nrm2_scaled(n, x, incx) }
}

/// `y[i] <- y[i] + alpha * x[i]`.
///
/// With `alpha == 0` nothing is read or written, as in the reference BLAS. On a CPU with
/// AVX-512 each update rounds once. On any other CPU the product rounds before the sum.
///
/// # Panics
///
/// When the lengths differ.
pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len(), "dense::axpy: the lengths differ");
    if alpha == 0.0 {
        return;
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has AVX-512F, both slices hold `x.len()` numbers, and `y` is
            // a unique borrow.
            unsafe { avx512::axpy(x.len(), alpha, x.as_ptr(), y.as_mut_ptr()) };
            return;
        }
    }
    for (out, &a) in y.iter_mut().zip(x) {
        *out += alpha * a;
    }
}

/// [`axpy`] by address: `y[i * incy] <- y[i * incy] + alpha * x[i * incx]` for `i < n`.
///
/// An update rounds once only with both increments 1 on a CPU with AVX-512.
///
/// # Safety
///
/// The numbers at `x + i * incx` are readable and those at `y + i * incy` writable for
/// `i < n`. No element of `y` is an element of `x`, except that the two vectors may be the
/// same elements in the same order.
pub unsafe fn axpy_raw(n: usize, alpha: f64, x: *const f64, incx: isize, y: *mut f64, incy: isize) {
    if n == 0 || alpha == 0.0 {
        return;
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if incx == 1 && incy == 1 && std::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has AVX-512F and both vectors hold `n` contiguous numbers.
            unsafe { avx512::axpy(n, alpha, x, y) };
            return;
        }
    }
    for i in 0..n {
        // SAFETY: the caller makes element `i` of `x` readable and of `y` writable.
        unsafe {
            let out = y.wrapping_offset(i as isize * incy);
            *out += alpha * *x.wrapping_offset(i as isize * incx);
        }
    }
}

/// `x[i] <- alpha * x[i]`.
///
/// Every number is multiplied, so `alpha == 0` turns an infinity or a NaN into a NaN, as in
/// the reference BLAS.
pub fn scal(alpha: f64, x: &mut [f64]) {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has AVX-512F and `x` is a unique borrow of `x.len()` numbers.
            unsafe { avx512::scal(x.len(), alpha, x.as_mut_ptr()) };
            return;
        }
    }
    for entry in x {
        *entry *= alpha;
    }
}

/// [`scal`] by address: `x[i * incx] <- alpha * x[i * incx]` for `i < n`.
///
/// # Safety
///
/// The numbers at `x + i * incx` are writable for `i < n`.
pub unsafe fn scal_raw(n: usize, alpha: f64, x: *mut f64, incx: isize) {
    if n == 0 {
        return;
    }
    if incx == 1 {
        // SAFETY: the vector is contiguous and holds `n` writable numbers.
        scal(alpha, unsafe { core::slice::from_raw_parts_mut(x, n) });
        return;
    }
    for i in 0..n {
        // SAFETY: the caller makes element `i` writable.
        unsafe { *x.wrapping_offset(i as isize * incx) *= alpha };
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod avx512 {
    use core::arch::x86_64::{
        __m512d, __mmask8, _mm_add_pd, _mm_add_sd, _mm_cvtsd_f64, _mm_unpackhi_pd, _mm256_add_pd,
        _mm256_castpd256_pd128, _mm256_extractf128_pd, _mm512_abs_pd, _mm512_add_pd,
        _mm512_castpd512_pd256, _mm512_extractf64x4_pd, _mm512_fmadd_pd, _mm512_loadu_pd,
        _mm512_mask_storeu_pd, _mm512_maskz_loadu_pd, _mm512_maskz_mov_pd, _mm512_mul_pd,
        _mm512_set1_pd, _mm512_setzero_pd, _mm512_storeu_pd,
    };

    /// The mask of the first `live` of eight numbers. `live` is at most 8.
    #[inline(always)]
    fn head(live: usize) -> __mmask8 {
        ((1u16 << live) - 1) as u8
    }

    /// The sum of the eight numbers of `v`, as `((v0 + v4) + (v2 + v6)) + ((v1 + v5) +
    /// (v3 + v7))`.
    #[target_feature(enable = "avx512f")]
    fn across(v: __m512d) -> f64 {
        let quarter = _mm256_add_pd(_mm512_castpd512_pd256(v), _mm512_extractf64x4_pd::<1>(v));
        let pair = _mm_add_pd(
            _mm256_castpd256_pd128(quarter),
            _mm256_extractf128_pd::<1>(quarter),
        );
        _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)))
    }

    /// The sum of eight registers of partial sums, in a fixed tree.
    #[target_feature(enable = "avx512f")]
    fn fold(s: [__m512d; 8]) -> f64 {
        let low = _mm512_add_pd(_mm512_add_pd(s[0], s[1]), _mm512_add_pd(s[2], s[3]));
        let high = _mm512_add_pd(_mm512_add_pd(s[4], s[5]), _mm512_add_pd(s[6], s[7]));
        across(_mm512_add_pd(low, high))
    }

    /// Runs `$step!(register, offset)` over a vector of `$n` numbers: registers 0 to 7 for
    /// each 64 numbers, then 0 to 3 for 32, 4 and 5 for 16 and 6 for 8, and `$tail!(7,
    /// offset, mask)` for what is left.
    macro_rules! reduce {
        ($n:ident, $step:ident, $tail:ident) => {{
            let mut i = 0;
            while i + 64 <= $n {
                $step!(0, i);
                $step!(1, i + 8);
                $step!(2, i + 16);
                $step!(3, i + 24);
                $step!(4, i + 32);
                $step!(5, i + 40);
                $step!(6, i + 48);
                $step!(7, i + 56);
                i += 64;
            }
            if i + 32 <= $n {
                $step!(0, i);
                $step!(1, i + 8);
                $step!(2, i + 16);
                $step!(3, i + 24);
                i += 32;
            }
            if i + 16 <= $n {
                $step!(4, i);
                $step!(5, i + 8);
                i += 16;
            }
            if i + 8 <= $n {
                $step!(6, i);
                i += 8;
            }
            if i < $n {
                $tail!(7, i, head($n - i));
            }
        }};
    }

    /// The sum of the products `x[i] * y[i]` for `i < n`. A fused multiply-add onto `+0`
    /// gives `-0` for a negative product too small to represent, so the sum takes one more
    /// `+0`, which turns `-0` into `+0` and changes no other value.
    ///
    /// # Safety
    ///
    /// The CPU has AVX-512F, and `x` and `y` each hold `n` readable numbers.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn dot(x: *const f64, y: *const f64, n: usize) -> f64 {
        // SAFETY: every load stays inside the `n` numbers or is masked to them.
        unsafe {
            let zero = _mm512_setzero_pd();
            if n <= 8 {
                let mask = head(n);
                return across(_mm512_fmadd_pd(
                    _mm512_maskz_loadu_pd(mask, x),
                    _mm512_maskz_loadu_pd(mask, y),
                    zero,
                )) + 0.0;
            }
            let mut s = [zero; 8];
            macro_rules! step {
                ($u:literal, $at:expr) => {
                    s[$u] = _mm512_fmadd_pd(
                        _mm512_loadu_pd(x.add($at)),
                        _mm512_loadu_pd(y.add($at)),
                        s[$u],
                    )
                };
            }
            macro_rules! tail {
                ($u:literal, $at:expr, $mask:expr) => {
                    s[$u] = _mm512_fmadd_pd(
                        _mm512_maskz_loadu_pd($mask, x.add($at)),
                        _mm512_maskz_loadu_pd($mask, y.add($at)),
                        s[$u],
                    )
                };
            }
            reduce!(n, step, tail);
            fold(s) + 0.0
        }
    }

    /// The sum of `x[i]` for `i < n`.
    ///
    /// # Safety
    ///
    /// The CPU has AVX-512F, and `x` holds `n` readable numbers.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn sum(x: *const f64, n: usize) -> f64 {
        // SAFETY: every load stays inside the `n` numbers or is masked to them.
        unsafe {
            let zero = _mm512_setzero_pd();
            if n <= 8 {
                return across(_mm512_add_pd(_mm512_maskz_loadu_pd(head(n), x), zero));
            }
            let mut s = [zero; 8];
            macro_rules! step {
                ($u:literal, $at:expr) => {
                    s[$u] = _mm512_add_pd(s[$u], _mm512_loadu_pd(x.add($at)))
                };
            }
            macro_rules! tail {
                ($u:literal, $at:expr, $mask:expr) => {
                    s[$u] = _mm512_add_pd(s[$u], _mm512_maskz_loadu_pd($mask, x.add($at)))
                };
            }
            reduce!(n, step, tail);
            fold(s)
        }
    }

    /// The sum of `|x[i]|` for `i < n`.
    ///
    /// # Safety
    ///
    /// The CPU has AVX-512F, and `x` holds `n` readable numbers.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn asum(x: *const f64, n: usize) -> f64 {
        // SAFETY: every load stays inside the `n` numbers or is masked to them.
        unsafe {
            let zero = _mm512_setzero_pd();
            if n <= 8 {
                return across(_mm512_abs_pd(_mm512_maskz_loadu_pd(head(n), x)));
            }
            let mut s = [zero; 8];
            macro_rules! step {
                ($u:literal, $at:expr) => {
                    s[$u] = _mm512_add_pd(s[$u], _mm512_abs_pd(_mm512_loadu_pd(x.add($at))))
                };
            }
            macro_rules! tail {
                ($u:literal, $at:expr, $mask:expr) => {
                    s[$u] = _mm512_add_pd(
                        s[$u],
                        _mm512_abs_pd(_mm512_maskz_loadu_pd($mask, x.add($at))),
                    )
                };
            }
            reduce!(n, step, tail);
            fold(s)
        }
    }

    /// The sum of the squares `x[i] * x[i]` for `i < n`.
    ///
    /// # Safety
    ///
    /// The CPU has AVX-512F, and `x` holds `n` readable numbers.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn sumsq(x: *const f64, n: usize) -> f64 {
        // SAFETY: every load stays inside the `n` numbers or is masked to them.
        unsafe {
            let zero = _mm512_setzero_pd();
            if n <= 8 {
                let v = _mm512_maskz_loadu_pd(head(n), x);
                return across(_mm512_mul_pd(v, v));
            }
            let mut s = [zero; 8];
            macro_rules! step {
                ($u:literal, $at:expr) => {{
                    let v = _mm512_loadu_pd(x.add($at));
                    s[$u] = _mm512_fmadd_pd(v, v, s[$u]);
                }};
            }
            macro_rules! tail {
                ($u:literal, $at:expr, $mask:expr) => {{
                    let v = _mm512_maskz_loadu_pd($mask, x.add($at));
                    s[$u] = _mm512_fmadd_pd(v, v, s[$u]);
                }};
            }
            reduce!(n, step, tail);
            fold(s)
        }
    }

    /// `y[i] <- y[i] + alpha * x[i]` for `i < n`, with one rounding for each update.
    ///
    /// # Safety
    ///
    /// The CPU has AVX-512F. `x` holds `n` readable and `y` holds `n` writable numbers.
    /// The two vectors are the same or do not overlap.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn axpy(n: usize, alpha: f64, x: *const f64, y: *mut f64) {
        // SAFETY: every load and store stays inside the `n` numbers or is masked to them.
        unsafe {
            let scale = _mm512_set1_pd(alpha);
            if n < 8 {
                // Zero past the end in both vectors and in the factor: a product there is
                // `0 * 0`, where an infinite `alpha` times a zero would raise the invalid
                // flag.
                let mask = head(n);
                let r = _mm512_fmadd_pd(
                    _mm512_maskz_mov_pd(mask, scale),
                    _mm512_maskz_loadu_pd(mask, x),
                    _mm512_maskz_loadu_pd(mask, y),
                );
                _mm512_mask_storeu_pd(y, mask, r);
                return;
            }
            // The last eight numbers where `n` is not a multiple of 8, from both vectors
            // as they are on entry. The loops below update some of them with the same
            // results, and the store at the end writes all eight.
            let end = n - 8;
            let ragged = !n.is_multiple_of(8);
            let mut last = _mm512_setzero_pd();
            if ragged {
                last = _mm512_fmadd_pd(
                    scale,
                    _mm512_loadu_pd(x.add(end)),
                    _mm512_loadu_pd(y.add(end)),
                );
            }
            let mut i = 0;
            while i + 32 <= n {
                let r0 =
                    _mm512_fmadd_pd(scale, _mm512_loadu_pd(x.add(i)), _mm512_loadu_pd(y.add(i)));
                let r1 = _mm512_fmadd_pd(
                    scale,
                    _mm512_loadu_pd(x.add(i + 8)),
                    _mm512_loadu_pd(y.add(i + 8)),
                );
                let r2 = _mm512_fmadd_pd(
                    scale,
                    _mm512_loadu_pd(x.add(i + 16)),
                    _mm512_loadu_pd(y.add(i + 16)),
                );
                let r3 = _mm512_fmadd_pd(
                    scale,
                    _mm512_loadu_pd(x.add(i + 24)),
                    _mm512_loadu_pd(y.add(i + 24)),
                );
                _mm512_storeu_pd(y.add(i), r0);
                _mm512_storeu_pd(y.add(i + 8), r1);
                _mm512_storeu_pd(y.add(i + 16), r2);
                _mm512_storeu_pd(y.add(i + 24), r3);
                i += 32;
            }
            while i + 8 <= n {
                let r =
                    _mm512_fmadd_pd(scale, _mm512_loadu_pd(x.add(i)), _mm512_loadu_pd(y.add(i)));
                _mm512_storeu_pd(y.add(i), r);
                i += 8;
            }
            if ragged {
                _mm512_storeu_pd(y.add(end), last);
            }
        }
    }

    /// `x[i] <- alpha * x[i]` for `i < n`.
    ///
    /// # Safety
    ///
    /// The CPU has AVX-512F, and `x` holds `n` writable numbers.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn scal(n: usize, alpha: f64, x: *mut f64) {
        // SAFETY: every load and store stays inside the `n` numbers or is masked to them.
        unsafe {
            let scale = _mm512_set1_pd(alpha);
            if n < 8 {
                // Zero past the end in the vector and in the factor: a product there is
                // `0 * 0`.
                let mask = head(n);
                let r = _mm512_mul_pd(
                    _mm512_maskz_mov_pd(mask, scale),
                    _mm512_maskz_loadu_pd(mask, x),
                );
                _mm512_mask_storeu_pd(x, mask, r);
                return;
            }
            // The last eight numbers where `n` is not a multiple of 8, as they are on
            // entry. The loops below scale some of them, and the store at the end writes
            // all eight with the same products.
            let end = n - 8;
            let ragged = !n.is_multiple_of(8);
            let mut last = _mm512_setzero_pd();
            if ragged {
                last = _mm512_mul_pd(scale, _mm512_loadu_pd(x.add(end)));
            }
            let mut i = 0;
            while i + 32 <= n {
                let r0 = _mm512_mul_pd(scale, _mm512_loadu_pd(x.add(i)));
                let r1 = _mm512_mul_pd(scale, _mm512_loadu_pd(x.add(i + 8)));
                let r2 = _mm512_mul_pd(scale, _mm512_loadu_pd(x.add(i + 16)));
                let r3 = _mm512_mul_pd(scale, _mm512_loadu_pd(x.add(i + 24)));
                _mm512_storeu_pd(x.add(i), r0);
                _mm512_storeu_pd(x.add(i + 8), r1);
                _mm512_storeu_pd(x.add(i + 16), r2);
                _mm512_storeu_pd(x.add(i + 24), r3);
                i += 32;
            }
            while i + 8 <= n {
                _mm512_storeu_pd(x.add(i), _mm512_mul_pd(scale, _mm512_loadu_pd(x.add(i))));
                i += 8;
            }
            if ragged {
                _mm512_storeu_pd(x.add(end), last);
            }
        }
    }
}

// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Buffers that a caller hands over as a pointer and a length.
//!
//! A pointer that Rust can use as a slice is aligned and not null, even for no elements, and its
//! elements have at most `isize::MAX` bytes. A caller from another language knows none of these
//! rules. The functions here check them first and then make the slices.

use super::{RGSAFEMATH_ERR_INVALID_ARG, RGSAFEMATH_ERR_SHAPE, RGSAFEMATH_OK};
use core::slice;

/// Status of a function whose checks and whose work are in `run`.
pub(crate) fn status(run: impl FnOnce() -> Result<(), i32>) -> i32 {
    run().err().unwrap_or(RGSAFEMATH_OK)
}

/// Value of a function that returns no status. It is NaN if the checks in `run` fail.
pub(crate) fn value(run: impl FnOnce() -> Result<f64, i32>) -> f64 {
    run().unwrap_or(f64::NAN)
}

/// Number of entries of a `rows x cols` matrix.
pub(crate) fn area(rows: usize, cols: usize) -> Result<usize, i32> {
    rows.checked_mul(cols).ok_or(RGSAFEMATH_ERR_SHAPE)
}

/// Address of the first byte of a buffer, and of the byte after its last one.
pub(crate) type Span = (usize, usize);

/// Span of `len` values at `ptr`.
///
/// The span of no values is empty, whatever `ptr` is. Any other pointer has to be aligned and
/// not null, and a slice has to be able to hold the values.
pub(crate) fn elem_span<T>(ptr: *const T, len: usize) -> Result<Span, i32> {
    if len == 0 {
        return Ok((0, 0));
    }
    let bytes = area(len, size_of::<T>())?;
    if bytes > isize::MAX as usize {
        return Err(RGSAFEMATH_ERR_SHAPE);
    }
    if ptr.is_null() || !ptr.is_aligned() {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    let start = ptr.addr();
    let end = start.checked_add(bytes).ok_or(RGSAFEMATH_ERR_INVALID_ARG)?;
    Ok((start, end))
}

/// [`elem_span`] of a buffer that the caller leaves out with a null pointer.
pub(crate) fn optional_span<T>(ptr: *const T, len: usize) -> Result<Span, i32> {
    elem_span(ptr, if ptr.is_null() { 0 } else { len })
}

/// Whether two buffers share a byte. An empty one shares none.
pub(crate) fn overlap(a: Span, b: Span) -> bool {
    a.0.max(b.0) < a.1.min(b.1)
}

/// Checks that none of the `outputs` shares a byte with another one or with one of the `others`.
pub(crate) fn separate(outputs: &[Span], others: &[Span]) -> Result<(), i32> {
    let shared = outputs.iter().enumerate().any(|(i, &output)| {
        let mut rest = outputs[..i].iter().chain(others);
        rest.any(|&other| overlap(output, other))
    });
    if shared {
        return Err(RGSAFEMATH_ERR_INVALID_ARG);
    }
    Ok(())
}

/// Slice of the `len` values at `ptr`.
///
/// # Safety
/// `ptr` addresses `len` readable values for `'a`, unless `len` is zero. Every bit pattern is a
/// value of `T`.
pub(crate) unsafe fn view<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], i32> {
    elem_span(ptr, len)?;
    Ok(if len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ptr, len) }
    })
}

/// Slice of the `len` values at `ptr` that can be written.
///
/// # Safety
/// `ptr` addresses `len` writable values for `'a`, unless `len` is zero. No other reference to
/// them is used in that time. Every bit pattern is a value of `T`.
pub(crate) unsafe fn view_mut<'a, T>(ptr: *mut T, len: usize) -> Result<&'a mut [T], i32> {
    elem_span(ptr, len)?;
    Ok(if len == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(ptr, len) }
    })
}

/// Values at `ptr`. If they share a byte with one of the `outputs`, it is their copy in `copy`.
///
/// # Safety
/// Same as [`view`].
pub(crate) unsafe fn view_beside<'a, T: Clone>(
    ptr: *const T,
    len: usize,
    outputs: &[Span],
    copy: &'a mut Vec<T>,
) -> Result<&'a [T], i32> {
    let span = elem_span(ptr, len)?;
    let values = unsafe { view(ptr, len) }?;
    if outputs.iter().any(|&output| overlap(span, output)) {
        copy.extend_from_slice(values);
        return Ok(copy.as_slice());
    }
    Ok(values)
}

/// Value at `ptr`.
///
/// # Safety
/// `ptr` is null, misaligned, or addresses a readable value.
pub(crate) unsafe fn load<T: Copy>(ptr: *const T) -> Result<T, i32> {
    elem_span(ptr, 1)?;
    Ok(unsafe { ptr.read() })
}

/// Stores `src` at `dst`.
///
/// # Safety
/// `dst` addresses `src.len()` writable values, unless `src` is empty.
pub(crate) unsafe fn store<T: Copy>(dst: *mut T, src: &[T]) -> Result<(), i32> {
    unsafe { view_mut(dst, src.len()) }?.copy_from_slice(src);
    Ok(())
}

/// Stores `src` unless `dst` is null.
///
/// # Safety
/// Same as [`store`] for a `dst` that is not null.
pub(crate) unsafe fn store_optional<T: Copy>(dst: *mut T, src: &[T]) -> Result<(), i32> {
    if dst.is_null() {
        return Ok(());
    }
    unsafe { store(dst, src) }
}

/// Runs an elementwise `kernel` on the values of `buf`, from a small copy at a time.
///
/// It is out of line, so that a short slice inlines the direct path.
#[inline(never)]
pub(crate) fn map_in_place(buf: &mut [f64], kernel: fn(&[f64], &mut [f64])) {
    let mut window = [0.0; WINDOW];
    for part in buf.chunks_mut(WINDOW) {
        let window = &mut window[..part.len()];
        window.copy_from_slice(part);
        kernel(window, part);
    }
}

/// Values that [`map_in_place`] copies at a time. A shorter slice is copied as a whole.
const WINDOW: usize = 64;

/// Runs `kernel` on the `inputs` and on `out`, all of `n` values. The kernel reads a copy of an
/// input that overlaps `out`, so the results are those of separate buffers.
///
/// # Safety
/// Each of the `inputs` addresses `n` readable values, and `out` addresses `n` writable ones.
pub(crate) unsafe fn map_slices<T: Clone, const N: usize>(
    inputs: [*const T; N],
    out: *mut T,
    n: usize,
    kernel: impl FnOnce([&[T]; N], &mut [T]) -> Result<(), i32>,
) -> Result<(), i32> {
    let out_span = elem_span(out, n)?;
    let mut copies = [const { Vec::new() }; N];
    let mut slices: [&[T]; N] = [&[]; N];
    for ((slice, copy), input) in slices.iter_mut().zip(&mut copies).zip(inputs) {
        *slice = unsafe { view_beside(input, n, &[out_span], copy) }?;
    }
    kernel(slices, unsafe { view_mut(out, n) }?)
}

/// [`map_slices`] for one input and a kernel that can share a long slice between threads.
///
/// # Safety
/// Same as [`map_slices`].
pub(crate) unsafe fn map_f64_slice_parallel(
    xs: *const f64,
    out: *mut f64,
    n: usize,
    kernel: fn(&[f64], &mut [f64]),
) -> i32 {
    let kernel = |[xs]: [&[f64]; 1], out: &mut [f64]| {
        kernel(xs, out);
        Ok(())
    };
    status(|| unsafe { map_slices([xs], out, n, kernel) })
}

/// [`map_slices`] for one input. The same buffer as input and output needs no copy of all its
/// values.
///
/// # Safety
/// Same as [`map_slices`].
pub(crate) unsafe fn map_f64_slice(
    xs: *const f64,
    out: *mut f64,
    n: usize,
    kernel: fn(&[f64], &mut [f64]),
) -> i32 {
    if n >= WINDOW && core::ptr::eq(xs, out) {
        return status(|| {
            map_in_place(unsafe { view_mut(out, n) }?, kernel);
            Ok(())
        });
    }
    unsafe { map_f64_slice_parallel(xs, out, n, kernel) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ptr;

    #[test]
    fn a_span_needs_an_aligned_pointer_and_room_in_memory() {
        let values = [0.0_f64; 3];
        let start = values.as_ptr().addr();
        assert_eq!(elem_span(values.as_ptr(), 3), Ok((start, start + 24)));
        let odd = values.as_ptr().cast::<u8>().wrapping_add(1).cast::<f64>();
        for ptr in [ptr::null(), odd] {
            assert_eq!(elem_span(ptr, 0), Ok((0, 0)));
            assert_eq!(elem_span(ptr, 1), Err(RGSAFEMATH_ERR_INVALID_ARG));
        }
        // The number of bytes is above the largest isize, or above the largest usize.
        for len in [isize::MAX as usize / 8 + 1, usize::MAX] {
            assert_eq!(elem_span(values.as_ptr(), len), Err(RGSAFEMATH_ERR_SHAPE));
        }
        // The buffer ends behind the last address.
        let last = ptr::without_provenance::<f64>(usize::MAX - 7);
        assert_eq!(elem_span(last, 2), Err(RGSAFEMATH_ERR_INVALID_ARG));

        assert_eq!(optional_span(ptr::null::<f64>(), 3), Ok((0, 0)));
        assert_eq!(optional_span(odd, 3), Err(RGSAFEMATH_ERR_INVALID_ARG));
    }

    #[test]
    fn separate_buffers_share_no_byte() {
        let (a, b) = ((16, 32), (32, 48));
        assert!(!overlap(a, b) && !overlap(b, a));
        assert!(overlap(a, (31, 32)) && overlap((0, 64), a));
        assert!(!overlap(a, (20, 20)) && !overlap((0, 0), (0, 64)));

        assert_eq!(separate(&[a, b], &[(48, 56), (0, 0)]), Ok(()));
        assert_eq!(separate(&[a], &[b, b]), Ok(()));
        let refused = Err(RGSAFEMATH_ERR_INVALID_ARG);
        assert_eq!(separate(&[a, (24, 40)], &[]), refused);
        assert_eq!(separate(&[a], &[b, (0, 17)]), refused);
    }

    #[test]
    fn an_output_over_an_input_gets_the_results_of_separate_buffers() {
        const N: usize = 3;
        let values: [f64; 9] = core::array::from_fn(|i| (i + 1) as f64);
        for place in 0..7 * 7 * 7 {
            let [x, y, out] = [place % 7, place / 7 % 7, place / 49];
            let mut want = values;
            for i in 0..N {
                want[out + i] = 10.0 * values[x + i] + values[y + i];
            }
            let mut buf = values;
            let p = buf.as_mut_ptr();
            let kernel = |[xs, ys]: [&[f64]; 2], out: &mut [f64]| {
                for ((out, x), y) in out.iter_mut().zip(xs).zip(ys) {
                    *out = 10.0 * x + y;
                }
                Ok(())
            };
            let done = unsafe { map_slices([p.add(x), p.add(y)], p.add(out), N, kernel) };
            assert_eq!((done, buf), (Ok(()), want), "{x} {y} {out}");
        }
    }

    #[test]
    fn one_buffer_gets_the_results_of_two() {
        fn halves(xs: &[f64], out: &mut [f64]) {
            for (out, x) in out.iter_mut().zip(xs) {
                *out = 0.5 * x;
            }
        }
        for n in [0, 1, WINDOW - 1, WINDOW, WINDOW + 1, 2 * WINDOW + 2] {
            let xs: Vec<f64> = (0..n).map(|i| i as f64).collect();
            let want: Vec<f64> = xs.iter().map(|x| 0.5 * x).collect();
            for map in [map_f64_slice, map_f64_slice_parallel] {
                let mut buf = xs.clone();
                let p = buf.as_mut_ptr();
                assert_eq!(unsafe { map(p, p, n, halves) }, RGSAFEMATH_OK);
                assert_eq!(buf, want);
            }
        }
    }
}

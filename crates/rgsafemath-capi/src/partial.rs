// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Sums whose terms lie in several processes or threads.
//!
//! As in the functions for one process, a null pointer stands for no terms, and an array without
//! the alignment of its numbers gives a NaN.

use crate::{
    RGSAFEMATH_ERR_INVALID_ARG, RGSAFEMATH_ERR_SHAPE, RGSAFEMATH_OK, elem_span, f64_span,
    ranges_overlap, view_f64, view_f64_mut, view_u16,
};
use core::slice;
use rgsafemath_core::{
    PartialSum, SumDigits, merge_partial_sums, repro_sum_columns, round_partial_sums,
};

const NAN: PartialSum = PartialSum {
    high: f64::NAN,
    ..PartialSum::NONE
};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_partial_sum(xs: *const f64, n: usize) -> PartialSum {
    if xs.is_null() {
        return PartialSum::NONE;
    }
    unsafe { view_f64(xs, n) }.map_or(NAN, PartialSum::sum)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_partial_dot(
    x: *const f64,
    y: *const f64,
    n: usize,
) -> PartialSum {
    if x.is_null() || y.is_null() {
        return PartialSum::NONE;
    }
    match unsafe { (view_f64(x, n), view_f64(y, n)) } {
        (Ok(x), Ok(y)) => PartialSum::dot(x, y),
        _ => NAN,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_partial_sum_f16(bits: *const u16, n: usize) -> PartialSum {
    if bits.is_null() {
        return PartialSum::NONE;
    }
    unsafe { view_u16(bits, n) }.map_or(NAN, PartialSum::sum_f16)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_partial_sum_bf16(bits: *const u16, n: usize) -> PartialSum {
    if bits.is_null() {
        return PartialSum::NONE;
    }
    unsafe { view_u16(bits, n) }.map_or(NAN, PartialSum::sum_bf16)
}

/// Adds `others[k]` to `sums[k]`. An MPI library calls this on its own buffers, and MPI says
/// nothing about their alignment.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_partial_merge(
    sums: *mut PartialSum,
    others: *const PartialSum,
    count: usize,
) {
    if sums.is_null() || others.is_null() {
        return;
    }
    if let (Ok(a), Ok(b)) = (
        elem_span(sums.cast_const(), count),
        elem_span(others, count),
    ) && !ranges_overlap(a, b)
    {
        let sums = unsafe { slice::from_raw_parts_mut(sums, count) };
        return merge_partial_sums(sums, unsafe { slice::from_raw_parts(others, count) });
    }
    for k in 0..count {
        let (sum, other) = (sums.wrapping_add(k), others.wrapping_add(k));
        unsafe { sum.write_unaligned(sum.read_unaligned().merge(other.read_unaligned())) };
    }
}

/// Rounds each of `sums`, and writes the places of the open ones to `open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_partial_round(
    sums: *const PartialSum,
    count: usize,
    out: *mut f64,
    open: *mut usize,
    n_open: *mut usize,
) -> i32 {
    let spans = (
        elem_span(sums, count),
        f64_span(out.cast_const(), count),
        elem_span(open.cast_const(), count),
    );
    let (Ok(from), Ok(to), Ok(_)) = spans else {
        return RGSAFEMATH_ERR_INVALID_ARG;
    };
    if n_open.is_null() || ranges_overlap(from, to) {
        return RGSAFEMATH_ERR_INVALID_ARG;
    }
    let mut places = Vec::new();
    if count > 0 {
        let sums = unsafe { slice::from_raw_parts(sums, count) };
        places = round_partial_sums(sums, unsafe { slice::from_raw_parts_mut(out, count) });
        unsafe { slice::from_raw_parts_mut(open, places.len()) }.copy_from_slice(&places);
    }
    unsafe { *n_open = places.len() };
    RGSAFEMATH_OK
}

/// The digits of a NaN.
fn nan_digits() -> SumDigits {
    SumDigits::sum(&[f64::NAN])
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_sum_digits(xs: *const f64, n: usize, digits: *mut SumDigits) {
    let sum = if xs.is_null() {
        SumDigits::sum(&[])
    } else {
        unsafe { view_f64(xs, n) }.map_or_else(|_| nan_digits(), SumDigits::sum)
    };
    if !digits.is_null() {
        unsafe { digits.write_unaligned(sum) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_dot_digits(
    x: *const f64,
    y: *const f64,
    n: usize,
    digits: *mut SumDigits,
) {
    let sum = if x.is_null() || y.is_null() {
        SumDigits::sum(&[])
    } else {
        match unsafe { (view_f64(x, n), view_f64(y, n)) } {
            (Ok(x), Ok(y)) => SumDigits::dot(x, y),
            _ => nan_digits(),
        }
    };
    if !digits.is_null() {
        unsafe { digits.write_unaligned(sum) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_round_digits(digits: *const SumDigits) -> f64 {
    if digits.is_null() {
        return 0.0;
    }
    unsafe { digits.read_unaligned() }.rounded()
}

/// The sum of each column of a matrix that is stored row by row.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_repro_sum_columns(
    xs: *const f64,
    rows: usize,
    columns: usize,
    out: *mut f64,
) -> i32 {
    let Some(n) = rows.checked_mul(columns) else {
        return RGSAFEMATH_ERR_SHAPE;
    };
    match (f64_span(xs, n), f64_span(out.cast_const(), columns)) {
        (Ok(xs), Ok(out)) if ranges_overlap(xs, out) => return RGSAFEMATH_ERR_INVALID_ARG,
        _ => {}
    }
    match unsafe { (view_f64(xs, n), view_f64_mut(out, columns)) } {
        (Ok(xs), Ok(out)) => {
            repro_sum_columns(xs, out);
            RGSAFEMATH_OK
        }
        (Err(error), _) | (_, Err(error)) => error,
    }
}

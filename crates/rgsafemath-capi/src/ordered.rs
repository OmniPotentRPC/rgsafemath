// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! C ABI for the ordered binary64 reductions.
//!
//! Status codes are those of [`OrderedError`], and 0 for success.

use super::buffers::{Span, elem_span, overlap, store, view, view_mut};
use rgsafemath_core::{OrderedError, OrderedF64, OrderedOp};

fn code(run: impl FnOnce() -> Result<(), OrderedError>) -> i32 {
    run().err().map_or(0, |e| e as i32)
}

/// [`elem_span`] with the error of this interface.
fn span<T>(ptr: *const T, len: usize) -> Result<Span, OrderedError> {
    elem_span(ptr, len).map_err(|_| OrderedError::Invalid)
}

/// Moves a state to the heap and hands it to the caller. An error gives a null pointer.
fn handle(state: Result<OrderedF64, OrderedError>) -> *mut OrderedF64 {
    state.map_or(core::ptr::null_mut(), |s| Box::into_raw(Box::new(s)))
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_ordered_new(stream: u64, len: u64, operation: u8) -> *mut OrderedF64 {
    handle(OrderedOp::try_from(operation).and_then(|op| OrderedF64::new(stream, len, op)))
}

/// # Safety
/// `state` is null or a live handle, which this call ends.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_free(state: *mut OrderedF64) {
    if span(state, 1).is_ok() {
        drop(unsafe { Box::from_raw(state) });
    }
}

/// # Safety
/// `state` is null or a live handle that no other thread uses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_push_bits(
    state: *mut OrderedF64,
    index: u64,
    value_bits: u64,
) -> i32 {
    code(|| {
        span(state, 1)?;
        unsafe { &mut *state }.push_bits(index, value_bits)
    })
}

/// # Safety
/// `state` is null or a live handle that no other thread uses. `data` addresses `n` readable
/// values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_push_span_bits(
    state: *mut OrderedF64,
    start: u64,
    data: *const u64,
    n: usize,
) -> i32 {
    code(|| {
        if overlap(span(state, 1)?, span(data, n)?) {
            return Err(OrderedError::Overlap);
        }
        let data = unsafe { view(data, n) }.map_err(|_| OrderedError::Invalid)?;
        unsafe { &mut *state }.push_span_bits(start, data)
    })
}

/// # Safety
/// `state` is null or a live handle that no other thread uses, and `other` is null or a live
/// handle that no other thread changes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_merge(
    state: *mut OrderedF64,
    other: *const OrderedF64,
) -> i32 {
    code(|| {
        if core::ptr::eq(state, other) || overlap(span(state, 1)?, span(other, 1)?) {
            return Err(OrderedError::Overlap);
        }
        unsafe { (*state).merge(&*other) }
    })
}

/// # Safety
/// `state` is null or a live handle that no other thread changes. `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_finish_bits(
    state: *const OrderedF64,
    out: *mut u64,
) -> i32 {
    code(|| {
        span(state, 1)?;
        span(out, 1)?;
        let bits = unsafe { &*state }.finish_bits()?;
        unsafe { store(out, &[bits]) }.map_err(|_| OrderedError::Invalid)
    })
}

/// # Safety
/// `state` is null, which gives 0, or a live handle that no other thread changes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_wire_size(state: *const OrderedF64) -> usize {
    if span(state, 1).is_err() {
        return 0;
    }
    unsafe { &*state }.wire_size().unwrap_or(0)
}

/// # Safety
/// `state` is null or a live handle that no other thread changes. `out` addresses `n` writable
/// bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_write_wire(
    state: *const OrderedF64,
    out: *mut u8,
    n: usize,
) -> i32 {
    code(|| {
        if out.is_null() {
            return Err(OrderedError::Buffer);
        }
        let out_span = elem_span(out, n).map_err(|_| OrderedError::Buffer)?;
        if overlap(span(state, 1)?, out_span) {
            return Err(OrderedError::Overlap);
        }
        let out = unsafe { view_mut(out, n) }.map_err(|_| OrderedError::Buffer)?;
        unsafe { &*state }.write_wire(out).map(|_| ())
    })
}

/// # Safety
/// `data` addresses `n` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_from_wire(
    data: *const u8,
    n: usize,
) -> *mut OrderedF64 {
    let bytes = unsafe { view(data, n) }.map_err(|_| OrderedError::Invalid);
    handle(bytes.and_then(OrderedF64::from_wire))
}

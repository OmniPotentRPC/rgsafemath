// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

use core::slice;
use rgsafemath_core::{OrderedError, OrderedF64, OrderedOp};
use std::boxed::Box;

fn code<T>(r: Result<T, OrderedError>) -> i32 {
    r.map_or_else(|e| e as i32, |_| 0)
}

fn ranges_overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

fn object_span<T>(ptr: *const T) -> Option<(usize, usize)> {
    if ptr.is_null() || !ptr.is_aligned() {
        return None;
    }
    let start = ptr as usize;
    start
        .checked_add(core::mem::size_of::<T>())
        .map(|end| (start, end))
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_ordered_new(stream: u64, len: u64, operation: u8) -> *mut OrderedF64 {
    OrderedOp::try_from(operation)
        .and_then(|op| OrderedF64::new(stream, len, op))
        .ok()
        .map_or(core::ptr::null_mut(), |s| Box::into_raw(Box::new(s)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_free(state: *mut OrderedF64) {
    if state.is_null() || !state.is_aligned() {
        return;
    }
    drop(unsafe { Box::from_raw(state) });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_push_bits(
    state: *mut OrderedF64,
    index: u64,
    value_bits: u64,
) -> i32 {
    if state.is_null() || !state.is_aligned() {
        return OrderedError::Invalid as i32;
    }
    let state = unsafe { &mut *state };
    code(state.push_bits(index, value_bits))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_push_span_bits(
    state: *mut OrderedF64,
    start: u64,
    data: *const u64,
    n: usize,
) -> i32 {
    let Some(state_span) = object_span(state.cast_const()) else {
        return OrderedError::Invalid as i32;
    };
    let elem = core::mem::size_of::<u64>();
    let Some(bytes) = n.checked_mul(elem) else {
        return OrderedError::Invalid as i32;
    };
    if bytes > isize::MAX as usize || (n != 0 && (data.is_null() || !data.is_aligned())) {
        return OrderedError::Invalid as i32;
    }
    if n != 0 {
        let data_start = data as usize;
        let Some(data_end) = data_start.checked_add(bytes) else {
            return OrderedError::Invalid as i32;
        };
        if ranges_overlap(state_span, (data_start, data_end)) {
            return OrderedError::Overlap as i32;
        }
    }
    let state = unsafe { &mut *state };
    let data = if n == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(data, n) }
    };
    code(state.push_span_bits(start, data))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_merge(
    state: *mut OrderedF64,
    other: *const OrderedF64,
) -> i32 {
    if core::ptr::eq(state.cast_const(), other) {
        return OrderedError::Overlap as i32;
    }
    let (Some(state_span), Some(other_span)) =
        (object_span(state.cast_const()), object_span(other))
    else {
        return OrderedError::Invalid as i32;
    };
    if ranges_overlap(state_span, other_span) {
        return OrderedError::Overlap as i32;
    }
    let state = unsafe { &mut *state };
    let other = unsafe { &*other };
    code(state.merge(other))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_finish_bits(
    state: *const OrderedF64,
    out: *mut u64,
) -> i32 {
    if out.is_null() || !out.is_aligned() {
        return OrderedError::Invalid as i32;
    }
    if state.is_null() || !state.is_aligned() {
        return OrderedError::Invalid as i32;
    }
    match unsafe { &*state }.finish_bits() {
        Ok(bits) => {
            unsafe { out.write(bits) };
            0
        }
        Err(e) => e as i32,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_wire_size(state: *const OrderedF64) -> usize {
    if state.is_null() || !state.is_aligned() {
        return 0;
    }
    unsafe { &*state }.wire_size().unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_write_wire(
    state: *const OrderedF64,
    out: *mut u8,
    n: usize,
) -> i32 {
    if out.is_null() || n > isize::MAX as usize {
        return OrderedError::Buffer as i32;
    }
    let out_start = out as usize;
    let Some(out_end) = out_start.checked_add(n) else {
        return OrderedError::Buffer as i32;
    };
    let Some(state_span) = object_span(state) else {
        return OrderedError::Invalid as i32;
    };
    if n != 0 && ranges_overlap(state_span, (out_start, out_end)) {
        return OrderedError::Overlap as i32;
    }
    let out_buf = if n == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(out, n) }
    };
    code(unsafe { &*state }.write_wire(out_buf))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_from_wire(
    data: *const u8,
    n: usize,
) -> *mut OrderedF64 {
    if data.is_null() || n > isize::MAX as usize || (data as usize).checked_add(n).is_none() {
        return core::ptr::null_mut();
    }
    OrderedF64::from_wire(unsafe { slice::from_raw_parts(data, n) })
        .ok()
        .map_or(core::ptr::null_mut(), |s| Box::into_raw(Box::new(s)))
}

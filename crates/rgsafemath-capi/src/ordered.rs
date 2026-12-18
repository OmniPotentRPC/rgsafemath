// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

use core::slice;
use rgsafemath_core::{OrderedError, OrderedF64, OrderedOp};
use std::boxed::Box;

fn code<T>(r: Result<T, OrderedError>) -> i32 {
    r.map_or_else(|e| e as i32, |_| 0)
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
    if !state.is_null() {
        drop(unsafe { Box::from_raw(state) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_push_bits(
    state: *mut OrderedF64,
    index: u64,
    value_bits: u64,
) -> i32 {
    let Some(state) = (unsafe { state.as_mut() }) else {
        return OrderedError::Invalid as i32;
    };
    code(state.push_bits(index, value_bits))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_push_span_bits(
    state: *mut OrderedF64,
    start: u64,
    data: *const u64,
    n: usize,
) -> i32 {
    let Some(state) = (unsafe { state.as_mut() }) else {
        return OrderedError::Invalid as i32;
    };
    if n > isize::MAX as usize / core::mem::size_of::<u64>()
        || (n != 0 && (data.is_null() || !data.is_aligned()))
    {
        return OrderedError::Invalid as i32;
    }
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
    let (Some(state), Some(other)) = (unsafe { (state.as_mut(), other.as_ref()) }) else {
        return OrderedError::Invalid as i32;
    };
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
    let Some(state) = (unsafe { state.as_ref() }) else {
        return OrderedError::Invalid as i32;
    };
    match state.finish_bits() {
        Ok(bits) => {
            unsafe { out.write(bits) };
            0
        }
        Err(e) => e as i32,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_wire_size(state: *const OrderedF64) -> usize {
    unsafe { state.as_ref() }
        .and_then(OrderedF64::wire_size)
        .unwrap_or(0)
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
    let Some(state) = (unsafe { state.as_ref() }) else {
        return OrderedError::Invalid as i32;
    };
    code(state.write_wire(unsafe { slice::from_raw_parts_mut(out, n) }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_ordered_from_wire(
    data: *const u8,
    n: usize,
) -> *mut OrderedF64 {
    if data.is_null() || n > isize::MAX as usize {
        return core::ptr::null_mut();
    }
    OrderedF64::from_wire(unsafe { slice::from_raw_parts(data, n) })
        .ok()
        .map_or(core::ptr::null_mut(), |s| Box::into_raw(Box::new(s)))
}

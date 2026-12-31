// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! nvptx64 kernels for the means and the row reductions.
//!
//! `rgsafemath_cuda_rows.hpp` loads this PTX and launches these entries.

#![allow(unsafe_op_in_unsafe_fn)]

extern crate self as rgsafemath_core;

use core::alloc::{GlobalAlloc, Layout};
use core::arch::nvptx;

unsafe extern "C" {
    fn malloc(size: usize) -> *mut u8;
    fn free(ptr: *mut u8);
}

struct DeviceAlloc;

unsafe impl GlobalAlloc for DeviceAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        malloc(layout.size().max(layout.align()).max(1))
    }

    unsafe fn dealloc(&self, ptr: *mut u8, _layout: Layout) {
        free(ptr);
    }
}

#[global_allocator]
static ALLOC: DeviceAlloc = DeviceAlloc;

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    unsafe { nvptx::trap() }
}

fn grid_index() -> (u64, u64) {
    let thread = unsafe { nvptx::_thread_idx_x() } as u64;
    let block = unsafe { nvptx::_block_idx_x() } as u64;
    let dim = unsafe { nvptx::_block_dim_x() } as u64;
    let grid = unsafe { nvptx::_grid_dim_x() } as u64;
    (block * dim + thread, dim * grid)
}

/// The host's `mean2_by`, so an empty mean has the bits it has there. A NaN among the values can
/// lose its payload, because a CUDA operation returns the canonical NaN.
unsafe fn mean2_of(x: *const f64, n: u64, count: f64) -> f64 {
    let values = if n == 0 || x.is_null() {
        &[]
    } else {
        core::slice::from_raw_parts(x, n as usize)
    };
    rgsafemath_core::mean2_by(values, count)
}

unsafe fn repro_dot_of(x: *const f64, y: *const f64, n: u64) -> f64 {
    let mut acc = rgsafemath_core::ReproAcc::new();
    let mut i = 0u64;
    while i < n {
        rgsafemath_core::ReproAcc::add_prod(&mut acc, *x.add(i as usize), *y.add(i as usize));
        i += 1;
    }
    rgsafemath_core::ReproAcc::finalize(&acc)
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn rgsafemath_sum2_rows_acc(
    x: *const f64,
    rows: u64,
    width: u64,
    out: *mut f64,
) {
    let (mut row, stride) = grid_index();
    while row < rows {
        let start = row.wrapping_mul(width) as usize;
        let value = if width == 0 || x.is_null() {
            0.0
        } else {
            let slice = core::slice::from_raw_parts(x.add(start), width as usize);
            rgsafemath_core::sum2_acc(slice).value()
        };
        *out.add(row as usize) = value;
        row = row.wrapping_add(stride);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn rgsafemath_dot2_rows_acc(
    x: *const f64,
    y: *const f64,
    rows: u64,
    width: u64,
    out: *mut f64,
) {
    let (mut row, stride) = grid_index();
    while row < rows {
        let start = row.wrapping_mul(width) as usize;
        let value = if width == 0 || x.is_null() || y.is_null() {
            0.0
        } else {
            let left = core::slice::from_raw_parts(x.add(start), width as usize);
            let right = core::slice::from_raw_parts(y.add(start), width as usize);
            rgsafemath_core::dot2(left, right)
        };
        *out.add(row as usize) = value;
        row = row.wrapping_add(stride);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn rgsafemath_mean2_seq(
    x: *const f64,
    n: u64,
    count: *const f64,
    out: *mut f64,
) {
    if grid_index().0 != 0 || out.is_null() || count.is_null() {
        return;
    }
    *out = mean2_of(x, n, *count);
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn rgsafemath_mean2_rows(
    x: *const f64,
    rows: u64,
    width: u64,
    out: *mut f64,
) {
    let (mut row, stride) = grid_index();
    while row < rows {
        let base = x.wrapping_add(row.wrapping_mul(width) as usize);
        *out.add(row as usize) = mean2_of(base, width, width as f64);
        row = row.wrapping_add(stride);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn rgsafemath_log_sum_exp_rows(
    x: *const f64,
    rows: u64,
    width: u64,
    out: *mut f64,
) {
    let (mut row, stride) = grid_index();
    while row < rows {
        let start = row.wrapping_mul(width) as usize;
        let value = if width == 0 || x.is_null() {
            f64::NEG_INFINITY
        } else {
            let slice = core::slice::from_raw_parts(x.add(start), width as usize);
            rgsafemath_core::log_sum_exp_certified(slice)
        };
        *out.add(row as usize) = value;
        row = row.wrapping_add(stride);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn rgsafemath_log_softmax_rows(
    x: *const f64,
    rows: u64,
    width: u64,
    out: *mut f64,
) {
    let (mut row, stride) = grid_index();
    while row < rows {
        let start = row.wrapping_mul(width) as usize;
        if width == 0 || x.is_null() {
            row = row.wrapping_add(stride);
            continue;
        }
        let slice = core::slice::from_raw_parts(x.add(start), width as usize);
        let total = rgsafemath_core::log_sum_exp_certified(slice);
        let mut k = 0u64;
        while k < width {
            *out.add(start + k as usize) = *x.add(start + k as usize) - total;
            k += 1;
        }
        row = row.wrapping_add(stride);
    }
}

/// Same `repro_dot` as one row. A stride of 0 reads that operand's first row again.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn rgsafemath_repro_dot_rows_strided(
    x: *const f64,
    y: *const f64,
    rows: u64,
    width: u64,
    x_stride: u64,
    y_stride: u64,
    out: *mut f64,
) {
    let (mut row, stride) = grid_index();
    while row < rows {
        let xs = x.wrapping_add(row.wrapping_mul(x_stride) as usize);
        let ys = y.wrapping_add(row.wrapping_mul(y_stride) as usize);
        *out.add(row as usize) = repro_dot_of(xs, ys, width);
        row = row.wrapping_add(stride);
    }
}

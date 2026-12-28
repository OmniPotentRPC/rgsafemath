// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Face-neighbor stencil on a curve of contiguous bricks.
//!
//! A Morton, Hilbert, or Peano index names one brick.
//! Inside that brick the last axis is contiguous.
//! Face neighbors are a fixed stride or the matching face of the next brick.
//! The ordered sum matches the decode body.
//!
//! Rohit Goswami, Amrita Goswami, and Debabrata Goswami,
//! "Space Filling Curves: Heuristics For Semi Classical Lasing Computations",
//! URSI AP-RASC 2019.
//! <https://doi.org/10.23919/ursiap-rasc.2019.8738612>

#![allow(clippy::too_many_arguments)]

use super::super::{Boundary, GridLayout, VectorLayout};
use super::{Form, Lanes, StencilMemory, StencilOptions, axis_neighbor, form_of, lanes, store_at};
use alloc::vec;

fn brick_volume(g: &GridLayout) -> u64 {
    let mut n = 1u64;
    for axis in 0..g.dim() as usize {
        n *= g.tile()[axis];
    }
    n
}

fn comp_step(g: &GridLayout) -> usize {
    if g.vector() == VectorLayout::AoS {
        3
    } else {
        1
    }
}

fn cell_u(cell: [usize; 3], dim: u32) -> [u64; 3] {
    let mut c = [cell[0] as u64, cell[1] as u64, cell[2] as u64];
    if dim == 2 {
        c[2] = 0;
    }
    c
}

fn slot_ptr(
    g: &GridLayout,
    input: *const f64,
    cell: [usize; 3],
    comp: usize,
) -> Option<*const f64> {
    let d = g.index(cell_u(cell, g.dim()))?;
    // Safety: the cell is inside the padded grid, so the slot is in range.
    Some(unsafe { input.add(g.slot(d, comp)) })
}

fn neighbor_ptr(
    g: &GridLayout,
    input: *const f64,
    cell: [usize; 3],
    axis: usize,
    plus: bool,
    boundary: Boundary,
    comp: usize,
) -> Option<*const f64> {
    let n = axis_neighbor(cell[axis], g.extent()[axis] as usize, plus, boundary)?;
    let mut nb = cell;
    nb[axis] = n;
    slot_ptr(g, input, nb, comp)
}

fn zero_cells(g: &GridLayout, output: *mut f64, d0: u64, n: usize) {
    let comps = g.vector().components();
    for i in 0..n {
        for comp in 0..comps {
            store_at(output, g.slot(d0 + i as u64, comp), 0.0);
        }
    }
}

fn zero_partial(g: &GridLayout, output: *mut f64, origin: [u64; 3]) {
    let dim = g.dim() as usize;
    let tile = g.tile();
    let extent = g.extent();
    let mut local = [0u64; 3];
    let limits = [tile[0], tile[1], if dim == 3 { tile[2] } else { 1 }];
    for lx in 0..limits[0] {
        local[0] = lx;
        for ly in 0..limits[1] {
            local[1] = ly;
            for lz in 0..limits[2] {
                local[2] = if dim == 3 { lz } else { 0 };
                let mut cell = [0u64; 3];
                let mut inside = true;
                for axis in 0..dim {
                    cell[axis] = origin[axis] + local[axis];
                    if cell[axis] >= extent[axis] {
                        inside = false;
                    }
                }
                if dim == 2 {
                    cell[2] = 0;
                }
                if inside {
                    continue;
                }
                if let Some(d) = g.index(cell) {
                    zero_cells(g, output, d, 1);
                }
            }
        }
    }
}

fn store_row(src: *const f64, dst: *mut f64, width: usize, step: usize, stream: bool, lane: Lanes) {
    if step == 1 {
        if stream {
            super::store_stream_row(src, dst, width, lane);
        } else {
            // Safety: the row is contiguous and the caller keeps it inside the output.
            unsafe { core::ptr::copy_nonoverlapping(src, dst, width) };
        }
        return;
    }
    for i in 0..width {
        // Safety: component `i` is `step` scalars past the previous one.
        unsafe { *dst.add(i * step) = *src.add(i) };
    }
}

fn curve_tile_2d(
    g: &GridLayout,
    input: *const f64,
    output: *mut f64,
    origin: [usize; 3],
    len: [usize; 3],
    boundary: Boundary,
    form: Form,
    lane: Lanes,
    ahead: usize,
    stream: bool,
    staged_in: &mut [f64],
    staged_out: &mut [f64],
    zeros: *const f64,
) {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = zeros;
    let y0 = origin[0];
    let x0 = origin[1];
    let height = len[0];
    let width = len[1];
    if width == 0 || height == 0 {
        return;
    }
    let step = comp_step(g);
    let row_stride = g.tile()[1] as usize * step;
    for comp in 0..g.vector().components() {
        let start = [y0, x0, 0];
        let above = neighbor_ptr(g, input, start, 0, false, boundary, comp);
        let mut bottom = start;
        bottom[0] = y0 + height - 1;
        let below = neighbor_ptr(g, input, bottom, 0, true, boundary, comp);
        let left_col = neighbor_ptr(g, input, start, 1, false, boundary, comp);
        let mut right_cell = start;
        right_cell[1] = x0 + width - 1;
        let right_col = neighbor_ptr(g, input, right_cell, 1, true, boundary, comp);
        let Some(origin_d) = g.index(cell_u(start, 2)) else {
            continue;
        };
        let scalar0 = g.slot(origin_d, comp);
        let center0 = unsafe { input.add(scalar0) };
        let dst0 = unsafe { output.add(scalar0) };
        #[cfg(target_arch = "x86_64")]
        if step == 1 && form == Form::Ordered && matches!(lane, Lanes::Avx512) {
            let (left_ptr, left_stride) = match left_col {
                Some(ptr) => (ptr, row_stride),
                None => (zeros, 0),
            };
            let (right_ptr, right_stride) = match right_col {
                Some(ptr) => (ptr, row_stride),
                None => (zeros, 0),
            };
            // Safety: this host lane set includes AVX-512F, and each brick row is contiguous.
            unsafe {
                super::brick_tile_dispatch(
                    stream,
                    center0,
                    dst0,
                    above.unwrap_or(zeros),
                    below.unwrap_or(zeros),
                    left_ptr,
                    right_ptr,
                    left_stride,
                    right_stride,
                    height,
                    width,
                    row_stride,
                    ahead,
                );
            }
            continue;
        }
        for iy in 0..height {
            let center = unsafe { center0.add(iy * row_stride) };
            let up = if iy == 0 {
                above
            } else {
                Some(unsafe { center.sub(row_stride) })
            };
            let down = if iy + 1 == height {
                below
            } else {
                Some(unsafe { center.add(row_stride) })
            };
            let left = match left_col {
                Some(ptr) => unsafe { *ptr.add(iy * row_stride) },
                None => 0.0,
            };
            let right = match right_col {
                Some(ptr) => unsafe { *ptr.add(iy * row_stride) },
                None => 0.0,
            };
            let result = super::run_brick_line(
                staged_in,
                staged_out,
                &[up, down],
                center,
                left,
                right,
                width,
                step,
                form,
                lane,
                ahead,
            );
            let dst = unsafe { dst0.add(iy * row_stride) };
            store_row(result, dst, width, step, stream, lane);
        }
    }
}

fn moved(ptr: Option<*const f64>, index: usize, stride: usize) -> Option<*const f64> {
    ptr.map(|base| unsafe { base.add(index * stride) })
}

fn curve_tile_3d(
    g: &GridLayout,
    input: *const f64,
    output: *mut f64,
    origin: [usize; 3],
    len: [usize; 3],
    boundary: Boundary,
    form: Form,
    lane: Lanes,
    ahead: usize,
    stream: bool,
    staged_in: &mut [f64],
    staged_out: &mut [f64],
) {
    let z0 = origin[0];
    let y0 = origin[1];
    let x0 = origin[2];
    let depth = len[0];
    let height = len[1];
    let width = len[2];
    if width == 0 || height == 0 || depth == 0 {
        return;
    }
    let step = comp_step(g);
    let row_stride = g.tile()[2] as usize * step;
    let plane_stride = g.tile()[1] as usize * row_stride;
    for comp in 0..g.vector().components() {
        let start = [z0, y0, x0];
        let z_minus = neighbor_ptr(g, input, start, 0, false, boundary, comp);
        let mut z_last = start;
        z_last[0] = z0 + depth - 1;
        let z_plus = neighbor_ptr(g, input, z_last, 0, true, boundary, comp);
        let y_minus = neighbor_ptr(g, input, start, 1, false, boundary, comp);
        let mut y_last = start;
        y_last[1] = y0 + height - 1;
        let y_plus = neighbor_ptr(g, input, y_last, 1, true, boundary, comp);
        let left_col = neighbor_ptr(g, input, start, 2, false, boundary, comp);
        let mut right_cell = start;
        right_cell[2] = x0 + width - 1;
        let right_col = neighbor_ptr(g, input, right_cell, 2, true, boundary, comp);
        let Some(origin_d) = g.index(cell_u(start, 3)) else {
            continue;
        };
        let scalar0 = g.slot(origin_d, comp);
        let center0 = unsafe { input.add(scalar0) };
        let dst0 = unsafe { output.add(scalar0) };
        for iz in 0..depth {
            for iy in 0..height {
                let center = unsafe { center0.add(iz * plane_stride + iy * row_stride) };
                let zm = if iz == 0 {
                    moved(z_minus, iy, row_stride)
                } else {
                    Some(unsafe { center.sub(plane_stride) })
                };
                let zp = if iz + 1 == depth {
                    moved(z_plus, iy, row_stride)
                } else {
                    Some(unsafe { center.add(plane_stride) })
                };
                let ym = if iy == 0 {
                    moved(y_minus, iz, plane_stride)
                } else {
                    Some(unsafe { center.sub(row_stride) })
                };
                let yp = if iy + 1 == height {
                    moved(y_plus, iz, plane_stride)
                } else {
                    Some(unsafe { center.add(row_stride) })
                };
                let left = match left_col {
                    Some(ptr) => unsafe { *ptr.add(iz * plane_stride + iy * row_stride) },
                    None => 0.0,
                };
                let right = match right_col {
                    Some(ptr) => unsafe { *ptr.add(iz * plane_stride + iy * row_stride) },
                    None => 0.0,
                };
                let result = super::run_brick_line(
                    staged_in,
                    staged_out,
                    &[zm, zp, ym, yp],
                    center,
                    left,
                    right,
                    width,
                    step,
                    form,
                    lane,
                    ahead,
                );
                let dst = unsafe { dst0.add(iz * plane_stride + iy * row_stride) };
                store_row(result, dst, width, step, stream, lane);
            }
        }
    }
}

fn one_brick(
    g: &GridLayout,
    input: *const f64,
    output: *mut f64,
    boundary: Boundary,
    form: Form,
    lane: Lanes,
    ahead: usize,
    stream: bool,
    staged_in: &mut [f64],
    staged_out: &mut [f64],
    zeros: *const f64,
    vol: u64,
    brick: u64,
) {
    let Some(origin_u) = g.cell(brick * vol) else {
        return;
    };
    let dim = g.dim() as usize;
    let extent = g.extent();
    let tile = g.tile();
    if (0..dim).any(|axis| origin_u[axis] >= extent[axis]) {
        zero_cells(g, output, brick * vol, vol as usize);
        return;
    }
    let mut len = [0usize; 3];
    let mut origin = [0usize; 3];
    for axis in 0..dim {
        origin[axis] = origin_u[axis] as usize;
        len[axis] = (tile[axis] as usize).min((extent[axis] - origin_u[axis]) as usize);
    }
    if dim == 2 {
        curve_tile_2d(
            g, input, output, origin, len, boundary, form, lane, ahead, stream, staged_in,
            staged_out, zeros,
        );
    } else {
        curve_tile_3d(
            g, input, output, origin, len, boundary, form, lane, ahead, stream, staged_in,
            staged_out,
        );
    }
    let full = (0..dim).all(|axis| origin_u[axis] + tile[axis] <= extent[axis]);
    if !full {
        zero_partial(g, output, origin_u);
    }
}

fn visit(
    g: &GridLayout,
    input: &[f64],
    output: *mut f64,
    boundary: Boundary,
    form: Form,
    lane: Lanes,
    ahead: usize,
    stream: bool,
    vol: u64,
    first: u64,
    last: u64,
) {
    let dim = g.dim() as usize;
    let fast = g.tile()[dim - 1] as usize;
    let slots = if dim == 3 { 5 } else { 3 };
    let cap = slots * (fast + 2) + 16;
    let mut staged_in = vec![0.0; cap];
    let mut staged_out = vec![0.0; cap];
    let zeros = vec![0.0; fast + 16];
    let input_ptr = input.as_ptr();
    for brick in first..last {
        one_brick(
            g,
            input_ptr,
            output,
            boundary,
            form,
            lane,
            ahead,
            stream,
            &mut staged_in,
            &mut staged_out,
            zeros.as_ptr(),
            vol,
            brick,
        );
    }
}

/// One step over every curve brick.
pub(super) fn curve_brick_all(
    g: &GridLayout,
    input: &[f64],
    output: *mut f64,
    boundary: Boundary,
    opts: StencilOptions,
) -> bool {
    let vol = brick_volume(g);
    if vol == 0 || !g.cells().is_multiple_of(vol) {
        return false;
    }
    let n = g.cells() / vol;
    let form = form_of(opts.body);
    let lane = lanes(opts.body);
    let ahead = opts.ahead();
    let stream = opts.memory == StencilMemory::Streaming;
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    if super::brick_step::launch_workers(g, opts, input.len()) {
        use rayon::prelude::*;
        let workers = rayon::current_num_threads().max(1);
        let by_workers = (n as usize / workers).max(1);
        let by_chunk = if opts.chunk_cells == 0 {
            by_workers
        } else {
            (opts.chunk_cells / vol as usize).max(1)
        };
        let chunk = by_chunk.max(1);
        let chunks = (n as usize).div_ceil(chunk);
        let out = super::OutPtr(output);
        (0..chunks).into_par_iter().for_each(|k| {
            #[allow(clippy::redundant_locals)]
            let out = out;
            let first = (k * chunk) as u64;
            let last = ((k + 1) * chunk).min(n as usize) as u64;
            visit(
                g, input, out.0, boundary, form, lane, ahead, stream, vol, first, last,
            );
        });
        if stream {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                core::arch::x86_64::_mm_sfence();
            }
        }
        return true;
    }
    visit(
        g, input, output, boundary, form, lane, ahead, stream, vol, 0, n,
    );
    if stream {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::x86_64::_mm_sfence();
        }
    }
    true
}

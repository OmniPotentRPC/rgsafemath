// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Several face-neighbor steps inside one spatial tile.
//!
//! The tile holds the cells a later step reads.
//! A periodic edge carries the wrapped strip in that tile.
//! Zero and clamp edges keep one ghost layer.
//! The arithmetic is the one-step body, so the bits match repeated calls.
//! Datta et al. 2008, Nguyen et al. 2010, and Bandishti et al. 2012
//! keep several steps inside a cache tile.
//! <https://doi.org/10.1109/sc.2008.5222004>
//! <https://doi.org/10.1109/sc.2010.2>
//! <https://doi.org/10.1109/sc.2012.107>

#![allow(clippy::too_many_arguments)]

use super::super::{Boundary, GridLayout, GridOrder, VectorLayout};
use super::{
    Form, Lanes, Run, StencilBody, StencilOptions, form_of, interior_run, lanes, store_at,
};
use alloc::vec;
use alloc::vec::Vec;

/// One rectangular piece of an axis, in global coordinates.
struct Axis {
    pieces: [[usize; 2]; 2],
    n_pieces: usize,
    ghost_lo: bool,
    ghost_hi: bool,
}

impl Axis {
    fn real_len(&self) -> usize {
        let mut n = 0usize;
        for piece in self.pieces.iter().take(self.n_pieces) {
            n += piece[1] - piece[0];
        }
        n
    }

    fn buffer_len(&self) -> usize {
        self.real_len() + usize::from(self.ghost_lo) + usize::from(self.ghost_hi)
    }

    fn global(&self, real_index: usize) -> usize {
        let mut left = real_index;
        for piece in self.pieces.iter().take(self.n_pieces) {
            let n = piece[1] - piece[0];
            if left < n {
                return piece[0] + left;
            }
            left -= n;
        }
        0
    }

    /// Local buffer index of a global coordinate stored in this axis.
    fn local_of(&self, global: usize) -> Option<usize> {
        let mut base = 0usize;
        for piece in self.pieces.iter().take(self.n_pieces) {
            if global >= piece[0] && global < piece[1] {
                return Some(base + (global - piece[0]) + usize::from(self.ghost_lo));
            }
            base += piece[1] - piece[0];
        }
        None
    }
}

fn linear(lo: usize, hi: usize, ghost_lo: bool, ghost_hi: bool) -> Axis {
    Axis {
        pieces: [[lo, hi], [0, 0]],
        n_pieces: 1,
        ghost_lo,
        ghost_hi,
    }
}

fn full_periodic(ext: usize) -> Axis {
    Axis {
        pieces: [[0, ext], [0, 0]],
        n_pieces: 1,
        ghost_lo: true,
        ghost_hi: true,
    }
}

/// Cells of one axis that `k` steps of `[out_lo, out_hi)` read.
fn axis_map(ext: usize, out_lo: usize, out_hi: usize, k: usize, boundary: Boundary) -> Axis {
    if out_lo >= out_hi || ext == 0 {
        return linear(0, 1, false, false);
    }
    let need_lo = out_lo as isize - k as isize;
    let need_hi = out_hi.saturating_add(k);
    if need_lo >= 0 && need_hi <= ext {
        return linear(need_lo as usize, need_hi, false, false);
    }
    if boundary != Boundary::Periodic {
        let lo = need_lo.max(0) as usize;
        let hi = need_hi.min(ext);
        return linear(lo, hi, lo == 0, hi == ext);
    }
    periodic_axis(ext, out_lo, out_hi, k)
}

fn periodic_axis(ext: usize, out_lo: usize, out_hi: usize, k: usize) -> Axis {
    if out_lo == 0 && out_hi == ext {
        return full_periodic(ext);
    }
    let left = k.saturating_sub(out_lo);
    let right = out_hi.saturating_add(k).saturating_sub(ext);
    if left > 0 && right > 0 {
        return full_periodic(ext);
    }
    if left > 0 {
        let span = left.saturating_add(k);
        if span >= ext {
            return full_periodic(ext);
        }
        let main_hi = out_hi.saturating_add(k).min(ext);
        if main_hi >= ext - span {
            return full_periodic(ext);
        }
        return Axis {
            pieces: [[ext - span, ext], [0, main_hi]],
            n_pieces: 2,
            ghost_lo: false,
            ghost_hi: false,
        };
    }
    if right > 0 {
        let span = right.saturating_add(k);
        let main_lo = out_lo.saturating_sub(k);
        if main_lo == 0 || span >= main_lo {
            return full_periodic(ext);
        }
        return Axis {
            pieces: [[main_lo, ext], [0, span]],
            n_pieces: 2,
            ghost_lo: false,
            ghost_hi: false,
        };
    }
    linear(0, ext, true, true)
}

struct Tile {
    origin: [usize; 3],
    size: [usize; 3],
}

fn regions(ext: usize, k: usize) -> Vec<(usize, usize)> {
    if k == 0 || ext <= 2 * k {
        vec![(0, ext)]
    } else {
        vec![(0, k), (k, ext - k), (ext - k, ext)]
    }
}

fn buffer_cells(tile: &Tile, k: usize, ext: [usize; 3], dim: usize, boundary: Boundary) -> usize {
    let mut n = 1usize;
    for (a, &extent) in ext.iter().enumerate().take(dim) {
        let axis = axis_map(
            extent,
            tile.origin[a],
            tile.origin[a] + tile.size[a],
            k,
            boundary,
        );
        n = n.saturating_mul(axis.buffer_len().max(1));
    }
    n
}

fn cache_budget() -> usize {
    #[cfg(feature = "std")]
    let l2 = crate::hwtopo::HardwareTopology::detect().l2_bytes;
    #[cfg(not(feature = "std"))]
    let l2 = crate::hwtopo::HardwareTopology::compile_time_default().l2_bytes;
    let l2 = if l2 == 0 { 256 * 1024 } else { l2 };
    (l2 / 16).max(64)
}

fn push_tile(
    tile: Tile,
    k: usize,
    ext: [usize; 3],
    dim: usize,
    boundary: Boundary,
    budget: usize,
    out: &mut Vec<Tile>,
) {
    if tile.size.iter().take(dim).any(|&s| s == 0) {
        return;
    }
    let cost = buffer_cells(&tile, k, ext, dim, boundary);
    if cost <= budget {
        out.push(tile);
        return;
    }
    let mut axis = 0usize;
    let mut best = 0usize;
    for (a, &size) in tile.size.iter().enumerate().take(dim) {
        if size > best {
            best = size;
            axis = a;
        }
    }
    if best <= 1 {
        out.push(tile);
        return;
    }
    let mid = best / 2;
    let mut left = Tile {
        origin: tile.origin,
        size: tile.size,
    };
    left.size[axis] = mid;
    let mut right = Tile {
        origin: tile.origin,
        size: tile.size,
    };
    right.origin[axis] += mid;
    right.size[axis] = best - mid;
    push_tile(left, k, ext, dim, boundary, budget, out);
    push_tile(right, k, ext, dim, boundary, budget, out);
}

fn plan_tiles(ext: [usize; 3], dim: usize, k: usize, boundary: Boundary) -> Vec<Tile> {
    let budget = cache_budget();
    let xs = regions(ext[0], k);
    let ys = regions(ext[1], k);
    let zs = if dim == 3 {
        regions(ext[2], k)
    } else {
        vec![(0, 1)]
    };
    let mut out = Vec::new();
    for x in &xs {
        for y in &ys {
            for z in &zs {
                let tile = Tile {
                    origin: [x.0, y.0, z.0],
                    size: [x.1 - x.0, y.1 - y.0, if dim == 3 { z.1 - z.0 } else { 1 }],
                };
                push_tile(tile, k, ext, dim, boundary, budget, &mut out);
            }
        }
    }
    out
}

fn pitches(size: [usize; 3], dim: usize) -> [usize; 3] {
    let mut pitch = [0usize; 3];
    pitch[dim - 1] = 1;
    let mut a = dim - 1;
    while a > 0 {
        a -= 1;
        pitch[a] = pitch[a + 1].saturating_mul(size[a + 1]);
    }
    pitch
}

fn index_of(local: [usize; 3], pitch: [usize; 3]) -> usize {
    local[0] * pitch[0] + local[1] * pitch[1] + local[2] * pitch[2]
}

fn load_comp(g: &GridLayout, input: &[f64], cell: [usize; 3], comp: usize) -> f64 {
    let mut c = [cell[0] as u64, cell[1] as u64, cell[2] as u64];
    if g.dim() == 2 {
        c[2] = 0;
    }
    let Some(d) = g.index(c) else {
        return 0.0;
    };
    input[g.slot(d, comp)]
}

fn store_comp(g: &GridLayout, output: *mut f64, cell: [usize; 3], comp: usize, value: f64) {
    let mut c = [cell[0] as u64, cell[1] as u64, cell[2] as u64];
    if g.dim() == 2 {
        c[2] = 0;
    }
    let Some(d) = g.index(c) else {
        return;
    };
    store_at(output, g.slot(d, comp), value);
}

fn update_bounds(axis: &Axis, step: usize) -> (usize, usize) {
    let g0 = usize::from(axis.ghost_lo);
    let rc = axis.real_len();
    if rc == 0 {
        return (0, 0);
    }
    let low = if axis.ghost_lo { g0 } else { step + 1 };
    let high = if axis.ghost_hi {
        g0 + rc
    } else {
        (g0 + rc).saturating_sub(step + 1)
    };
    (low, high)
}

fn copy_in(g: &GridLayout, input: &[f64], dst: &mut [f64], src_d: usize, comp: usize) {
    let len = dst.len();
    match g.vector() {
        VectorLayout::Scalar => {
            let src = src_d;
            dst.copy_from_slice(&input[src..src + len]);
        }
        VectorLayout::SoA => {
            let src = comp * g.cells() as usize + src_d;
            dst.copy_from_slice(&input[src..src + len]);
        }
        VectorLayout::AoS => {
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = input[(src_d + i) * 3 + comp];
            }
        }
    }
}

fn copy_out(g: &GridLayout, src: &[f64], output: *mut f64, dst_d: usize, comp: usize) {
    match g.vector() {
        VectorLayout::Scalar => {
            // Safety: dst_d starts a contiguous run inside the output.
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr(), output.add(dst_d), src.len());
            }
        }
        VectorLayout::SoA => {
            let base = comp * g.cells() as usize + dst_d;
            // Safety: this component plane holds a contiguous run at dst_d.
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr(), output.add(base), src.len());
            }
        }
        VectorLayout::AoS => {
            for (i, &value) in src.iter().enumerate() {
                store_at(output, (dst_d + i) * 3 + comp, value);
            }
        }
    }
}

fn row_major_d(g: &GridLayout, cell: [usize; 3]) -> usize {
    let padded = g.padded;
    let mut d = 0usize;
    for a in 0..g.dim() as usize {
        d = d * padded[a] as usize + cell[a];
    }
    d
}

fn fill_fast_pieces(
    g: &GridLayout,
    input: &[f64],
    buf: &mut [f64],
    axis: &Axis,
    dst_row: usize,
    slow: [usize; 3],
    fast_axis: usize,
    comp: usize,
) {
    let mut local = usize::from(axis.ghost_lo);
    for piece in axis.pieces.iter().take(axis.n_pieces) {
        let len = piece[1] - piece[0];
        let mut cell = slow;
        cell[fast_axis] = piece[0];
        let src_d = row_major_d(g, cell);
        copy_in(
            g,
            input,
            &mut buf[dst_row + local..dst_row + local + len],
            src_d,
            comp,
        );
        local += len;
    }
}

fn fill_row_major(
    g: &GridLayout,
    input: &[f64],
    buf: &mut [f64],
    axes: &[Axis; 3],
    pitch: [usize; 3],
    dim: usize,
    comp: usize,
) -> bool {
    if g.order() != GridOrder::RowMajor {
        return false;
    }
    let g0 = usize::from(axes[0].ghost_lo);
    if dim == 2 {
        for i0 in 0..axes[0].real_len() {
            let gy = axes[0].global(i0);
            let dst_row = (i0 + g0) * pitch[0];
            fill_fast_pieces(g, input, buf, &axes[1], dst_row, [gy, 0, 0], 1, comp);
        }
        return true;
    }
    let g1 = usize::from(axes[1].ghost_lo);
    for i0 in 0..axes[0].real_len() {
        let gz = axes[0].global(i0);
        for i1 in 0..axes[1].real_len() {
            let gy = axes[1].global(i1);
            let dst_row = (i0 + g0) * pitch[0] + (i1 + g1) * pitch[1];
            fill_fast_pieces(g, input, buf, &axes[2], dst_row, [gz, gy, 0], 2, comp);
        }
    }
    true
}

fn fill_real(
    g: &GridLayout,
    input: &[f64],
    buf: &mut [f64],
    axes: &[Axis; 3],
    pitch: [usize; 3],
    dim: usize,
    comp: usize,
) {
    if fill_row_major(g, input, buf, axes, pitch, dim, comp) {
        return;
    }
    let n0 = axes[0].real_len();
    let n1 = axes[1].real_len();
    let n2 = if dim == 3 { axes[2].real_len() } else { 1 };
    let g0 = usize::from(axes[0].ghost_lo);
    let g1 = usize::from(axes[1].ghost_lo);
    let g2 = usize::from(axes[2].ghost_lo);
    for i0 in 0..n0 {
        for i1 in 0..n1 {
            for i2 in 0..n2 {
                let cell = [
                    axes[0].global(i0),
                    axes[1].global(i1),
                    if dim == 3 { axes[2].global(i2) } else { 0 },
                ];
                let local = [i0 + g0, i1 + g1, if dim == 3 { i2 + g2 } else { 0 }];
                buf[index_of(local, pitch)] = load_comp(g, input, cell, comp);
            }
        }
    }
}

fn refresh_ghosts(
    buf: &mut [f64],
    axes: &[Axis; 3],
    pitch: [usize; 3],
    dim: usize,
    boundary: Boundary,
) {
    if axes.iter().take(dim).all(|a| !a.ghost_lo && !a.ghost_hi) {
        return;
    }
    let n = [
        axes[0].buffer_len(),
        if dim > 1 { axes[1].buffer_len() } else { 1 },
        if dim > 2 { axes[2].buffer_len() } else { 1 },
    ];
    for i0 in 0..n[0] {
        for i1 in 0..n[1] {
            for i2 in 0..n[2] {
                let local = [i0, i1, i2];
                if !slot_is_ghost(local, axes, dim) {
                    continue;
                }
                buf[index_of(local, pitch)] = ghost_value(local, buf, axes, pitch, dim, boundary);
            }
        }
    }
}

fn slot_is_ghost(local: [usize; 3], axes: &[Axis; 3], dim: usize) -> bool {
    (0..dim).any(|a| {
        let g0 = usize::from(axes[a].ghost_lo);
        let end = g0 + axes[a].real_len();
        local[a] < g0 || local[a] >= end
    })
}

fn ghost_value(
    local: [usize; 3],
    buf: &[f64],
    axes: &[Axis; 3],
    pitch: [usize; 3],
    dim: usize,
    boundary: Boundary,
) -> f64 {
    let mut src = local;
    for a in 0..dim {
        let g0 = usize::from(axes[a].ghost_lo);
        let rc = axes[a].real_len();
        if rc == 0 {
            return 0.0;
        }
        let last = g0 + rc - 1;
        if local[a] < g0 {
            match boundary {
                Boundary::Zero => return 0.0,
                Boundary::Clamp => src[a] = g0,
                Boundary::Periodic => src[a] = last,
            }
        } else if local[a] > last {
            match boundary {
                Boundary::Zero => return 0.0,
                Boundary::Clamp => src[a] = last,
                Boundary::Periodic => src[a] = g0,
            }
        }
    }
    buf[index_of(src, pitch)]
}

fn step_buffer(
    src: &[f64],
    dst: &mut [f64],
    axes: &[Axis; 3],
    pitch: [usize; 3],
    dim: usize,
    step: usize,
    form: Form,
    lane: Lanes,
) {
    let mut lo = [0usize; 3];
    let mut hi = [0usize; 3];
    for a in 0..dim {
        let (low, high) = update_bounds(&axes[a], step);
        if low >= high {
            return;
        }
        lo[a] = low;
        hi[a] = high;
    }
    let scale = (2 * dim) as f64;
    let mut delta = [0isize; 6];
    for a in 0..dim {
        delta[2 * a] = -(pitch[a] as isize);
        delta[2 * a + 1] = pitch[a] as isize;
    }
    let faces = 2 * dim;
    if dim == 2 {
        for y in lo[0]..hi[0] {
            let run = Run {
                first: y * pitch[0] + lo[1],
                len: hi[1] - lo[1],
                delta,
                faces,
                scale,
            };
            interior_run(src, dst.as_mut_ptr(), &run, form, lane, 0, false);
        }
        return;
    }
    for z in lo[0]..hi[0] {
        for y in lo[1]..hi[1] {
            let run = Run {
                first: z * pitch[0] + y * pitch[1] + lo[2],
                len: hi[2] - lo[2],
                delta,
                faces,
                scale,
            };
            interior_run(src, dst.as_mut_ptr(), &run, form, lane, 0, false);
        }
    }
}

fn store_contiguous(
    g: &GridLayout,
    buf: &[f64],
    output: *mut f64,
    axis: &Axis,
    src_row: usize,
    origin: usize,
    len: usize,
    slow: [usize; 3],
    fast_axis: usize,
    comp: usize,
) -> bool {
    if len == 0 {
        return true;
    }
    let Some(local) = axis.local_of(origin) else {
        return false;
    };
    let Some(last) = axis.local_of(origin + len - 1) else {
        return false;
    };
    if last != local + len - 1 {
        return false;
    }
    let mut cell = slow;
    cell[fast_axis] = origin;
    copy_out(
        g,
        &buf[src_row + local..src_row + local + len],
        output,
        row_major_d(g, cell),
        comp,
    );
    true
}

fn store_row_major(
    g: &GridLayout,
    buf: &[f64],
    output: *mut f64,
    tile: &Tile,
    axes: &[Axis; 3],
    pitch: [usize; 3],
    dim: usize,
    comp: usize,
) -> bool {
    if g.order() != GridOrder::RowMajor {
        return false;
    }
    if dim == 2 {
        for i0 in 0..tile.size[0] {
            let gy = tile.origin[0] + i0;
            let Some(l0) = axes[0].local_of(gy) else {
                return false;
            };
            if !store_contiguous(
                g,
                buf,
                output,
                &axes[1],
                l0 * pitch[0],
                tile.origin[1],
                tile.size[1],
                [gy, 0, 0],
                1,
                comp,
            ) {
                return false;
            }
        }
        return true;
    }
    for i0 in 0..tile.size[0] {
        let gz = tile.origin[0] + i0;
        let Some(l0) = axes[0].local_of(gz) else {
            return false;
        };
        for i1 in 0..tile.size[1] {
            let gy = tile.origin[1] + i1;
            let Some(l1) = axes[1].local_of(gy) else {
                return false;
            };
            if !store_contiguous(
                g,
                buf,
                output,
                &axes[2],
                l0 * pitch[0] + l1 * pitch[1],
                tile.origin[2],
                tile.size[2],
                [gz, gy, 0],
                2,
                comp,
            ) {
                return false;
            }
        }
    }
    true
}

fn store_output(
    g: &GridLayout,
    buf: &[f64],
    output: *mut f64,
    tile: &Tile,
    axes: &[Axis; 3],
    pitch: [usize; 3],
    dim: usize,
    comp: usize,
) {
    if store_row_major(g, buf, output, tile, axes, pitch, dim, comp) {
        return;
    }
    let n0 = tile.size[0];
    let n1 = tile.size[1];
    let n2 = if dim == 3 { tile.size[2] } else { 1 };
    for i0 in 0..n0 {
        for i1 in 0..n1 {
            for i2 in 0..n2 {
                let cell = [
                    tile.origin[0] + i0,
                    tile.origin[1] + i1,
                    if dim == 3 { tile.origin[2] + i2 } else { 0 },
                ];
                let Some(l0) = axes[0].local_of(cell[0]) else {
                    continue;
                };
                let Some(l1) = axes[1].local_of(cell[1]) else {
                    continue;
                };
                let l2 = if dim == 3 {
                    let Some(z) = axes[2].local_of(cell[2]) else {
                        continue;
                    };
                    z
                } else {
                    0
                };
                let value = buf[index_of([l0, l1, l2], pitch)];
                store_comp(g, output, cell, comp, value);
            }
        }
    }
}

fn tile_cells(g: &GridLayout, tile: &Tile, k: usize, boundary: Boundary) -> usize {
    let dim = g.dim() as usize;
    let extent = g.extent();
    let mut ext = [1usize; 3];
    for a in 0..dim {
        ext[a] = extent[a] as usize;
    }
    buffer_cells(tile, k, ext, dim, boundary)
}

fn evolve_tile(
    g: &GridLayout,
    input: &[f64],
    output: *mut f64,
    boundary: Boundary,
    tile: &Tile,
    k: usize,
    form: Form,
    lane: Lanes,
    cur: &mut [f64],
    nxt: &mut [f64],
) {
    let dim = g.dim() as usize;
    let ext = g.extent();
    let mut axes = [
        axis_map(1, 0, 1, k, boundary),
        axis_map(1, 0, 1, k, boundary),
        axis_map(1, 0, 1, k, boundary),
    ];
    let mut bsize = [1usize; 3];
    for a in 0..dim {
        axes[a] = axis_map(
            ext[a] as usize,
            tile.origin[a],
            tile.origin[a] + tile.size[a],
            k,
            boundary,
        );
        bsize[a] = axes[a].buffer_len();
    }
    let pitch = pitches(bsize, dim);
    let cells = pitch[0].saturating_mul(bsize[0]).max(1);
    let cur = &mut cur[..cells];
    let nxt = &mut nxt[..cells];
    let comps = g.vector().components();
    for comp in 0..comps {
        fill_real(g, input, cur, &axes, pitch, dim, comp);
        refresh_ghosts(cur, &axes, pitch, dim, boundary);
        let mut src_is_cur = true;
        for s in 0..k {
            if src_is_cur {
                step_buffer(cur, nxt, &axes, pitch, dim, s, form, lane);
                refresh_ghosts(nxt, &axes, pitch, dim, boundary);
            } else {
                step_buffer(nxt, cur, &axes, pitch, dim, s, form, lane);
                refresh_ghosts(cur, &axes, pitch, dim, boundary);
            }
            src_is_cur = !src_is_cur;
        }
        let done: &[f64] = if src_is_cur { cur } else { nxt };
        store_output(g, done, output, tile, &axes, pitch, dim, comp);
    }
}

fn zero_outside(g: &GridLayout, output: *mut f64) {
    if g.order() == GridOrder::Blocked {
        super::zero_padding(g, output, 0, g.cells() as usize);
        return;
    }
    let dim = g.dim() as usize;
    let ext = g.extent();
    let mut logical = 1u64;
    for &extent in ext.iter().take(dim) {
        logical *= extent;
    }
    if g.cells() == logical {
        return;
    }
    let comps = g.vector().components();
    for d in 0..g.cells() {
        let Some(cell) = g.cell(d) else {
            continue;
        };
        if g.in_grid(cell) {
            continue;
        }
        for comp in 0..comps {
            store_at(output, g.slot(d, comp), 0.0);
        }
    }
}

/// Apply `opts.steps` face-neighbor steps.
pub(super) fn multi_step(
    g: &GridLayout,
    input: &[f64],
    output: *mut f64,
    boundary: Boundary,
    opts: StencilOptions,
) -> bool {
    let k = opts.steps.max(1) as usize;
    let dim = g.dim() as usize;
    let extent_u = g.extent();
    let mut ext = [1usize; 3];
    for a in 0..dim {
        ext[a] = extent_u[a] as usize;
    }
    let form = form_of(opts.body);
    let lane = if form == Form::Ordered {
        lanes(StencilBody::StridedSimd)
    } else {
        lanes(opts.body)
    };
    // The current interior has no shifted schedule. That body stays on the
    // one-step path, which keeps its bits.
    if opts.body == StencilBody::Shift {
        return false;
    }
    let tiles = plan_tiles(ext, dim, k, boundary);
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    if opts.parallel(input.len()) {
        use rayon::prelude::*;
        let out = super::OutPtr(output);
        tiles.par_iter().for_each(|tile| {
            // Copy the wrapper so the closure sends `OutPtr`, not `*mut f64`.
            #[allow(clippy::redundant_locals)]
            let out = out;
            scratch_with(|scratch| {
                evolve_reused(g, input, out.0, boundary, tile, k, form, lane, scratch);
            });
        });
        zero_outside(g, output);
        return true;
    }
    let mut scratch = (Vec::new(), Vec::new());
    for tile in &tiles {
        evolve_reused(
            g,
            input,
            output,
            boundary,
            tile,
            k,
            form,
            lane,
            &mut scratch,
        );
    }
    zero_outside(g, output);
    true
}

fn evolve_reused(
    g: &GridLayout,
    input: &[f64],
    output: *mut f64,
    boundary: Boundary,
    tile: &Tile,
    k: usize,
    form: Form,
    lane: Lanes,
    scratch: &mut (Vec<f64>, Vec<f64>),
) {
    let cells = tile_cells(g, tile, k, boundary).max(1);
    if scratch.0.len() < cells {
        scratch.0.resize(cells, 0.0);
        scratch.1.resize(cells, 0.0);
    }
    evolve_tile(
        g,
        input,
        output,
        boundary,
        tile,
        k,
        form,
        lane,
        &mut scratch.0,
        &mut scratch.1,
    );
}

#[cfg(all(feature = "par", not(target_arch = "wasm32")))]
std::thread_local! {
    static TILE_SCRATCH: std::cell::RefCell<(Vec<f64>, Vec<f64>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

#[cfg(all(feature = "par", not(target_arch = "wasm32")))]
fn scratch_with(f: impl FnOnce(&mut (Vec<f64>, Vec<f64>))) {
    TILE_SCRATCH.with(|slot| {
        let mut scratch = slot.borrow_mut();
        f(&mut scratch);
    });
}

#[cfg(test)]
mod tests {
    use super::super::stencil_all;
    use super::*;

    #[test]
    fn tile_matches_successive_steps_on_a_periodic_plane() {
        let g = GridLayout::new(
            2,
            [32, 24, 1],
            GridOrder::RowMajor,
            [0, 0, 0],
            VectorLayout::Scalar,
        )
        .unwrap();
        let n = g.scalars().unwrap();
        let input: Vec<f64> = (0..n).map(|i| ((i * 17) % 11) as f64).collect();
        let mut opts = StencilOptions::new(StencilBody::StridedSimd);
        opts.steps = 4;
        let mut tiled = vec![0.0; n];
        assert!(multi_step(
            &g,
            &input,
            tiled.as_mut_ptr(),
            Boundary::Periodic,
            opts
        ));
        let one = StencilOptions::new(StencilBody::StridedSimd);
        let mut a = input.clone();
        let mut b = vec![0.0; n];
        for i in 0..4 {
            let (src, dst) = if i % 2 == 0 {
                (a.as_slice(), b.as_mut_ptr())
            } else {
                (b.as_slice(), a.as_mut_ptr())
            };
            assert!(stencil_all(&g, None, src, dst, Boundary::Periodic, one));
        }
        let reference = &a;
        for (i, (got, want)) in tiled.iter().zip(reference).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "cell {i}");
        }
    }

    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    #[test]
    fn parallel_floor_skips_a_side_55_grid() {
        let mut opts = super::super::StencilOptions {
            threads: super::super::StencilThreads::Parallel,
            ..super::super::StencilOptions::default()
        };
        assert!(!opts.parallel(55 * 55));
        assert!(!opts.parallel(220 * 220));
        assert!(opts.parallel(8192 * 8192));
        opts.parallel_threshold = 0;
        assert!(opts.parallel(55 * 55));
    }
}

// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Optional storage orders for grids.
//!
//! A contiguous reduction reads its input in address order.
//! A neighborhood stencil reads the neighbors of each cell, so the storage
//! order decides how far apart those neighbors sit.
//! Morton, Hilbert, and Peano orders keep a neighborhood in one stretch of
//! memory.
//! A tile side above 1 on every axis stores one contiguous brick at each
//! curve index. The cell curve stays in place when a tile side is zero.
//!
//! The serial plain kernels stay the default.
//! These entries are separate choices.
//!
//! The Hilbert maps follow Skilling, "Programming the Hilbert curve",
//! AIP Conf. Proc. 707 (2004).
//! The Peano maps follow the ternary serpentine of Peano (1890).

use crate::hwtopo::HardwareTopology;

// The body file sits next to this module, not inside it.
#[path = "stencil.rs"]
mod stencil;
pub use stencil::{
    DEFAULT_STENCIL_CHUNK_CELLS, MAX_STENCIL_STEPS, StencilBody, StencilMemory, StencilOptions,
    StencilTable, StencilThreads,
};

/// Order in which a grid is stored.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum GridOrder {
    /// Last coordinate varies fastest.
    RowMajor = 0,
    /// Bits of the coordinates are interleaved.
    Morton = 1,
    /// Hilbert curve on a power-of-two side.
    Hilbert = 2,
    /// Peano curve on a power-of-three side.
    Peano = 3,
    /// Tiles whose side comes from the L1 data cache.
    Blocked = 4,
}

impl GridOrder {
    /// Order with the given ABI code.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::RowMajor),
            1 => Some(Self::Morton),
            2 => Some(Self::Hilbert),
            3 => Some(Self::Peano),
            4 => Some(Self::Blocked),
            _ => None,
        }
    }
}

/// Storage of a grid of 3-vectors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum VectorLayout {
    /// One scalar per cell.
    Scalar = 0,
    /// Components of one cell sit together.
    AoS = 1,
    /// One stream per component.
    SoA = 2,
}

impl VectorLayout {
    /// Layout with the given ABI code.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Scalar),
            1 => Some(Self::AoS),
            2 => Some(Self::SoA),
            _ => None,
        }
    }

    /// Scalars stored for one cell.
    #[must_use]
    pub const fn components(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::AoS | Self::SoA => 3,
        }
    }
}

/// What a stencil reads past the edge of the grid.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Boundary {
    /// The outside cell is zero.
    Zero = 0,
    /// The grid wraps on each axis.
    Periodic = 1,
    /// The outside cell is the edge cell.
    Clamp = 2,
}

impl Boundary {
    /// Boundary with the given ABI code.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Zero),
            1 => Some(Self::Periodic),
            2 => Some(Self::Clamp),
            _ => None,
        }
    }
}

/// Bytes of L1 data cache.
#[must_use]
pub fn l1d_bytes() -> usize {
    #[cfg(feature = "std")]
    let l1 = HardwareTopology::detect_core().l1d_bytes;
    #[cfg(not(feature = "std"))]
    let l1 = HardwareTopology::compile_time_default().l1d_bytes;
    if l1 == 0 { 32 * 1024 } else { l1 }
}

/// Elements of one input stream that fill half of L1.
///
/// A dot reads two streams, so half of L1 is the budget for one stream.
#[must_use]
pub fn l1_stream_elems() -> usize {
    (l1d_bytes() / 16).max(64)
}

/// Spread the low 21 bits of `v` so that each bit sits in every third bit.
fn spread3(v: u64) -> u64 {
    let mut x = v & 0x1f_ffff;
    x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x << 2)) & 0x1249_2492_4924_9249;
    x
}

/// Gather every third bit of `v` into the low 21 bits.
pub(super) fn compact3(v: u64) -> u64 {
    let mut x = v & 0x1249_2492_4924_9249;
    x = (x | (x >> 2)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x >> 4)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x >> 8)) & 0x001f_0000_ff00_00ff;
    x = (x | (x >> 16)) & 0x001f_0000_0000_ffff;
    (x | (x >> 32)) & 0x1f_ffff
}

/// Spread the low 32 bits of `v` so that each bit sits in every second bit.
fn spread2(v: u64) -> u64 {
    let mut x = v & 0xffff_ffff;
    x = (x | (x << 16)) & 0x0000_ffff_0000_ffff;
    x = (x | (x << 8)) & 0x00ff_00ff_00ff_00ff;
    x = (x | (x << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    x = (x | (x << 1)) & 0x5555_5555_5555_5555;
    x
}

pub(super) fn compact2(v: u64) -> u64 {
    let mut x = v & 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | (x >> 4)) & 0x00ff_00ff_00ff_00ff;
    x = (x | (x >> 8)) & 0x0000_ffff_0000_ffff;
    x = (x | (x >> 16)) & 0x0000_0000_ffff_ffff;
    x
}

/// Side of a cube of `order` digits in `base`, or `None` past `max_order`.
fn cube_side(base: u64, order: u32, max_order: u32) -> Option<u64> {
    if order > max_order {
        return None;
    }
    let mut side = 1u64;
    let mut k = 0;
    while k < order {
        side = side.checked_mul(base)?;
        k += 1;
    }
    Some(side)
}

/// Morton index of a cell in a square grid of side `2^order`.
///
/// `order` is at most 32.
#[must_use]
pub fn morton2(order: u32, x: u64, y: u64) -> Option<u64> {
    let side = cube_side(2, order, 32)?;
    if x >= side || y >= side {
        return None;
    }
    Some(spread2(x) | (spread2(y) << 1))
}

/// Cell of a Morton index on a square grid of side `2^order`.
#[must_use]
pub fn morton2_cell(order: u32, d: u64) -> Option<(u64, u64)> {
    cube_side(2, order, 32)?;
    if u128::from(d) >= (1u128 << (2 * order)) {
        return None;
    }
    Some((compact2(d), compact2(d >> 1)))
}

/// Morton index of a cell in a cube of side `2^order`.
///
/// `order` is at most 21.
#[must_use]
pub fn morton3(order: u32, x: u64, y: u64, z: u64) -> Option<u64> {
    let side = cube_side(2, order, 21)?;
    if x >= side || y >= side || z >= side {
        return None;
    }
    Some(spread3(x) | (spread3(y) << 1) | (spread3(z) << 2))
}

/// Cell of a Morton index on a cube of side `2^order`.
#[must_use]
pub fn morton3_cell(order: u32, d: u64) -> Option<(u64, u64, u64)> {
    cube_side(2, order, 21)?;
    if u128::from(d) >= (1u128 << (3 * order)) {
        return None;
    }
    Some((compact3(d), compact3(d >> 1), compact3(d >> 2)))
}

/// Skilling's axes-to-transpose transform.
fn axes_to_transpose<const N: usize>(p: &mut [u64; N], order: u32) {
    if order == 0 {
        return;
    }
    let m = 1u64 << (order - 1);
    let mut q = m;
    while q > 1 {
        let mask = q - 1;
        #[allow(clippy::needless_range_loop)]
        for i in 0..N {
            if p[i] & q != 0 {
                p[0] ^= mask;
            } else {
                let t = (p[0] ^ p[i]) & mask;
                p[0] ^= t;
                p[i] ^= t;
            }
        }
        q >>= 1;
    }
    for i in 1..N {
        p[i] ^= p[i - 1];
    }
    let mut t = 0u64;
    let mut q = m;
    while q > 1 {
        if p[N - 1] & q != 0 {
            t ^= q - 1;
        }
        q >>= 1;
    }
    for c in p.iter_mut() {
        *c ^= t;
    }
}

/// Skilling's transpose-to-axes transform.
fn transpose_to_axes<const N: usize>(p: &mut [u64; N], order: u32) {
    if order == 0 {
        return;
    }
    let n = 2u64 << (order - 1);
    let t0 = p[N - 1] >> 1;
    let mut i = N - 1;
    while i > 0 {
        p[i] ^= p[i - 1];
        i -= 1;
    }
    p[0] ^= t0;
    let mut q = 2u64;
    while q != n {
        let mask = q - 1;
        let mut i = N;
        while i > 0 {
            i -= 1;
            if p[i] & q != 0 {
                p[0] ^= mask;
            } else {
                let t = (p[0] ^ p[i]) & mask;
                p[0] ^= t;
                p[i] ^= t;
            }
        }
        q <<= 1;
    }
}

/// Interleave the transpose bits.
/// Axis 0 is the most significant bit of each digit.
fn interleave<const N: usize>(p: &[u64; N], order: u32) -> u64 {
    let mut d = 0u64;
    let mut bit = 0u32;
    while bit < order {
        let mut digit = 0u64;
        for (axis, c) in p.iter().enumerate() {
            digit |= ((c >> bit) & 1) << (N - 1 - axis);
        }
        d |= digit << (N as u32 * bit);
        bit += 1;
    }
    d
}

fn deinterleave<const N: usize>(d: u64, order: u32) -> [u64; N] {
    let mut p = [0u64; N];
    let mask = (1u64 << N) - 1;
    let mut bit = 0u32;
    while bit < order {
        let digit = (d >> (N as u32 * bit)) & mask;
        for (axis, c) in p.iter_mut().enumerate() {
            *c |= ((digit >> (N - 1 - axis)) & 1) << bit;
        }
        bit += 1;
    }
    p
}

fn hilbert<const N: usize>(order: u32, max_order: u32, cell: [u64; N]) -> Option<u64> {
    let side = cube_side(2, order, max_order)?;
    if cell.iter().any(|&c| c >= side) {
        return None;
    }
    let mut p = cell;
    axes_to_transpose(&mut p, order);
    Some(interleave(&p, order))
}

fn hilbert_cell<const N: usize>(order: u32, max_order: u32, d: u64) -> Option<[u64; N]> {
    cube_side(2, order, max_order)?;
    if u128::from(d) >= (1u128 << (N as u32 * order)) {
        return None;
    }
    let mut p = deinterleave::<N>(d, order);
    transpose_to_axes(&mut p, order);
    Some(p)
}

/// Hilbert index of a cell in a square grid of side `2^order`.
///
/// `order` is at most 32.
#[must_use]
pub fn hilbert2(order: u32, x: u64, y: u64) -> Option<u64> {
    hilbert::<2>(order, 32, [x, y])
}

/// Cell of a Hilbert index on a square grid of side `2^order`.
#[must_use]
pub fn hilbert2_cell(order: u32, d: u64) -> Option<(u64, u64)> {
    let p = hilbert_cell::<2>(order, 32, d)?;
    Some((p[0], p[1]))
}

/// Hilbert index of a cell in a cube of side `2^order`.
///
/// `order` is at most 21.
#[must_use]
pub fn hilbert3(order: u32, x: u64, y: u64, z: u64) -> Option<u64> {
    hilbert::<3>(order, 21, [x, y, z])
}

/// Cell of a Hilbert index on a cube of side `2^order`.
#[must_use]
pub fn hilbert3_cell(order: u32, d: u64) -> Option<(u64, u64, u64)> {
    let p = hilbert_cell::<3>(order, 21, d)?;
    Some((p[0], p[1], p[2]))
}

/// Largest Peano order whose cell count fits in `u64`.
const fn peano_max_order(dim: usize) -> u32 {
    if dim == 2 { 20 } else { 13 }
}

/// Serpentine rank of one ternary subcube, and the serpentine digits.
///
/// The base serpentine runs along the last axis first.
/// An odd digit on an outer axis reverses the inner block.
fn serpentine_rank<const N: usize>(sub: &[u64; N]) -> (u64, [u64; N]) {
    let mut rank = 0u64;
    let mut loc = [0u64; N];
    let mut flip = 0u64;
    #[allow(clippy::needless_range_loop)]
    for i in 0..N {
        loc[i] = if flip == 1 { 2 - sub[i] } else { sub[i] };
        flip ^= loc[i] & 1;
        rank = rank * 3 + loc[i];
    }
    (rank, loc)
}

/// Ternary subcube of one serpentine rank, and the serpentine digits.
fn serpentine_sub<const N: usize>(rank: u64) -> ([u64; N], [u64; N]) {
    let mut loc = [0u64; N];
    let mut k = rank;
    let mut i = N;
    while i > 0 {
        i -= 1;
        loc[i] = k % 3;
        k /= 3;
    }
    let mut sub = [0u64; N];
    let mut flip = 0u64;
    #[allow(clippy::needless_range_loop)]
    for i in 0..N {
        sub[i] = if flip == 1 { 2 - loc[i] } else { loc[i] };
        flip ^= loc[i] & 1;
    }
    (loc, sub)
}

/// Reflection of a child subcube.
///
/// Axis `i` is reflected when an odd number of the other serpentine digits
/// equals one.
fn peano_reflect<const N: usize>(loc: &[u64; N]) -> [bool; N] {
    let mut odd = 0u64;
    for &l in loc.iter() {
        odd += l & 1;
    }
    let mut refl = [false; N];
    #[allow(clippy::needless_range_loop)]
    for i in 0..N {
        refl[i] = (odd - (loc[i] & 1)) & 1 == 1;
    }
    refl
}

fn peano<const N: usize>(order: u32, cell: [u64; N]) -> Option<u64> {
    let side = cube_side(3, order, peano_max_order(N))?;
    if cell.iter().any(|&c| c >= side) {
        return None;
    }
    let mut digits = [[0u64; 3]; 20];
    let mut c = cell;
    let mut level = order as usize;
    while level > 0 {
        level -= 1;
        #[allow(clippy::needless_range_loop)]
        for i in 0..N {
            digits[level][i] = c[i] % 3;
            c[i] /= 3;
        }
    }
    let mut refl = [false; N];
    let mut index = 0u64;
    for lvl in digits.iter().take(order as usize) {
        let mut sub = [0u64; N];
        #[allow(clippy::needless_range_loop)]
        for i in 0..N {
            sub[i] = if refl[i] { 2 - lvl[i] } else { lvl[i] };
        }
        let (rank, loc) = serpentine_rank(&sub);
        index = index * 3u64.pow(N as u32) + rank;
        let rel = peano_reflect(&loc);
        #[allow(clippy::needless_range_loop)]
        for i in 0..N {
            refl[i] ^= rel[i];
        }
    }
    Some(index)
}

fn peano_cell<const N: usize>(order: u32, d: u64) -> Option<[u64; N]> {
    let side = cube_side(3, order, peano_max_order(N))?;
    let mut cells = 1u64;
    for _ in 0..N {
        cells *= side;
    }
    if d >= cells {
        return None;
    }
    let radix = 3u64.pow(N as u32);
    let mut ranks = [0u64; 20];
    let mut rest = d;
    let mut level = order as usize;
    while level > 0 {
        level -= 1;
        ranks[level] = rest % radix;
        rest /= radix;
    }
    let mut refl = [false; N];
    let mut cell = [0u64; N];
    for &rank in ranks.iter().take(order as usize) {
        let (loc, sub) = serpentine_sub::<N>(rank);
        #[allow(clippy::needless_range_loop)]
        for i in 0..N {
            let digit = if refl[i] { 2 - sub[i] } else { sub[i] };
            cell[i] = cell[i] * 3 + digit;
        }
        let rel = peano_reflect(&loc);
        #[allow(clippy::needless_range_loop)]
        for i in 0..N {
            refl[i] ^= rel[i];
        }
    }
    Some(cell)
}

/// Peano index of a cell in a square grid of side `3^order`.
///
/// `order` is at most 20.
#[must_use]
pub fn peano2(order: u32, x: u64, y: u64) -> Option<u64> {
    peano::<2>(order, [x, y])
}

/// Cell of a Peano index on a square grid of side `3^order`.
#[must_use]
pub fn peano2_cell(order: u32, d: u64) -> Option<(u64, u64)> {
    let p = peano_cell::<2>(order, d)?;
    Some((p[0], p[1]))
}

/// Peano index of a cell in a cube of side `3^order`.
///
/// `order` is at most 13.
#[must_use]
pub fn peano3(order: u32, x: u64, y: u64, z: u64) -> Option<u64> {
    peano::<3>(order, [x, y, z])
}

/// Cell of a Peano index on a cube of side `3^order`.
#[must_use]
pub fn peano3_cell(order: u32, d: u64) -> Option<(u64, u64, u64)> {
    let p = peano_cell::<3>(order, d)?;
    Some((p[0], p[1], p[2]))
}

/// True when every used axis asks for a brick larger than one cell.
fn curve_brick_requested(dim: usize, tile: [u64; 3]) -> bool {
    (0..dim).all(|axis| tile[axis] > 1)
}

fn max_brick_count(dim: usize, extent: &[u64; 3], tile: &[u64; 3]) -> u64 {
    let mut bricks = 1u64;
    for axis in 0..dim {
        bricks = bricks.max(extent[axis].div_ceil(tile[axis]));
    }
    bricks
}

/// Smallest order with base^order >= extent.
fn covering_order(base: u64, extent: u64) -> u32 {
    let mut order = 0u32;
    let mut side = 1u64;
    while side < extent {
        side = side.saturating_mul(base);
        order += 1;
        if side == u64::MAX {
            break;
        }
    }
    order
}

fn isqrt(v: u64) -> u64 {
    if v < 2 {
        return v;
    }
    let mut r = v;
    let mut s = v / 2 + 1;
    while s < r {
        r = s;
        s = (r + v / r) / 2;
    }
    r
}

/// Tile side that keeps one tile of `components` scalars inside half of L1.
fn l1_tile_side(dim: usize, components: usize) -> u64 {
    let budget = (l1d_bytes() / (16 * components.max(1))).max(1) as u64;
    if dim == 2 {
        isqrt(budget).max(1)
    } else {
        let mut s = 1u64;
        while (s + 1).saturating_mul(s + 1).saturating_mul(s + 1) <= budget {
            s += 1;
        }
        s
    }
}

/// Face-neighbor storage indices of a grid, computed once.
///
/// Each stored cell has two neighbors on each axis.
/// A slot of all ones is an outside cell under the zero boundary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GridNeighbors {
    layout: GridLayout,
    boundary: Boundary,
    neighbors: alloc::vec::Vec<u64>,
    prepared: stencil::Prepared,
}

impl GridNeighbors {
    /// Neighbor table of the layout under the boundary.
    #[must_use]
    pub fn new(layout: GridLayout, boundary: Boundary) -> Option<Self> {
        let dim = layout.dim as usize;
        let cells = usize::try_from(layout.cells).ok()?;
        let mut neighbors = alloc::vec![u64::MAX; cells.checked_mul(2 * dim)?];
        #[allow(clippy::needless_range_loop)]
        for d in 0..layout.cells {
            let cell = layout.cell(d)?;
            if !layout.in_grid(cell) {
                continue;
            }
            let mut k = 0usize;
            #[allow(clippy::needless_range_loop)]
            for axis in 0..dim {
                for step in [-1i64, 1] {
                    if let Some(nb) = layout.neighbor(cell, axis, step, boundary) {
                        neighbors[d as usize * 2 * dim + k] = layout.index(nb)?;
                    }
                    k += 1;
                }
            }
        }
        let prepared = stencil::prepared_table(&layout, boundary)?;
        Some(Self {
            layout,
            boundary,
            neighbors,
            prepared,
        })
    }

    /// Layout this table was built from.
    #[must_use]
    pub const fn layout(&self) -> GridLayout {
        self.layout
    }

    /// Boundary this table was built with.
    #[must_use]
    pub const fn boundary(&self) -> Boundary {
        self.boundary
    }

    /// Face-neighbor stencil that reads the stored neighbor table.
    ///
    /// The body is table SIMD.
    /// The center cell is not decoded.
    /// The bits match the decode body.
    pub fn stencil(&self, input: &[f64], output: &mut [f64]) -> bool {
        self.stencil_with(
            input,
            output,
            stencil::StencilOptions::new(stencil::StencilBody::TableSimd),
        )
    }

    /// Face-neighbor stencil over the prepared table with chosen options.
    ///
    /// A decode body ignores the stored table.
    /// Table and runs bodies read that table.
    /// On a curve, every other body also reads the stored runs.
    /// On a row-major or blocked grid, every other body uses its own interior.
    /// This table is owned by the caller.
    /// It does not use the process-wide reuse cache.
    /// A parallel chunk visits only its own lines and prepared runs.
    pub fn stencil_with(
        &self,
        input: &[f64],
        output: &mut [f64],
        opts: stencil::StencilOptions,
    ) -> bool {
        let g = &self.layout;
        let Some(need) = g.scalars() else {
            return false;
        };
        if input.len() != need || output.len() != need {
            return false;
        }
        stencil::stencil_all(
            g,
            Some(&self.prepared),
            input,
            output.as_mut_ptr(),
            self.boundary,
            opts,
        )
    }

    /// Earlier face-neighbor stencil that decodes the center cell.
    pub fn stencil_decode(&self, input: &[f64], output: &mut [f64]) -> bool {
        let g = &self.layout;
        let Some(need) = g.scalars() else {
            return false;
        };
        if input.len() != need || output.len() != need {
            return false;
        }
        let dim = g.dim as usize;
        let faces = 2 * dim;
        #[allow(clippy::needless_range_loop)]
        for d in 0..g.cells {
            let base = d as usize * faces;
            let Some(cell) = g.cell(d) else {
                return false;
            };
            for comp in 0..g.vector.components() {
                let here = g.slot(d, comp);
                if !g.in_grid(cell) {
                    output[here] = 0.0;
                    continue;
                }
                let mut acc = 0.0_f64;
                for k in 0..faces {
                    let nd = self.neighbors[base + k];
                    if nd != u64::MAX {
                        acc += input[g.slot(nd, comp)];
                    }
                }
                output[here] = acc - faces as f64 * input[here];
            }
        }
        true
    }
}

/// A grid stored in one storage order.
///
/// Morton, Hilbert, and Peano pad each axis to the side of the covering cube.
/// A curve of bricks pads each axis to that cube times the brick side.
/// Blocked pads each axis to a multiple of the tile.
/// Padding cells are stored.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GridLayout {
    dim: u32,
    extent: [u64; 3],
    order: GridOrder,
    curve_order: u32,
    tile: [u64; 3],
    padded: [u64; 3],
    cells: u64,
    vector: VectorLayout,
}

impl GridLayout {
    /// Layout of a 2D or 3D grid.
    ///
    /// A zero tile side selects the L1-sized tile for [`GridOrder::Blocked`].
    /// On a Morton, Hilbert, or Peano grid, a zero tile keeps one cell at
    /// each curve index.
    /// A tile side above 1 on every used axis stores that curve index as one
    /// contiguous brick. Inside the brick the last axis varies fastest, so a
    /// face neighbor is a fixed stride.
    /// `None` when the dimension is not 2 or 3, an extent is zero, or the
    /// padded cell count does not fit in `u64`.
    #[must_use]
    pub fn new(
        dim: u32,
        extent: [u64; 3],
        order: GridOrder,
        tile: [u64; 3],
        vector: VectorLayout,
    ) -> Option<Self> {
        if dim != 2 && dim != 3 {
            return None;
        }
        let mut ext = extent;
        if dim == 2 {
            ext[2] = 1;
        }
        let dims = dim as usize;
        if ext.iter().take(dims).any(|&e| e == 0) {
            return None;
        }
        let mut padded = ext;
        let mut curve_order = 0u32;
        let mut tile_side = [1u64; 3];
        match order {
            GridOrder::RowMajor => {}
            GridOrder::Morton | GridOrder::Hilbert => {
                let max_order = if dim == 2 { 32 } else { 21 };
                if curve_brick_requested(dims, tile) {
                    tile_side[..dims].copy_from_slice(&tile[..dims]);
                    let bricks = max_brick_count(dims, &ext, &tile_side);
                    curve_order = covering_order(2, bricks);
                    let side = cube_side(2, curve_order, max_order)?;
                    for i in 0..dims {
                        padded[i] = side.checked_mul(tile_side[i])?;
                    }
                } else {
                    let max_ext = ext.iter().take(dims).copied().max()?;
                    curve_order = covering_order(2, max_ext);
                    let side = cube_side(2, curve_order, max_order)?;
                    for p in padded.iter_mut().take(dims) {
                        *p = side;
                    }
                }
            }
            GridOrder::Peano => {
                if curve_brick_requested(dims, tile) {
                    tile_side[..dims].copy_from_slice(&tile[..dims]);
                    let bricks = max_brick_count(dims, &ext, &tile_side);
                    curve_order = covering_order(3, bricks);
                    let side = cube_side(3, curve_order, peano_max_order(dims))?;
                    for i in 0..dims {
                        padded[i] = side.checked_mul(tile_side[i])?;
                    }
                } else {
                    let max_ext = ext.iter().take(dims).copied().max()?;
                    curve_order = covering_order(3, max_ext);
                    let side = cube_side(3, curve_order, peano_max_order(dims))?;
                    for p in padded.iter_mut().take(dims) {
                        *p = side;
                    }
                }
            }
            GridOrder::Blocked => {
                let auto_side = l1_tile_side(dims, vector.components());
                #[allow(clippy::needless_range_loop)]
                for i in 0..dims {
                    let t = if tile[i] == 0 { auto_side } else { tile[i] };
                    tile_side[i] = t;
                    let blocks = ext[i].div_ceil(t);
                    padded[i] = blocks.checked_mul(t)?;
                }
            }
        }
        let mut cells = 1u64;
        for &p in padded.iter().take(dims) {
            cells = cells.checked_mul(p)?;
        }
        Some(Self {
            dim,
            extent: ext,
            order,
            curve_order,
            tile: tile_side,
            padded,
            cells,
            vector,
        })
    }

    /// Dimension, 2 or 3.
    #[must_use]
    pub const fn dim(&self) -> u32 {
        self.dim
    }

    /// Extent on each axis.
    #[must_use]
    pub const fn extent(&self) -> [u64; 3] {
        self.extent
    }

    /// Storage order.
    #[must_use]
    pub const fn order(&self) -> GridOrder {
        self.order
    }

    /// Tile side on each axis.
    #[must_use]
    pub const fn tile(&self) -> [u64; 3] {
        self.tile
    }

    /// Stored cells, including padding.
    #[must_use]
    pub const fn cells(&self) -> u64 {
        self.cells
    }

    /// Scalars stored for the whole grid.
    #[must_use]
    pub fn scalars(&self) -> Option<usize> {
        usize::try_from(self.cells)
            .ok()?
            .checked_mul(self.vector.components())
    }

    /// Vector layout.
    #[must_use]
    pub const fn vector(&self) -> VectorLayout {
        self.vector
    }

    /// Whether a curve index names a contiguous brick.
    ///
    /// The cell curve stays in place when any used tile side is 0 or 1.
    #[must_use]
    pub fn curve_bricks(&self) -> bool {
        let dims = self.dim as usize;
        matches!(
            self.order,
            GridOrder::Morton | GridOrder::Hilbert | GridOrder::Peano
        ) && (0..dims).all(|axis| self.tile[axis] > 1)
    }

    fn brick_volume(&self) -> u64 {
        let mut n = 1u64;
        for &side in self.tile.iter().take(self.dim as usize) {
            n *= side;
        }
        n
    }

    fn brick_curve(&self, brick: [u64; 3]) -> Option<u64> {
        match self.order {
            GridOrder::Morton => {
                if self.dim == 2 {
                    morton2(self.curve_order, brick[0], brick[1])
                } else {
                    morton3(self.curve_order, brick[0], brick[1], brick[2])
                }
            }
            GridOrder::Hilbert => {
                if self.dim == 2 {
                    hilbert::<2>(self.curve_order, 32, [brick[0], brick[1]])
                } else {
                    hilbert::<3>(self.curve_order, 21, brick)
                }
            }
            GridOrder::Peano => {
                if self.dim == 2 {
                    peano::<2>(self.curve_order, [brick[0], brick[1]])
                } else {
                    peano::<3>(self.curve_order, brick)
                }
            }
            GridOrder::RowMajor | GridOrder::Blocked => None,
        }
    }

    fn brick_curve_cell(&self, index: u64) -> Option<[u64; 3]> {
        let mut c = [0u64; 3];
        match self.order {
            GridOrder::Morton => {
                if self.dim == 2 {
                    let (x, y) = morton2_cell(self.curve_order, index)?;
                    c[0] = x;
                    c[1] = y;
                } else {
                    let (x, y, z) = morton3_cell(self.curve_order, index)?;
                    c = [x, y, z];
                }
            }
            GridOrder::Hilbert => {
                if self.dim == 2 {
                    let p = hilbert_cell::<2>(self.curve_order, 32, index)?;
                    c[0] = p[0];
                    c[1] = p[1];
                } else {
                    c = hilbert_cell::<3>(self.curve_order, 21, index)?;
                }
            }
            GridOrder::Peano => {
                if self.dim == 2 {
                    let p = peano_cell::<2>(self.curve_order, index)?;
                    c[0] = p[0];
                    c[1] = p[1];
                } else {
                    c = peano_cell::<3>(self.curve_order, index)?;
                }
            }
            GridOrder::RowMajor | GridOrder::Blocked => return None,
        }
        Some(c)
    }

    fn curve_brick_index(&self, cell: [u64; 3]) -> Option<u64> {
        let dims = self.dim as usize;
        let mut brick = [0u64; 3];
        let mut local = 0u64;
        for axis in 0..dims {
            let side = self.tile[axis];
            brick[axis] = cell[axis] / side;
            local = local * side + cell[axis] % side;
        }
        let curve = self.brick_curve(brick)?;
        Some(curve * self.brick_volume() + local)
    }

    fn curve_brick_cell(&self, index: u64) -> Option<[u64; 3]> {
        let volume = self.brick_volume();
        let curve = self.brick_curve_cell(index / volume)?;
        let mut local = index % volume;
        let mut cell = [0u64; 3];
        let mut axis = self.dim as usize;
        while axis > 0 {
            axis -= 1;
            let side = self.tile[axis];
            let at = local % side;
            local /= side;
            cell[axis] = curve[axis] * side + at;
        }
        Some(cell)
    }

    fn inside_padded(&self, cell: [u64; 3]) -> bool {
        (0..self.dim as usize).all(|i| cell[i] < self.padded[i])
    }

    fn in_grid(&self, cell: [u64; 3]) -> bool {
        (0..self.dim as usize).all(|i| cell[i] < self.extent[i])
    }

    fn row_major_cells(&self) -> u64 {
        let mut n = 1u64;
        #[allow(clippy::needless_range_loop)]
        for i in 0..self.dim as usize {
            n *= self.extent[i];
        }
        n
    }

    fn row_major(&self, cell: [u64; 3]) -> u64 {
        let mut d = 0u64;
        #[allow(clippy::needless_range_loop)]
        for i in 0..self.dim as usize {
            d = d * self.extent[i] + cell[i];
        }
        d
    }

    /// Storage index of a cell of the padded grid.
    #[must_use]
    pub fn index(&self, cell: [u64; 3]) -> Option<u64> {
        let mut c = cell;
        if self.dim == 2 {
            c[2] = 0;
        }
        if !self.inside_padded(c) {
            return None;
        }
        match self.order {
            GridOrder::RowMajor => {
                let mut d = 0u64;
                #[allow(clippy::needless_range_loop)]
                for i in 0..self.dim as usize {
                    d = d * self.padded[i] + c[i];
                }
                Some(d)
            }
            GridOrder::Morton => {
                if self.curve_bricks() {
                    self.curve_brick_index(c)
                } else if self.dim == 2 {
                    morton2(self.curve_order, c[0], c[1])
                } else {
                    morton3(self.curve_order, c[0], c[1], c[2])
                }
            }
            GridOrder::Hilbert => {
                if self.curve_bricks() {
                    self.curve_brick_index(c)
                } else if self.dim == 2 {
                    hilbert::<2>(self.curve_order, 32, [c[0], c[1]])
                } else {
                    hilbert::<3>(self.curve_order, 21, c)
                }
            }
            GridOrder::Peano => {
                if self.curve_bricks() {
                    self.curve_brick_index(c)
                } else if self.dim == 2 {
                    peano::<2>(self.curve_order, [c[0], c[1]])
                } else {
                    peano::<3>(self.curve_order, c)
                }
            }
            GridOrder::Blocked => {
                let mut block = 0u64;
                let mut local = 0u64;
                let mut tile_cells = 1u64;
                #[allow(clippy::needless_range_loop)]
                for i in 0..self.dim as usize {
                    let blocks = self.padded[i] / self.tile[i];
                    block = block * blocks + c[i] / self.tile[i];
                    local = local * self.tile[i] + c[i] % self.tile[i];
                    tile_cells *= self.tile[i];
                }
                Some(block * tile_cells + local)
            }
        }
    }

    /// Cell of a storage index.
    #[must_use]
    pub fn cell(&self, d: u64) -> Option<[u64; 3]> {
        if d >= self.cells {
            return None;
        }
        let mut c = [0u64; 3];
        match self.order {
            GridOrder::RowMajor => {
                let mut rest = d;
                let mut i = self.dim as usize;
                while i > 0 {
                    i -= 1;
                    c[i] = rest % self.padded[i];
                    rest /= self.padded[i];
                }
            }
            GridOrder::Morton | GridOrder::Hilbert | GridOrder::Peano if self.curve_bricks() => {
                c = self.curve_brick_cell(d)?;
            }
            GridOrder::Morton => {
                if self.dim == 2 {
                    let (x, y) = morton2_cell(self.curve_order, d)?;
                    c[0] = x;
                    c[1] = y;
                } else {
                    let (x, y, z) = morton3_cell(self.curve_order, d)?;
                    c = [x, y, z];
                }
            }
            GridOrder::Hilbert => {
                if self.dim == 2 {
                    let p = hilbert_cell::<2>(self.curve_order, 32, d)?;
                    c[0] = p[0];
                    c[1] = p[1];
                } else {
                    c = hilbert_cell::<3>(self.curve_order, 21, d)?;
                }
            }
            GridOrder::Peano => {
                if self.dim == 2 {
                    let p = peano_cell::<2>(self.curve_order, d)?;
                    c[0] = p[0];
                    c[1] = p[1];
                } else {
                    c = peano_cell::<3>(self.curve_order, d)?;
                }
            }
            GridOrder::Blocked => {
                let mut tile_cells = 1u64;
                #[allow(clippy::needless_range_loop)]
                for i in 0..self.dim as usize {
                    tile_cells *= self.tile[i];
                }
                let mut block = d / tile_cells;
                let mut local = d % tile_cells;
                let mut i = self.dim as usize;
                while i > 0 {
                    i -= 1;
                    let blocks = self.padded[i] / self.tile[i];
                    c[i] = (block % blocks) * self.tile[i] + local % self.tile[i];
                    block /= blocks;
                    local /= self.tile[i];
                }
            }
        }
        Some(c)
    }

    fn slot(&self, d: u64, comp: usize) -> usize {
        match self.vector {
            VectorLayout::Scalar => d as usize,
            VectorLayout::AoS => d as usize * 3 + comp,
            VectorLayout::SoA => comp * self.cells as usize + d as usize,
        }
    }

    fn row_slot(&self, rm: usize, row_cells: usize, comp: usize) -> usize {
        match self.vector {
            VectorLayout::Scalar => rm,
            VectorLayout::AoS => rm * 3 + comp,
            VectorLayout::SoA => comp * row_cells + rm,
        }
    }

    /// Copy a row-major grid into this storage order.
    ///
    /// `src` is row-major over the unpadded extents and uses this vector
    /// layout.
    /// Padding cells are set to zero.
    /// `false` when a buffer has the wrong length.
    pub fn from_row_major(&self, src: &[f64], dst: &mut [f64]) -> bool {
        let comps = self.vector.components();
        let Some(need) = self.scalars() else {
            return false;
        };
        let row_cells = self.row_major_cells() as usize;
        if dst.len() != need || src.len() != row_cells * comps {
            return false;
        }
        dst.fill(0.0);
        #[allow(clippy::needless_range_loop)]
        for d in 0..self.cells {
            let Some(cell) = self.cell(d) else {
                return false;
            };
            if !self.in_grid(cell) {
                continue;
            }
            let rm = self.row_major(cell) as usize;
            for comp in 0..comps {
                dst[self.slot(d, comp)] = src[self.row_slot(rm, row_cells, comp)];
            }
        }
        true
    }

    /// Copy this storage order back into row-major order.
    ///
    /// `dst` is row-major over the unpadded extents and uses this vector
    /// layout.
    pub fn to_row_major(&self, src: &[f64], dst: &mut [f64]) -> bool {
        let comps = self.vector.components();
        let Some(need) = self.scalars() else {
            return false;
        };
        let row_cells = self.row_major_cells() as usize;
        if src.len() != need || dst.len() != row_cells * comps {
            return false;
        }
        #[allow(clippy::needless_range_loop)]
        for d in 0..self.cells {
            let Some(cell) = self.cell(d) else {
                return false;
            };
            if !self.in_grid(cell) {
                continue;
            }
            let rm = self.row_major(cell) as usize;
            for comp in 0..comps {
                dst[self.row_slot(rm, row_cells, comp)] = src[self.slot(d, comp)];
            }
        }
        true
    }

    fn neighbor(
        &self,
        cell: [u64; 3],
        axis: usize,
        step: i64,
        boundary: Boundary,
    ) -> Option<[u64; 3]> {
        let ext = self.extent[axis] as i64;
        let mut n = cell;
        let v = cell[axis] as i64 + step;
        if v < 0 || v >= ext {
            match boundary {
                Boundary::Zero => return None,
                Boundary::Periodic => n[axis] = v.rem_euclid(ext) as u64,
                Boundary::Clamp => n[axis] = if v < 0 { 0 } else { (ext - 1) as u64 },
            }
        } else {
            n[axis] = v as u64;
        }
        Some(n)
    }

    fn stencil_value(&self, input: &[f64], d: u64, comp: usize, boundary: Boundary) -> f64 {
        let dim = self.dim as usize;
        let Some(cell) = self.cell(d) else {
            return 0.0;
        };
        if !self.in_grid(cell) {
            return 0.0;
        }
        let mut acc = 0.0_f64;
        #[allow(clippy::needless_range_loop)]
        for axis in 0..dim {
            for step in [-1i64, 1] {
                if let Some(nb) = self.neighbor(cell, axis, step, boundary)
                    && let Some(nd) = self.index(nb)
                {
                    acc += input[self.slot(nd, comp)];
                }
            }
        }
        acc - (2 * dim) as f64 * input[self.slot(d, comp)]
    }

    /// Face-neighbor stencil over this storage order.
    ///
    /// Output cell `c` is the sum of the face neighbors of `c` minus
    /// `2 * dim` times the center.
    /// Padding cells of the output are zero.
    /// The default body is the strided SIMD body on one thread.
    /// Morton, Hilbert, and Peano build a prepared neighbor table on this call.
    /// On those orders the table SIMD body reads that table.
    /// This call uses [`StencilTable::Rebuild`].
    /// The default row-major strided SIMD body reads its neighbors directly.
    /// `GridNeighbors::stencil` keeps a caller-owned table.
    pub fn stencil(&self, input: &[f64], output: &mut [f64], boundary: Boundary) -> bool {
        self.stencil_with(input, output, boundary, stencil::StencilOptions::default())
    }

    /// Face-neighbor stencil with chosen body, memory, and threading.
    ///
    /// The decode, strided, strided SIMD, table, table SIMD, and runs bodies
    /// keep the same bits.
    /// The pairwise and fused bodies can change those bits.
    /// A Morton, Hilbert, or Peano cell curve builds a prepared table on this
    /// call unless the body is decode.
    /// On that call, strided becomes table and strided SIMD becomes table
    /// SIMD.
    /// A curve of bricks reads fixed strides inside each brick and does not
    /// build that table for a direct body.
    /// [`StencilBody::CurveBrick`] requires that storage and keeps the decode bits.
    /// Pairwise and fused keep their bodies and still read the stored runs.
    /// [`StencilTable::Rebuild`] builds a table on every call that needs one.
    /// The default row-major strided SIMD body reads its neighbors directly.
    /// [`StencilTable::Reuse`] keeps a process-wide table for a grid of
    /// at most one million cells.
    /// That reuse cache holds four slots, and the oldest entry leaves when it is full.
    /// A parallel chunk visits only its own lines and prepared runs.
    /// A row-major chunk visits only the rows in its range.
    pub fn stencil_with(
        &self,
        input: &[f64],
        output: &mut [f64],
        boundary: Boundary,
        opts: stencil::StencilOptions,
    ) -> bool {
        let Some(need) = self.scalars() else {
            return false;
        };
        if input.len() != need || output.len() != need {
            return false;
        }
        if opts.body == stencil::StencilBody::CurveBrick && !self.curve_bricks() {
            return false;
        }
        let curve = matches!(
            self.order,
            GridOrder::Morton | GridOrder::Hilbert | GridOrder::Peano
        );
        let direct_brick = self.curve_bricks()
            && opts.body != stencil::StencilBody::Decode
            && !opts.body.needs_table();
        if !direct_brick
            && (stencil::wants_table(opts) || (curve && opts.body != stencil::StencilBody::Decode))
        {
            let mut run = |prep: &stencil::Prepared, mut opts: stencil::StencilOptions| {
                if curve && !stencil::wants_table(opts) {
                    opts.body = match opts.body {
                        stencil::StencilBody::Strided => stencil::StencilBody::Table,
                        stencil::StencilBody::Pairwise | stencil::StencilBody::Fused => opts.body,
                        _ => stencil::StencilBody::TableSimd,
                    };
                }
                stencil::stencil_all(self, Some(prep), input, output.as_mut_ptr(), boundary, opts)
            };
            if opts.table == stencil::StencilTable::Reuse {
                let Some(prep) = stencil::prepared_reused(self, boundary) else {
                    return false;
                };
                return run(prep.as_ref(), opts);
            }
            let Some(prep) = stencil::prepared_table(self, boundary) else {
                return false;
            };
            return run(&prep, opts);
        }
        stencil::stencil_all(self, None, input, output.as_mut_ptr(), boundary, opts)
    }

    /// Earlier face-neighbor stencil that decodes and re-encodes each neighbor.
    pub fn stencil_decode(&self, input: &[f64], output: &mut [f64], boundary: Boundary) -> bool {
        self.stencil_with(
            input,
            output,
            boundary,
            stencil::StencilOptions::new(stencil::StencilBody::Decode),
        )
    }

    /// Face-neighbor stencil in chunks of storage cells.
    ///
    /// A row-major chunk of 0 grows to about four tasks per thread.
    /// A blocked chunk grows to whole lines.
    ///
    /// With feature `par` the chunks run on the thread pool.
    /// Each cell is computed on its own, so the bits do not depend on the
    /// thread count.
    /// A chunk visits only its own lines and prepared runs.
    /// A row-major chunk visits only the rows in its range.
    pub fn stencil_parallel(&self, input: &[f64], output: &mut [f64], boundary: Boundary) -> bool {
        let Some(need) = self.scalars() else {
            return false;
        };
        if input.len() != need || output.len() != need {
            return false;
        }
        let opts = stencil::StencilOptions {
            threads: stencil::StencilThreads::Parallel,
            ..stencil::StencilOptions::default()
        };
        self.stencil_with(input, output, boundary, opts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn adj(a: [u64; 3], b: [u64; 3], dim: usize) -> bool {
        let mut dist = 0u64;
        for i in 0..dim {
            dist += a[i].abs_diff(b[i]);
        }
        dist == 1
    }

    #[test]
    fn morton_round_trips() {
        for order in 0..=5u32 {
            let side = 1u64 << order;
            let mut seen = vec![false; 1usize << (2 * order)];
            for x in 0..side {
                for y in 0..side {
                    let d = morton2(order, x, y).unwrap();
                    assert!(!seen[d as usize]);
                    seen[d as usize] = true;
                    assert_eq!(morton2_cell(order, d), Some((x, y)));
                }
            }
        }
        assert!(morton2(32, 0, 0).is_some());
        assert_eq!(
            morton2_cell(32, morton2(32, (1u64 << 32) - 1, 7).unwrap()),
            Some(((1u64 << 32) - 1, 7))
        );
        for order in 0..=3u32 {
            let side = 1u64 << order;
            for x in 0..side {
                for y in 0..side {
                    for z in 0..side {
                        let d = morton3(order, x, y, z).unwrap();
                        assert_eq!(morton3_cell(order, d), Some((x, y, z)));
                    }
                }
            }
        }
        assert_eq!(
            morton3_cell(21, morton3(21, 0x1f_ffff, 3, 5).unwrap()),
            Some((0x1f_ffff, 3, 5))
        );
    }

    #[test]
    fn hilbert_is_a_contiguous_bijection() {
        for order in 0..=4u32 {
            let mut seen = vec![false; 1usize << (2 * order)];
            let mut prev = None;
            for d in 0..(1u64 << (2 * order)) {
                let (x, y) = hilbert2_cell(order, d).unwrap();
                assert_eq!(hilbert2(order, x, y), Some(d));
                assert!(!seen[d as usize]);
                seen[d as usize] = true;
                if let Some(p) = prev {
                    assert!(adj(p, [x, y, 0], 2));
                }
                prev = Some([x, y, 0]);
            }
        }
        for order in 0..=3u32 {
            let mut prev = None;
            for d in 0..(1u64 << (3 * order)) {
                let (x, y, z) = hilbert3_cell(order, d).unwrap();
                assert_eq!(hilbert3(order, x, y, z), Some(d));
                if let Some(p) = prev {
                    assert!(adj(p, [x, y, z], 3));
                }
                prev = Some([x, y, z]);
            }
        }
        assert!(hilbert2(32, 1, 2).is_some());
        assert!(hilbert2(33, 0, 0).is_none());
    }

    #[test]
    fn peano_is_a_contiguous_bijection() {
        for order in 0..=3u32 {
            let cells = 9u64.pow(order);
            let mut seen = vec![false; cells as usize];
            let mut prev = None;
            for d in 0..cells {
                let (x, y) = peano2_cell(order, d).unwrap();
                assert_eq!(peano2(order, x, y), Some(d));
                assert!(!seen[d as usize]);
                seen[d as usize] = true;
                if let Some(p) = prev {
                    assert!(adj(p, [x, y, 0], 2));
                }
                prev = Some([x, y, 0]);
            }
        }
        for order in 0..=3u32 {
            let cells = 27u64.pow(order);
            let mut prev = None;
            for d in 0..cells {
                let (x, y, z) = peano3_cell(order, d).unwrap();
                assert_eq!(peano3(order, x, y, z), Some(d));
                if let Some(p) = prev {
                    assert!(adj(p, [x, y, z], 3));
                }
                prev = Some([x, y, z]);
            }
        }
        assert!(peano2(20, 0, 0).is_some());
        assert!(peano2(21, 0, 0).is_none());
        assert!(peano3(13, 0, 0, 0).is_some());
        assert!(peano3(14, 0, 0, 0).is_none());
    }

    #[test]
    fn layout_permutes_round_trip() {
        for order in [
            GridOrder::RowMajor,
            GridOrder::Morton,
            GridOrder::Hilbert,
            GridOrder::Peano,
            GridOrder::Blocked,
        ] {
            for vector in [VectorLayout::Scalar, VectorLayout::AoS, VectorLayout::SoA] {
                let g = GridLayout::new(2, [5, 7, 1], order, [0, 0, 0], vector).unwrap();
                let comps = vector.components();
                let src: Vec<f64> = (0..5 * 7 * comps).map(|i| i as f64).collect();
                let mut mid = vec![0.0; g.scalars().unwrap()];
                let mut back = vec![0.0; src.len()];
                assert!(g.from_row_major(&src, &mut mid));
                assert!(g.to_row_major(&mid, &mut back));
                assert_eq!(src, back);
            }
        }
    }

    #[test]
    fn stencil_is_independent_of_storage_order() {
        let mut results = Vec::new();
        for order in [
            GridOrder::RowMajor,
            GridOrder::Morton,
            GridOrder::Hilbert,
            GridOrder::Peano,
            GridOrder::Blocked,
        ] {
            let g = GridLayout::new(2, [6, 6, 1], order, [2, 2, 1], VectorLayout::Scalar).unwrap();
            let src: Vec<f64> = (0..36).map(|i| (i % 5) as f64).collect();
            let mut stored = vec![0.0; g.scalars().unwrap()];
            assert!(g.from_row_major(&src, &mut stored));
            let mut out = vec![0.0; stored.len()];
            assert!(g.stencil(&stored, &mut out, Boundary::Periodic));
            let mut back = vec![0.0; 36];
            assert!(g.to_row_major(&out, &mut back));
            results.push(back);
        }
        for r in &results[1..] {
            assert_eq!(r, &results[0]);
        }
    }

    #[test]
    fn prepared_stencil_matches_direct_stencil() {
        for order in [
            GridOrder::RowMajor,
            GridOrder::Morton,
            GridOrder::Hilbert,
            GridOrder::Peano,
            GridOrder::Blocked,
        ] {
            for vector in [VectorLayout::Scalar, VectorLayout::AoS, VectorLayout::SoA] {
                let g = GridLayout::new(3, [4, 5, 3], order, [0, 0, 0], vector).unwrap();
                let n = g.scalars().unwrap();
                let input: Vec<f64> = (0..n).map(|i| (i % 7) as f64).collect();
                let mut a = vec![0.0; n];
                let mut b = vec![0.0; n];
                let nb = GridNeighbors::new(g, Boundary::Clamp).unwrap();
                assert!(g.stencil(&input, &mut a, Boundary::Clamp));
                assert!(nb.stencil(&input, &mut b));
                assert_eq!(a, b);
            }
        }
    }
    #[test]
    fn prepared_stencil_skips_a_missing_face_after_a_present_face() {
        for order in [
            GridOrder::RowMajor,
            GridOrder::Morton,
            GridOrder::Hilbert,
            GridOrder::Peano,
            GridOrder::Blocked,
        ] {
            for vector in [VectorLayout::Scalar, VectorLayout::AoS, VectorLayout::SoA] {
                for (dim, extent) in [(2u32, [4u64, 4, 1]), (3, [4, 5, 3]), (2, [8, 8, 1])] {
                    let g = GridLayout::new(dim, extent, order, [2, 2, 2], vector).unwrap();
                    let n = g.scalars().unwrap();
                    // A nonzero value before the input exposes a missing face
                    // that is read as an address before the buffer.
                    let mut backing = vec![42.0_f64; n + 8];
                    for i in 0..n {
                        backing[8 + i] = (i % 7) as f64 + 1.0;
                    }
                    let input = &backing[8..];
                    let mut old = vec![0.0; n];
                    assert!(g.stencil_decode(input, &mut old, Boundary::Zero));
                    let nb = GridNeighbors::new(g, Boundary::Zero).unwrap();
                    for body in [
                        StencilBody::StridedSimd,
                        StencilBody::Table,
                        StencilBody::TableSimd,
                        StencilBody::Runs,
                        StencilBody::Shift,
                        StencilBody::Brick,
                        StencilBody::Contig,
                    ] {
                        let opts = StencilOptions::new(body);
                        let mut got = vec![1.0; n];
                        assert!(g.stencil_with(input, &mut got, Boundary::Zero, opts));
                        let mut got2 = vec![1.0; n];
                        assert!(nb.stencil_with(input, &mut got2, opts));
                        for i in 0..n {
                            assert_eq!(
                                old[i].to_bits(),
                                got[i].to_bits(),
                                "{order:?} {vector:?} {body:?}"
                            );
                            assert_eq!(
                                old[i].to_bits(),
                                got2[i].to_bits(),
                                "{order:?} {vector:?} {body:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    fn padding_field(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| match i % 6 {
                0 => -0.0,
                1 => 0.0,
                2 => (i % 5) as f64 - 2.0,
                3 => 1.5,
                4 => -2.25,
                _ => (i as f64) * 0.125,
            })
            .collect()
    }

    fn assert_blocked_padding_matches_decode(
        g: &GridLayout,
        input: &[f64],
        boundary: Boundary,
        opts: StencilOptions,
    ) {
        let n = input.len();
        let mut expect = vec![1.0; n];
        assert!(g.stencil_decode(input, &mut expect, boundary));
        let mut got = vec![1.0; n];
        assert!(g.stencil_with(input, &mut got, boundary, opts));
        for (i, (a, b)) in expect.iter().zip(got.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "idx {i} {:?}", opts.body);
        }
        for d in 0..g.cells {
            let cell = g.cell(d).unwrap();
            if g.in_grid(cell) {
                continue;
            }
            for comp in 0..g.vector.components() {
                assert_eq!(got[g.slot(d, comp)].to_bits(), 0.0_f64.to_bits(), "pad {d}");
            }
        }
    }

    #[test]
    fn blocked_padding_cells_are_zeroed() {
        let shapes = [
            (2u32, [15u64, 9, 1], [2u64, 6, 1]),
            (2, [9, 17, 1], [8, 8, 8]),
            (3, [4, 5, 3], [2, 3, 2]),
        ];
        for vector in [VectorLayout::Scalar, VectorLayout::AoS, VectorLayout::SoA] {
            for (dim, extent, tile) in shapes {
                let g = GridLayout::new(dim, extent, GridOrder::Blocked, tile, vector).unwrap();
                let input = padding_field(g.scalars().unwrap());
                for boundary in [Boundary::Zero, Boundary::Periodic, Boundary::Clamp] {
                    for body in [StencilBody::Strided, StencilBody::StridedSimd] {
                        assert_blocked_padding_matches_decode(
                            &g,
                            &input,
                            boundary,
                            StencilOptions::new(body),
                        );
                    }
                }
            }
        }
    }

    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    #[test]
    fn blocked_padding_chunks_match_decode() {
        let shapes = [
            (2u32, [15u64, 9, 1], [2u64, 6, 1]),
            (2, [9, 17, 1], [8, 8, 8]),
            (3, [4, 5, 3], [2, 3, 2]),
        ];
        for threads in [1usize, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                for vector in [VectorLayout::Scalar, VectorLayout::AoS, VectorLayout::SoA] {
                    for (dim, extent, tile) in shapes {
                        let g =
                            GridLayout::new(dim, extent, GridOrder::Blocked, tile, vector).unwrap();
                        let input = padding_field(g.scalars().unwrap());
                        for chunk in [1usize, 7] {
                            let mut opts = StencilOptions::new(StencilBody::StridedSimd);
                            opts.threads = StencilThreads::Parallel;
                            opts.chunk_cells = chunk;
                            assert_blocked_padding_matches_decode(
                                &g,
                                &input,
                                Boundary::Periodic,
                                opts,
                            );
                        }
                    }
                }
            });
        }
    }

    #[test]
    fn dense_stencil_keeps_positive_zero_of_negative_zero_neighbors() {
        for order in [GridOrder::RowMajor, GridOrder::Blocked] {
            for vector in [VectorLayout::Scalar, VectorLayout::AoS, VectorLayout::SoA] {
                for boundary in [Boundary::Zero, Boundary::Periodic, Boundary::Clamp] {
                    for (dim, extent, tile) in [
                        (3u32, [4u64, 5, 3], [2u64, 2, 2]),
                        (2, [3, 3, 1], [2, 2, 2]),
                        (2, [32, 32, 1], [16, 16, 16]),
                    ] {
                        let g = GridLayout::new(dim, extent, order, tile, vector).unwrap();
                        let n = g.scalars().unwrap();
                        let input = vec![-0.0_f64; n];
                        let mut old = vec![1.0; n];
                        assert!(g.stencil_decode(&input, &mut old, boundary));
                        let nb = GridNeighbors::new(g, boundary).unwrap();
                        for body in [
                            StencilBody::Decode,
                            StencilBody::Strided,
                            StencilBody::StridedSimd,
                            StencilBody::Table,
                            StencilBody::TableSimd,
                            StencilBody::Runs,
                            StencilBody::Shift,
                            StencilBody::Brick,
                            StencilBody::Contig,
                        ] {
                            let opts = StencilOptions::new(body);
                            let mut got = vec![1.0; n];
                            assert!(g.stencil_with(&input, &mut got, boundary, opts));
                            let mut got2 = vec![1.0; n];
                            assert!(nb.stencil_with(&input, &mut got2, opts));
                            for i in 0..n {
                                assert_eq!(
                                    old[i].to_bits(),
                                    got[i].to_bits(),
                                    "{order:?} {vector:?} {body:?}"
                                );
                                assert_eq!(
                                    old[i].to_bits(),
                                    got2[i].to_bits(),
                                    "{order:?} {vector:?} {body:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn specialized_stencils_keep_decode_bits() {
        for order in [
            GridOrder::RowMajor,
            GridOrder::Morton,
            GridOrder::Hilbert,
            GridOrder::Peano,
            GridOrder::Blocked,
        ] {
            for vector in [VectorLayout::Scalar, VectorLayout::AoS, VectorLayout::SoA] {
                for boundary in [Boundary::Zero, Boundary::Periodic, Boundary::Clamp] {
                    for (dim, extent) in [
                        (2u32, [5u64, 6, 1]),
                        (3, [4, 3, 5]),
                        (2, [1, 1, 1]),
                        (3, [2, 1, 3]),
                    ] {
                        let g = GridLayout::new(dim, extent, order, [2, 2, 2], vector).unwrap();
                        let n = g.scalars().unwrap();
                        let input: Vec<f64> = (0..n)
                            .map(|i| match i % 6 {
                                0 => -0.0,
                                1 => 0.0,
                                2 => (i % 5) as f64 - 2.0,
                                3 => 1.5,
                                4 => -2.25,
                                _ => (i as f64) * 0.125,
                            })
                            .collect();
                        let mut old = vec![0.0; n];
                        assert!(g.stencil_decode(&input, &mut old, boundary));
                        let nb = GridNeighbors::new(g, boundary).unwrap();
                        for body in [
                            StencilBody::Decode,
                            StencilBody::Strided,
                            StencilBody::StridedSimd,
                            StencilBody::Table,
                            StencilBody::TableSimd,
                            StencilBody::Runs,
                            StencilBody::Shift,
                            StencilBody::Brick,
                            StencilBody::Contig,
                        ] {
                            let opts = StencilOptions::new(body);
                            let mut got = vec![1.0; n];
                            assert!(g.stencil_with(&input, &mut got, boundary, opts));
                            for (a, b) in old.iter().zip(got.iter()) {
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "{order:?} {vector:?} {body:?}"
                                );
                            }
                            let mut got2 = vec![1.0; n];
                            assert!(nb.stencil_with(&input, &mut got2, opts));
                            for (a, b) in old.iter().zip(got2.iter()) {
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "{order:?} {vector:?} {body:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn parallel_stencil_keeps_serial_bits() {
        let g = GridLayout::new(
            2,
            [9, 11, 1],
            GridOrder::RowMajor,
            [0, 0, 0],
            VectorLayout::Scalar,
        )
        .unwrap();
        let n = g.scalars().unwrap();
        let input: Vec<f64> = (0..n).map(|i| (i % 7) as f64 - 3.0).collect();
        let mut serial = vec![0.0; n];
        let mut par = vec![0.0; n];
        assert!(g.stencil(&input, &mut serial, Boundary::Periodic));
        assert!(g.stencil_parallel(&input, &mut par, Boundary::Periodic));
        for (a, b) in serial.iter().zip(par.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let mut opts = StencilOptions::new(StencilBody::StridedSimd);
        opts.threads = StencilThreads::Parallel;
        opts.chunk_cells = 7;
        let mut par2 = vec![0.0; n];
        assert!(g.stencil_with(&input, &mut par2, Boundary::Periodic, opts));
        for (a, b) in serial.iter().zip(par2.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn a_wide_prefetch_names_every_cache_line() {
        let lines = |count: usize, ahead: usize| {
            let mut out = Vec::new();
            super::stencil::for_each_prefetch_line(count, ahead, |index| out.push(index));
            out
        };
        assert_eq!(lines(55, 32), vec![32, 40, 48, 56, 64, 72, 80]);
        assert_eq!(lines(8, 32), vec![32]);
        assert!(lines(8, 0).is_empty());
    }

    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    fn parallel_bits_match_decode(g: GridLayout, input: &[f64], opts: StencilOptions) {
        let n = input.len();
        let mut expect = vec![0.0; n];
        assert!(g.stencil_decode(input, &mut expect, Boundary::Periodic));
        let mut first = Vec::new();
        for threads in [1usize, 2, 4] {
            let mut got = vec![1.0; n];
            let ok = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| g.stencil_with(input, &mut got, Boundary::Periodic, opts));
            assert!(ok, "{:?} threads {threads}", opts.body);
            for (i, (a, b)) in expect.iter().zip(got.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "idx {i} {:?} threads {threads}",
                    opts.memory
                );
            }
            if first.is_empty() {
                first = got;
            } else {
                assert_eq!(first, got);
            }
        }
    }

    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    #[test]
    fn parallel_stencil_bits_match_at_one_two_and_four_threads() {
        let cases = [
            (2u32, [40u64, 24, 1], GridOrder::RowMajor, [0u64, 0, 0]),
            (2, [32, 32, 1], GridOrder::Blocked, [8, 8, 1]),
            (2, [16, 16, 1], GridOrder::Morton, [0, 0, 0]),
            (2, [16, 16, 1], GridOrder::Hilbert, [0, 0, 0]),
            (2, [9, 9, 1], GridOrder::Peano, [0, 0, 0]),
            (3, [8, 8, 8], GridOrder::RowMajor, [0, 0, 0]),
            (3, [8, 8, 8], GridOrder::Blocked, [4, 4, 4]),
            (2, [15, 9, 1], GridOrder::Blocked, [2, 6, 1]),
            (2, [9, 17, 1], GridOrder::Blocked, [8, 8, 8]),
            (3, [4, 5, 3], GridOrder::Blocked, [2, 3, 2]),
        ];
        for (dim, extent, order, tile) in cases {
            for vector in [VectorLayout::Scalar, VectorLayout::AoS, VectorLayout::SoA] {
                let g = GridLayout::new(dim, extent, order, tile, vector).unwrap();
                let n = g.scalars().unwrap();
                let input: Vec<f64> = (0..n)
                    .map(|i| match i % 5 {
                        0 => -0.0,
                        1 => 0.0,
                        2 => (i % 7) as f64 - 3.0,
                        3 => -1.25,
                        _ => (i as f64) * 0.125,
                    })
                    .collect();
                let mut cached = StencilOptions::new(StencilBody::StridedSimd);
                cached.threads = StencilThreads::Parallel;
                cached.chunk_cells = 13;
                parallel_bits_match_decode(g, &input, cached);
                let mut streamed = cached;
                streamed.memory = StencilMemory::Streaming;
                parallel_bits_match_decode(g, &input, streamed);
                let mut prefetched = cached;
                prefetched.memory = StencilMemory::Prefetch;
                parallel_bits_match_decode(g, &input, prefetched);
            }
        }
    }

    #[test]
    fn wide_row_major_and_blocked_runs_keep_decode_bits() {
        for order in [GridOrder::RowMajor, GridOrder::Blocked] {
            for vector in [VectorLayout::Scalar, VectorLayout::AoS, VectorLayout::SoA] {
                for boundary in [Boundary::Zero, Boundary::Periodic, Boundary::Clamp] {
                    for (dim, extent, tile) in [
                        (2u32, [8u64, 24, 1], [8u64, 8, 8]),
                        (2, [32, 32, 1], [16, 16, 16]),
                        (2, [9, 17, 1], [8, 8, 8]),
                        (3, [8, 8, 8], [8, 8, 8]),
                    ] {
                        let g = GridLayout::new(dim, extent, order, tile, vector).unwrap();
                        let n = g.scalars().unwrap();
                        let input: Vec<f64> = (0..n)
                            .map(|i| match i % 8 {
                                0 => -0.0,
                                1 => 0.0,
                                2 => 1.0e16,
                                3 => -1.0e16,
                                4 => 1.0,
                                5 => -2.25,
                                6 => (i as f64) * 0.125,
                                _ => 3.5,
                            })
                            .collect();
                        let mut old = vec![0.0; n];
                        assert!(g.stencil_decode(&input, &mut old, boundary));
                        let nb = GridNeighbors::new(g, boundary).unwrap();
                        for body in [
                            StencilBody::Strided,
                            StencilBody::StridedSimd,
                            StencilBody::Table,
                            StencilBody::TableSimd,
                            StencilBody::Runs,
                            StencilBody::Shift,
                            StencilBody::Brick,
                            StencilBody::Contig,
                        ] {
                            for memory in [
                                StencilMemory::Cached,
                                StencilMemory::Prefetch,
                                StencilMemory::Streaming,
                            ] {
                                let opts = StencilOptions {
                                    body,
                                    memory,
                                    ..StencilOptions::default()
                                };
                                let mut got = vec![1.0; n];
                                assert!(g.stencil_with(&input, &mut got, boundary, opts));
                                for (a, b) in old.iter().zip(got.iter()) {
                                    assert_eq!(
                                        a.to_bits(),
                                        b.to_bits(),
                                        "{order:?} {vector:?} {body:?} {memory:?}"
                                    );
                                }
                                let mut got2 = vec![1.0; n];
                                assert!(nb.stencil_with(&input, &mut got2, opts));
                                for (a, b) in old.iter().zip(got2.iter()) {
                                    assert_eq!(
                                        a.to_bits(),
                                        b.to_bits(),
                                        "stored {order:?} {vector:?} {body:?}"
                                    );
                                }
                            }
                        }
                        let mut par = StencilOptions::new(StencilBody::StridedSimd);
                        par.threads = StencilThreads::Parallel;
                        par.chunk_cells = 5;
                        let mut got = vec![1.0; n];
                        assert!(g.stencil_with(&input, &mut got, boundary, par));
                        for (a, b) in old.iter().zip(got.iter()) {
                            assert_eq!(a.to_bits(), b.to_bits(), "parallel {order:?} {vector:?}");
                        }
                    }
                }
            }
        }
    }

    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    #[test]
    fn curve_stencils_match_at_one_two_and_four_threads() {
        let pools: Vec<rayon::ThreadPool> = [1usize, 2, 4]
            .into_iter()
            .map(|threads| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
            })
            .collect();
        let orders = [GridOrder::Morton, GridOrder::Hilbert, GridOrder::Peano];
        let vectors = [VectorLayout::Scalar, VectorLayout::AoS, VectorLayout::SoA];
        let bodies = [
            StencilBody::Decode,
            StencilBody::Strided,
            StencilBody::StridedSimd,
            StencilBody::Table,
            StencilBody::TableSimd,
            StencilBody::Runs,
            StencilBody::Pairwise,
            StencilBody::Fused,
            StencilBody::Shift,
            StencilBody::Brick,
            StencilBody::Contig,
        ];
        let shapes = [(2u32, [8u64, 8, 1]), (3, [4, 4, 4])];
        for order in orders {
            for vector in vectors {
                for &(dim, extent) in &shapes {
                    let g = GridLayout::new(dim, extent, order, [0, 0, 0], vector).unwrap();
                    let n = g.scalars().unwrap();
                    let input: Vec<f64> = (0..n)
                        .map(|i| match i % 6 {
                            0 => -0.0,
                            1 => 0.0,
                            2 => (i % 5) as f64 - 2.0,
                            3 => 1.5,
                            4 => -2.25,
                            _ => (i as f64) * 0.125,
                        })
                        .collect();
                    for boundary in [Boundary::Zero, Boundary::Periodic, Boundary::Clamp] {
                        let mut decode = vec![0.0; n];
                        assert!(g.stencil_decode(&input, &mut decode, boundary));
                        for body in bodies {
                            let opts = StencilOptions {
                                chunk_cells: 3,
                                parallel_threshold: 0,
                                ..StencilOptions::new(body)
                            };
                            let mut serial = vec![1.0; n];
                            assert!(g.stencil_with(&input, &mut serial, boundary, opts));
                            if body.keeps_bits() {
                                for (a, b) in decode.iter().zip(serial.iter()) {
                                    assert_eq!(
                                        a.to_bits(),
                                        b.to_bits(),
                                        "{order:?} {vector:?} {body:?} {boundary:?}"
                                    );
                                }
                            }
                            for (threads, pool) in [1usize, 2, 4].into_iter().zip(&pools) {
                                let mut got = vec![1.0; n];
                                let ok = pool.install(|| {
                                    let par = StencilOptions {
                                        threads: StencilThreads::Parallel,
                                        ..opts
                                    };
                                    g.stencil_with(&input, &mut got, boundary, par)
                                });
                                assert!(ok, "{order:?} {body:?} threads {threads}");
                                for (a, b) in serial.iter().zip(got.iter()) {
                                    assert_eq!(
                                        a.to_bits(),
                                        b.to_bits(),
                                        "{order:?} {vector:?} {body:?} threads {threads}"
                                    );
                                }
                            }
                        }
                        let mut serial_def = vec![0.0; n];
                        assert!(g.stencil(&input, &mut serial_def, boundary));
                        for (a, b) in decode.iter().zip(serial_def.iter()) {
                            assert_eq!(a.to_bits(), b.to_bits(), "{order:?} default");
                        }
                        for (threads, pool) in [1usize, 2, 4].into_iter().zip(&pools) {
                            let mut got = vec![1.0; n];
                            let ok =
                                pool.install(|| g.stencil_parallel(&input, &mut got, boundary));
                            assert!(ok, "{order:?} threads {threads}");
                            for (a, b) in serial_def.iter().zip(got.iter()) {
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "{order:?} {vector:?} default threads {threads}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn reused_table_matches_a_rebuilt_table() {
        let g = GridLayout::new(
            2,
            [16, 16, 1],
            GridOrder::Morton,
            [0, 0, 0],
            VectorLayout::Scalar,
        )
        .unwrap();
        let n = g.scalars().unwrap();
        let input: Vec<f64> = (0..n).map(|i| (i as f64) * 0.125 - 1.0).collect();
        let rebuilt = StencilOptions {
            table: StencilTable::Rebuild,
            ..StencilOptions::new(StencilBody::StridedSimd)
        };
        let reused = StencilOptions {
            table: StencilTable::Reuse,
            ..StencilOptions::new(StencilBody::StridedSimd)
        };
        let mut rebuild = vec![0.0; n];
        let mut reuse_a = vec![1.0; n];
        let mut reuse_b = vec![1.0; n];
        assert!(g.stencil_with(&input, &mut rebuild, Boundary::Periodic, rebuilt));
        assert!(g.stencil_with(&input, &mut reuse_a, Boundary::Periodic, reused));
        assert!(g.stencil_with(&input, &mut reuse_b, Boundary::Periodic, reused));
        for ((a, b), c) in rebuild.iter().zip(reuse_a.iter()).zip(reuse_b.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
            assert_eq!(a.to_bits(), c.to_bits());
        }
        let owned = GridNeighbors::new(g, Boundary::Periodic).unwrap();
        let mut stored = vec![1.0; n];
        assert!(owned.stencil(&input, &mut stored));
        for (a, b) in rebuild.iter().zip(stored.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn fused_row_major_and_blocked_finish() {
        let opts = StencilOptions::new(StencilBody::Fused);
        let cases = [
            (GridOrder::RowMajor, [0u64, 0, 1], Boundary::Zero, 32u64),
            (GridOrder::Blocked, [8, 8, 1], Boundary::Periodic, 32),
            (GridOrder::Blocked, [8, 8, 1], Boundary::Periodic, 64),
        ];
        for (order, tile, boundary, side) in cases {
            let g = GridLayout::new(2, [side, side, 1], order, tile, VectorLayout::Scalar).unwrap();
            let row = GridLayout::new(
                2,
                [side, side, 1],
                GridOrder::RowMajor,
                [0, 0, 0],
                VectorLayout::Scalar,
            )
            .unwrap();
            let cells = (side * side) as usize;
            let src: Vec<f64> = (0..cells).map(|i| (i % 17) as f64 - 8.0).collect();
            let mut stored = vec![0.0; g.scalars().unwrap()];
            let mut row_in = vec![0.0; row.scalars().unwrap()];
            assert!(g.from_row_major(&src, &mut stored));
            assert!(row.from_row_major(&src, &mut row_in));
            let mut got = vec![0.0; stored.len()];
            let mut row_out = vec![0.0; row_in.len()];
            assert!(g.stencil_with(&stored, &mut got, boundary, opts));
            assert!(row.stencil_with(&row_in, &mut row_out, boundary, opts));
            let mut got_rm = vec![0.0; cells];
            let mut row_rm = vec![0.0; cells];
            assert!(g.to_row_major(&got, &mut got_rm));
            assert!(row.to_row_major(&row_out, &mut row_rm));
            for (i, (a, b)) in got_rm.iter().zip(row_rm.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{order:?} {boundary:?} {i}");
            }
        }
    }

    #[test]
    fn repeated_steps_match_successive_calls() {
        let bodies = [
            StencilBody::Decode,
            StencilBody::StridedSimd,
            StencilBody::Shift,
            StencilBody::Brick,
            StencilBody::Contig,
            StencilBody::Fused,
        ];
        let cases = [
            (
                GridOrder::RowMajor,
                VectorLayout::Scalar,
                [0u64, 0, 0],
                [8u64, 9, 1],
            ),
            (GridOrder::RowMajor, VectorLayout::SoA, [0, 0, 0], [6, 8, 1]),
            (
                GridOrder::Blocked,
                VectorLayout::Scalar,
                [4, 5, 1],
                [8, 9, 1],
            ),
            (GridOrder::Blocked, VectorLayout::AoS, [4, 4, 2], [4, 4, 4]),
            (
                GridOrder::Morton,
                VectorLayout::Scalar,
                [0, 0, 0],
                [8, 8, 1],
            ),
            (
                GridOrder::RowMajor,
                VectorLayout::Scalar,
                [0, 0, 0],
                [5, 5, 1],
            ),
        ];
        for (order, vector, tile, extent) in cases {
            let dim = if extent[2] == 1 { 2 } else { 3 };
            let g = GridLayout::new(dim, extent, order, tile, vector).unwrap();
            let n = g.scalars().unwrap();
            let input: Vec<f64> = (0..n)
                .map(|i| match i % 5 {
                    0 => -0.0,
                    1 => 0.0,
                    2 => (i as f64) * 0.25 - 3.0,
                    3 => 1.0e16,
                    _ => -2.5,
                })
                .collect();
            for boundary in [Boundary::Periodic, Boundary::Zero, Boundary::Clamp] {
                for body in bodies {
                    for steps in [2u32, 3] {
                        let mut once = StencilOptions::new(body);
                        let mut got = input.clone();
                        for _ in 0..steps {
                            let src = got.clone();
                            assert!(
                                g.stencil_with(&src, &mut got, boundary, once),
                                "{order:?} {body:?} one"
                            );
                        }
                        let mut many = vec![1.0; n];
                        once.steps = steps;
                        assert!(
                            g.stencil_with(&input, &mut many, boundary, once),
                            "{order:?} {vector:?} {body:?} {boundary:?} steps {steps}"
                        );
                        for (i, (a, b)) in got.iter().zip(many.iter()).enumerate() {
                            assert_eq!(
                                a.to_bits(),
                                b.to_bits(),
                                "{order:?} {vector:?} {body:?} {boundary:?} steps {steps} {i}"
                            );
                        }
                        if boundary == Boundary::Periodic && dim == 2 {
                            let mut par = once;
                            par.threads = StencilThreads::Parallel;
                            par.parallel_threshold = 0;
                            let mut threaded = vec![1.0; n];
                            assert!(g.stencil_with(&input, &mut threaded, boundary, par));
                            for (a, b) in many.iter().zip(threaded.iter()) {
                                assert_eq!(a.to_bits(), b.to_bits());
                            }
                        }
                    }
                }
            }
        }
        let g = GridLayout::new(
            2,
            [4, 4, 1],
            GridOrder::RowMajor,
            [0, 0, 0],
            VectorLayout::Scalar,
        )
        .unwrap();
        let n = g.scalars().unwrap();
        let input = vec![1.0; n];
        let mut out = vec![0.0; n];
        let mut opts = StencilOptions::new(StencilBody::StridedSimd);
        opts.steps = MAX_STENCIL_STEPS + 1;
        assert!(!g.stencil_with(&input, &mut out, Boundary::Periodic, opts));
    }

    #[test]
    fn cell_curve_ignores_a_partial_tile() {
        let cell = GridLayout::new(
            2,
            [8, 8, 1],
            GridOrder::Morton,
            [0, 0, 0],
            VectorLayout::Scalar,
        )
        .unwrap();
        let partial = GridLayout::new(
            2,
            [8, 8, 1],
            GridOrder::Morton,
            [8, 0, 0],
            VectorLayout::Scalar,
        )
        .unwrap();
        assert!(!cell.curve_bricks());
        assert!(!partial.curve_bricks());
        assert_eq!(cell.cells(), partial.cells());
        for x in 0..8 {
            for y in 0..8 {
                assert_eq!(cell.index([x, y, 0]), partial.index([x, y, 0]));
            }
        }
    }

    #[test]
    fn curve_brick_index_round_trips_and_has_fixed_strides() {
        let shapes = [
            (2u32, [16u64, 16, 1], [8u64, 8, 1], GridOrder::Morton),
            (2, [16, 16, 1], [8, 8, 1], GridOrder::Hilbert),
            (2, [9, 9, 1], [3, 3, 1], GridOrder::Peano),
            (3, [8, 8, 8], [4, 4, 4], GridOrder::Morton),
            (2, [12, 10, 1], [4, 8, 1], GridOrder::Hilbert),
        ];
        for (dim, extent, tile, order) in shapes {
            let g = GridLayout::new(dim, extent, order, tile, VectorLayout::Scalar).unwrap();
            assert!(g.curve_bricks());
            let mut seen = vec![false; g.cells() as usize];
            for d in 0..g.cells() {
                let cell = g.cell(d).unwrap();
                assert_eq!(g.index(cell), Some(d));
                assert!(!seen[d as usize]);
                seen[d as usize] = true;
            }
            let fast = dim as usize - 1;
            let mut slow = [0u64; 3];
            slow[0] = 1;
            if dim == 3 {
                slow[1] = 1;
            }
            let mut left = slow;
            left[fast] = 1;
            let mut right = slow;
            right[fast] = 2;
            let a = g.index(left).unwrap();
            let b = g.index(right).unwrap();
            assert_eq!(b, a + 1, "{order:?} fast stride");
            if dim == 2 {
                let mut down = left;
                down[0] += 1;
                assert_eq!(
                    g.index(down).unwrap(),
                    a + tile[fast],
                    "{order:?} slow stride"
                );
            }
        }
    }

    #[test]
    fn curve_brick_stencil_matches_decode_and_repeated_steps() {
        let orders = [GridOrder::Morton, GridOrder::Hilbert, GridOrder::Peano];
        let shapes = [
            (2u32, [16u64, 16, 1], [8u64, 8, 1]),
            (2, [12, 10, 1], [4, 4, 1]),
            (3, [8, 8, 8], [4, 4, 4]),
            (2, [9, 9, 1], [3, 3, 1]),
        ];
        for order in orders {
            for &(dim, extent, tile) in &shapes {
                for vector in [VectorLayout::Scalar, VectorLayout::AoS, VectorLayout::SoA] {
                    let g = GridLayout::new(dim, extent, order, tile, vector).unwrap();
                    let n = g.scalars().unwrap();
                    let input: Vec<f64> = (0..n)
                        .map(|i| match i % 5 {
                            0 => -0.0,
                            1 => 0.0,
                            2 => (i as f64) * 0.25 - 3.0,
                            3 => 1.0e16,
                            _ => -2.5,
                        })
                        .collect();
                    for boundary in [Boundary::Zero, Boundary::Periodic, Boundary::Clamp] {
                        let mut expect = vec![1.0; n];
                        assert!(g.stencil_decode(&input, &mut expect, boundary));
                        for body in [
                            StencilBody::StridedSimd,
                            StencilBody::Shift,
                            StencilBody::Brick,
                            StencilBody::CurveBrick,
                            StencilBody::Fused,
                        ] {
                            let opts = StencilOptions::new(body);
                            let mut got = vec![1.0; n];
                            assert!(
                                g.stencil_with(&input, &mut got, boundary, opts),
                                "{order:?} {body:?}"
                            );
                            if body.keeps_bits() {
                                for (i, (a, b)) in expect.iter().zip(got.iter()).enumerate() {
                                    assert_eq!(
                                        a.to_bits(),
                                        b.to_bits(),
                                        "{order:?} {vector:?} {body:?} {boundary:?} {i}"
                                    );
                                }
                            }
                            let mut once = got.clone();
                            let src = got.clone();
                            assert!(g.stencil_with(&src, &mut once, boundary, opts));
                            let mut many = vec![1.0; n];
                            let mut stepped = opts;
                            stepped.steps = 2;
                            assert!(g.stencil_with(&input, &mut many, boundary, stepped));
                            for (i, (a, b)) in once.iter().zip(many.iter()).enumerate() {
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "steps {order:?} {vector:?} {body:?} {boundary:?} {i}"
                                );
                            }
                        }
                    }
                }
            }
        }
        let cell = GridLayout::new(
            2,
            [8, 8, 1],
            GridOrder::Morton,
            [0, 0, 0],
            VectorLayout::Scalar,
        )
        .unwrap();
        let n = cell.scalars().unwrap();
        let input = vec![1.0; n];
        let mut out = vec![0.0; n];
        assert!(!cell.stencil_with(
            &input,
            &mut out,
            Boundary::Periodic,
            StencilOptions::new(StencilBody::CurveBrick),
        ));
    }

    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    #[test]
    fn curve_brick_and_cached_steps_match_on_several_threads() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(|| {
            let cases = [
                (
                    GridOrder::Morton,
                    [128u64, 128, 1],
                    [8u64, 8, 1],
                    StencilBody::CurveBrick,
                ),
                (
                    GridOrder::Hilbert,
                    [64, 64, 1],
                    [8, 8, 1],
                    StencilBody::StridedSimd,
                ),
                (
                    GridOrder::Blocked,
                    [96, 80, 1],
                    [16, 16, 1],
                    StencilBody::Brick,
                ),
                (
                    GridOrder::Morton,
                    [55, 55, 1],
                    [5, 5, 1],
                    StencilBody::StridedSimd,
                ),
            ];
            for (order, extent, tile, body) in cases {
                let g = GridLayout::new(2, extent, order, tile, VectorLayout::Scalar).unwrap();
                let n = g.scalars().unwrap();
                let input: Vec<f64> = (0..n)
                    .map(|i| {
                        if i % 7 == 0 {
                            -0.0
                        } else {
                            (i as f64) * 0.125 - 4.0
                        }
                    })
                    .collect();
                for boundary in [Boundary::Zero, Boundary::Periodic] {
                    let mut expect = vec![1.0; n];
                    assert!(g.stencil_decode(&input, &mut expect, boundary));
                    let mut opts = StencilOptions::new(body);
                    opts.threads = StencilThreads::Parallel;
                    let mut got = vec![1.0; n];
                    assert!(g.stencil_with(&input, &mut got, boundary, opts));
                    for (i, (a, b)) in expect.iter().zip(got.iter()).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "{order:?} {boundary:?} {i}");
                    }
                    let mut once = got.clone();
                    let src = got.clone();
                    opts.steps = 0;
                    assert!(g.stencil_with(&src, &mut once, boundary, opts));
                    opts.steps = 2;
                    let mut many = vec![1.0; n];
                    assert!(g.stencil_with(&input, &mut many, boundary, opts));
                    for (i, (a, b)) in once.iter().zip(many.iter()).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "steps {order:?} {boundary:?} {i}");
                    }
                }
            }
        });
    }
}

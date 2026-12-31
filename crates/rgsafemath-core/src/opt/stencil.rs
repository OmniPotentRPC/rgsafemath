// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Face-neighbor stencil bodies for grid storage orders.
//!
//! Row-major and blocked interiors use fixed strides and contiguous loads.
//! A direct Morton body steps the Morton bits.
//! A direct Hilbert or Peano body decodes the center once.
//! The public curve entries build a prepared neighbor table instead.
//! `StencilTable::Rebuild` builds a table on every call that needs one.
//! The default row-major strided SIMD body reads its neighbors directly.
//! `StencilTable::Reuse` keeps a table in a four-slot reuse cache.
//! That cache keeps a grid of at most one million cells.
//! Ordered bodies keep the bits of the decode body.
//! Pairwise and fused bodies can change those bits.
//! A dense AVX-512 interior covers a short tail without a scalar scan.
//! Shift builds the left and right faces from lanes already loaded.
//! Brick keeps the ends of a step-1 line in those lanes.
//! A blocked brick carries the neighboring tile faces and stays in SIMD.
//! A step count repeats one body inside a cache tile.
//! The tile copies contiguous runs, including a blocked tile and a curve brick.
//! Contiguous curve centers use vector loads and stores.
//! A curve brick stores a Morton, Hilbert, or Peano index as one contiguous brick.
//! A parallel chunk visits only its own lines and prepared runs.

#![allow(clippy::too_many_arguments)]

use super::{Boundary, GridLayout, GridOrder, VectorLayout};
use alloc::vec;
use alloc::vec::Vec;

#[path = "stencil_brick_step.rs"]
mod brick_step;
#[path = "stencil_curve.rs"]
mod curve;
#[path = "stencil_step.rs"]
mod stencil_step;

/// Arithmetic body of a face-neighbor stencil.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum StencilBody {
    /// Decode each center and encode each neighbor.
    /// This is the body of the earlier stencil entries.
    Decode = 0,
    /// Fixed strides on row-major and blocked interiors, scalar lanes.
    /// Curves use bit steps on Morton and one decode per cell on Hilbert
    /// and Peano.
    Strided = 1,
    /// Fixed strides on row-major and blocked interiors, SIMD lanes.
    /// On a curve, `stencil_with` runs this body as table SIMD.
    StridedSimd = 2,
    /// Prepared neighbor table, scalar gathers.
    Table = 3,
    /// Prepared neighbor table, SIMD lanes over contiguous storage runs.
    TableSimd = 4,
    /// Prepared contiguous storage runs with constant neighbor strides.
    Runs = 5,
    /// Pairwise neighbor sums on the specialized interior.
    /// The bits can differ from the decode body.
    Pairwise = 6,
    /// Fused center term on the specialized interior.
    /// The bits can differ from the decode body.
    Fused = 7,
    /// Left and right faces come from lanes already loaded.
    /// Ordered adds keep the bits of the decode body.
    Shift = 8,
    /// A step-1 line, including its ends, stays in SIMD lanes.
    /// A blocked tile carries the neighboring faces so both ends stay in lanes.
    /// A missing end face stays on the scalar path outside that tile body.
    /// Ordered adds keep the bits of the decode body.
    Brick = 9,
    /// Contiguous centers of a prepared run use vector loads and stores.
    /// Ordered adds keep the bits of the decode body.
    Contig = 10,
    /// Fixed strides inside a Morton, Hilbert, or Peano brick.
    /// The layout tile names that brick. Ordered adds keep the decode bits.
    /// A layout that is not a curve of bricks rejects this body.
    CurveBrick = 11,
}

impl StencilBody {
    /// Body with the given ABI code.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Decode),
            1 => Some(Self::Strided),
            2 => Some(Self::StridedSimd),
            3 => Some(Self::Table),
            4 => Some(Self::TableSimd),
            5 => Some(Self::Runs),
            6 => Some(Self::Pairwise),
            7 => Some(Self::Fused),
            8 => Some(Self::Shift),
            9 => Some(Self::Brick),
            10 => Some(Self::Contig),
            11 => Some(Self::CurveBrick),
            _ => None,
        }
    }

    /// Whether this body keeps the bits of the decode body.
    #[must_use]
    pub const fn keeps_bits(self) -> bool {
        !matches!(self, Self::Pairwise | Self::Fused)
    }

    pub(super) const fn needs_table(self) -> bool {
        matches!(
            self,
            Self::Table | Self::TableSimd | Self::Runs | Self::Contig
        )
    }
}

/// Memory behavior of a face-neighbor stencil.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum StencilMemory {
    /// Ordinary loads and stores.
    Cached = 0,
    /// Software prefetch ahead of the loads.
    Prefetch = 1,
    /// Non-temporal stores when the output is aligned.
    Streaming = 2,
}

impl StencilMemory {
    /// Memory mode with the given ABI code.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Cached),
            1 => Some(Self::Prefetch),
            2 => Some(Self::Streaming),
            _ => None,
        }
    }
}

/// Threading of a face-neighbor stencil.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum StencilThreads {
    /// One thread.
    Serial = 0,
    /// Chunks of storage cells on the thread pool.
    Parallel = 1,
}

impl StencilThreads {
    /// Thread mode with the given ABI code.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Serial),
            1 => Some(Self::Parallel),
            _ => None,
        }
    }
}

/// Prepared-table policy for one stencil call.
///
/// [`StencilTable::Rebuild`] builds a table on every call that needs one.
/// The default row-major strided SIMD body reads its neighbors directly.
/// [`StencilTable::Reuse`] keeps a process-wide table for a grid of at most
/// one million cells.
/// That reuse cache holds four slots, and the oldest entry leaves when it is full.
/// [`crate::GridNeighbors`] holds its own table and does not use this cache.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum StencilTable {
    /// Build a prepared table on every call that needs one.
    Rebuild = 0,
    /// Reuse a table from a four-slot process-wide cache for at most one million cells.
    Reuse = 1,
}

impl StencilTable {
    /// Table policy with the given ABI code.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Rebuild),
            1 => Some(Self::Reuse),
            _ => None,
        }
    }
}

/// Floor of a parallel stencil chunk.
/// A curve chunk keeps this size when the caller leaves the chunk at zero.
pub const DEFAULT_STENCIL_CHUNK_CELLS: usize = 1024;

/// Largest accepted step count.
/// Zero and one both mean a single step.
pub const MAX_STENCIL_STEPS: u32 = 64;

/// Options for a face-neighbor stencil.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StencilOptions {
    /// Arithmetic body.
    pub body: StencilBody,
    /// Memory behavior.
    pub memory: StencilMemory,
    /// Threading.
    pub threads: StencilThreads,
    /// Prefetch distance in bytes.
    /// Zero disables prefetch.
    /// Cached and streaming modes ignore this field.
    pub prefetch_bytes: u32,
    /// Storage cells in one chunk.
    /// Zero selects the default chunk.
    /// A row-major chunk of zero grows to about four tasks per thread.
    pub chunk_cells: usize,
    /// Stored scalars below which a parallel stencil runs on one thread.
    ///
    /// Zero is no floor: a parallel call launches at every length.
    /// The default is 65536 scalars, the same floor as a grid walk, so a
    /// small grid does not pay to launch workers.
    pub parallel_threshold: usize,
    /// Whether a call rebuilds a prepared table or reuses one.
    pub table: StencilTable,
    /// Applications of this body.
    /// Zero and one run a single step.
    /// A larger count runs that many steps of the same body.
    /// The result matches that many one-step calls.
    /// Row-major, blocked, and curve-brick layouts keep those steps in a
    /// cache tile of contiguous runs.
    /// A count above [`MAX_STENCIL_STEPS`] is rejected.
    pub steps: u32,
}

impl Default for StencilOptions {
    fn default() -> Self {
        Self {
            body: StencilBody::StridedSimd,
            memory: StencilMemory::Cached,
            threads: StencilThreads::Serial,
            prefetch_bytes: 256,
            chunk_cells: 0,
            parallel_threshold: 1 << 16,
            table: StencilTable::Rebuild,
            steps: 0,
        }
    }
}

impl StencilOptions {
    /// Options for one body with cached serial memory.
    ///
    /// Strided SIMD body, cached stores, and one thread.
    #[must_use]
    pub fn new(body: StencilBody) -> Self {
        Self {
            body,
            ..Self::default()
        }
    }

    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    fn chunk(&self) -> usize {
        if self.chunk_cells == 0 {
            DEFAULT_STENCIL_CHUNK_CELLS
        } else {
            self.chunk_cells
        }
    }

    #[cfg(all(feature = "par", any(not(target_arch = "wasm32"), test)))]
    fn parallel(&self, scalars: usize) -> bool {
        self.threads == StencilThreads::Parallel && scalars >= self.parallel_threshold
    }

    fn ahead(&self) -> usize {
        if self.memory == StencilMemory::Prefetch {
            (self.prefetch_bytes as usize) / 8
        } else {
            0
        }
    }
}

/// Missing neighbor under the zero boundary.
const OUTSIDE: usize = usize::MAX;

/// SIMD width available for a stencil body.
///
/// The fused body takes the AVX2 tier only when the CPU also has FMA.
/// Without FMA, the fused body takes the scalar fused multiply-add.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Lanes {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

fn lanes(body: StencilBody) -> Lanes {
    if matches!(
        body,
        StencilBody::Decode | StencilBody::Strided | StencilBody::Table
    ) {
        return Lanes::Scalar;
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            return Lanes::Avx512;
        }
        if std::is_x86_feature_detected!("avx2")
            && (body != StencilBody::Fused || std::is_x86_feature_detected!("fma"))
        {
            return Lanes::Avx2;
        }
    }
    #[cfg(all(not(feature = "std"), target_arch = "x86_64"))]
    {
        if cfg!(target_feature = "avx512f") {
            return Lanes::Avx512;
        }
        if cfg!(target_feature = "avx2")
            && (body != StencilBody::Fused || cfg!(target_feature = "fma"))
        {
            return Lanes::Avx2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return Lanes::Neon;
    }
    #[allow(unreachable_code)]
    Lanes::Scalar
}

/// Neighbor coordinate on one axis.
#[inline]
fn axis_neighbor(c: usize, n: usize, plus: bool, boundary: Boundary) -> Option<usize> {
    if plus {
        if c + 1 < n {
            Some(c + 1)
        } else {
            match boundary {
                Boundary::Zero => None,
                Boundary::Periodic => Some(0),
                Boundary::Clamp => Some(n - 1),
            }
        }
    } else if c > 0 {
        Some(c - 1)
    } else {
        match boundary {
            Boundary::Zero => None,
            Boundary::Periodic => Some(n - 1),
            Boundary::Clamp => Some(0),
        }
    }
}

/// Prefetch one cache line.
#[inline]
fn prefetch(ptr: *const f64, scalars: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // Safety: prefetch does not fault on x86.
        unsafe {
            _mm_prefetch::<_MM_HINT_T0>(ptr.wrapping_add(scalars) as *const i8);
        }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let ptr = ptr.wrapping_add(scalars);
        core::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(readonly, nostack, preserves_flags)
        );
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (ptr, scalars);
    }
}

/// Call `visit` on the first element of each cache line covering
/// `ahead..ahead + count`.
#[cfg(test)]
pub(super) fn for_each_prefetch_line(count: usize, ahead: usize, mut visit: impl FnMut(usize)) {
    if ahead == 0 || count == 0 {
        return;
    }
    let last = (count - 1).saturating_add(ahead);
    let mut j = ahead - (ahead % 8);
    loop {
        visit(j);
        if last - j < 8 {
            break;
        }
        j += 8;
    }
}

/// Prefetch every cache line of `count` elements beginning at `ptr`.
/// A zero distance does not call the walk.
#[inline(always)]
fn prefetch_count(ptr: *const f64, count: usize, ahead: usize) {
    if ahead != 0 && count != 0 {
        prefetch_lines(ptr, count, ahead);
    }
}

#[inline(always)]
fn prefetch_lines(ptr: *const f64, count: usize, ahead: usize) {
    let last = (count - 1).saturating_add(ahead);
    let mut j = ahead - (ahead % 8);
    loop {
        prefetch(ptr, j);
        if last - j < 8 {
            break;
        }
        j += 8;
    }
}

/// Arithmetic form of one face-neighbor cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Form {
    Ordered,
    Pairwise,
    Fused,
}

fn form_of(body: StencilBody) -> Form {
    match body {
        StencilBody::Pairwise => Form::Pairwise,
        StencilBody::Fused => Form::Fused,
        _ => Form::Ordered,
    }
}

/// How a fixed-stride line treats its ends.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum LineMode {
    /// Scalar ends, then a contiguous interior.
    Plain,
    /// Scalar ends, and an interior that shifts loaded lanes.
    Shift,
    /// The whole step-1 line stays in SIMD lanes when the end face exists.
    Brick,
}

fn line_mode(body: StencilBody) -> LineMode {
    match body {
        StencilBody::Shift => LineMode::Shift,
        StencilBody::Brick => LineMode::Brick,
        _ => LineMode::Plain,
    }
}

fn simd_shift(lanes: Lanes) -> bool {
    match lanes {
        #[cfg(target_arch = "x86_64")]
        Lanes::Avx512 | Lanes::Avx2 => true,
        _ => false,
    }
}

/// Ordered face-neighbor value.
///
/// `offs` holds scalar indices of the neighbors in axis order, minus then plus.
/// `OUTSIDE` marks a missing neighbor.
#[inline(always)]
fn ordered_at(input: *const f64, at: usize, offs: &[usize; 6], faces: usize, scale: f64) -> f64 {
    let mut acc = 0.0_f64;
    // Safety: the caller passes indices inside the input.
    unsafe {
        for &o in offs.iter().take(faces) {
            if o != OUTSIDE {
                acc += *input.add(o);
            }
        }
        acc - scale * *input.add(at)
    }
}

/// Pairwise face-neighbor value.
#[inline(always)]
fn pairwise_at(input: *const f64, at: usize, offs: &[usize; 6], faces: usize, scale: f64) -> f64 {
    let mut acc = 0.0_f64;
    let mut k = 0usize;
    // Safety: the caller passes indices inside the input.
    unsafe {
        while k < faces {
            let a = offs[k];
            let b = offs[k + 1];
            let va = if a == OUTSIDE { 0.0 } else { *input.add(a) };
            let vb = if b == OUTSIDE { 0.0 } else { *input.add(b) };
            let pair = va + vb;
            acc = if k == 0 { pair } else { acc + pair };
            k += 2;
        }
        acc - scale * *input.add(at)
    }
}

/// Face-neighbor value with a fused center term.
///
/// The center term is one fused multiply-add.
/// [`crate::eft::fma_f64`] is that operation without `std`.
#[inline(always)]
fn fused_at(input: *const f64, at: usize, offs: &[usize; 6], faces: usize, scale: f64) -> f64 {
    let mut acc = 0.0_f64;
    // Safety: the caller passes indices inside the input.
    unsafe {
        for &o in offs.iter().take(faces) {
            if o != OUTSIDE {
                acc += *input.add(o);
            }
        }
        crate::eft::fma_f64(-scale, *input.add(at), acc)
    }
}

#[inline(always)]
fn form_at(
    form: Form,
    input: *const f64,
    at: usize,
    offs: &[usize; 6],
    faces: usize,
    scale: f64,
) -> f64 {
    match form {
        Form::Ordered => ordered_at(input, at, offs, faces, scale),
        Form::Pairwise => pairwise_at(input, at, offs, faces, scale),
        Form::Fused => fused_at(input, at, offs, faces, scale),
    }
}

#[inline(always)]
fn store_at(output: *mut f64, at: usize, v: f64) {
    // Safety: the caller passes an index inside the output.
    unsafe {
        *output.add(at) = v;
    }
}

/// Fixed-stride interior of one storage line.
struct Line {
    /// Scalar index of the first cell of the line for component 0.
    base: usize,
    /// In-grid cells on this line.
    width: usize,
    /// Scalars between consecutive cells on this line.
    step: usize,
    /// Scalar index of the outer-axis neighbors of the first cell.
    outer: [usize; 4],
    /// Outer faces on this line.
    outer_faces: usize,
    /// Scalar index of the left neighbor of the left end.
    left_end: usize,
    /// Scalar index of the right neighbor of the right end.
    right_end: usize,
}

/// Scalar indices of the face neighbors of one scalar.
#[inline(always)]
fn line_offsets(line: &Line, i: usize, comp_off: usize) -> [usize; 6] {
    let mut offs = [OUTSIDE; 6];
    let at = line.base + i * line.step + comp_off;
    for (slot, &o) in offs
        .iter_mut()
        .zip(line.outer.iter().take(line.outer_faces))
    {
        *slot = if o == OUTSIDE {
            OUTSIDE
        } else {
            o + i * line.step + comp_off
        };
    }
    let fast = line.outer_faces;
    // Left neighbor.
    offs[fast] = if i == 0 {
        if line.left_end == OUTSIDE {
            OUTSIDE
        } else {
            line.left_end + comp_off
        }
    } else {
        at - line.step
    };
    // Right neighbor.
    offs[fast + 1] = if i + 1 == line.width {
        if line.right_end == OUTSIDE {
            OUTSIDE
        } else {
            line.right_end + comp_off
        }
    } else {
        at + line.step
    };
    offs
}

/// Contiguous scalars of one line interior.
///
/// Each face k of scalar at is the scalar at + delta[k].
/// The interior cells of a line share those deltas.
#[derive(Clone, Copy)]
struct Run {
    /// First scalar of the run.
    first: usize,
    /// Scalars in the run.
    len: usize,
    /// Scalar deltas of the faces.
    delta: [isize; 6],
    /// Faces in use.
    faces: usize,
    /// 2 * dim.
    scale: f64,
}

/// One scalar cell of a fixed-stride interior run.
#[inline(always)]
fn step_at(input: *const f64, output: *mut f64, run: &Run, form: Form, at: usize) {
    let mut offs = [OUTSIDE; 6];
    for (slot, &d) in offs.iter_mut().zip(run.delta.iter().take(run.faces)) {
        *slot = if d == isize::MAX {
            OUTSIDE
        } else {
            (at as isize + d) as usize
        };
    }
    store_at(
        output,
        at,
        form_at(form, input, at, &offs, run.faces, run.scale),
    );
}

/// True when the store at `at` is aligned to `align` bytes.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn store_aligned(output: *mut f64, at: usize, align: usize) -> bool {
    // Safety: the address is only inspected.
    (unsafe { output.add(at) } as usize).is_multiple_of(align)
}

/// Scalar cells until a streaming store is aligned.
///
/// A row interior starts one cell past the line origin.
/// That address misses a 32-byte or 64-byte boundary.
/// Peel at most one vector of scalars, then stop.
#[cfg(target_arch = "x86_64")]
fn peel_stream(
    input: *const f64,
    output: *mut f64,
    run: &Run,
    form: Form,
    at: usize,
    end: usize,
    lanes: usize,
    align: usize,
    ahead: usize,
) -> usize {
    let mut at = at;
    let mut peeled = 0usize;
    let limit = align / 8;
    while at + lanes <= end && peeled < limit && !store_aligned(output, at, align) {
        if ahead != 0 {
            prefetch(input, at + ahead);
        }
        step_at(input, output, run, form, at);
        at += 1;
        peeled += 1;
    }
    at
}

/// Scalar interior run.
fn run_scalar(input: &[f64], output: *mut f64, run: &Run, form: Form, ahead: usize) {
    let inp = input.as_ptr();
    let end = run.first + run.len;
    let mut at = run.first;
    while at < end {
        if ahead != 0 {
            prefetch(inp, at + ahead);
        }
        step_at(inp, output, run, form, at);
        at += 1;
    }
}

/// AVX2 interior run.
///
/// The ordered form multiplies and subtracts separately.
/// The fused form calls the AVX2 fused multiply-add, so `lanes` selects
/// this tier for that form only when the CPU has FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn run_avx2(
    input: *const f64,
    output: *mut f64,
    run: &Run,
    form: Form,
    ahead: usize,
    stream: bool,
) {
    use core::arch::x86_64::*;
    let end = run.first + run.len;
    let mut at = run.first;
    if stream {
        at = peel_stream(input, output, run, form, at, end, 4, 32, ahead);
    }
    let scale = _mm256_set1_pd(run.scale);
    let nscale = _mm256_set1_pd(-run.scale);
    while at + 4 <= end {
        if ahead != 0 {
            prefetch(input, at + ahead);
        }
        // Safety: the run and its neighbors lie inside the buffers.
        unsafe {
            let mut acc = _mm256_setzero_pd();
            if form == Form::Pairwise {
                let mut k = 0usize;
                while k < run.faces {
                    let a = load4(input, at, run.delta[k]);
                    let b = load4(input, at, run.delta[k + 1]);
                    let pair = _mm256_add_pd(a, b);
                    acc = if k == 0 {
                        pair
                    } else {
                        _mm256_add_pd(acc, pair)
                    };
                    k += 2;
                }
            } else {
                for &d in run.delta.iter().take(run.faces) {
                    if d != isize::MAX {
                        let n = _mm256_loadu_pd(input.offset(at as isize + d));
                        acc = _mm256_add_pd(acc, n);
                    }
                }
            }
            let c = _mm256_loadu_pd(input.add(at));
            let v = if form == Form::Fused {
                _mm256_fmadd_pd(nscale, c, acc)
            } else {
                _mm256_sub_pd(acc, _mm256_mul_pd(scale, c))
            };
            if stream && (output.add(at) as usize).is_multiple_of(32) {
                _mm256_stream_pd(output.add(at), v);
            } else {
                _mm256_storeu_pd(output.add(at), v);
            }
        }
        at += 4;
    }
    while at < end {
        step_at(input, output, run, form, at);
        at += 1;
    }
    if stream {
        // Safety: sfence orders the non-temporal stores.
        #[allow(unused_unsafe)]
        unsafe {
            _mm_sfence();
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load4(input: *const f64, at: usize, d: isize) -> core::arch::x86_64::__m256d {
    use core::arch::x86_64::*;
    if d == isize::MAX {
        _mm256_setzero_pd()
    } else {
        unsafe { _mm256_loadu_pd(input.offset(at as isize + d)) }
    }
}

/// One dense cell. Every face delta lies inside the buffer.
#[cfg(target_arch = "x86_64")]
fn dense_scalar(input: *const f64, output: *mut f64, at: usize, run: &Run, form: Form) {
    let mut offs = [0usize; 6];
    for (slot, &d) in offs.iter_mut().zip(run.delta.iter().take(run.faces)) {
        *slot = (at as isize + d) as usize;
    }
    let v = form_at(form, input, at, &offs, run.faces, run.scale);
    store_at(output, at, v);
}

/// AVX-512 interior whose faces are all present.
///
/// Four or six neighbor loads use the ordered add, then the center term.
/// A short tail uses a masked store of the same arithmetic.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn run_avx512_dense(
    input: *const f64,
    output: *mut f64,
    run: &Run,
    form: Form,
    ahead: usize,
    stream: bool,
) {
    use core::arch::x86_64::*;
    let end = run.first + run.len;
    let mut at = run.first;
    let scale = _mm512_set1_pd(run.scale);
    let nscale = _mm512_set1_pd(-run.scale);
    let six = run.faces == 6;
    if stream {
        while at < end {
            // Safety: at is inside the output run.
            let aligned = unsafe { (output.add(at) as usize).is_multiple_of(64) };
            if aligned {
                break;
            }
            dense_scalar(input, output, at, run, form);
            at += 1;
        }
    }
    while at + 8 <= end {
        if ahead != 0 {
            prefetch(input, at + ahead);
        }
        // Safety: each lane is a cell of this run, and each face is present.
        let v = unsafe {
            let n0 = _mm512_loadu_pd(input.offset(at as isize + run.delta[0]));
            let n1 = _mm512_loadu_pd(input.offset(at as isize + run.delta[1]));
            let n2 = _mm512_loadu_pd(input.offset(at as isize + run.delta[2]));
            let n3 = _mm512_loadu_pd(input.offset(at as isize + run.delta[3]));
            // Start at +0 so two negative-zero neighbors stay a positive zero.
            let mut acc = _mm512_add_pd(_mm512_setzero_pd(), n0);
            acc = _mm512_add_pd(acc, n1);
            acc = _mm512_add_pd(acc, n2);
            acc = _mm512_add_pd(acc, n3);
            if six {
                let n4 = _mm512_loadu_pd(input.offset(at as isize + run.delta[4]));
                let n5 = _mm512_loadu_pd(input.offset(at as isize + run.delta[5]));
                acc = _mm512_add_pd(acc, n4);
                acc = _mm512_add_pd(acc, n5);
            }
            let c = _mm512_loadu_pd(input.add(at));
            if form == Form::Fused {
                _mm512_fmadd_pd(nscale, c, acc)
            } else {
                _mm512_sub_pd(acc, _mm512_mul_pd(scale, c))
            }
        };
        unsafe {
            if stream && (output.add(at) as usize).is_multiple_of(64) {
                _mm512_stream_pd(output.add(at), v);
            } else {
                _mm512_storeu_pd(output.add(at), v);
            }
        }
        at += 8;
    }
    if at < end {
        let nleft = end - at;
        let mask = (1u8 << u32::try_from(nleft).unwrap_or(0)) - 1;
        // Safety: masked-off lanes are not stored. Active lanes stay in the run.
        let v = unsafe {
            let n0 = _mm512_maskz_loadu_pd(mask, input.offset(at as isize + run.delta[0]));
            let n1 = _mm512_maskz_loadu_pd(mask, input.offset(at as isize + run.delta[1]));
            let n2 = _mm512_maskz_loadu_pd(mask, input.offset(at as isize + run.delta[2]));
            let n3 = _mm512_maskz_loadu_pd(mask, input.offset(at as isize + run.delta[3]));
            // Start at +0 so two negative-zero neighbors stay a positive zero.
            let mut acc = _mm512_add_pd(_mm512_setzero_pd(), n0);
            acc = _mm512_add_pd(acc, n1);
            acc = _mm512_add_pd(acc, n2);
            acc = _mm512_add_pd(acc, n3);
            if six {
                let n4 = _mm512_maskz_loadu_pd(mask, input.offset(at as isize + run.delta[4]));
                let n5 = _mm512_maskz_loadu_pd(mask, input.offset(at as isize + run.delta[5]));
                acc = _mm512_add_pd(acc, n4);
                acc = _mm512_add_pd(acc, n5);
            }
            let c = _mm512_maskz_loadu_pd(mask, input.add(at));
            if form == Form::Fused {
                _mm512_fmadd_pd(nscale, c, acc)
            } else {
                _mm512_sub_pd(acc, _mm512_mul_pd(scale, c))
            }
        };
        unsafe {
            _mm512_mask_storeu_pd(output.add(at), mask, v);
        }
    }
    if stream {
        // Safety: sfence orders the non-temporal stores.
        #[allow(unused_unsafe)]
        unsafe {
            _mm_sfence();
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn run_avx512(
    input: *const f64,
    output: *mut f64,
    run: &Run,
    form: Form,
    ahead: usize,
    stream: bool,
) {
    let dense = form != Form::Pairwise
        && (run.faces == 4 || run.faces == 6)
        && (0..run.faces).all(|k| run.delta[k] != isize::MAX);
    if dense {
        // Safety: this function already requires AVX-512F.
        unsafe {
            run_avx512_dense(input, output, run, form, ahead, stream);
        }
        return;
    }
    use core::arch::x86_64::*;
    let end = run.first + run.len;
    let mut at = run.first;
    if stream {
        at = peel_stream(input, output, run, form, at, end, 8, 64, ahead);
    }
    let scale = _mm512_set1_pd(run.scale);
    let nscale = _mm512_set1_pd(-run.scale);
    while at + 8 <= end {
        if ahead != 0 {
            prefetch(input, at + ahead);
        }
        // Safety: the run and its neighbors lie inside the buffers.
        unsafe {
            let mut acc = _mm512_setzero_pd();
            if form == Form::Pairwise {
                let mut k = 0usize;
                while k < run.faces {
                    let a = load8(input, at, run.delta[k]);
                    let b = load8(input, at, run.delta[k + 1]);
                    let pair = _mm512_add_pd(a, b);
                    acc = if k == 0 {
                        pair
                    } else {
                        _mm512_add_pd(acc, pair)
                    };
                    k += 2;
                }
            } else {
                for &d in run.delta.iter().take(run.faces) {
                    if d != isize::MAX {
                        let n = _mm512_loadu_pd(input.offset(at as isize + d));
                        acc = _mm512_add_pd(acc, n);
                    }
                }
            }
            let c = _mm512_loadu_pd(input.add(at));
            let v = if form == Form::Fused {
                _mm512_fmadd_pd(nscale, c, acc)
            } else {
                _mm512_sub_pd(acc, _mm512_mul_pd(scale, c))
            };
            if stream && (output.add(at) as usize).is_multiple_of(64) {
                _mm512_stream_pd(output.add(at), v);
            } else {
                _mm512_storeu_pd(output.add(at), v);
            }
        }
        at += 8;
    }
    while at < end {
        step_at(input, output, run, form, at);
        at += 1;
    }
    if stream {
        // Safety: sfence orders the non-temporal stores.
        #[allow(unused_unsafe)]
        unsafe {
            _mm_sfence();
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load8(input: *const f64, at: usize, d: isize) -> core::arch::x86_64::__m512d {
    use core::arch::x86_64::*;
    if d == isize::MAX {
        _mm512_setzero_pd()
    } else {
        unsafe { _mm512_loadu_pd(input.offset(at as isize + d)) }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn run_neon(input: *const f64, output: *mut f64, run: &Run, form: Form, ahead: usize) {
    use core::arch::aarch64::*;
    let end = run.first + run.len;
    let mut at = run.first;
    let scale = unsafe { vdupq_n_f64(run.scale) };
    let nscale = unsafe { vdupq_n_f64(-run.scale) };
    while at + 2 <= end {
        prefetch_count(unsafe { input.add(at) }, 2, ahead);
        // Safety: the run and its neighbors lie inside the buffers.
        unsafe {
            let mut acc = vdupq_n_f64(0.0);
            if form == Form::Pairwise {
                let mut k = 0usize;
                while k < run.faces {
                    let a = load2(input, at, run.delta[k]);
                    let b = load2(input, at, run.delta[k + 1]);
                    let pair = vaddq_f64(a, b);
                    acc = if k == 0 { pair } else { vaddq_f64(acc, pair) };
                    k += 2;
                }
            } else {
                for &d in run.delta.iter().take(run.faces) {
                    if d != isize::MAX {
                        let n = vld1q_f64(input.offset(at as isize + d));
                        acc = vaddq_f64(acc, n);
                    }
                }
            }
            let c = vld1q_f64(input.add(at));
            let v = if form == Form::Fused {
                vfmaq_f64(acc, nscale, c)
            } else {
                vsubq_f64(acc, vmulq_f64(scale, c))
            };
            vst1q_f64(output.add(at), v);
        }
        at += 2;
    }
    while at < end {
        let mut offs = [OUTSIDE; 6];
        for (slot, &d) in offs.iter_mut().zip(run.delta.iter().take(run.faces)) {
            *slot = if d == isize::MAX {
                OUTSIDE
            } else {
                (at as isize + d) as usize
            };
        }
        let v = form_at(form, input, at, &offs, run.faces, run.scale);
        store_at(output, at, v);
        at += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn load2(input: *const f64, at: usize, d: isize) -> core::arch::aarch64::float64x2_t {
    use core::arch::aarch64::*;
    if d == isize::MAX {
        unsafe { vdupq_n_f64(0.0) }
    } else {
        unsafe { vld1q_f64(input.offset(at as isize + d)) }
    }
}

/// Interior run of contiguous scalars.
fn interior_run(
    input: &[f64],
    output: *mut f64,
    run: &Run,
    form: Form,
    lanes: Lanes,
    ahead: usize,
    stream: bool,
) {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = stream;
    match lanes {
        Lanes::Scalar => run_scalar(input, output, run, form, ahead),
        #[cfg(target_arch = "x86_64")]
        Lanes::Avx2 => {
            {
                // Safety: lanes is Avx2 only after the AVX2 check.
                unsafe { run_avx2(input.as_ptr(), output, run, form, ahead, stream) };
            }
            #[cfg(not(target_arch = "x86_64"))]
            run_scalar(input, output, run, form, ahead);
        }
        #[cfg(target_arch = "x86_64")]
        Lanes::Avx512 => {
            {
                // Safety: lanes is Avx512 only after the AVX-512F check.
                unsafe { run_avx512(input.as_ptr(), output, run, form, ahead, stream) };
            }
            #[cfg(not(target_arch = "x86_64"))]
            run_scalar(input, output, run, form, ahead);
        }
        #[cfg(target_arch = "aarch64")]
        Lanes::Neon => {
            {
                // Safety: NEON is part of the aarch64 base.
                unsafe { run_neon(input.as_ptr(), output, run, form, ahead) };
            }
            #[cfg(not(target_arch = "aarch64"))]
            run_scalar(input, output, run, form, ahead);
        }
    }
}

/// Scalar index of one cell on a line.
#[inline(always)]
fn line_at(line: &Line, i: usize, comp_off: usize) -> usize {
    line.base + i * line.step + comp_off
}

/// Write one boundary cell of a line.
fn edge_cell(input: &[f64], output: *mut f64, line: &Line, i: usize, comp_off: usize, form: Form) {
    let at = line_at(line, i, comp_off);
    let offs = line_offsets(line, i, comp_off);
    let v = form_at(
        form,
        input.as_ptr(),
        at,
        &offs,
        line.outer_faces + 2,
        (line.outer_faces + 2) as f64,
    );
    store_at(output, at, v);
}

/// Geometry of a row-major or blocked grid in scalars.
struct Grid {
    dim: usize,
    /// In-grid extent on each axis.
    extent: [usize; 3],
    /// Padded extent on each axis.
    padded: [usize; 3],
    /// Tile side on each axis. One for row-major.
    tile: [usize; 3],
    /// Scalars between consecutive cells on the fastest axis.
    step: usize,
    /// Components stored side by side on one line.
    comps: usize,
    /// Scalar offset of component 1 when the layout is SoA.
    soa: usize,
    order: GridOrder,
}

fn grid_of(g: &GridLayout) -> Grid {
    let dim = g.dim as usize;
    let mut extent = [1usize; 3];
    let mut padded = [1usize; 3];
    let mut tile = [1usize; 3];
    // `i` indexes the layout arrays and the three local arrays together.
    #[allow(clippy::needless_range_loop)]
    for i in 0..dim {
        extent[i] = g.extent[i] as usize;
        padded[i] = g.padded[i] as usize;
        tile[i] = if g.order == GridOrder::Blocked {
            g.tile[i] as usize
        } else {
            g.padded[i] as usize
        };
    }
    let (step, comps, soa) = match g.vector {
        VectorLayout::Scalar => (1, 1, 0),
        VectorLayout::AoS => (3, 1, 0),
        VectorLayout::SoA => (1, 3, g.cells as usize),
    };
    Grid {
        dim,
        extent,
        padded,
        tile,
        step,
        comps,
        soa,
        order: g.order,
    }
}

/// Scalar index of storage cell d for component c.
#[inline(always)]
fn scalar_index(gr: &Grid, d: usize, c: usize) -> usize {
    if gr.soa != 0 {
        c * gr.soa + d
    } else {
        d * gr.step + c
    }
}

/// Storage cell of a padded row-major or blocked cell.
fn rect_storage(gr: &Grid, c: [usize; 3]) -> usize {
    if gr.order == GridOrder::Blocked {
        let mut block = 0usize;
        let mut local = 0usize;
        let mut tile_cells = 1usize;
        for ((&p, &t), &ci) in gr
            .padded
            .iter()
            .zip(gr.tile.iter())
            .zip(c.iter())
            .take(gr.dim)
        {
            let blocks = p / t;
            block = block * blocks + ci / t;
            local = local * t + ci % t;
            tile_cells *= t;
        }
        block * tile_cells + local
    } else {
        let mut d = 0usize;
        for (&p, &ci) in gr.padded.iter().zip(c.iter()).take(gr.dim) {
            d = d * p + ci;
        }
        d
    }
}

/// Scalar index of a grid cell on a row-major or blocked layout.
fn rect_scalar(gr: &Grid, c: [usize; 3], comp: usize) -> usize {
    scalar_index(gr, rect_storage(gr, c), comp)
}

/// Outer-axis neighbor of a line start.
fn outer_neighbor(
    gr: &Grid,
    cell: [usize; 3],
    axis: usize,
    plus: bool,
    boundary: Boundary,
    comp: usize,
) -> usize {
    match axis_neighbor(cell[axis], gr.extent[axis], plus, boundary) {
        Some(n) => {
            let mut nb = cell;
            nb[axis] = n;
            rect_scalar(gr, nb, comp)
        }
        None => OUTSIDE,
    }
}

/// Build the line that starts at grid cell `cell` along the fastest axis.
///
/// The line covers in-grid cells only.
fn build_line(gr: &Grid, cell: [usize; 3], width: usize, comp: usize, boundary: Boundary) -> Line {
    let fast = gr.dim - 1;
    let base = rect_scalar(gr, cell, comp);
    let mut outer = [OUTSIDE; 4];
    let mut k = 0usize;
    for axis in 0..fast {
        outer[k] = outer_neighbor(gr, cell, axis, false, boundary, comp);
        outer[k + 1] = outer_neighbor(gr, cell, axis, true, boundary, comp);
        k += 2;
    }
    let left_end = outer_neighbor(gr, cell, fast, false, boundary, comp);
    let mut last = cell;
    last[fast] = cell[fast] + (width - 1);
    let right_end = outer_neighbor(gr, last, fast, true, boundary, comp);
    Line {
        base,
        width,
        step: gr.step,
        outer,
        outer_faces: k,
        left_end,
        right_end,
    }
}

/// Visit only the in-grid row-major rows whose cells meet `[first, last)`.
///
/// A chunk visits only the rows in its range.
fn for_each_row_major_line<F: FnMut(&Line)>(
    gr: &Grid,
    comp: usize,
    boundary: Boundary,
    first: usize,
    last: usize,
    mut f: F,
) {
    let fast = gr.dim - 1;
    let row = gr.padded[fast];
    if row == 0 || first >= last {
        return;
    }
    let slow = if gr.dim == 2 {
        gr.padded[0]
    } else {
        gr.padded[0].saturating_mul(gr.padded[1])
    };
    let line0 = first / row;
    let mut line1 = (last - 1) / row + 1;
    if line1 > slow {
        line1 = slow;
    }
    let mut line = line0;
    while line < line1 {
        let mut cell = [0usize; 3];
        if gr.dim == 2 {
            cell[0] = line;
        } else {
            cell[0] = line / gr.padded[1];
            cell[1] = line % gr.padded[1];
        }
        cell[fast] = 0;
        if (0..gr.dim).all(|i| cell[i] < gr.extent[i]) {
            let built = build_line(gr, cell, gr.extent[fast], comp, boundary);
            f(&built);
        }
        line += 1;
    }
}

/// Visit only the in-grid lines whose cells meet `[first, last)`.
///
/// A chunk starts at the first line that meets that range.
/// Lines are visited in storage order.
/// The walk returns at the first line that starts at or past `last`.
fn for_each_line<F: FnMut(&Line)>(
    gr: &Grid,
    comp: usize,
    boundary: Boundary,
    first: usize,
    last: usize,
    mut f: F,
) {
    let fast = gr.dim - 1;
    let tile_fast = gr.tile[fast];
    let ext_fast = gr.extent[fast];
    let pad_fast = gr.padded[fast];
    let lines0 = gr.padded[0] / gr.tile[0];
    let lines1 = if gr.dim == 3 {
        gr.padded[1] / gr.tile[1]
    } else {
        1
    };
    let tiles_fast = pad_fast / tile_fast;
    if tile_fast == 0 || first >= last {
        return;
    }
    // Decode `first` into the blocked line that holds it.
    let mut tile_cells = 1usize;
    for &t in gr.tile.iter().take(gr.dim) {
        tile_cells *= t;
    }
    if tile_cells == 0 {
        return;
    }
    let mut block = first / tile_cells;
    let mut local = first % tile_cells;
    let mut at = [0usize; 3];
    let mut i = gr.dim;
    while i > 0 {
        i -= 1;
        let t = gr.tile[i];
        let blocks = gr.padded[i] / t;
        at[i] = (block % blocks) * t + local % t;
        block /= blocks;
        local /= t;
    }
    let start0 = at[0] / gr.tile[0];
    let start1 = if gr.dim == 3 { at[1] / gr.tile[1] } else { 0 };
    let start_f = at[fast] / tile_fast;
    let start_a0 = at[0] % gr.tile[0];
    let start_a1 = if gr.dim == 3 { at[1] % gr.tile[1] } else { 0 };
    // Walk storage lines in storage order from that line.
    let mut outer0 = start0;
    let mut lead = true;
    while outer0 < lines0 {
        let mut outer1 = if lead { start1 } else { 0 };
        while outer1 < lines1 {
            let mut tf = if lead { start_f } else { 0 };
            while tf < tiles_fast {
                // One tile on the fastest axis.
                let mut a0 = if lead { start_a0 } else { 0 };
                while a0 < gr.tile[0] {
                    let y0 = outer0 * gr.tile[0] + a0;
                    let mut a1 = if lead { start_a1 } else { 0 };
                    lead = false;
                    let inner1 = if gr.dim == 3 { gr.tile[1] } else { 1 };
                    while a1 < inner1 {
                        let y1 = if gr.dim == 3 {
                            outer1 * gr.tile[1] + a1
                        } else {
                            0
                        };
                        let x0 = tf * tile_fast;
                        let mut cell = [0usize; 3];
                        cell[0] = y0;
                        if gr.dim == 3 {
                            cell[1] = y1;
                        }
                        cell[fast] = x0;
                        let in_grid = (0..gr.dim).all(|i| cell[i] < gr.extent[i]);
                        if in_grid {
                            let width = tile_fast.min(ext_fast - x0);
                            let start = rect_storage(gr, cell);
                            if start >= last {
                                return;
                            }
                            if start + width > first {
                                let line = build_line(gr, cell, width, comp, boundary);
                                f(&line);
                            }
                        }
                        a1 += 1;
                        if gr.dim == 2 {
                            a1 = inner1;
                        }
                    }
                    a0 += 1;
                }
                tf += 1;
            }
            outer1 += 1;
        }
        outer0 += 1;
    }
}

/// Store `+0` on the padding cells of storage cells `[lo, hi)`.
fn zero_cells(
    g: &GridLayout,
    gr: &Grid,
    output: *mut f64,
    lo: usize,
    hi: usize,
    first: usize,
    last: usize,
) {
    let lo = lo.max(first);
    let hi = hi.min(last);
    if lo >= hi {
        return;
    }
    for comp in 0..g.vector.components() {
        let mut d = lo;
        while d < hi {
            store_at(output, scalar_index(gr, d, comp), 0.0);
            d += 1;
        }
    }
}

/// Zero the padding cells of a blocked grid.
///
/// A tile inside the extent holds no padding cells.
/// A tile past the extent on some axis is one padding span.
/// A tile that crosses the extent zeros only its padding runs.
fn zero_padding(g: &GridLayout, output: *mut f64, first: usize, last: usize) {
    if g.order != GridOrder::Blocked || first >= last {
        return;
    }
    let gr = grid_of(g);
    // A tile that divides every axis stores no padding cells.
    if gr.padded == gr.extent {
        return;
    }
    let dim = gr.dim;
    let fast = dim - 1;
    let mut tile_cells = 1usize;
    for &t in gr.tile.iter().take(dim) {
        tile_cells *= t;
    }
    if tile_cells == 0 {
        return;
    }
    let tile_fast = gr.tile[fast];
    let outer_lines = tile_cells / tile_fast;
    let mut block = first / tile_cells;
    let last_block = (last - 1) / tile_cells;
    while block <= last_block {
        let tile_start = block * tile_cells;
        let mut origin = [0usize; 3];
        let mut rest = block;
        let mut i = dim;
        while i > 0 {
            i -= 1;
            let blocks = gr.padded[i] / gr.tile[i];
            origin[i] = (rest % blocks) * gr.tile[i];
            rest /= blocks;
        }
        let inside = (0..dim).all(|i| origin[i] + gr.tile[i] <= gr.extent[i]);
        let outside = (0..dim).any(|i| origin[i] >= gr.extent[i]);
        if outside {
            zero_cells(
                g,
                &gr,
                output,
                tile_start,
                tile_start + tile_cells,
                first,
                last,
            );
        } else if !inside {
            let mut line = 0usize;
            while line < outer_lines {
                let line_start = tile_start + line * tile_fast;
                if line_start >= last {
                    break;
                }
                if line_start + tile_fast > first {
                    // Decode the outer local offsets of this line.
                    let mut local = line;
                    let mut outer_pad = false;
                    let mut axis = fast;
                    while axis > 0 {
                        axis -= 1;
                        let t = gr.tile[axis];
                        let coord = origin[axis] + local % t;
                        local /= t;
                        if coord >= gr.extent[axis] {
                            outer_pad = true;
                        }
                    }
                    if outer_pad {
                        zero_cells(
                            g,
                            &gr,
                            output,
                            line_start,
                            line_start + tile_fast,
                            first,
                            last,
                        );
                    } else if origin[fast] + tile_fast > gr.extent[fast] {
                        let pad_from = line_start + (gr.extent[fast] - origin[fast]);
                        zero_cells(
                            g,
                            &gr,
                            output,
                            pad_from,
                            line_start + tile_fast,
                            first,
                            last,
                        );
                    }
                }
                line += 1;
            }
        }
        block += 1;
    }
}

/// Scalar index of cell `i` on a step-1 line.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn line_scalar(line: &Line, i: usize) -> usize {
    line.base + i * line.step
}

/// Value of the right neighbor of a step-1 cell.
///
/// A cell inside the line reads the next stored cell.
/// The last cell reads `right_end` when that face exists.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn right_face(input: &[f64], line: &Line, i: usize) -> f64 {
    if i + 1 < line.width {
        input[line_scalar(line, i + 1)]
    } else if line.right_end != OUTSIDE {
        input[line.right_end]
    } else {
        0.0
    }
}

/// Value of the left neighbor of the first cell in `[lo, hi)`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn left_face(input: &[f64], line: &Line, lo: usize) -> f64 {
    if lo == 0 {
        if line.left_end == OUTSIDE {
            0.0
        } else {
            input[line.left_end]
        }
    } else {
        input[line_scalar(line, lo - 1)]
    }
}

/// Ordered sum of one face onto `acc`, starting from `+0` on the first face.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn add_outer_avx512(
    started: bool,
    acc: core::arch::x86_64::__m512d,
    n: core::arch::x86_64::__m512d,
) -> (bool, core::arch::x86_64::__m512d) {
    use core::arch::x86_64::{_mm512_add_pd, _mm512_setzero_pd};
    if started {
        (true, _mm512_add_pd(acc, n))
    } else {
        (true, _mm512_add_pd(_mm512_setzero_pd(), n))
    }
}

/// AVX-512 line whose left and right faces are lane shifts.
///
/// Full groups of eight load each center once.
/// The left face is the previous lane, and the right face is the next lane.
/// A short tail keeps the real right face in the unused lane and stores with a mask.
/// Ordered adds start at `+0`, so a negative zero stays the decode body's zero.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::needless_range_loop)]
unsafe fn shift_avx512(
    input: &[f64],
    output: *mut f64,
    line: &Line,
    lo: usize,
    hi: usize,
    ahead: usize,
    stream: bool,
) {
    use core::arch::x86_64::{
        _mm_sfence, _mm512_add_pd, _mm512_loadu_pd, _mm512_mask_storeu_pd, _mm512_maskz_loadu_pd,
        _mm512_mul_pd, _mm512_permutex2var_pd, _mm512_set_epi64, _mm512_set1_pd, _mm512_setzero_pd,
        _mm512_storeu_pd, _mm512_stream_pd, _mm512_sub_pd,
    };
    // Lane 0 is the lowest address. 8 selects the carried face in the second vector.
    let left_idx = _mm512_set_epi64(6, 5, 4, 3, 2, 1, 0, 8);
    let right_idx = _mm512_set_epi64(8, 7, 6, 5, 4, 3, 2, 1);
    let mut delta = [isize::MAX; 4];
    for k in 0..line.outer_faces.min(4) {
        delta[k] = if line.outer[k] == OUTSIDE {
            isize::MAX
        } else {
            line.outer[k] as isize - line.base as isize
        };
    }
    let scale = _mm512_set1_pd((line.outer_faces + 2) as f64);
    let mut prev = left_face(input, line, lo);
    let mut i = lo;
    let mut streamed = false;
    let src = input.as_ptr();
    while i + 8 <= hi {
        if ahead != 0 {
            prefetch(src, line_scalar(line, i) + ahead);
        }
        let at = line_scalar(line, i);
        // Safety: eight centers lie on this line, and each outer face is in range or absent.
        let (c, left, right) = unsafe {
            let c = _mm512_loadu_pd(src.add(at));
            let next = right_face(input, line, i + 7);
            let left = _mm512_permutex2var_pd(c, left_idx, _mm512_set1_pd(prev));
            let right = _mm512_permutex2var_pd(c, right_idx, _mm512_set1_pd(next));
            (c, left, right)
        };
        let mut acc = _mm512_setzero_pd();
        let mut started = false;
        for k in 0..line.outer_faces.min(4) {
            if delta[k] == isize::MAX {
                continue;
            }
            let n = unsafe { _mm512_loadu_pd(src.offset(at as isize + delta[k])) };
            (started, acc) = unsafe { add_outer_avx512(started, acc, n) };
        }
        (started, acc) = unsafe { add_outer_avx512(started, acc, left) };
        let _ = started;
        acc = _mm512_add_pd(acc, right);
        let v = _mm512_sub_pd(acc, _mm512_mul_pd(scale, c));
        unsafe {
            if stream && (output.add(at) as usize).is_multiple_of(64) {
                _mm512_stream_pd(output.add(at), v);
                streamed = true;
            } else {
                _mm512_storeu_pd(output.add(at), v);
            }
        }
        let mut lane = [0.0_f64; 8];
        unsafe { _mm512_storeu_pd(lane.as_mut_ptr(), c) };
        prev = lane[7];
        i += 8;
    }
    if i < hi {
        let nleft = hi - i;
        let mut tmp = [0.0_f64; 8];
        for k in 0..nleft {
            tmp[k] = input[line_scalar(line, i + k)];
        }
        if nleft < 8 {
            tmp[nleft] = right_face(input, line, i + nleft - 1);
        }
        let mask = (1u8 << nleft) - 1;
        let at = line_scalar(line, i);
        // Safety: the mask limits the store to cells in `[i, hi)`.
        let v = unsafe {
            let c = _mm512_loadu_pd(tmp.as_ptr());
            let left = _mm512_permutex2var_pd(c, left_idx, _mm512_set1_pd(prev));
            let right = _mm512_permutex2var_pd(c, right_idx, _mm512_setzero_pd());
            let mut acc = _mm512_setzero_pd();
            let mut started = false;
            for k in 0..line.outer_faces.min(4) {
                if delta[k] == isize::MAX {
                    continue;
                }
                let n = _mm512_maskz_loadu_pd(mask, src.offset(at as isize + delta[k]));
                (started, acc) = add_outer_avx512(started, acc, n);
            }
            (started, acc) = add_outer_avx512(started, acc, left);
            let _ = started;
            acc = _mm512_add_pd(acc, right);
            _mm512_sub_pd(acc, _mm512_mul_pd(scale, c))
        };
        unsafe { _mm512_mask_storeu_pd(output.add(at), mask, v) };
    }
    if streamed {
        // Safety: sfence orders the non-temporal stores.
        // Inside this target-feature function the intrinsic is already callable.
        #[allow(unused_unsafe)]
        unsafe {
            _mm_sfence();
        }
    }
}

/// AVX2 line whose left and right faces are lane shifts.
///
/// A permute builds `[c1, c2, c3, c0]` and `[c3, c0, c1, c2]`.
/// Blends then put the carried faces in the end lanes.
/// A short tail parks the real right face in the unused lane.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::needless_range_loop)]
unsafe fn shift_avx2(
    input: &[f64],
    output: *mut f64,
    line: &Line,
    lo: usize,
    hi: usize,
    ahead: usize,
    stream: bool,
) {
    use core::arch::x86_64::{
        _mm_sfence, _mm256_add_pd, _mm256_blend_pd, _mm256_loadu_pd, _mm256_mul_pd,
        _mm256_permute4x64_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd,
        _mm256_stream_pd, _mm256_sub_pd,
    };
    let mut delta = [isize::MAX; 4];
    for k in 0..line.outer_faces.min(4) {
        delta[k] = if line.outer[k] == OUTSIDE {
            isize::MAX
        } else {
            line.outer[k] as isize - line.base as isize
        };
    }
    let scale = _mm256_set1_pd((line.outer_faces + 2) as f64);
    let mut prev = left_face(input, line, lo);
    let mut i = lo;
    let mut streamed = false;
    let src = input.as_ptr();
    let finish = |c, left, right, at, nleft: usize, mask_store: bool| unsafe {
        let mut acc = _mm256_setzero_pd();
        let mut started = false;
        for k in 0..line.outer_faces.min(4) {
            if delta[k] == isize::MAX {
                continue;
            }
            let n = if mask_store {
                let mut got = [0.0_f64; 4];
                for lane in 0..nleft {
                    got[lane] = *src.offset(at as isize + delta[k] + lane as isize);
                }
                _mm256_loadu_pd(got.as_ptr())
            } else {
                _mm256_loadu_pd(src.offset(at as isize + delta[k]))
            };
            acc = if started {
                _mm256_add_pd(acc, n)
            } else {
                _mm256_add_pd(_mm256_setzero_pd(), n)
            };
            started = true;
        }
        let _ = started;
        acc = if started {
            _mm256_add_pd(acc, left)
        } else {
            _mm256_add_pd(_mm256_setzero_pd(), left)
        };
        acc = _mm256_add_pd(acc, right);
        _mm256_sub_pd(acc, _mm256_mul_pd(scale, c))
    };
    while i + 4 <= hi {
        if ahead != 0 {
            prefetch(src, line_scalar(line, i) + ahead);
        }
        let at = line_scalar(line, i);
        // Safety: four centers lie on this line.
        let (v, c) = unsafe {
            let c = _mm256_loadu_pd(src.add(at));
            let next = right_face(input, line, i + 3);
            let left = _mm256_blend_pd(_mm256_permute4x64_pd(c, 0x93), _mm256_set1_pd(prev), 0x1);
            let right = _mm256_blend_pd(_mm256_permute4x64_pd(c, 0x39), _mm256_set1_pd(next), 0x8);
            (finish(c, left, right, at, 4, false), c)
        };
        unsafe {
            if stream && (output.add(at) as usize).is_multiple_of(32) {
                _mm256_stream_pd(output.add(at), v);
                streamed = true;
            } else {
                _mm256_storeu_pd(output.add(at), v);
            }
        }
        let mut lane = [0.0_f64; 4];
        unsafe { _mm256_storeu_pd(lane.as_mut_ptr(), c) };
        prev = lane[3];
        i += 4;
    }
    if i < hi {
        let nleft = hi - i;
        let mut tmp = [0.0_f64; 4];
        for k in 0..nleft {
            tmp[k] = input[line_scalar(line, i + k)];
        }
        if nleft < 4 {
            tmp[nleft] = right_face(input, line, i + nleft - 1);
        }
        let at = line_scalar(line, i);
        // Safety: only the active lanes are stored.
        let v = unsafe {
            let c = _mm256_loadu_pd(tmp.as_ptr());
            let left = _mm256_blend_pd(_mm256_permute4x64_pd(c, 0x93), _mm256_set1_pd(prev), 0x1);
            let right = _mm256_permute4x64_pd(c, 0x39);
            finish(c, left, right, at, nleft, true)
        };
        let mut lane = [0.0_f64; 4];
        unsafe { _mm256_storeu_pd(lane.as_mut_ptr(), v) };
        for k in 0..nleft {
            store_at(output, at + k, lane[k]);
        }
    }
    if streamed {
        // Safety: sfence orders the non-temporal stores.
        // Inside this target-feature function the intrinsic is already callable.
        #[allow(unused_unsafe)]
        unsafe {
            _mm_sfence();
        }
    }
}

/// Cells `[lo, hi)` of one step-1 line, with shifted left and right faces.
fn shift_span(
    input: &[f64],
    output: *mut f64,
    line: &Line,
    lo: usize,
    hi: usize,
    form: Form,
    ahead: usize,
    stream: bool,
    lanes: Lanes,
) {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (ahead, stream);
    if lo >= hi {
        return;
    }
    if form != Form::Ordered || line.step != 1 {
        for i in lo..hi {
            edge_cell(input, output, line, i, 0, form);
        }
        return;
    }
    match lanes {
        #[cfg(target_arch = "x86_64")]
        Lanes::Avx512 => {
            // Safety: lanes is Avx512 only after the AVX-512F check.
            unsafe { shift_avx512(input, output, line, lo, hi, ahead, stream) };
        }
        #[cfg(target_arch = "x86_64")]
        Lanes::Avx2 => {
            // Safety: lanes is Avx2 only after the AVX2 check.
            unsafe { shift_avx2(input, output, line, lo, hi, ahead, stream) };
        }
        _ => {
            for i in lo..hi {
                edge_cell(input, output, line, i, 0, form);
            }
        }
    }
}

/// Interior of one line, limited to storage cells [first, last).
fn clipped_line(
    input: &[f64],
    output: *mut f64,
    line: &Line,
    first: usize,
    last: usize,
    form: Form,
    lanes: Lanes,
    ahead: usize,
    stream: bool,
    gr: &Grid,
    mode: LineMode,
) {
    // Map scalar index back to storage cell.
    let cell_of = |scalar: usize| -> usize {
        if gr.soa != 0 {
            scalar % gr.soa
        } else {
            scalar / gr.step
        }
    };
    let start_cell = cell_of(line.base);
    // The two ends are the only cells outside the contiguous interior.
    let write_edge = |i: usize| {
        let cell = start_cell + i;
        if cell >= first && cell < last {
            edge_cell(input, output, line, i, 0, form);
            if gr.step == 3 && gr.soa == 0 {
                edge_cell(input, output, line, i, 1, form);
                edge_cell(input, output, line, i, 2, form);
            }
        }
    };
    if mode == LineMode::Brick && line.step == 1 && simd_shift(lanes) {
        let mut lo = 0usize;
        let mut hi = line.width;
        if start_cell + lo < first {
            lo = first.saturating_sub(start_cell);
        }
        if start_cell + hi > last {
            hi = last.saturating_sub(start_cell);
        }
        if lo == 0 && line.left_end == OUTSIDE && lo < hi {
            write_edge(0);
            lo = 1;
        }
        if hi == line.width && line.right_end == OUTSIDE && lo < hi {
            write_edge(line.width - 1);
            hi -= 1;
        }
        if lo < hi {
            shift_span(input, output, line, lo, hi, form, ahead, stream, lanes);
        }
        return;
    }
    if line.width == 1 {
        write_edge(0);
    } else if line.width >= 2 {
        write_edge(0);
        write_edge(line.width - 1);
    }
    if line.width >= 3 {
        // Contiguous interior cells 1 .. width-1.
        let mut lo = 1usize;
        let mut hi = line.width - 1;
        // Clip to the storage range.
        if start_cell + lo < first {
            lo = first.saturating_sub(start_cell);
        }
        if start_cell + hi > last {
            hi = last.saturating_sub(start_cell);
        }
        if lo < hi {
            if mode == LineMode::Shift && line.step == 1 && simd_shift(lanes) {
                shift_span(input, output, line, lo, hi, form, ahead, stream, lanes);
            } else {
                let mut delta = [0isize; 6];
                for (slot, &o) in delta
                    .iter_mut()
                    .zip(line.outer.iter().take(line.outer_faces))
                {
                    *slot = if o == OUTSIDE {
                        isize::MAX
                    } else {
                        o as isize - line.base as isize
                    };
                }
                delta[line.outer_faces] = -(line.step as isize);
                delta[line.outer_faces + 1] = line.step as isize;
                let run = Run {
                    first: line.base + lo * line.step,
                    len: (hi - lo) * line.step,
                    delta,
                    faces: line.outer_faces + 2,
                    scale: (line.outer_faces + 2) as f64,
                };
                interior_run(input, output, &run, form, lanes, ahead, stream);
            }
        }
    }
}

/// Row-major or blocked cells [first, last) of storage cells.
fn rect_range(
    g: &GridLayout,
    input: &[f64],
    output: *mut f64,
    boundary: Boundary,
    first: usize,
    last: usize,
    form: Form,
    lanes: Lanes,
    ahead: usize,
    stream: bool,
    mode: LineMode,
) {
    let gr = grid_of(g);
    for comp in 0..gr.comps {
        let visit = |line: &Line| {
            clipped_line(
                input, output, line, first, last, form, lanes, ahead, stream, &gr, mode,
            );
        };
        if g.order == GridOrder::RowMajor {
            for_each_row_major_line(&gr, comp, boundary, first, last, visit);
        } else {
            for_each_line(&gr, comp, boundary, first, last, visit);
        }
    }
    zero_padding(g, output, first, last);
}

/// Increment the bits of a Morton index under mask.
#[inline(always)]
fn morton_inc(d: u64, mask: u64, low: u64) -> u64 {
    let filled = d | !mask;
    let sum = filled.wrapping_add(low);
    (sum & mask) | (d & !mask)
}

/// Decrement the bits of a Morton index under mask.
#[inline(always)]
fn morton_dec(d: u64, mask: u64, low: u64) -> u64 {
    let bits = d & mask;
    let diff = bits.wrapping_sub(low);
    (diff & mask) | (d & !mask)
}

/// Morton neighbor index of storage cell d along one axis.
fn morton_face(g: &GridLayout, d: u64, axis: usize, plus: bool, boundary: Boundary) -> usize {
    let dim = g.dim as usize;
    let (mask, low) = if dim == 2 {
        if axis == 0 {
            (0x5555_5555_5555_5555u64, 1u64)
        } else {
            (0xaaaa_aaaa_aaaa_aaaau64, 2u64)
        }
    } else {
        match axis {
            0 => (0x1249_2492_4924_9249u64, 1u64),
            1 => (0x2492_4924_9249_2492u64, 2u64),
            _ => (0x4924_9249_2492_4924u64, 4u64),
        }
    };
    let ext = g.extent[axis];
    let coord = if dim == 2 {
        if axis == 0 {
            super::compact2(d)
        } else {
            super::compact2(d >> 1)
        }
    } else {
        super::compact3(d >> axis)
    };
    let Some(nc) = axis_neighbor(coord as usize, ext as usize, plus, boundary) else {
        return OUTSIDE;
    };
    let nb = if nc as u64
        == if plus {
            coord + 1
        } else {
            coord.wrapping_sub(1)
        }
        && nc as u64 != coord
    {
        if plus {
            morton_inc(d, mask, low)
        } else {
            morton_dec(d, mask, low)
        }
    } else {
        // Boundary wrap or clamp on this axis.
        let mut cell = g.cell(d).unwrap_or([0; 3]);
        cell[axis] = nc as u64;
        g.index(cell).unwrap_or(0)
    };
    nb as usize
}

/// Storage cell of a Hilbert or Peano neighbor by decoding the center once.
fn curve_face(
    g: &GridLayout,
    cell: [u64; 3],
    axis: usize,
    plus: bool,
    boundary: Boundary,
) -> usize {
    let step = if plus { 1 } else { -1 };
    match g.neighbor(cell, axis, step, boundary) {
        Some(nb) => g.index(nb).map_or(OUTSIDE, |v| v as usize),
        None => OUTSIDE,
    }
}

/// Direct curve stencil on storage cells [first, last).
fn curve_range(
    g: &GridLayout,
    input: &[f64],
    output: *mut f64,
    boundary: Boundary,
    first: usize,
    last: usize,
    form: Form,
    _lanes: Lanes,
    ahead: usize,
) {
    let dim = g.dim as usize;
    let faces = 2 * dim;
    let scale = faces as f64;
    let mut d = first;
    while d < last {
        let Some(cell) = g.cell(d as u64) else {
            d += 1;
            continue;
        };
        if !g.in_grid(cell) {
            for comp in 0..g.vector.components() {
                store_at(output, g.slot(d as u64, comp), 0.0);
            }
            d += 1;
            continue;
        }
        let mut nb_cell = [OUTSIDE; 6];
        let mut k = 0usize;
        #[allow(clippy::needless_range_loop)]
        for axis in 0..dim {
            for plus in [false, true] {
                nb_cell[k] = if g.order == GridOrder::Morton {
                    morton_face(g, d as u64, axis, plus, boundary)
                } else {
                    curve_face(g, cell, axis, plus, boundary)
                };
                k += 1;
            }
        }
        for comp in 0..g.vector.components() {
            let at = g.slot(d as u64, comp);
            let mut offs = [OUTSIDE; 6];
            for (k, &n) in nb_cell.iter().enumerate().take(faces) {
                offs[k] = if n == OUTSIDE {
                    OUTSIDE
                } else {
                    g.slot(n as u64, comp)
                };
            }
            if ahead != 0 {
                prefetch(input.as_ptr(), at + ahead);
            }
            let v = form_at(form, input.as_ptr(), at, &offs, faces, scale);
            store_at(output, at, v);
        }
        d += 1;
    }
}

/// Prepared face-neighbor scalar offsets.
///
/// Entry `k * cells + d` is the scalar index of face k of storage cell d
/// for component 0.
/// A padding cell has every face set to OUTSIDE and its padding flag set.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Prepared {
    /// Face-major neighbor scalar indices for component 0.
    faces: Vec<usize>,
    /// Nonzero when the cell is padding.
    padding: Vec<u8>,
    /// Contiguous storage runs.
    runs: Vec<StorageRun>,
}

/// A run of consecutive storage cells whose face neighbors advance by one
/// constant stride.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct StorageRun {
    /// First storage cell of the run.
    start: usize,
    /// Cells in the run.
    len: usize,
    /// Neighbor scalar index of the first cell for each face.
    nb: [usize; 6],
    /// Whether every face neighbor of the run is contiguous.
    contiguous: bool,
}

/// Build the prepared table of a grid.
fn prepare(g: &GridLayout, boundary: Boundary) -> Option<Prepared> {
    let dim = g.dim as usize;
    let cells = usize::try_from(g.cells).ok()?;
    let faces = 2 * dim;
    let mut table = alloc::vec![OUTSIDE; cells.checked_mul(faces)?];
    let mut padding = alloc::vec![0u8; cells];
    let gr = grid_of(g);
    #[allow(clippy::needless_range_loop)]
    for d in 0..cells {
        let cell = g.cell(d as u64)?;
        if !g.in_grid(cell) {
            padding[d] = 1;
            continue;
        }
        let mut k = 0usize;
        #[allow(clippy::needless_range_loop)]
        for axis in 0..dim {
            for plus in [false, true] {
                let step = if plus { 1 } else { -1 };
                if let Some(nb) = g.neighbor(cell, axis, step, boundary) {
                    let nd = g.index(nb)? as usize;
                    table[k * cells + d] = scalar_index(&gr, nd, 0);
                }
                k += 1;
            }
        }
    }
    let mut runs = Vec::new();
    let mut d = 0usize;
    while d < cells {
        if padding[d] != 0 {
            d += 1;
            continue;
        }
        // Extend while every face neighbor advances by the stride of this run.
        let mut nb = [OUTSIDE; 6];
        let mut stride = [0isize; 6];
        #[allow(clippy::needless_range_loop)]
        for k in 0..faces {
            nb[k] = table[k * cells + d];
        }
        let mut len = 1usize;
        let mut contiguous = true;
        let mut paired = d + 1 < cells && padding[d + 1] == 0;
        if paired {
            #[allow(clippy::needless_range_loop)]
            for k in 0..faces {
                let a = table[k * cells + d];
                let b = table[k * cells + d + 1];
                if a == OUTSIDE || b == OUTSIDE {
                    stride[k] = 0;
                    if a != b {
                        contiguous = false;
                        paired = false;
                    }
                } else {
                    stride[k] = b as isize - a as isize;
                    if stride[k] != gr.step as isize {
                        contiguous = false;
                    }
                }
            }
        }
        if paired {
            len = 2;
            while d + len < cells && padding[d + len] == 0 {
                let mut same = true;
                #[allow(clippy::needless_range_loop)]
                for k in 0..faces {
                    let a = table[k * cells + d + len - 1];
                    let b = table[k * cells + d + len];
                    let s = if a == OUTSIDE && b == OUTSIDE {
                        0
                    } else if a == OUTSIDE || b == OUTSIDE {
                        same = false;
                        0
                    } else {
                        b as isize - a as isize
                    };
                    if s != stride[k] {
                        same = false;
                    }
                }
                if !same {
                    break;
                }
                len += 1;
            }
        }
        runs.push(StorageRun {
            start: d,
            len,
            nb,
            contiguous,
        });
        d += len;
    }
    Some(Prepared {
        faces: table,
        padding,
        runs,
    })
}

/// Scalar gather over the prepared table.
fn table_range(
    g: &GridLayout,
    prep: &Prepared,
    input: &[f64],
    output: *mut f64,
    first: usize,
    last: usize,
    form: Form,
    ahead: usize,
) {
    let cells = g.cells as usize;
    let faces = 2 * g.dim as usize;
    let scale = faces as f64;
    let gr = grid_of(g);
    let inp = input.as_ptr();
    for d in first..last {
        if prep.padding[d] != 0 {
            for comp in 0..g.vector.components() {
                store_at(output, g.slot(d as u64, comp), 0.0);
            }
            continue;
        }
        if ahead != 0 {
            prefetch(inp, scalar_index(&gr, d, 0) + ahead);
        }
        for comp in 0..g.vector.components() {
            let at = g.slot(d as u64, comp);
            let mut offs = [OUTSIDE; 6];
            #[allow(clippy::needless_range_loop)]
            for k in 0..faces {
                let n = prep.faces[k * cells + d];
                offs[k] = if n == OUTSIDE {
                    OUTSIDE
                } else if gr.soa != 0 {
                    n + comp * gr.soa
                } else {
                    n + comp
                };
            }
            store_at(output, at, form_at(form, inp, at, &offs, faces, scale));
        }
    }
}

/// Prefetch the center and the contiguous neighbor streams of one vector.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn warm_run(
    input: *const f64,
    run: &StorageRun,
    j: usize,
    n: usize,
    faces: usize,
    comp_shift: usize,
    step: usize,
    ahead: usize,
) {
    if ahead == 0 {
        return;
    }
    // Safety: the address is only used as a prefetch hint.
    prefetch_count(unsafe { input.add(run.start + j + comp_shift) }, n, ahead);
    if run.contiguous && step == 1 {
        for k in 0..faces {
            if run.nb[k] != OUTSIDE {
                prefetch_count(
                    unsafe { input.add(run.nb[k] + j * step + comp_shift) },
                    n,
                    ahead,
                );
            }
        }
    }
}

/// SIMD over a prepared contiguous storage run.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn storage_run_avx2(
    input: *const f64,
    output: *mut f64,
    run: &StorageRun,
    cells: usize,
    faces: usize,
    comp_shift: usize,
    step: usize,
    form: Form,
    scale: f64,
    prep: &Prepared,
    pack: bool,
    ahead: usize,
) {
    use core::arch::x86_64::*;
    let mut j = 0usize;
    while j + 4 <= run.len {
        warm_run(input, run, j, 4, faces, comp_shift, step, ahead);
        // Safety: the run and its neighbors lie inside the buffers.
        unsafe {
            let mut at = [0usize; 4];
            for (m, slot) in at.iter_mut().enumerate() {
                *slot = (run.start + j + m) * step + comp_shift;
            }
            let mut acc = _mm256_setzero_pd();
            #[allow(clippy::needless_range_loop)]
            for k in 0..faces {
                let n = if run.contiguous && step == 1 && run.nb[k] != OUTSIDE {
                    _mm256_loadu_pd(input.add(run.nb[k] + j * step + comp_shift))
                } else {
                    let mut got = [0.0_f64; 4];
                    for (m, slot) in got.iter_mut().enumerate() {
                        let n = prep.faces[k * cells + run.start + j + m];
                        if n != OUTSIDE {
                            *slot = *input.add(n + comp_shift);
                        }
                    }
                    _mm256_loadu_pd(got.as_ptr())
                };
                acc = _mm256_add_pd(acc, n);
            }
            let packed = pack && step == 1;
            let c = if packed {
                _mm256_loadu_pd(input.add(run.start + j + comp_shift))
            } else {
                let ids_c = _mm256_loadu_si256(at.as_ptr() as *const __m256i);
                _mm256_i64gather_pd::<8>(input, ids_c)
            };
            let sc = _mm256_set1_pd(scale);
            let v = if form == Form::Fused {
                _mm256_fmadd_pd(_mm256_sub_pd(_mm256_setzero_pd(), sc), c, acc)
            } else {
                _mm256_sub_pd(acc, _mm256_mul_pd(sc, c))
            };
            if packed {
                _mm256_storeu_pd(output.add(run.start + j + comp_shift), v);
            } else {
                let mut lane = [0.0_f64; 4];
                _mm256_storeu_pd(lane.as_mut_ptr(), v);
                for (&a, &v) in at.iter().zip(lane.iter()) {
                    *output.add(a) = v;
                }
            }
        }
        j += 4;
    }
}

/// AVX-512 over a prepared contiguous storage run.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn storage_run_avx512(
    input: *const f64,
    output: *mut f64,
    run: &StorageRun,
    cells: usize,
    faces: usize,
    comp_shift: usize,
    step: usize,
    form: Form,
    scale: f64,
    prep: &Prepared,
    pack: bool,
    ahead: usize,
) {
    use core::arch::x86_64::*;
    let mut j = 0usize;
    while j + 8 <= run.len {
        warm_run(input, run, j, 8, faces, comp_shift, step, ahead);
        // Safety: the run and its neighbors lie inside the buffers.
        unsafe {
            let mut at = [0i64; 8];
            for (m, slot) in at.iter_mut().enumerate() {
                *slot = ((run.start + j + m) * step + comp_shift) as i64;
            }
            let mut acc = _mm512_setzero_pd();
            #[allow(clippy::needless_range_loop)]
            for k in 0..faces {
                let n = if run.contiguous && step == 1 && run.nb[k] != OUTSIDE {
                    _mm512_loadu_pd(input.add(run.nb[k] + j * step + comp_shift))
                } else {
                    let mut got = [0.0_f64; 8];
                    for (m, slot) in got.iter_mut().enumerate() {
                        let n = prep.faces[k * cells + run.start + j + m];
                        if n != OUTSIDE {
                            *slot = *input.add(n + comp_shift);
                        }
                    }
                    _mm512_loadu_pd(got.as_ptr())
                };
                acc = _mm512_add_pd(acc, n);
            }
            let packed = pack && step == 1;
            let c = if packed {
                _mm512_loadu_pd(input.add(run.start + j + comp_shift))
            } else {
                let ids_c = _mm512_loadu_si512(at.as_ptr() as *const __m512i);
                _mm512_i64gather_pd::<8>(ids_c, input)
            };
            let sc = _mm512_set1_pd(scale);
            let v = if form == Form::Fused {
                _mm512_fmadd_pd(_mm512_sub_pd(_mm512_setzero_pd(), sc), c, acc)
            } else {
                _mm512_sub_pd(acc, _mm512_mul_pd(sc, c))
            };
            if packed {
                _mm512_storeu_pd(output.add(run.start + j + comp_shift), v);
            } else {
                _mm512_i64scatter_pd::<8>(output, at_vec(at), v);
            }
        }
        j += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn at_vec(at: [i64; 8]) -> core::arch::x86_64::__m512i {
    unsafe {
        core::arch::x86_64::_mm512_loadu_si512(at.as_ptr() as *const core::arch::x86_64::__m512i)
    }
}

/// NEON over a prepared contiguous storage run.
#[cfg(target_arch = "aarch64")]
unsafe fn storage_run_neon(
    input: *const f64,
    output: *mut f64,
    run: &StorageRun,
    cells: usize,
    faces: usize,
    comp_shift: usize,
    step: usize,
    form: Form,
    scale: f64,
    prep: &Prepared,
    pack: bool,
    ahead: usize,
) {
    use core::arch::aarch64::*;
    let mut j = 0usize;
    while j + 2 <= run.len {
        warm_run(input, run, j, 2, faces, comp_shift, step, ahead);
        // Safety: the run and its neighbors lie inside the buffers.
        unsafe {
            let a0 = (run.start + j) * step + comp_shift;
            let a1 = (run.start + j + 1) * step + comp_shift;
            let mut acc = vdupq_n_f64(0.0);
            #[allow(clippy::needless_range_loop)]
            for k in 0..faces {
                let n0 = prep.faces[k * cells + run.start + j];
                let n1 = prep.faces[k * cells + run.start + j + 1];
                let pair = [
                    if n0 == OUTSIDE {
                        0.0
                    } else {
                        *input.add(n0 + comp_shift)
                    },
                    if n1 == OUTSIDE {
                        0.0
                    } else {
                        *input.add(n1 + comp_shift)
                    },
                ];
                let n = vld1q_f64(pair.as_ptr());
                acc = vaddq_f64(acc, n);
            }
            let packed = pack && step == 1;
            let c = if packed {
                vld1q_f64(input.add(run.start + j + comp_shift))
            } else {
                let ctr = [*input.add(a0), *input.add(a1)];
                vld1q_f64(ctr.as_ptr())
            };
            let sc = vdupq_n_f64(scale);
            let v = if form == Form::Fused {
                vfmaq_f64(acc, vnegq_f64(sc), c)
            } else {
                vsubq_f64(acc, vmulq_f64(sc, c))
            };
            if packed {
                vst1q_f64(output.add(run.start + j + comp_shift), v);
            } else {
                let mut lane = [0.0_f64; 2];
                vst1q_f64(lane.as_mut_ptr(), v);
                *output.add(a0) = lane[0];
                *output.add(a1) = lane[1];
            }
        }
        j += 2;
    }
}

/// Prepared runs that overlap storage cells [first, last).
///
/// A chunk visits only these runs.
/// Runs are ordered by start and do not overlap.
fn overlapping_runs(runs: &[StorageRun], first: usize, last: usize) -> &[StorageRun] {
    if first >= last || runs.is_empty() {
        return &[];
    }
    let lo = runs.partition_point(|run| run.start + run.len <= first);
    let hi = lo + runs[lo..].partition_point(|run| run.start < last);
    &runs[lo..hi]
}

/// Prepared runs over storage cells [first, last).
fn runs_range(
    g: &GridLayout,
    prep: &Prepared,
    input: &[f64],
    output: *mut f64,
    first: usize,
    last: usize,
    form: Form,
    lanes: Lanes,
    ahead: usize,
    #[cfg_attr(
        not(any(target_arch = "x86_64", target_arch = "aarch64")),
        allow(unused_variables)
    )]
    pack: bool,
) {
    let cells = g.cells as usize;
    let faces = 2 * g.dim as usize;
    let scale = faces as f64;
    let gr = grid_of(g);
    // AoS keeps three scalars in each cell. SoA keeps three separate streams.
    let comps = g.vector.components();
    // Vector bodies are the only readers. A wasm build still has the argument.
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = pack;
    for run in overlapping_runs(&prep.runs, first, last) {
        let lo = run.start.max(first);
        let hi = (run.start + run.len).min(last);
        if lo >= hi {
            continue;
        }
        for comp in 0..comps {
            let comp_shift = if gr.soa != 0 { comp * gr.soa } else { comp };
            let mut d = lo;
            // SIMD lanes on the part of the run that starts at d.
            // Every cell of this run must have every face.
            let present =
                (d..hi).all(|cell| (0..faces).all(|k| prep.faces[k * cells + cell] != OUTSIDE));
            let lane_ok = present && form != Form::Pairwise;
            let lanes = if lane_ok { lanes } else { Lanes::Scalar };
            match lanes {
                #[cfg(target_arch = "x86_64")]
                Lanes::Avx2 => {
                    {
                        let mut sub = *run;
                        sub.start = d;
                        sub.len = hi - d;
                        #[allow(clippy::needless_range_loop)]
                        for k in 0..faces {
                            let n = prep.faces[k * cells + d];
                            sub.nb[k] = if n == OUTSIDE { OUTSIDE } else { n };
                        }
                        // Safety: lanes is Avx2 only after the AVX2 check.
                        unsafe {
                            storage_run_avx2(
                                input.as_ptr(),
                                output,
                                &sub,
                                cells,
                                faces,
                                comp_shift,
                                gr.step,
                                form,
                                scale,
                                prep,
                                pack,
                                ahead,
                            );
                        }
                        d += (hi - d) / 4 * 4;
                    }
                }
                #[cfg(target_arch = "x86_64")]
                Lanes::Avx512 => {
                    {
                        let mut sub = *run;
                        sub.start = d;
                        sub.len = hi - d;
                        #[allow(clippy::needless_range_loop)]
                        for k in 0..faces {
                            sub.nb[k] = prep.faces[k * cells + d];
                        }
                        // Safety: lanes is Avx512 only after the AVX-512F check.
                        unsafe {
                            storage_run_avx512(
                                input.as_ptr(),
                                output,
                                &sub,
                                cells,
                                faces,
                                comp_shift,
                                gr.step,
                                form,
                                scale,
                                prep,
                                pack,
                                ahead,
                            );
                        }
                        d += (hi - d) / 8 * 8;
                    }
                }
                #[cfg(target_arch = "aarch64")]
                Lanes::Neon => {
                    let mut sub = *run;
                    sub.start = d;
                    sub.len = hi - d;
                    #[allow(clippy::needless_range_loop)]
                    for k in 0..faces {
                        sub.nb[k] = prep.faces[k * cells + d];
                    }
                    // Safety: NEON is part of the aarch64 base.
                    unsafe {
                        storage_run_neon(
                            input.as_ptr(),
                            output,
                            &sub,
                            cells,
                            faces,
                            comp_shift,
                            gr.step,
                            form,
                            scale,
                            prep,
                            pack,
                            ahead,
                        );
                    }
                    d += (hi - d) / 2 * 2;
                }
                Lanes::Scalar => {}
            }
            while d < hi {
                let at = scalar_index(&gr, d, comp);
                let mut offs = [OUTSIDE; 6];
                #[allow(clippy::needless_range_loop)]
                for k in 0..faces {
                    let n = prep.faces[k * cells + d];
                    offs[k] = if n == OUTSIDE {
                        OUTSIDE
                    } else {
                        n + comp_shift
                    };
                }
                if ahead != 0 {
                    prefetch(input.as_ptr(), at + ahead);
                }
                store_at(
                    output,
                    at,
                    form_at(form, input.as_ptr(), at, &offs, faces, scale),
                );
                d += 1;
            }
        }
    }
    #[allow(clippy::needless_range_loop)]
    for d in first..last {
        if prep.padding[d] != 0 {
            for comp in 0..g.vector.components() {
                store_at(output, g.slot(d as u64, comp), 0.0);
            }
        }
    }
}

fn brick_components(gr: &Grid) -> usize {
    if gr.step == 3 { 3 } else { gr.comps }
}

/// Origin of one blocked tile, in in-grid coordinates.
fn blocked_origin(gr: &Grid, block: usize) -> [usize; 3] {
    let mut origin = [0usize; 3];
    let mut rest = block;
    let mut axis = gr.dim;
    while axis > 0 {
        axis -= 1;
        let blocks = gr.padded[axis] / gr.tile[axis];
        origin[axis] = (rest % blocks) * gr.tile[axis];
        rest /= blocks;
    }
    origin
}

/// Pointer to one in-grid face cell, or none when the boundary contributes nothing.
///
/// `input` is the first scalar of the grid.
fn face_ptr(
    gr: &Grid,
    input: *const f64,
    cell: [usize; 3],
    axis: usize,
    plus: bool,
    boundary: Boundary,
    comp: usize,
) -> Option<*const f64> {
    let n = axis_neighbor(cell[axis], gr.extent[axis], plus, boundary)?;
    let mut nb = cell;
    nb[axis] = n;
    let scalar = rect_scalar(gr, nb, comp);
    // Safety: the neighbor is inside the grid, so the scalar index is in range.
    Some(unsafe { input.add(scalar) })
}

/// Face pointer advanced by `index` steps of `stride` scalars.
fn face_at(face: Option<*const f64>, index: usize, stride: usize) -> Option<*const f64> {
    face.map(|ptr| unsafe { ptr.add(index * stride) })
}

/// Load one carried face scalar. A missing face is `+0`.
fn face_scalar(face: Option<*const f64>, index: usize, stride: usize) -> f64 {
    match face {
        Some(ptr) => unsafe { *ptr.add(index * stride) },
        None => 0.0,
    }
}

/// Copy one staged face into `slot`.
///
/// A missing face stays `+0`.
/// The center slot also stores the carried fast-axis faces in its end cells.
fn fill_brick_slot(
    buf: &mut [f64],
    slot: usize,
    pitch: usize,
    src: Option<*const f64>,
    width: usize,
    step: usize,
    left: Option<f64>,
    right: Option<f64>,
    ahead: usize,
) {
    let base = slot * pitch;
    if let Some(value) = left {
        buf[base] = value;
    }
    if let Some(value) = right {
        buf[base + 1 + width] = value;
    }
    let dst = base + 1;
    if let Some(src) = src {
        if ahead != 0 && step == 1 {
            prefetch_count(src, width, ahead);
        }
        if ahead != 0 && step != 1 {
            let mut i = 0usize;
            while i < width {
                prefetch(src, i * step + ahead);
                i += 1;
            }
        }
        if step == 1 {
            // Safety: the face row has `width` in-grid scalars and `dst` has room.
            unsafe { core::ptr::copy_nonoverlapping(src, buf.as_mut_ptr().add(dst), width) };
        } else {
            for i in 0..width {
                // Safety: component `i` of this row is `step` scalars past the previous one.
                buf[dst + i] = unsafe { *src.add(i * step) };
            }
        }
    }
}

/// Stencil one staged line.
///
/// `faces` are the slow-axis rows, minus then plus, in axis order.
/// The center row is the last slot and includes the fast-axis faces.
/// The returned pointer is the first result scalar.
fn run_brick_line(
    staged_in: &mut [f64],
    staged_out: &mut [f64],
    faces: &[Option<*const f64>],
    center: *const f64,
    left: f64,
    right: f64,
    width: usize,
    step: usize,
    form: Form,
    lanes: Lanes,
    ahead: usize,
) -> *const f64 {
    let pitch = width + 2;
    let slow = faces.len();
    let used = (slow + 1) * pitch;
    staged_in[..used].fill(0.0);
    for (slot, face) in faces.iter().copied().enumerate() {
        fill_brick_slot(staged_in, slot, pitch, face, width, step, None, None, ahead);
    }
    fill_brick_slot(
        staged_in,
        slow,
        pitch,
        Some(center),
        width,
        step,
        Some(left),
        Some(right),
        ahead,
    );
    let center_at = slow * pitch + 1;
    let mut delta = [0isize; 6];
    let center_pos = center_at as isize;
    for (slot, delta_slot) in delta.iter_mut().enumerate().take(slow) {
        *delta_slot = (slot * pitch + 1) as isize - center_pos;
    }
    delta[slow] = -1;
    delta[slow + 1] = 1;
    let run = Run {
        first: center_at,
        len: width,
        delta,
        faces: slow + 2,
        scale: (slow + 2) as f64,
    };
    interior_run(
        staged_in,
        staged_out.as_mut_ptr(),
        &run,
        form,
        lanes,
        ahead,
        false,
    );
    // Safety: the run writes `width` result scalars at `center_at`.
    unsafe { staged_out.as_ptr().add(center_at) }
}

/// Write one staged result row into the grid.
fn store_brick_row(
    src: *const f64,
    gr: &Grid,
    output: *mut f64,
    cell: [usize; 3],
    width: usize,
    comp: usize,
    first: usize,
    last: usize,
    stream: bool,
    lanes: Lanes,
) {
    let d0 = rect_storage(gr, cell);
    let scalar0 = rect_scalar(gr, cell, comp);
    let step = gr.step;
    let row_end = d0.saturating_add(width);
    if step == 1 && d0 >= first && row_end <= last {
        if stream {
            store_stream_row(src, unsafe { output.add(scalar0) }, width, lanes);
        } else {
            // Safety: the in-grid row is contiguous and lies in this chunk.
            unsafe { core::ptr::copy_nonoverlapping(src, output.add(scalar0), width) };
        }
        return;
    }
    for i in 0..width {
        let d = d0 + i;
        if d >= first && d < last {
            // Safety: `i` is an in-grid cell of this staged row.
            let value = unsafe { *src.add(i) };
            store_at(output, scalar0 + i * step, value);
        }
    }
}

/// Streaming copy of one contiguous row.
fn store_stream_row(src: *const f64, dst: *mut f64, n: usize, lanes: Lanes) {
    match lanes {
        #[cfg(target_arch = "x86_64")]
        Lanes::Avx512 => unsafe { store_stream512(src, dst, n) },
        #[cfg(target_arch = "x86_64")]
        Lanes::Avx2 => unsafe { store_stream256(src, dst, n) },
        _ => unsafe { core::ptr::copy_nonoverlapping(src, dst, n) },
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn store_stream512(src: *const f64, dst: *mut f64, n: usize) {
    use core::arch::x86_64::{_mm512_loadu_pd, _mm512_stream_pd};
    let mut i = 0usize;
    while i < n && i < 8 && unsafe { !(dst.add(i) as usize).is_multiple_of(64) } {
        unsafe { *dst.add(i) = *src.add(i) };
        i += 1;
    }
    if i < n && unsafe { !(dst.add(i) as usize).is_multiple_of(64) } {
        unsafe { core::ptr::copy_nonoverlapping(src.add(i), dst.add(i), n - i) };
        return;
    }
    while i + 8 <= n {
        // Safety: eight result scalars are inside this row, and the store is aligned.
        unsafe {
            let value = _mm512_loadu_pd(src.add(i));
            _mm512_stream_pd(dst.add(i), value);
        }
        i += 8;
    }
    while i < n {
        unsafe { *dst.add(i) = *src.add(i) };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn store_stream256(src: *const f64, dst: *mut f64, n: usize) {
    use core::arch::x86_64::{_mm256_loadu_pd, _mm256_stream_pd};
    let mut i = 0usize;
    while i < n && i < 4 && unsafe { !(dst.add(i) as usize).is_multiple_of(32) } {
        unsafe { *dst.add(i) = *src.add(i) };
        i += 1;
    }
    if i < n && unsafe { !(dst.add(i) as usize).is_multiple_of(32) } {
        unsafe { core::ptr::copy_nonoverlapping(src.add(i), dst.add(i), n - i) };
        return;
    }
    while i + 4 <= n {
        // Safety: four result scalars are inside this row, and the store is aligned.
        unsafe {
            let value = _mm256_loadu_pd(src.add(i));
            _mm256_stream_pd(dst.add(i), value);
        }
        i += 4;
    }
    while i < n {
        unsafe { *dst.add(i) = *src.add(i) };
        i += 1;
    }
}

/// Ordered, pairwise, or fused value of one AVX-512 vector.
///
/// `FORM` is 0 for ordered, 1 for pairwise, and 2 for fused.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn brick_combine_c<const FORM: u8>(
    up: core::arch::x86_64::__m512d,
    down: core::arch::x86_64::__m512d,
    left: core::arch::x86_64::__m512d,
    right: core::arch::x86_64::__m512d,
    center: core::arch::x86_64::__m512d,
    scale: core::arch::x86_64::__m512d,
    nscale: core::arch::x86_64::__m512d,
) -> core::arch::x86_64::__m512d {
    use core::arch::x86_64::{
        _mm512_add_pd, _mm512_fmadd_pd, _mm512_mul_pd, _mm512_setzero_pd, _mm512_sub_pd,
    };
    if FORM == 1 {
        let pairs = _mm512_add_pd(_mm512_add_pd(up, down), _mm512_add_pd(left, right));
        _mm512_sub_pd(pairs, _mm512_mul_pd(scale, center))
    } else if FORM == 2 {
        let mut acc = _mm512_add_pd(_mm512_setzero_pd(), up);
        acc = _mm512_add_pd(acc, down);
        acc = _mm512_add_pd(acc, left);
        acc = _mm512_add_pd(acc, right);
        _mm512_fmadd_pd(nscale, center, acc)
    } else {
        let mut acc = _mm512_add_pd(_mm512_setzero_pd(), up);
        acc = _mm512_add_pd(acc, down);
        acc = _mm512_add_pd(acc, left);
        acc = _mm512_add_pd(acc, right);
        _mm512_sub_pd(acc, _mm512_mul_pd(scale, center))
    }
}

/// Left end vector: lane 0 is the carried face and the rest shift in.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn brick_insert_left(
    cells: core::arch::x86_64::__m512d,
    halo: f64,
) -> core::arch::x86_64::__m512d {
    use core::arch::x86_64::{
        _mm512_alignr_epi64, _mm512_castpd_si512, _mm512_castsi512_pd, _mm512_set1_pd,
    };
    let face = _mm512_set1_pd(halo);
    _mm512_castsi512_pd(_mm512_alignr_epi64(
        _mm512_castpd_si512(cells),
        _mm512_castpd_si512(face),
        7,
    ))
}

/// Right end vector: the last lane is the carried face and the rest shift in.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn brick_insert_right(
    cells: core::arch::x86_64::__m512d,
    halo: f64,
) -> core::arch::x86_64::__m512d {
    use core::arch::x86_64::{
        _mm512_alignr_epi64, _mm512_castpd_si512, _mm512_castsi512_pd, _mm512_set1_pd,
    };
    let face = _mm512_set1_pd(halo);
    _mm512_castsi512_pd(_mm512_alignr_epi64(
        _mm512_castpd_si512(face),
        _mm512_castpd_si512(cells),
        1,
    ))
}

/// Store one AVX-512 result. A streaming store waits for a 64-byte address.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn brick_emit<const FORM: u8, const STREAM: bool>(
    upv: core::arch::x86_64::__m512d,
    downv: core::arch::x86_64::__m512d,
    left: core::arch::x86_64::__m512d,
    right: core::arch::x86_64::__m512d,
    cells: core::arch::x86_64::__m512d,
    dst: *mut f64,
    scale: core::arch::x86_64::__m512d,
    nscale: core::arch::x86_64::__m512d,
) {
    use core::arch::x86_64::{_mm512_storeu_pd, _mm512_stream_pd};
    // Safety: the caller owns eight result lanes at `dst`.
    unsafe {
        let value = brick_combine_c::<FORM>(upv, downv, left, right, cells, scale, nscale);
        if STREAM && (dst as usize).is_multiple_of(64) {
            _mm512_stream_pd(dst, value);
        } else {
            _mm512_storeu_pd(dst, value);
        }
    }
}

/// One interior vector whose left and right neighbors sit in the same row.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn brick_plain<const FORM: u8, const STREAM: bool>(
    up: *const f64,
    down: *const f64,
    center: *const f64,
    dst: *mut f64,
    scale: core::arch::x86_64::__m512d,
    nscale: core::arch::x86_64::__m512d,
) {
    use core::arch::x86_64::_mm512_loadu_pd;
    let upv = unsafe { _mm512_loadu_pd(up) };
    let downv = unsafe { _mm512_loadu_pd(down) };
    let cells = unsafe { _mm512_loadu_pd(center) };
    let left = unsafe { _mm512_loadu_pd(center.sub(1)) };
    let right = unsafe { _mm512_loadu_pd(center.add(1)) };
    unsafe { brick_emit::<FORM, STREAM>(upv, downv, left, right, cells, dst, scale, nscale) };
}

/// One 2D brick row on AVX-512, including both carried end faces.
///
/// Full vectors cover the interior.
/// A short tail stays in a masked vector so both ends use the same arithmetic.
/// The body is a macro so the tile loop can inline it. `target_feature` functions do not.
#[cfg(target_arch = "x86_64")]
macro_rules! brick_span_body {
    ($FORM:tt, $STREAM:tt, $up:expr, $down:expr, $center:expr, $dst:expr, $width:expr, $left_halo:expr, $right_halo:expr, $ahead:expr, $warm:expr) => {{
        let up: *const f64 = $up;
        let down: *const f64 = $down;
        let center: *const f64 = $center;
        let dst: *mut f64 = $dst;
        let width: usize = $width;
        let left_halo: f64 = $left_halo;
        let right_halo: f64 = $right_halo;
        let ahead: usize = $ahead;

        use core::arch::x86_64::{
            _mm512_loadu_pd, _mm512_mask_storeu_pd, _mm512_maskz_loadu_pd, _mm512_set1_pd,
        };
        let scale = _mm512_set1_pd(4.0);
        let nscale = _mm512_set1_pd(-4.0);
        let mut index = 0usize;
        if width > 8 {
            if $warm {
                prefetch_lines(center, 8, ahead);
            }
            if $warm {
                prefetch_lines(up, 8, ahead);
            }
            if $warm {
                prefetch_lines(down, 8, ahead);
            }
            let upv = unsafe { _mm512_loadu_pd(up) };
            let downv = unsafe { _mm512_loadu_pd(down) };
            let cells = unsafe { _mm512_loadu_pd(center) };
            let left = unsafe { brick_insert_left(cells, left_halo) };
            let right = unsafe { _mm512_loadu_pd(center.add(1)) };
            unsafe {
                brick_emit::<$FORM, $STREAM>(upv, downv, left, right, cells, dst, scale, nscale)
            };
            index = 8;
            while index + 16 < width {
                unsafe {
                    if $warm {
                        prefetch_lines(center.add(index), 16, ahead);
                    }
                    if $warm {
                        prefetch_lines(up.add(index), 16, ahead);
                    }
                    if $warm {
                        prefetch_lines(down.add(index), 16, ahead);
                    }
                    brick_plain::<$FORM, $STREAM>(
                        up.add(index),
                        down.add(index),
                        center.add(index),
                        dst.add(index),
                        scale,
                        nscale,
                    );
                    brick_plain::<$FORM, $STREAM>(
                        up.add(index + 8),
                        down.add(index + 8),
                        center.add(index + 8),
                        dst.add(index + 8),
                        scale,
                        nscale,
                    );
                }
                index += 16;
            }
            while index + 8 < width {
                unsafe {
                    if $warm {
                        prefetch_lines(center.add(index), 8, ahead);
                    }
                    if $warm {
                        prefetch_lines(up.add(index), 8, ahead);
                    }
                    if $warm {
                        prefetch_lines(down.add(index), 8, ahead);
                    }
                    brick_plain::<$FORM, $STREAM>(
                        up.add(index),
                        down.add(index),
                        center.add(index),
                        dst.add(index),
                        scale,
                        nscale,
                    );
                }
                index += 8;
            }
        }
        if index + 8 == width {
            unsafe {
                if $warm {
                    prefetch_lines(center.add(index), 8, ahead);
                }
                if $warm {
                    prefetch_lines(up.add(index), 8, ahead);
                }
                if $warm {
                    prefetch_lines(down.add(index), 8, ahead);
                }
            }
            let upv = unsafe { _mm512_loadu_pd(up.add(index)) };
            let downv = unsafe { _mm512_loadu_pd(down.add(index)) };
            let cells = unsafe { _mm512_loadu_pd(center.add(index)) };
            let left = if index == 0 {
                unsafe { brick_insert_left(cells, left_halo) }
            } else {
                unsafe { _mm512_loadu_pd(center.add(index - 1)) }
            };
            let right = unsafe { brick_insert_right(cells, right_halo) };
            unsafe {
                brick_emit::<$FORM, $STREAM>(
                    upv,
                    downv,
                    left,
                    right,
                    cells,
                    dst.add(index),
                    scale,
                    nscale,
                );
            }
            index += 8;
        }
        if index < width {
            let n = width - index;
            unsafe {
                if $warm {
                    prefetch_lines(center.add(index), n, ahead);
                }
                if $warm {
                    prefetch_lines(up.add(index), n, ahead);
                }
                if $warm {
                    prefetch_lines(down.add(index), n, ahead);
                }
            }
            let mut up_pad = [0.0f64; 8];
            let mut down_pad = [0.0f64; 8];
            let mut cell_pad = [0.0f64; 8];
            let mut left_pad = [0.0f64; 8];
            let mut right_pad = [0.0f64; 8];
            for lane in 0..n {
                let at = index + lane;
                up_pad[lane] = unsafe { *up.add(at) };
                down_pad[lane] = unsafe { *down.add(at) };
                cell_pad[lane] = unsafe { *center.add(at) };
                left_pad[lane] = if at == 0 {
                    left_halo
                } else {
                    unsafe { *center.add(at - 1) }
                };
                right_pad[lane] = if at + 1 == width {
                    right_halo
                } else {
                    unsafe { *center.add(at + 1) }
                };
            }
            let mask = (1u8 << u32::try_from(n).unwrap_or(0)) - 1;
            // Safety: the pads hold `n` lanes and the store covers only those lanes.
            unsafe {
                let upv = _mm512_maskz_loadu_pd(mask, up_pad.as_ptr());
                let downv = _mm512_maskz_loadu_pd(mask, down_pad.as_ptr());
                let left = _mm512_maskz_loadu_pd(mask, left_pad.as_ptr());
                let cells = _mm512_maskz_loadu_pd(mask, cell_pad.as_ptr());
                let right = _mm512_maskz_loadu_pd(mask, right_pad.as_ptr());
                let value = brick_combine_c::<$FORM>(upv, downv, left, right, cells, scale, nscale);
                _mm512_mask_storeu_pd(dst.add(index), mask, value);
            }
        }
    }};
}

/// One 2D brick row on AVX-512, including both carried end faces.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn brick_span_c<const FORM: u8, const STREAM: bool, const WARM: bool>(
    up: *const f64,
    down: *const f64,
    center: *const f64,
    dst: *mut f64,
    width: usize,
    left_halo: f64,
    right_halo: f64,
    ahead: usize,
) {
    brick_span_body!(
        FORM, STREAM, up, down, center, dst, width, left_halo, right_halo, ahead, WARM
    );
}

/// Pick the monomorphized row body.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn brick_span_dispatch(
    stream: bool,
    up: *const f64,
    down: *const f64,
    center: *const f64,
    dst: *mut f64,
    width: usize,
    left_halo: f64,
    right_halo: f64,
    ahead: usize,
) {
    if stream {
        unsafe {
            if ahead == 0 {
                brick_span_c::<0, true, false>(
                    up, down, center, dst, width, left_halo, right_halo, ahead,
                );
            } else {
                brick_span_c::<0, true, true>(
                    up, down, center, dst, width, left_halo, right_halo, ahead,
                );
            }
        }
    } else {
        unsafe {
            if ahead == 0 {
                brick_span_c::<0, false, false>(
                    up, down, center, dst, width, left_halo, right_halo, ahead,
                );
            } else {
                brick_span_c::<0, false, true>(
                    up, down, center, dst, width, left_halo, right_halo, ahead,
                );
            }
        }
    }
}

/// Every in-grid row of one 2D tile, as one AVX-512 brick.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn brick_tile_c<const FORM: u8, const STREAM: bool, const WARM: bool>(
    center0: *const f64,
    output0: *mut f64,
    above: *const f64,
    below: *const f64,
    left0: *const f64,
    right0: *const f64,
    left_stride: usize,
    right_stride: usize,
    height: usize,
    width: usize,
    stride: usize,
    ahead: usize,
) {
    let mut iy = 0usize;
    while iy < height {
        let center = unsafe { center0.add(iy * stride) };
        let dst = unsafe { output0.add(iy * stride) };
        let up = if iy == 0 {
            above
        } else {
            unsafe { center.sub(stride) }
        };
        let down = if iy + 1 == height {
            below
        } else {
            unsafe { center.add(stride) }
        };
        let left = unsafe { *left0.add(iy * left_stride) };
        let right = unsafe { *right0.add(iy * right_stride) };
        brick_span_body!(
            FORM, STREAM, up, down, center, dst, width, left, right, ahead, WARM
        );
        iy += 1;
    }
}

/// Pick the monomorphized tile body.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn brick_tile_dispatch(
    stream: bool,
    center0: *const f64,
    output0: *mut f64,
    above: *const f64,
    below: *const f64,
    left0: *const f64,
    right0: *const f64,
    left_stride: usize,
    right_stride: usize,
    height: usize,
    width: usize,
    stride: usize,
    ahead: usize,
) {
    if stream {
        unsafe {
            if ahead == 0 {
                brick_tile_c::<0, true, false>(
                    center0,
                    output0,
                    above,
                    below,
                    left0,
                    right0,
                    left_stride,
                    right_stride,
                    height,
                    width,
                    stride,
                    ahead,
                );
            } else {
                brick_tile_c::<0, true, true>(
                    center0,
                    output0,
                    above,
                    below,
                    left0,
                    right0,
                    left_stride,
                    right_stride,
                    height,
                    width,
                    stride,
                    ahead,
                );
            }
        }
    } else {
        unsafe {
            if ahead == 0 {
                brick_tile_c::<0, false, false>(
                    center0,
                    output0,
                    above,
                    below,
                    left0,
                    right0,
                    left_stride,
                    right_stride,
                    height,
                    width,
                    stride,
                    ahead,
                );
            } else {
                brick_tile_c::<0, false, true>(
                    center0,
                    output0,
                    above,
                    below,
                    left0,
                    right0,
                    left_stride,
                    right_stride,
                    height,
                    width,
                    stride,
                    ahead,
                );
            }
        }
    }
}

/// One 2D blocked tile.
fn brick_tile_2d(
    gr: &Grid,
    input: *const f64,
    output: *mut f64,
    origin: [usize; 3],
    len: [usize; 3],
    boundary: Boundary,
    first: usize,
    last: usize,
    form: Form,
    lanes: Lanes,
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
    let scalar_stride = gr.tile[1] * gr.step;
    for comp in 0..brick_components(gr) {
        let start = [y0, x0, 0];
        let above = face_ptr(gr, input, start, 0, false, boundary, comp);
        let mut bottom = start;
        bottom[0] = y0 + height - 1;
        let below = face_ptr(gr, input, bottom, 0, true, boundary, comp);
        let left_col = face_ptr(gr, input, start, 1, false, boundary, comp);
        let mut right_cell = start;
        right_cell[1] = x0 + width - 1;
        let right_col = face_ptr(gr, input, right_cell, 1, true, boundary, comp);
        let center0 = unsafe { input.add(rect_scalar(gr, start, comp)) };
        #[cfg(target_arch = "x86_64")]
        if gr.step == 1 && form == Form::Ordered && matches!(lanes, Lanes::Avx512) {
            let row_cells = gr.tile[1];
            let start_storage = rect_storage(gr, start);
            let last_storage = start_storage + (height - 1) * row_cells;
            if start_storage >= first && last_storage.saturating_add(width) <= last {
                let scalar0 = rect_scalar(gr, start, comp);
                let (left_ptr, left_stride) = match left_col {
                    Some(ptr) => (ptr, scalar_stride),
                    None => (zeros, 0),
                };
                let (right_ptr, right_stride) = match right_col {
                    Some(ptr) => (ptr, scalar_stride),
                    None => (zeros, 0),
                };
                // Safety: this host lane set includes AVX-512F, and the tile rows are contiguous.
                unsafe {
                    brick_tile_dispatch(
                        stream,
                        center0,
                        output.add(scalar0),
                        above.unwrap_or(zeros),
                        below.unwrap_or(zeros),
                        left_ptr,
                        right_ptr,
                        left_stride,
                        right_stride,
                        height,
                        width,
                        scalar_stride,
                        ahead,
                    );
                }
                continue;
            }
        }
        for iy in 0..height {
            let center = unsafe { center0.add(iy * scalar_stride) };
            let up = if iy == 0 {
                above
            } else {
                Some(unsafe { center.sub(scalar_stride) })
            };
            let down = if iy + 1 == height {
                below
            } else {
                Some(unsafe { center.add(scalar_stride) })
            };
            let left = face_scalar(left_col, iy, scalar_stride);
            let right = face_scalar(right_col, iy, scalar_stride);
            #[cfg(target_arch = "x86_64")]
            if gr.step == 1 && form == Form::Ordered && matches!(lanes, Lanes::Avx512) {
                let up_ptr = up.unwrap_or(zeros);
                let down_ptr = down.unwrap_or(zeros);
                let storage = rect_storage(gr, {
                    let mut cell = start;
                    cell[0] = y0 + iy;
                    cell
                });
                let scalar0 = rect_scalar(
                    gr,
                    {
                        let mut cell = start;
                        cell[0] = y0 + iy;
                        cell
                    },
                    comp,
                );
                let row_end = storage.saturating_add(width);
                let direct = storage >= first && row_end <= last;
                if direct {
                    // Safety: this host lane set includes AVX-512F, and the row is contiguous.
                    unsafe {
                        brick_span_dispatch(
                            stream,
                            up_ptr,
                            down_ptr,
                            center,
                            output.add(scalar0),
                            width,
                            left,
                            right,
                            ahead,
                        );
                    }
                } else {
                    unsafe {
                        brick_span_dispatch(
                            false,
                            up_ptr,
                            down_ptr,
                            center,
                            staged_out.as_mut_ptr(),
                            width,
                            left,
                            right,
                            ahead,
                        );
                    }
                    let mut cell = start;
                    cell[0] = y0 + iy;
                    store_brick_row(
                        staged_out.as_ptr(),
                        gr,
                        output,
                        cell,
                        width,
                        comp,
                        first,
                        last,
                        stream,
                        lanes,
                    );
                }
                continue;
            }
            let result = run_brick_line(
                staged_in,
                staged_out,
                &[up, down],
                center,
                left,
                right,
                width,
                gr.step,
                form,
                lanes,
                ahead,
            );
            let mut cell = start;
            cell[0] = y0 + iy;
            store_brick_row(
                result, gr, output, cell, width, comp, first, last, stream, lanes,
            );
        }
    }
}

/// One 3D blocked tile.
fn brick_tile_3d(
    gr: &Grid,
    input: *const f64,
    output: *mut f64,
    origin: [usize; 3],
    len: [usize; 3],
    boundary: Boundary,
    first: usize,
    last: usize,
    form: Form,
    lanes: Lanes,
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
    let scalar_row = gr.tile[2] * gr.step;
    let scalar_plane = gr.tile[1] * gr.tile[2] * gr.step;
    for comp in 0..brick_components(gr) {
        let start = [z0, y0, x0];
        let z_minus = face_ptr(gr, input, start, 0, false, boundary, comp);
        let mut z_last = start;
        z_last[0] = z0 + depth - 1;
        let z_plus = face_ptr(gr, input, z_last, 0, true, boundary, comp);
        let y_minus = face_ptr(gr, input, start, 1, false, boundary, comp);
        let mut y_last = start;
        y_last[1] = y0 + height - 1;
        let y_plus = face_ptr(gr, input, y_last, 1, true, boundary, comp);
        let left_col = face_ptr(gr, input, start, 2, false, boundary, comp);
        let mut right_cell = start;
        right_cell[2] = x0 + width - 1;
        let right_col = face_ptr(gr, input, right_cell, 2, true, boundary, comp);
        let center0 = unsafe { input.add(rect_scalar(gr, start, comp)) };
        for iz in 0..depth {
            for iy in 0..height {
                let center = unsafe { center0.add(iz * scalar_plane + iy * scalar_row) };
                let zm = if iz == 0 {
                    face_at(z_minus, iy, scalar_row)
                } else {
                    Some(unsafe { center.sub(scalar_plane) })
                };
                let zp = if iz + 1 == depth {
                    face_at(z_plus, iy, scalar_row)
                } else {
                    Some(unsafe { center.add(scalar_plane) })
                };
                let ym = if iy == 0 {
                    face_at(y_minus, iz, scalar_plane)
                } else {
                    Some(unsafe { center.sub(scalar_row) })
                };
                let yp = if iy + 1 == height {
                    face_at(y_plus, iz, scalar_plane)
                } else {
                    Some(unsafe { center.add(scalar_row) })
                };
                let left = match left_col {
                    Some(ptr) => unsafe { *ptr.add(iz * scalar_plane + iy * scalar_row) },
                    None => 0.0,
                };
                let right = match right_col {
                    Some(ptr) => unsafe { *ptr.add(iz * scalar_plane + iy * scalar_row) },
                    None => 0.0,
                };
                let result = run_brick_line(
                    staged_in,
                    staged_out,
                    &[zm, zp, ym, yp],
                    center,
                    left,
                    right,
                    width,
                    gr.step,
                    form,
                    lanes,
                    ahead,
                );
                let mut cell = start;
                cell[0] = z0 + iz;
                cell[1] = y0 + iy;
                store_brick_row(
                    result, gr, output, cell, width, comp, first, last, stream, lanes,
                );
            }
        }
    }
}

/// Blocked tiles that meet storage cells `[first, last)`.
///
/// Each tile is one brick.
/// The slow-axis faces and the fast-axis end cells are carried into that brick,
/// so both ends of a tile line use the same SIMD body as the interior.
fn brick_range(
    g: &GridLayout,
    input: &[f64],
    output: *mut f64,
    boundary: Boundary,
    first: usize,
    last: usize,
    form: Form,
    lanes: Lanes,
    ahead: usize,
    stream: bool,
) {
    let gr = grid_of(g);
    let mut tile_cells = 1usize;
    for &tile in gr.tile.iter().take(gr.dim) {
        tile_cells *= tile;
    }
    if tile_cells == 0 || first >= last {
        zero_padding(g, output, first, last);
        return;
    }
    let max_width = gr.tile[gr.dim - 1].max(1);
    let slots = if gr.dim == 3 { 5 } else { 3 };
    let cap = slots * (max_width + 2) + 16;
    let mut staged_in = alloc::vec![0.0; cap];
    let mut staged_out = alloc::vec![0.0; cap];
    let zeros = alloc::vec![0.0; max_width + 16];
    let input_ptr = input.as_ptr();
    let block0 = first / tile_cells;
    let block1 = (last - 1) / tile_cells;
    let mut block = block0;
    while block <= block1 {
        let origin = blocked_origin(&gr, block);
        let inside = (0..gr.dim).all(|axis| origin[axis] < gr.extent[axis]);
        if inside {
            let mut len = [0usize; 3];
            for axis in 0..gr.dim {
                len[axis] = gr.tile[axis].min(gr.extent[axis] - origin[axis]);
            }
            if gr.dim == 2 {
                brick_tile_2d(
                    &gr,
                    input_ptr,
                    output,
                    origin,
                    len,
                    boundary,
                    first,
                    last,
                    form,
                    lanes,
                    ahead,
                    stream,
                    &mut staged_in,
                    &mut staged_out,
                    zeros.as_ptr(),
                );
            } else {
                brick_tile_3d(
                    &gr,
                    input_ptr,
                    output,
                    origin,
                    len,
                    boundary,
                    first,
                    last,
                    form,
                    lanes,
                    ahead,
                    stream,
                    &mut staged_in,
                    &mut staged_out,
                );
            }
        }
        block += 1;
    }
    zero_padding(g, output, first, last);
    if stream {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::x86_64::_mm_sfence();
        }
    }
}

/// Face-neighbor stencil on storage cells [first, last).
fn stencil_cells(
    g: &GridLayout,
    prep: Option<&Prepared>,
    input: &[f64],
    output: *mut f64,
    boundary: Boundary,
    first: usize,
    last: usize,
    opts: StencilOptions,
    lanes: Lanes,
) {
    let form = form_of(opts.body);
    let ahead = opts.ahead();
    let stream = opts.memory == StencilMemory::Streaming;
    match g.order {
        GridOrder::Blocked if opts.body == StencilBody::Brick => {
            brick_range(
                g, input, output, boundary, first, last, form, lanes, ahead, stream,
            );
        }
        GridOrder::RowMajor | GridOrder::Blocked => {
            rect_range(
                g,
                input,
                output,
                boundary,
                first,
                last,
                form,
                lanes,
                ahead,
                stream,
                line_mode(opts.body),
            );
        }
        GridOrder::Morton | GridOrder::Hilbert | GridOrder::Peano => {
            if let Some(p) = prep {
                runs_range(g, p, input, output, first, last, form, lanes, ahead, false);
            } else {
                curve_range(g, input, output, boundary, first, last, form, lanes, ahead);
            }
        }
    }
}

/// Earlier decode body on storage cells [first, last).
fn decode_range(
    g: &GridLayout,
    input: &[f64],
    output: *mut f64,
    boundary: Boundary,
    first: usize,
    last: usize,
) {
    for d in first..last {
        for comp in 0..g.vector.components() {
            let here = g.slot(d as u64, comp);
            store_at(
                output,
                here,
                g.stencil_value(input, d as u64, comp, boundary),
            );
        }
    }
}

/// Run one storage-cell range with the chosen body.
pub(super) fn stencil_span(
    g: &GridLayout,
    prep: Option<&Prepared>,
    input: &[f64],
    output: *mut f64,
    boundary: Boundary,
    first: usize,
    last: usize,
    opts: StencilOptions,
) {
    if first >= last {
        return;
    }
    let lanes = lanes(opts.body);
    if opts.body == StencilBody::Decode {
        decode_range(g, input, output, boundary, first, last);
        return;
    }
    if opts.body.needs_table()
        && let Some(p) = prep
    {
        if matches!(g.order, GridOrder::RowMajor | GridOrder::Blocked) {
            if opts.body == StencilBody::Table {
                table_range(
                    g,
                    p,
                    input,
                    output,
                    first,
                    last,
                    form_of(opts.body),
                    opts.ahead(),
                );
            } else {
                runs_range(
                    g,
                    p,
                    input,
                    output,
                    first,
                    last,
                    form_of(opts.body),
                    lanes,
                    opts.ahead(),
                    opts.body == StencilBody::Contig,
                );
            }
        } else if opts.body == StencilBody::Table {
            table_range(
                g,
                p,
                input,
                output,
                first,
                last,
                form_of(opts.body),
                opts.ahead(),
            );
        } else {
            runs_range(
                g,
                p,
                input,
                output,
                first,
                last,
                form_of(opts.body),
                lanes,
                opts.ahead(),
                opts.body == StencilBody::Contig,
            );
        }
        return;
    }
    stencil_cells(g, prep, input, output, boundary, first, last, opts, lanes);
}

/// Raw output pointer shared by disjoint parallel chunks.
#[cfg(all(feature = "par", not(target_arch = "wasm32")))]
#[derive(Clone, Copy)]
struct OutPtr(*mut f64);

// Safety: each parallel chunk writes disjoint cells.
#[cfg(all(feature = "par", not(target_arch = "wasm32")))]
unsafe impl Send for OutPtr {}
#[cfg(all(feature = "par", not(target_arch = "wasm32")))]
unsafe impl Sync for OutPtr {}

/// Storage cells per parallel chunk.
///
/// A chunk visits only its own lines.
/// A row-major chunk visits only the rows in its range.
/// A row-major chunk of zero grows to about four tasks per thread.
/// An explicit row-major chunk size is kept.
/// A blocked chunk grows to whole lines, with about eight chunks per worker.
#[cfg(all(feature = "par", not(target_arch = "wasm32")))]
fn parallel_chunk(g: &GridLayout, cells: usize, opts: StencilOptions) -> usize {
    let chunk = opts.chunk().max(1);
    let workers = rayon::current_num_threads().max(1);
    if g.order == GridOrder::RowMajor {
        if opts.chunk_cells == 0 {
            let tasks = workers.saturating_mul(4).max(1);
            return chunk.max(cells.div_ceil(tasks)).max(1);
        }
        return chunk;
    }
    if g.order != GridOrder::Blocked {
        return chunk;
    }
    let gr = grid_of(g);
    let line = gr.tile[gr.dim - 1].max(1);
    let target = cells / workers.saturating_mul(8).max(1);
    let want = chunk.max(line).max(target.max(1));
    let lines = want.div_ceil(line);
    lines.saturating_mul(line).max(1)
}

fn cache_l2() -> usize {
    #[cfg(feature = "std")]
    {
        crate::HardwareTopology::detect().l2_bytes_nonzero()
    }
    #[cfg(not(feature = "std"))]
    {
        crate::HardwareTopology::compile_time_default().l2_bytes_nonzero()
    }
}

fn wrap_index(i: isize, n: usize) -> usize {
    i.rem_euclid(n as isize) as usize
}

/// Rows of one periodic slab, not counting the halo.
fn slab_height(width: usize, steps: usize) -> usize {
    let width = width.max(1);
    let local = (cache_l2() / 16 / width).max(steps.saturating_mul(2).saturating_add(1));
    local.saturating_sub(steps.saturating_mul(2)).max(1)
}

fn dense_plane(height: usize, width: usize) -> Grid {
    Grid {
        dim: 2,
        extent: [height, width, 1],
        padded: [height, width, 1],
        tile: [height, width, 1],
        step: 1,
        comps: 1,
        soa: 0,
        order: GridOrder::RowMajor,
    }
}

/// One periodic row of a dense slab. `r` is at least 1 and not the last row.
fn periodic_row(r: usize, width: usize) -> Line {
    let base = r * width;
    Line {
        base,
        width,
        step: 1,
        outer: [base - width, base + width, OUTSIDE, OUTSIDE],
        outer_faces: 2,
        left_end: base + width - 1,
        right_end: base,
    }
}

#[allow(clippy::needless_range_loop)]
fn load_logical_row(g: &GridLayout, buf: &[f64], y: usize, comp: usize, dst: &mut [f64]) {
    let width = dst.len();
    if g.order == GridOrder::RowMajor && g.vector != VectorLayout::AoS {
        let Some(d) = g.index([y as u64, 0, 0]) else {
            return;
        };
        let start = g.slot(d, comp);
        dst.copy_from_slice(&buf[start..start + width]);
        return;
    }
    for x in 0..width {
        if let Some(d) = g.index([y as u64, x as u64, 0]) {
            dst[x] = buf[g.slot(d, comp)];
        }
    }
}

#[allow(clippy::needless_range_loop)]
fn store_logical_row(g: &GridLayout, output: *mut f64, y: usize, comp: usize, src: &[f64]) {
    let width = src.len();
    if g.order == GridOrder::RowMajor && g.vector != VectorLayout::AoS {
        let Some(d) = g.index([y as u64, 0, 0]) else {
            return;
        };
        let start = g.slot(d, comp);
        // The row is inside the output and does not overlap `src`.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), output.add(start), width);
        }
        return;
    }
    for x in 0..width {
        if let Some(d) = g.index([y as u64, x as u64, 0]) {
            store_at(output, g.slot(d, comp), src[x]);
        }
    }
}

/// `k` ordered steps of one periodic plane, with a halo of `k` rows.
///
/// Each step updates a band one row thinner than the band before it.
/// The rows kept at the end match `k` calls of the one-step body.
fn evolve_window(
    input: &[f64],
    output: *mut f64,
    g: &GridLayout,
    comp: usize,
    y0: usize,
    rows: usize,
    height: usize,
    width: usize,
    steps: usize,
    form: Form,
    lanes: Lanes,
    ahead: usize,
    stream: bool,
    mode: LineMode,
) {
    let local_h = rows + steps * 2;
    let mut a = vec![0.0_f64; local_h * width];
    let mut b = vec![0.0_f64; local_h * width];
    for i in 0..local_h {
        let y = wrap_index(y0 as isize + i as isize - steps as isize, height);
        load_logical_row(g, input, y, comp, &mut a[i * width..(i + 1) * width]);
    }
    let plane = dense_plane(local_h, width);
    let mut src_a = true;
    for s in 1..=steps {
        let r0 = s;
        let r1 = local_h - s;
        if src_a {
            step_band(
                &a, &mut b, r0, r1, width, &plane, form, lanes, ahead, stream, mode,
            );
        } else {
            step_band(
                &b, &mut a, r0, r1, width, &plane, form, lanes, ahead, stream, mode,
            );
        }
        src_a = !src_a;
    }
    let result = if src_a { &a } else { &b };
    for i in 0..rows {
        let local = steps + i;
        store_logical_row(
            g,
            output,
            y0 + i,
            comp,
            &result[local * width..(local + 1) * width],
        );
    }
}

fn step_band(
    src: &[f64],
    dst: &mut [f64],
    r0: usize,
    r1: usize,
    width: usize,
    plane: &Grid,
    form: Form,
    lanes: Lanes,
    ahead: usize,
    stream: bool,
    mode: LineMode,
) {
    let last = src.len();
    for r in r0..r1 {
        let line = periodic_row(r, width);
        clipped_line(
            src,
            dst.as_mut_ptr(),
            &line,
            0,
            last,
            form,
            lanes,
            ahead,
            stream,
            plane,
            mode,
        );
    }
}

fn buffers_alias(input: &[f64], output: *mut f64) -> bool {
    let a0 = input.as_ptr() as usize;
    let b0 = output as usize;
    let a1 = a0.saturating_add(input.len().saturating_mul(8));
    let b1 = b0.saturating_add(input.len().saturating_mul(8));
    a0 < b1 && b0 < a1
}

/// Several steps on a periodic row-major plane, from the original input.
///
/// A blocked slab gathers each logical row, so a blocked grid repeats the
/// one-step body instead. Returns false when this grid should do that.
fn temporal_periodic(
    g: &GridLayout,
    input: &[f64],
    output: *mut f64,
    boundary: Boundary,
    opts: StencilOptions,
) -> bool {
    if g.dim != 2
        || boundary != Boundary::Periodic
        || !opts.body.keeps_bits()
        || buffers_alias(input, output)
        || g.order != GridOrder::RowMajor
    {
        return false;
    }
    let height = g.extent[0] as usize;
    let width = g.extent[1] as usize;
    let steps = opts.steps as usize;
    if width == 0 || height == 0 || steps < 2 {
        return false;
    }
    let form = form_of(opts.body);
    let lanes = lanes(opts.body);
    let mode = line_mode(opts.body);
    let ahead = opts.ahead();
    let stream = opts.memory == StencilMemory::Streaming;
    let slab = slab_height(width, steps);
    let comps = g.vector.components();
    for comp in 0..comps {
        let mut ranges = Vec::new();
        let mut y = 0usize;
        while y < height {
            let rows = slab.min(height - y);
            ranges.push((y, rows));
            y += rows;
        }
        #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
        if opts.parallel(input.len()) {
            use rayon::prelude::*;
            let out = OutPtr(output);
            ranges.into_par_iter().for_each(|(y0, rows)| {
                #[allow(clippy::redundant_locals)]
                let out = out;
                evolve_window(
                    input, out.0, g, comp, y0, rows, height, width, steps, form, lanes, ahead,
                    stream, mode,
                );
            });
            continue;
        }
        for (y0, rows) in ranges {
            evolve_window(
                input, output, g, comp, y0, rows, height, width, steps, form, lanes, ahead, stream,
                mode,
            );
        }
    }
    if g.order == GridOrder::Blocked {
        zero_padding(g, output, 0, g.cells as usize);
    }
    true
}

/// `steps` calls of the one-step body.
fn ping_pong(
    g: &GridLayout,
    prep: Option<&Prepared>,
    input: &[f64],
    output: *mut f64,
    boundary: Boundary,
    opts: StencilOptions,
) -> bool {
    let mut cur = input.to_vec();
    let mut nxt = vec![0.0_f64; input.len()];
    let mut once = opts;
    once.steps = 0;
    let steps = opts.steps.max(1) as usize;
    for _ in 1..steps {
        if !stencil_all(g, prep, &cur, nxt.as_mut_ptr(), boundary, once) {
            return false;
        }
        core::mem::swap(&mut cur, &mut nxt);
    }
    stencil_all(g, prep, &cur, output, boundary, once)
}

/// Whole-grid stencil.
pub(super) fn stencil_all(
    g: &GridLayout,
    prep: Option<&Prepared>,
    input: &[f64],
    output: *mut f64,
    boundary: Boundary,
    opts: StencilOptions,
) -> bool {
    if opts.steps > MAX_STENCIL_STEPS {
        return false;
    }
    if opts.steps > 1 {
        // A row-major grid of at least 4096 by 4096 steps inside a copied tile.
        // Smaller grids, and a blocked grid, repeat the one-step body.
        let tile_grid = g.order == GridOrder::RowMajor && g.cells() >= 16_777_216;
        if tile_grid && stencil_step::multi_step(g, input, output, boundary, opts) {
            return true;
        }
        if temporal_periodic(g, input, output, boundary, opts) {
            return true;
        }
        // A blocked grid or a curve of bricks keeps several steps in one tile.
        if (g.order == GridOrder::Blocked || g.curve_bricks())
            && brick_step::try_steps(g, input, output, boundary, opts)
        {
            return true;
        }
        return ping_pong(g, prep, input, output, boundary, opts);
    }
    if g.curve_bricks() && opts.body != StencilBody::Decode && !opts.body.needs_table() {
        return curve::curve_brick_all(g, input, output, boundary, opts);
    }
    let cells = g.cells as usize;
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    if opts.parallel(input.len()) {
        use rayon::prelude::*;
        let chunk = parallel_chunk(g, cells, opts);
        let out = OutPtr(output);
        let chunks = cells.div_ceil(chunk);
        (0..chunks).into_par_iter().for_each(|k| {
            let first = k * chunk;
            let last = (first + chunk).min(cells);
            // Copy the wrapper so the closure sends `OutPtr`, not `*mut f64`.
            #[allow(clippy::redundant_locals)]
            let out = out;
            stencil_span(g, prep, input, out.0, boundary, first, last, opts);
        });
        return true;
    }
    stencil_span(g, prep, input, output, boundary, 0, cells, opts);
    true
}

/// Prepared table of a grid, built on this call.
pub(super) fn prepared_table(g: &GridLayout, boundary: Boundary) -> Option<Prepared> {
    prepare(g, boundary)
}

/// Cells at or below which a reused table is kept for a later call.
const PREPARED_CACHE_CELLS: u64 = 1_000_000;
/// Tables kept at once. The oldest entry leaves when the cache is full.
const PREPARED_CACHE_SLOTS: usize = 4;

type CacheEntries = Vec<(GridLayout, Boundary, alloc::sync::Arc<Prepared>)>;

/// Spin lock that holds the reuse cache without `std`.
#[cfg(not(feature = "std"))]
struct CacheLock {
    held: core::sync::atomic::AtomicBool,
    entries: core::cell::UnsafeCell<CacheEntries>,
}

// Safety: the entries are reached only while `held` is taken.
#[cfg(not(feature = "std"))]
unsafe impl Sync for CacheLock {}

/// Guard that releases the spin lock when it drops.
#[cfg(not(feature = "std"))]
struct CacheGuard(&'static CacheLock);

#[cfg(not(feature = "std"))]
impl CacheLock {
    const fn new() -> Self {
        Self {
            held: core::sync::atomic::AtomicBool::new(false),
            entries: core::cell::UnsafeCell::new(Vec::new()),
        }
    }

    fn lock(&'static self) -> CacheGuard {
        use core::sync::atomic::Ordering;
        while self
            .held
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        CacheGuard(self)
    }
}

#[cfg(not(feature = "std"))]
impl core::ops::Deref for CacheGuard {
    type Target = CacheEntries;
    fn deref(&self) -> &CacheEntries {
        // Safety: this guard holds the lock.
        unsafe { &*self.0.entries.get() }
    }
}

#[cfg(not(feature = "std"))]
impl core::ops::DerefMut for CacheGuard {
    fn deref_mut(&mut self) -> &mut CacheEntries {
        // Safety: this guard holds the lock.
        unsafe { &mut *self.0.entries.get() }
    }
}

#[cfg(not(feature = "std"))]
impl Drop for CacheGuard {
    fn drop(&mut self) {
        self.0
            .held
            .store(false, core::sync::atomic::Ordering::Release);
    }
}

#[cfg(feature = "std")]
fn prepared_cache() -> &'static std::sync::Mutex<CacheEntries> {
    static CACHE: std::sync::Mutex<CacheEntries> = std::sync::Mutex::new(Vec::new());
    &CACHE
}

#[cfg(not(feature = "std"))]
fn prepared_cache() -> &'static CacheLock {
    static CACHE: CacheLock = CacheLock::new();
    &CACHE
}

fn cache_lock() -> impl core::ops::DerefMut<Target = CacheEntries> {
    #[cfg(feature = "std")]
    {
        prepared_cache()
            .lock()
            .unwrap_or_else(|err| err.into_inner())
    }
    #[cfg(not(feature = "std"))]
    {
        prepared_cache().lock()
    }
}

fn prepared_cache_get(g: &GridLayout, boundary: Boundary) -> Option<alloc::sync::Arc<Prepared>> {
    let guard = cache_lock();
    guard
        .iter()
        .find(|(layout, bound, _)| layout == g && *bound == boundary)
        .map(|(_, _, table)| alloc::sync::Arc::clone(table))
}

fn prepared_cache_put(g: &GridLayout, boundary: Boundary, table: alloc::sync::Arc<Prepared>) {
    let mut guard = cache_lock();
    if guard
        .iter()
        .any(|(layout, bound, _)| layout == g && *bound == boundary)
    {
        return;
    }
    if guard.len() >= PREPARED_CACHE_SLOTS {
        guard.remove(0);
    }
    guard.push((*g, boundary, table));
}

/// Prepared table for a reuse request.
///
/// A grid of at most one million cells reuses the table on a later call.
/// A larger grid builds a new table.
pub(super) fn prepared_reused(
    g: &GridLayout,
    boundary: Boundary,
) -> Option<alloc::sync::Arc<Prepared>> {
    if g.cells() <= PREPARED_CACHE_CELLS
        && let Some(hit) = prepared_cache_get(g, boundary)
    {
        return Some(hit);
    }
    let built = alloc::sync::Arc::new(prepare(g, boundary)?);
    if g.cells() <= PREPARED_CACHE_CELLS {
        prepared_cache_put(g, boundary, alloc::sync::Arc::clone(&built));
    }
    Some(built)
}

/// Whether the chosen body reads the prepared table.
pub(super) fn wants_table(opts: StencilOptions) -> bool {
    opts.body.needs_table()
}

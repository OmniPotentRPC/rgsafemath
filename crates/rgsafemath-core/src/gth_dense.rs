// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Zero-allocation dense subtraction-free Grassmann-Taksar-Heyman (GTH) and
//! symmetric conductance `LDL^T` frontal elimination kernels.
//!
//! Both factorizations form no subtraction: every pivot is a compensated sum
//! of nonnegative outgoing rates or conductances to states not yet eliminated,
//! and every Schur complement update is a nonnegative matrix product. Relative
//! errors stay bounded independently of rate stiffness across hundreds of
//! decades (Grassmann, Taksar and Heyman 1985, Oper. Res. 33, 1107;
//! O'Leary and Wu 1996, SIAM J. Matrix Anal. Appl. 17, 470).
//!
//! Two factor layouts are provided:
//!
//! - **Nonsymmetric GTH (`(I - L)(S - U)`):** [`gth_eliminate_front`] eliminates
//!   `p` pivots with `c` border states and `cols` outgoing/RHS columns (`out_cols`
//!   rate columns entering pivots plus `cols - out_cols` right-hand-side columns).
//! - **Symmetric conductance GTH (`(I - L) D (I - L)^T`):**
//!   [`gth_sym_eliminate_front`] exploits detailed-balance symmetry `C = C^T >= 0`
//!   storing only the strict lower triangle `i > j`, halving memory and FLOPs via
//!   a strict lower-triangle weighted symmetric rank-`k` update
//!   `C_22 += W_21 D_11^{-1} W_21^T` with `W_21 = C_21 (I - L_11)^{-T}`.
//!
//! All dense microkernels dispatch through [`crate::lanes::dispatch`] over
//! [`Eight`] and [`Four`] using fixed `t = 0..k` fused multiply-add order, so
//! results are bit-for-bit identical across AVX-512F, AVX2+FMA, NEON, scalar
//! builds, cache tile sizes, and thread counts.
//!
//! Four-lane and eight-lane AoSoA SIMD-batched variants
//! (`gth_eliminate_batched_{4,8}`, `gth_sym_eliminate_batched_{4,8}`,
//! `gth_solve_batched_{4,8}`, `gth_sym_solve_batched_{4,8}`) eliminate and
//! solve independent fronts in lockstep for leaf fronts, parameter sweeps, and
//! posterior draws.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;

use crate::cert::Interval;
use crate::eft::{add_slice_sum2, dot2, fma_f64, two_sum};
use crate::elem::one_minus_sum;
use crate::hwtopo::HardwareTopology;
use crate::lanes::batched::{
    TriDiag, TriSign, TriTrans, TriUpLo, TrsmError, TrsmWork, sum_nonneg,
    trsm_dot2_batched_4_colmajor_with_work, trsm_dot2_batched_8_colmajor_with_work,
    trsm_dot2_colmajor_with_work,
};
use crate::lanes::sum::Acc;
use crate::lanes::{Eight, Four, Job, Job4, Lanes, dispatch, dispatch4};
use crate::outward::{add_down, add_up, div_up, mul_up, sub_down, sub_up};
use crate::repro::{ReproAcc, repro_sum};
use crate::siam::{frexp_exp, ldexp_f64};

/// Default minimum acceptable pivot (`2^-960`).
///
/// Below this share of a power-of-two equilibrated row, subnormal rounding
/// (`2^-1074`) can reach the pivot.
pub const GTH_DEFAULT_MIN_PIVOT: f64 = f64::from_bits(63u64 << 52);

/// Canonical diagonal block size for reproducible cross-host rounding counts.
pub const GTH_CANONICAL_BLOCK: usize = 32;

/// Pure-NVRTC and NVCC device kernel source for subtraction-free batched GTH,
/// symmetric conductance `LDL^T`, compensated `Dot2` triangular solves,
/// right-looking cuBLAS panel factorization, and host-bit-identical CSR `Dot2`
/// residuals. Compile with `--fmad=false` to preserve exact IEEE-754 EFT
/// boundaries.
pub const CUDA_GTH_KERNELS_SRC: &str = include_str!("cuda/gth_kernels.cu");

/// Device entry-point names exported by [`CUDA_GTH_KERNELS_SRC`].
pub const CUDA_GTH_ENTRY_POINTS: &[&str] = &[
    "rgs_gth_elim_batched_f64",
    "rgs_gth_sym_elim_batched_f64",
    "rgs_trsm_dot2_batched_f64",
    "rgs_scale_inv_piv_batched_f64",
    "rgs_gth_validate_and_colsum_nonsym_f64",
    "rgs_gth_validate_and_colsum_sym_f64",
    "rgs_gth_panel_past_nonsym_f64",
    "rgs_gth_panel_past_sym_f64",
    "rgs_gth_panel_factor_nonsym_f64",
    "rgs_gth_panel_factor_sym_f64",
    "rgs_gth_sym_scale_panel_f64",
    "rgs_gth_apply_inv_l_panel_f64",
    "rgs_gth_zero_upper_f64",
    "rgs_csr_dot2_residual_f64",
    "rgs_csr_abs_times_f64",
];

/// Fronts with at most this many pivots bypass diagonal-block inversion and
/// eliminate directly one pivot at a time.
const FEW_PIVOTS: usize = 6;

/// Upper bound on the K-panel width inside `syrk_lower_diag` so its 4-column
/// scaled stack buffer fits comfortably in L1d (`256 * 4 * 8 = 8 KiB`).
const MAX_SYRK_KC: usize = 256;

/// Error returned by dense GTH factorization and solve kernels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GthError {
    /// Slice dimensions or strides are inconsistent with `(p, c, cols, out_cols)`.
    ShapeMismatch,
    /// An input rate, conductance, or right-hand side is NaN or infinite.
    NonFiniteInput,
    /// A rate or conductance input is strictly negative.
    NegativeInput,
    /// A pivot fell below the configured minimum or became non-positive.
    PivotTooSmall {
        index: usize,
        pivot: f64,
        min_pivot: f64,
    },
    /// A pivot overflowed the finite `f64` range.
    PivotOverflow { index: usize, pivot: f64 },
}

impl fmt::Display for GthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ShapeMismatch => write!(f, "GTH dense buffer shape mismatch"),
            Self::NonFiniteInput => write!(f, "GTH dense input contains NaN or infinity"),
            Self::NegativeInput => write!(f, "GTH dense rate or conductance input is negative"),
            Self::PivotTooSmall {
                index,
                pivot,
                min_pivot,
            } => write!(
                f,
                "GTH pivot {index} ({pivot:e}) is below minimum {min_pivot:e}"
            ),
            Self::PivotOverflow { index, pivot } => {
                write!(f, "GTH pivot {index} overflowed ({pivot:e})")
            }
        }
    }
}

impl core::error::Error for GthError {}

impl From<TrsmError> for GthError {
    fn from(err: TrsmError) -> Self {
        match err {
            TrsmError::Shape(_) => Self::ShapeMismatch,
            TrsmError::SingularPivot { row, value, .. } => {
                if !value.is_finite() {
                    Self::PivotOverflow {
                        index: row,
                        pivot: value,
                    }
                } else {
                    Self::PivotTooSmall {
                        index: row,
                        pivot: value,
                        min_pivot: 0.0,
                    }
                }
            }
        }
    }
}

/// Hardware-tuned blocking, parallel-strip, and pivot-guard configuration for
/// dense GTH frontal elimination.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GthConfig {
    /// Diagonal block size for recursive inversion (`>= 4`).
    pub block: usize,
    /// Column/row strip chunk for in-place triangular-inverse replacement (`>= 16`).
    pub strip: usize,
    /// Row cache tile for dense SIMD GEMM/SYRK (`>= 16`).
    pub mc: usize,
    /// Inner-dimension cache tile for dense SIMD GEMM/SYRK (`>= 16`, `<= 256`).
    pub kc: usize,
    /// Column cache tile for dense SIMD GEMM (`>= 16`).
    pub nc: usize,
    /// Minimum multiply-add count per parallel strip task.
    pub grain: usize,
    /// Maximum number of parallel strips spawned for one product.
    pub max_strips: usize,
    /// Minimum allowed pivot value (`GTH_DEFAULT_MIN_PIVOT` by default).
    pub min_pivot: f64,
    /// Allow intra-front parallelism when compiled with `par`.
    pub parallel: bool,
}

impl Default for GthConfig {
    fn default() -> Self {
        Self::for_host()
    }
}

impl GthConfig {
    /// Configuration derived from the detected host [`HardwareTopology`] and
    /// [`crate::tuned_profiles::CpuTunedProfile`].
    #[must_use]
    pub fn for_host() -> Self {
        #[cfg(feature = "std")]
        {
            Self::from_topology(HardwareTopology::detect_core())
        }
        #[cfg(not(feature = "std"))]
        {
            let topo = HardwareTopology::compile_time_default();
            Self::from_topology(&topo)
        }
    }

    /// Configuration derived from an explicit [`HardwareTopology`] snapshot.
    #[must_use]
    pub fn from_topology(topo: &HardwareTopology) -> Self {
        let profile = topo.runtime_cpu_profile();
        let l1d = topo.l1d_bytes;
        let l2 = topo.l2_bytes_nonzero();
        let block = if l1d > 0 && l1d < 24 * 1024 {
            16
        } else {
            GTH_CANONICAL_BLOCK
        };
        let kc = (profile.ozaki_kc as usize).clamp(64, MAX_SYRK_KC);
        let (mc, nc, strip) = if topo.has_avx512f && l2 >= 512 * 1024 {
            (256, 256, 256)
        } else if topo.has_avx2 || l2 >= 256 * 1024 {
            (128, 128, 128)
        } else {
            (64, 64, 128)
        };
        let max_strips = (topo.physical_cores.saturating_mul(2)).clamp(4, 32);
        Self {
            block,
            strip,
            mc,
            kc,
            nc,
            grain: 1 << 20,
            max_strips,
            min_pivot: GTH_DEFAULT_MIN_PIVOT,
            parallel: true,
        }
    }

    /// Fixed cross-host canonical configuration (`block = 32`, `strip = 128`,
    /// `max_strips = 16`, `grain = 1 << 20`).
    #[must_use]
    pub const fn canonical() -> Self {
        Self {
            block: GTH_CANONICAL_BLOCK,
            strip: 128,
            mc: 128,
            kc: 128,
            nc: 128,
            grain: 1 << 20,
            max_strips: 16,
            min_pivot: GTH_DEFAULT_MIN_PIVOT,
            parallel: true,
        }
    }

    /// Returns a copy with an explicit diagonal block size (clamped to `>= 4`).
    #[must_use]
    pub const fn with_block(mut self, block: usize) -> Self {
        self.block = if block < 4 { 4 } else { block };
        self
    }

    /// Returns a copy with an explicit minimum pivot threshold.
    #[must_use]
    pub const fn with_min_pivot(mut self, min_pivot: f64) -> Self {
        self.min_pivot = min_pivot;
        self
    }

    /// Returns a copy with intra-front parallelism toggled.
    #[must_use]
    pub const fn with_parallel(mut self, parallel: bool) -> Self {
        self.parallel = parallel;
        self
    }

    /// Returns a copy with an explicit parallel strip grain.
    #[must_use]
    pub const fn with_grain(mut self, grain: usize) -> Self {
        self.grain = if grain == 0 { 1 } else { grain };
        self
    }

    #[inline]
    fn sanitized(self) -> Self {
        Self {
            block: self.block.max(4),
            strip: self.strip.max(16),
            mc: self.mc.max(16),
            kc: self.kc.clamp(16, MAX_SYRK_KC),
            nc: self.nc.max(16),
            grain: self.grain.max(1),
            max_strips: self.max_strips.max(1),
            min_pivot: if self.min_pivot.is_finite() && self.min_pivot >= 0.0 {
                self.min_pivot
            } else {
                GTH_DEFAULT_MIN_PIVOT
            },
            parallel: self.parallel,
        }
    }
}

/// Reusable zero-allocation scratch workspace for [`gth_eliminate_front`] and
/// [`gth_sym_eliminate_front`].
#[derive(Clone, Debug, Default)]
pub struct GthWork {
    /// Diagonal block inverses (`2 * block * block` per tile for nonsymmetric,
    /// `block * block` per tile for symmetric).
    inverse: Vec<f64>,
    /// Preallocated per-strip scratch pool (`max_strips * block * strip`).
    strip_pool: Vec<f64>,
    /// Outgoing rate sums for the front pivots.
    out: Vec<f64>,
    /// Compensation terms for `out`.
    rest: Vec<f64>,
    /// Recursive left-spine `past` buffer (eliminates per-level allocations).
    rec_past: Vec<f64>,
    /// Recursive left-spine `rest` buffer.
    rec_rest: Vec<f64>,
    /// Leaf tile matrix copy (`block * block`).
    tile_t: Vec<f64>,
    /// Leaf tile lower factor `L` (`block * block`).
    tile_l: Vec<f64>,
    /// Leaf tile upper factor `U` (`block * block`).
    tile_u: Vec<f64>,
    /// Leaf tile outgoing vector (`block`).
    tile_past: Vec<f64>,
    /// Leaf tile inverse-column scratch (`block`).
    tile_x: Vec<f64>,
}

impl GthWork {
    /// Creates an empty workspace that grows lazily on first use.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inverse: Vec::new(),
            strip_pool: Vec::new(),
            out: Vec::new(),
            rest: Vec::new(),
            rec_past: Vec::new(),
            rec_rest: Vec::new(),
            tile_t: Vec::new(),
            tile_l: Vec::new(),
            tile_u: Vec::new(),
            tile_past: Vec::new(),
            tile_x: Vec::new(),
        }
    }

    /// Preallocates all buffers for fronts up to `max_pivots` under `config`.
    #[must_use]
    pub fn with_capacity(max_pivots: usize, config: &GthConfig) -> Self {
        let mut work = Self::new();
        work.ensure(max_pivots, &config.sanitized(), false);
        work
    }

    fn ensure(&mut self, p: usize, cfg: &GthConfig, symmetric: bool) {
        let block = cfg.block;
        let tile = block * block;
        let inv_factor = if symmetric { 1 } else { 2 };
        let inv_need = p.div_ceil(block) * inv_factor * tile;
        if self.inverse.len() < inv_need {
            self.inverse.resize(inv_need, 0.0);
        }
        let strip_need = cfg.max_strips * block * cfg.strip;
        if self.strip_pool.len() < strip_need {
            self.strip_pool.resize(strip_need, 0.0);
        }
        self.out.clear();
        self.out.resize(p, 0.0);
        self.rest.clear();
        self.rest.resize(p, 0.0);
        let rec_need = rec_scratch_len(p, block);
        if self.rec_past.len() < rec_need {
            self.rec_past.resize(rec_need, 0.0);
        }
        if self.rec_rest.len() < rec_need {
            self.rec_rest.resize(rec_need, 0.0);
        }
        if self.tile_t.len() < tile {
            self.tile_t.resize(tile, 0.0);
        }
        if self.tile_l.len() < tile {
            self.tile_l.resize(tile, 0.0);
        }
        if !symmetric && self.tile_u.len() < tile {
            self.tile_u.resize(tile, 0.0);
        }
        if self.tile_past.len() < block {
            self.tile_past.resize(block, 0.0);
        }
        if self.tile_x.len() < block {
            self.tile_x.resize(block, 0.0);
        }
    }
}

/// Reusable scratch workspace for 4-lane and 8-lane AoSoA batched GTH kernels.
#[derive(Clone, Debug, Default)]
pub struct GthBatchWork {
    out4: Vec<[f64; 4]>,
    w4: Vec<[f64; 4]>,
    out8: Vec<[f64; 8]>,
    w8: Vec<[f64; 8]>,
    trsm: TrsmWork,
}

impl GthBatchWork {
    /// Creates an empty batched workspace.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            out4: Vec::new(),
            w4: Vec::new(),
            out8: Vec::new(),
            w8: Vec::new(),
            trsm: TrsmWork::new(),
        }
    }

    /// Preallocates scratch for fronts up to `max_pivots` pivots and `max_nrhs`
    /// right-hand sides.
    #[must_use]
    pub fn with_capacity(max_pivots: usize, max_nrhs: usize) -> Self {
        Self {
            out4: vec![[0.0; 4]; max_pivots],
            w4: vec![[0.0; 4]; max_pivots],
            out8: vec![[0.0; 8]; max_pivots],
            w8: vec![[0.0; 8]; max_pivots],
            trsm: TrsmWork::with_capacity(max_pivots, max_nrhs),
        }
    }
}

/// Exact power-of-two equilibration factor taking `max_rate > 0` into `[1, 2)`.
///
/// Multiplication by an exact power of two rounds no mantissa bits. Returns
/// `1.0` for zero, negative, or non-finite inputs, and clamps to normal powers
/// of two (`2^-1022 ..= 2^1023`).
#[inline]
#[must_use]
pub fn equilibrate_pow2(max_rate: f64) -> f64 {
    if !max_rate.is_finite() || max_rate <= 0.0 {
        return 1.0;
    }
    let exponent = max_rate.to_bits() >> 52;
    f64::from_bits(2046u64.saturating_sub(exponent).max(1) << 52)
}

/// Recursive split point: first half of a `p`-pivot block rounded up to a
/// multiple of `block`. Always lies strictly in `block..p` when `p > block`.
#[inline]
#[must_use]
pub const fn gth_block_half(p: usize, block: usize) -> usize {
    let b = if block < 4 { 4 } else { block };
    p.div_ceil(2).next_multiple_of(b)
}

fn rec_scratch_len(mut p: usize, block: usize) -> usize {
    let mut total = 0usize;
    while p > block {
        let h = gth_block_half(p, block);
        total += h;
        p = h;
    }
    total
}

/// Certified upper bound on the number of floating-point roundings along the
/// longest dependency path through a nonsymmetric front of `p` pivots and `c`
/// border states with diagonal tile size `block`.
#[must_use]
pub fn gth_front_rounding_count(p: usize, c: usize, block: usize) -> u64 {
    if p == 0 {
        return 0;
    }
    let b = block.max(4);
    fn left_rc(p: usize, b: usize) -> u64 {
        if p <= b {
            return 3 * p as u64 - 1;
        }
        let h = gth_block_half(p, b);
        left_rc(h, b) + h as u64 + 1 + left_rc(p - h, b)
    }
    fn right_rc(p: usize, b: usize) -> u64 {
        if p <= b {
            return 6 * p as u64 - 1;
        }
        let h = gth_block_half(p, b);
        past_rc(h, b) + right_rc(p - h, b)
    }
    fn past_rc(p: usize, b: usize) -> u64 {
        right_rc(p, b) + 2 * left_rc(p, b) + p as u64 + 1
    }
    fn within_rc(p: usize, b: usize) -> u64 {
        if p <= b {
            return 5 * (p as u64 * (p as u64 - 1) / 2);
        }
        let h = gth_block_half(p, b);
        within_rc(h, b) + 2 * h as u64 + (p - h) as u64 * past_rc(h, b) + within_rc(p - h, b)
    }
    within_rc(p, b) + c as u64 * (past_rc(p, b) + 2) + p as u64 * (4 * left_rc(p, b) + 20)
}

/// Certified upper bound on the number of floating-point roundings along the
/// longest dependency path through a symmetric conductance front of `p` pivots
/// and `c` border states with diagonal tile size `block`.
#[must_use]
pub fn gth_sym_front_rounding_count(p: usize, c: usize, block: usize) -> u64 {
    if p == 0 {
        return 0;
    }
    let b = block.max(4);
    fn left_rc(p: usize, b: usize) -> u64 {
        if p <= b {
            return 3 * p as u64 - 1;
        }
        let h = gth_block_half(p, b);
        left_rc(h, b) + h as u64 + 1 + left_rc(p - h, b)
    }
    fn right_lt_rc(p: usize, b: usize) -> u64 {
        if p <= b {
            return 3 * p as u64 - 1;
        }
        let h = gth_block_half(p, b);
        right_lt_rc(h, b) + h as u64 + 1 + right_lt_rc(p - h, b)
    }
    fn past_sym_rc(p: usize, b: usize) -> u64 {
        // W_21 = C_21 (I - L_11)^{-T}, L_21 = W_21 D^{-1} (+1),
        // Schur C_22 += W_21 D^{-1} W_21^T, out update (I - L_11)^{-1}.
        2 * right_lt_rc(p, b) + left_rc(p, b) + p as u64 + 3
    }
    fn within_sym_rc(p: usize, b: usize) -> u64 {
        if p <= b {
            return 5 * (p as u64 * (p as u64 - 1) / 2);
        }
        let h = gth_block_half(p, b);
        within_sym_rc(h, b)
            + 2 * h as u64
            + (p - h) as u64 * past_sym_rc(h, b)
            + within_sym_rc(p - h, b)
    }
    within_sym_rc(p, b) + c as u64 * (past_sym_rc(p, b) + 2) + p as u64 * (4 * left_rc(p, b) + 18)
}

// ---------------------------------------------------------------------------
// Strict-provenance column-major matrix views (zero external deps, Miri-clean)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ColRef<'a> {
    ptr: *const f64,
    nrows: usize,
    ncols: usize,
    stride: usize,
    _marker: PhantomData<&'a f64>,
}

// SAFETY: `ColRef` is an immutable view over `f64` elements whose lifetime `'a`
// prevents concurrent mutation.
unsafe impl Send for ColRef<'_> {}
unsafe impl Sync for ColRef<'_> {}

struct ColMut<'a> {
    ptr: *mut f64,
    nrows: usize,
    ncols: usize,
    stride: usize,
    _marker: PhantomData<&'a mut f64>,
}

// SAFETY: `ColMut` uniquely owns its disjoint `[j*stride .. j*stride + nrows)`
// element sets for lifetime `'a`. Every split produces strictly disjoint sets.
unsafe impl Send for ColMut<'_> {}
unsafe impl Sync for ColMut<'_> {}

impl<'a> ColRef<'a> {
    #[inline]
    fn from_slice_strided(slice: &'a [f64], nrows: usize, ncols: usize, stride: usize) -> Self {
        debug_assert!(stride >= nrows);
        debug_assert!(ncols == 0 || (ncols - 1) * stride + nrows <= slice.len());
        Self {
            ptr: slice.as_ptr(),
            nrows,
            ncols,
            stride,
            _marker: PhantomData,
        }
    }

    #[inline]
    fn col(&self, j: usize) -> &'a [f64] {
        debug_assert!(j < self.ncols);
        // SAFETY: `j < self.ncols` and `nrows` elements at `j * stride` lie
        // inside the originating slice.
        unsafe { core::slice::from_raw_parts(self.ptr.add(j * self.stride), self.nrows) }
    }

    #[inline]
    fn split_at(self, row: usize, col: usize) -> (Self, Self, Self, Self) {
        debug_assert!(row <= self.nrows && col <= self.ncols);
        // SAFETY: all four quadrants lie strictly within `[0..nrows) x [0..ncols)`.
        unsafe {
            let a11 = Self {
                ptr: self.ptr,
                nrows: row,
                ncols: col,
                stride: self.stride,
                _marker: PhantomData,
            };
            let a12 = Self {
                ptr: self.ptr.add(col * self.stride),
                nrows: row,
                ncols: self.ncols - col,
                stride: self.stride,
                _marker: PhantomData,
            };
            let a21 = Self {
                ptr: self.ptr.add(row),
                nrows: self.nrows - row,
                ncols: col,
                stride: self.stride,
                _marker: PhantomData,
            };
            let a22 = Self {
                ptr: self.ptr.add(col * self.stride + row),
                nrows: self.nrows - row,
                ncols: self.ncols - col,
                stride: self.stride,
                _marker: PhantomData,
            };
            (a11, a12, a21, a22)
        }
    }
}

impl<'a> ColMut<'a> {
    #[inline]
    fn from_slice_strided(slice: &'a mut [f64], nrows: usize, ncols: usize, stride: usize) -> Self {
        debug_assert!(stride >= nrows);
        debug_assert!(ncols == 0 || (ncols - 1) * stride + nrows <= slice.len());
        Self {
            ptr: slice.as_mut_ptr(),
            nrows,
            ncols,
            stride,
            _marker: PhantomData,
        }
    }

    #[inline]
    fn from_slice(slice: &'a mut [f64], nrows: usize, ncols: usize) -> Self {
        Self::from_slice_strided(slice, nrows, ncols, nrows)
    }

    #[inline]
    fn rb(&self) -> ColRef<'_> {
        ColRef {
            ptr: self.ptr as *const f64,
            nrows: self.nrows,
            ncols: self.ncols,
            stride: self.stride,
            _marker: PhantomData,
        }
    }

    #[inline]
    fn rb_mut(&mut self) -> ColMut<'_> {
        ColMut {
            ptr: self.ptr,
            nrows: self.nrows,
            ncols: self.ncols,
            stride: self.stride,
            _marker: PhantomData,
        }
    }

    #[inline]
    fn col(&self, j: usize) -> &[f64] {
        debug_assert!(j < self.ncols);
        // SAFETY: `j < self.ncols`, disjoint from other columns.
        unsafe { core::slice::from_raw_parts(self.ptr.add(j * self.stride), self.nrows) }
    }

    #[inline]
    fn col_mut(&mut self, j: usize) -> &mut [f64] {
        debug_assert!(j < self.ncols);
        // SAFETY: `self` has unique access to `[j*stride .. j*stride + nrows)`.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.add(j * self.stride), self.nrows) }
    }

    #[inline]
    fn split_at_row_mut(self, row: usize) -> (Self, Self) {
        debug_assert!(row <= self.nrows);
        // SAFETY: top owns `[j*stride .. j*stride + row)` and bottom owns
        // `[j*stride + row .. j*stride + nrows)` for each column `j`, which are
        // strictly disjoint element sets.
        unsafe {
            let top = Self {
                ptr: self.ptr,
                nrows: row,
                ncols: self.ncols,
                stride: self.stride,
                _marker: PhantomData,
            };
            let bot = Self {
                ptr: if row == self.nrows {
                    self.ptr
                } else {
                    self.ptr.add(row)
                },
                nrows: self.nrows - row,
                ncols: self.ncols,
                stride: self.stride,
                _marker: PhantomData,
            };
            (top, bot)
        }
    }

    #[inline]
    fn split_at_col_mut(self, col: usize) -> (Self, Self) {
        debug_assert!(col <= self.ncols);
        // SAFETY: left owns columns `0..col` and right owns columns `col..ncols`.
        unsafe {
            let left = Self {
                ptr: self.ptr,
                nrows: self.nrows,
                ncols: col,
                stride: self.stride,
                _marker: PhantomData,
            };
            let right = Self {
                ptr: if col == self.ncols {
                    self.ptr
                } else {
                    self.ptr.add(col * self.stride)
                },
                nrows: self.nrows,
                ncols: self.ncols - col,
                stride: self.stride,
                _marker: PhantomData,
            };
            (left, right)
        }
    }

    #[inline]
    fn split_at_mut(self, row: usize, col: usize) -> (Self, Self, Self, Self) {
        let (left, right) = self.split_at_col_mut(col);
        let (a11, a21) = left.split_at_row_mut(row);
        let (a12, a22) = right.split_at_row_mut(row);
        (a11, a12, a21, a22)
    }

    #[inline]
    fn subcols_mut(&mut self, col: usize, count: usize) -> ColMut<'_> {
        debug_assert!(col + count <= self.ncols);
        // SAFETY: sub-view borrows `self` mutably for columns `col..col + count`.
        unsafe {
            ColMut {
                ptr: self.ptr.add(col * self.stride),
                nrows: self.nrows,
                ncols: count,
                stride: self.stride,
                _marker: PhantomData,
            }
        }
    }

    #[inline]
    fn subrows_mut(&mut self, row: usize, count: usize) -> ColMut<'_> {
        debug_assert!(row + count <= self.nrows);
        // SAFETY: sub-view borrows `self` mutably for rows `row..row + count`.
        unsafe {
            ColMut {
                ptr: self.ptr.add(row),
                nrows: count,
                ncols: self.ncols,
                stride: self.stride,
                _marker: PhantomData,
            }
        }
    }
}

#[inline]
fn join_tasks<A, B, RA, RB>(parallel: bool, a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    {
        if parallel && crate::parallel_workers() > 1 {
            return rayon::join(a, b);
        }
    }
    let _ = parallel;
    (a(), b())
}

// ---------------------------------------------------------------------------
// SIMD microkernels: deterministic FMA GEMM (NN, NT) and strict-lower SYRK
// ---------------------------------------------------------------------------

#[inline(always)]
fn load8<E: Eight>(slice: &[f64], at: usize) -> E {
    debug_assert!(at + 8 <= slice.len());
    if let Some(arr) = slice[at..].first_chunk::<8>() {
        E::load(arr)
    } else {
        E::splat(0.0)
    }
}

#[inline(always)]
fn store8<E: Eight>(v: E, slice: &mut [f64], at: usize) {
    debug_assert!(at + 8 <= slice.len());
    if let Some(arr) = slice[at..].first_chunk_mut::<8>() {
        v.store(arr);
    }
}

#[inline(always)]
fn load4<F: Four>(slice: &[f64], at: usize) -> F {
    debug_assert!(at + 4 <= slice.len());
    if let Some(arr) = slice[at..].first_chunk::<4>() {
        F::load(arr)
    } else {
        F::splat(0.0)
    }
}

#[inline(always)]
fn store4<F: Four>(v: F, slice: &mut [f64], at: usize) {
    debug_assert!(at + 4 <= slice.len());
    if let Some(arr) = slice[at..].first_chunk_mut::<4>() {
        v.store(arr);
    }
}

/// `y += scale * x` over equal-length slices in SIMD FMA order.
#[inline(always)]
fn add_scaled_vec<E: Eight>(y: &mut [f64], x: &[f64], scale: f64) {
    debug_assert_eq!(y.len(), x.len());
    let n = y.len();
    let s8 = E::splat(scale);
    let mut i = 0;
    while i + 8 <= n {
        let xv = load8::<E>(x, i);
        let yv = load8::<E>(y, i);
        store8(xv.fma(s8, yv), y, i);
        i += 8;
    }
    if i + 4 <= n {
        let s4 = E::Half::splat(scale);
        let xv = load4::<E::Half>(x, i);
        let yv = load4::<E::Half>(y, i);
        store4(xv.fma(s4, yv), y, i);
        i += 4;
    }
    while i < n {
        y[i] = fma_f64(x[i], scale, y[i]);
        i += 1;
    }
}

/// `C (+)= A * B` (all column-major, `C: m x n`, `A: m x k`, `B: k x n`).
struct GemmNnJob<'a> {
    a: ColRef<'a>,
    b: ColRef<'a>,
    c: ColMut<'a>,
    replace: bool,
    mc: usize,
    kc: usize,
    nc: usize,
}

impl Job for GemmNnJob<'_> {
    type Out = ();

    #[inline(always)]
    fn run<E: Eight>(mut self) {
        let m = self.c.nrows;
        let n = self.c.ncols;
        let k = self.a.ncols;
        if m == 0 || n == 0 {
            return;
        }
        if k == 0 {
            if self.replace {
                for j in 0..n {
                    self.c.col_mut(j).fill(0.0);
                }
            }
            return;
        }
        let mc = self.mc;
        let kc = self.kc;
        let nc = self.nc;

        let mut j0 = 0;
        while j0 < n {
            let j1 = (j0 + nc).min(n);
            let mut t0 = 0;
            while t0 < k {
                let t1 = (t0 + kc).min(k);
                let init_zero = self.replace && t0 == 0;
                let mut i0 = 0;
                while i0 < m {
                    let i1 = (i0 + mc).min(m);
                    gemm_nn_tile::<E>(
                        self.a,
                        self.b,
                        self.c.rb_mut(),
                        i0,
                        i1,
                        j0,
                        j1,
                        t0,
                        t1,
                        init_zero,
                    );
                    i0 = i1;
                }
                t0 = t1;
            }
            j0 = j1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn gemm_nn_tile<E: Eight>(
    a: ColRef<'_>,
    b: ColRef<'_>,
    mut c: ColMut<'_>,
    i0: usize,
    i1: usize,
    j0: usize,
    j1: usize,
    t0: usize,
    t1: usize,
    init_zero: bool,
) {
    let mut j = j0;
    while j + 4 <= j1 {
        let b0 = b.col(j);
        let b1 = b.col(j + 1);
        let b2 = b.col(j + 2);
        let b3 = b.col(j + 3);
        let mut i = i0;
        if E::REGISTERS >= 16 {
            while i + 16 <= i1 {
                let (mut c00, mut c01, mut c02, mut c03, mut c10, mut c11, mut c12, mut c13) =
                    if init_zero {
                        let z = E::splat(0.0);
                        (z, z, z, z, z, z, z, z)
                    } else {
                        (
                            load8::<E>(c.col(j), i),
                            load8::<E>(c.col(j + 1), i),
                            load8::<E>(c.col(j + 2), i),
                            load8::<E>(c.col(j + 3), i),
                            load8::<E>(c.col(j), i + 8),
                            load8::<E>(c.col(j + 1), i + 8),
                            load8::<E>(c.col(j + 2), i + 8),
                            load8::<E>(c.col(j + 3), i + 8),
                        )
                    };
                for t in t0..t1 {
                    let ac = a.col(t);
                    let a0 = load8::<E>(ac, i);
                    let a1 = load8::<E>(ac, i + 8);
                    let bt0 = E::splat(b0[t]);
                    let bt1 = E::splat(b1[t]);
                    let bt2 = E::splat(b2[t]);
                    let bt3 = E::splat(b3[t]);
                    c00 = a0.fma(bt0, c00);
                    c01 = a0.fma(bt1, c01);
                    c02 = a0.fma(bt2, c02);
                    c03 = a0.fma(bt3, c03);
                    c10 = a1.fma(bt0, c10);
                    c11 = a1.fma(bt1, c11);
                    c12 = a1.fma(bt2, c12);
                    c13 = a1.fma(bt3, c13);
                }
                store8(c00, c.col_mut(j), i);
                store8(c01, c.col_mut(j + 1), i);
                store8(c02, c.col_mut(j + 2), i);
                store8(c03, c.col_mut(j + 3), i);
                store8(c10, c.col_mut(j), i + 8);
                store8(c11, c.col_mut(j + 1), i + 8);
                store8(c12, c.col_mut(j + 2), i + 8);
                store8(c13, c.col_mut(j + 3), i + 8);
                i += 16;
            }
        }
        while i + 8 <= i1 {
            let (mut c0, mut c1, mut c2, mut c3) = if init_zero {
                let z = E::splat(0.0);
                (z, z, z, z)
            } else {
                (
                    load8::<E>(c.col(j), i),
                    load8::<E>(c.col(j + 1), i),
                    load8::<E>(c.col(j + 2), i),
                    load8::<E>(c.col(j + 3), i),
                )
            };
            for t in t0..t1 {
                let a0 = load8::<E>(a.col(t), i);
                c0 = a0.fma(E::splat(b0[t]), c0);
                c1 = a0.fma(E::splat(b1[t]), c1);
                c2 = a0.fma(E::splat(b2[t]), c2);
                c3 = a0.fma(E::splat(b3[t]), c3);
            }
            store8(c0, c.col_mut(j), i);
            store8(c1, c.col_mut(j + 1), i);
            store8(c2, c.col_mut(j + 2), i);
            store8(c3, c.col_mut(j + 3), i);
            i += 8;
        }
        if i + 4 <= i1 {
            let (mut c0, mut c1, mut c2, mut c3) = if init_zero {
                let z = E::Half::splat(0.0);
                (z, z, z, z)
            } else {
                (
                    load4::<E::Half>(c.col(j), i),
                    load4::<E::Half>(c.col(j + 1), i),
                    load4::<E::Half>(c.col(j + 2), i),
                    load4::<E::Half>(c.col(j + 3), i),
                )
            };
            for t in t0..t1 {
                let a0 = load4::<E::Half>(a.col(t), i);
                c0 = a0.fma(E::Half::splat(b0[t]), c0);
                c1 = a0.fma(E::Half::splat(b1[t]), c1);
                c2 = a0.fma(E::Half::splat(b2[t]), c2);
                c3 = a0.fma(E::Half::splat(b3[t]), c3);
            }
            store4(c0, c.col_mut(j), i);
            store4(c1, c.col_mut(j + 1), i);
            store4(c2, c.col_mut(j + 2), i);
            store4(c3, c.col_mut(j + 3), i);
            i += 4;
        }
        while i < i1 {
            let (mut s0, mut s1, mut s2, mut s3) = if init_zero {
                (0.0, 0.0, 0.0, 0.0)
            } else {
                (
                    c.col(j)[i],
                    c.col(j + 1)[i],
                    c.col(j + 2)[i],
                    c.col(j + 3)[i],
                )
            };
            for t in t0..t1 {
                let av = a.col(t)[i];
                s0 = fma_f64(av, b0[t], s0);
                s1 = fma_f64(av, b1[t], s1);
                s2 = fma_f64(av, b2[t], s2);
                s3 = fma_f64(av, b3[t], s3);
            }
            c.col_mut(j)[i] = s0;
            c.col_mut(j + 1)[i] = s1;
            c.col_mut(j + 2)[i] = s2;
            c.col_mut(j + 3)[i] = s3;
            i += 1;
        }
        j += 4;
    }
    while j < j1 {
        let bj = b.col(j);
        let cj = c.col_mut(j);
        let mut i = i0;
        while i + 8 <= i1 {
            let mut acc = if init_zero {
                E::splat(0.0)
            } else {
                load8::<E>(cj, i)
            };
            for (t, &bt) in bj.iter().enumerate().take(t1).skip(t0) {
                acc = load8::<E>(a.col(t), i).fma(E::splat(bt), acc);
            }
            store8(acc, cj, i);
            i += 8;
        }
        if i + 4 <= i1 {
            let mut acc = if init_zero {
                E::Half::splat(0.0)
            } else {
                load4::<E::Half>(cj, i)
            };
            for (t, &bt) in bj.iter().enumerate().take(t1).skip(t0) {
                acc = load4::<E::Half>(a.col(t), i).fma(E::Half::splat(bt), acc);
            }
            store4(acc, cj, i);
            i += 4;
        }
        while i < i1 {
            let mut acc = if init_zero { 0.0 } else { cj[i] };
            for (t, &bt) in bj.iter().enumerate().take(t1).skip(t0) {
                acc = fma_f64(a.col(t)[i], bt, acc);
            }
            cj[i] = acc;
            i += 1;
        }
        j += 1;
    }
}

#[inline]
fn gemm_nn(a: ColRef<'_>, b: ColRef<'_>, c: ColMut<'_>, replace: bool, cfg: &GthConfig) {
    dispatch(GemmNnJob {
        a,
        b,
        c,
        replace,
        mc: cfg.mc,
        kc: cfg.kc,
        nc: cfg.nc,
    });
}

/// `C (+)= A * B^T` (all column-major, `C: m x n`, `A: m x k`, `B: n x k`).
struct GemmNtJob<'a> {
    a: ColRef<'a>,
    b: ColRef<'a>,
    c: ColMut<'a>,
    replace: bool,
    mc: usize,
    kc: usize,
    nc: usize,
}

impl Job for GemmNtJob<'_> {
    type Out = ();

    #[inline(always)]
    fn run<E: Eight>(mut self) {
        let m = self.c.nrows;
        let n = self.c.ncols;
        let k = self.a.ncols;
        if m == 0 || n == 0 {
            return;
        }
        if k == 0 {
            if self.replace {
                for j in 0..n {
                    self.c.col_mut(j).fill(0.0);
                }
            }
            return;
        }
        let mc = self.mc;
        let kc = self.kc;
        let nc = self.nc;

        let mut j0 = 0;
        while j0 < n {
            let j1 = (j0 + nc).min(n);
            let mut t0 = 0;
            while t0 < k {
                let t1 = (t0 + kc).min(k);
                let init_zero = self.replace && t0 == 0;
                let mut i0 = 0;
                while i0 < m {
                    let i1 = (i0 + mc).min(m);
                    gemm_nt_tile::<E>(
                        self.a,
                        self.b,
                        self.c.rb_mut(),
                        i0,
                        i1,
                        j0,
                        j1,
                        t0,
                        t1,
                        init_zero,
                    );
                    i0 = i1;
                }
                t0 = t1;
            }
            j0 = j1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn gemm_nt_tile<E: Eight>(
    a: ColRef<'_>,
    b: ColRef<'_>,
    mut c: ColMut<'_>,
    i0: usize,
    i1: usize,
    j0: usize,
    j1: usize,
    t0: usize,
    t1: usize,
    init_zero: bool,
) {
    let mut j = j0;
    while j + 4 <= j1 {
        let mut i = i0;
        if E::REGISTERS >= 16 {
            while i + 16 <= i1 {
                let (mut c00, mut c01, mut c02, mut c03, mut c10, mut c11, mut c12, mut c13) =
                    if init_zero {
                        let z = E::splat(0.0);
                        (z, z, z, z, z, z, z, z)
                    } else {
                        (
                            load8::<E>(c.col(j), i),
                            load8::<E>(c.col(j + 1), i),
                            load8::<E>(c.col(j + 2), i),
                            load8::<E>(c.col(j + 3), i),
                            load8::<E>(c.col(j), i + 8),
                            load8::<E>(c.col(j + 1), i + 8),
                            load8::<E>(c.col(j + 2), i + 8),
                            load8::<E>(c.col(j + 3), i + 8),
                        )
                    };
                for t in t0..t1 {
                    let ac = a.col(t);
                    let bc = b.col(t);
                    let a0 = load8::<E>(ac, i);
                    let a1 = load8::<E>(ac, i + 8);
                    let bt0 = E::splat(bc[j]);
                    let bt1 = E::splat(bc[j + 1]);
                    let bt2 = E::splat(bc[j + 2]);
                    let bt3 = E::splat(bc[j + 3]);
                    c00 = a0.fma(bt0, c00);
                    c01 = a0.fma(bt1, c01);
                    c02 = a0.fma(bt2, c02);
                    c03 = a0.fma(bt3, c03);
                    c10 = a1.fma(bt0, c10);
                    c11 = a1.fma(bt1, c11);
                    c12 = a1.fma(bt2, c12);
                    c13 = a1.fma(bt3, c13);
                }
                store8(c00, c.col_mut(j), i);
                store8(c01, c.col_mut(j + 1), i);
                store8(c02, c.col_mut(j + 2), i);
                store8(c03, c.col_mut(j + 3), i);
                store8(c10, c.col_mut(j), i + 8);
                store8(c11, c.col_mut(j + 1), i + 8);
                store8(c12, c.col_mut(j + 2), i + 8);
                store8(c13, c.col_mut(j + 3), i + 8);
                i += 16;
            }
        }
        while i + 8 <= i1 {
            let (mut c0, mut c1, mut c2, mut c3) = if init_zero {
                let z = E::splat(0.0);
                (z, z, z, z)
            } else {
                (
                    load8::<E>(c.col(j), i),
                    load8::<E>(c.col(j + 1), i),
                    load8::<E>(c.col(j + 2), i),
                    load8::<E>(c.col(j + 3), i),
                )
            };
            for t in t0..t1 {
                let a0 = load8::<E>(a.col(t), i);
                let bc = b.col(t);
                c0 = a0.fma(E::splat(bc[j]), c0);
                c1 = a0.fma(E::splat(bc[j + 1]), c1);
                c2 = a0.fma(E::splat(bc[j + 2]), c2);
                c3 = a0.fma(E::splat(bc[j + 3]), c3);
            }
            store8(c0, c.col_mut(j), i);
            store8(c1, c.col_mut(j + 1), i);
            store8(c2, c.col_mut(j + 2), i);
            store8(c3, c.col_mut(j + 3), i);
            i += 8;
        }
        if i + 4 <= i1 {
            let (mut c0, mut c1, mut c2, mut c3) = if init_zero {
                let z = E::Half::splat(0.0);
                (z, z, z, z)
            } else {
                (
                    load4::<E::Half>(c.col(j), i),
                    load4::<E::Half>(c.col(j + 1), i),
                    load4::<E::Half>(c.col(j + 2), i),
                    load4::<E::Half>(c.col(j + 3), i),
                )
            };
            for t in t0..t1 {
                let a0 = load4::<E::Half>(a.col(t), i);
                let bc = b.col(t);
                c0 = a0.fma(E::Half::splat(bc[j]), c0);
                c1 = a0.fma(E::Half::splat(bc[j + 1]), c1);
                c2 = a0.fma(E::Half::splat(bc[j + 2]), c2);
                c3 = a0.fma(E::Half::splat(bc[j + 3]), c3);
            }
            store4(c0, c.col_mut(j), i);
            store4(c1, c.col_mut(j + 1), i);
            store4(c2, c.col_mut(j + 2), i);
            store4(c3, c.col_mut(j + 3), i);
            i += 4;
        }
        while i < i1 {
            let (mut s0, mut s1, mut s2, mut s3) = if init_zero {
                (0.0, 0.0, 0.0, 0.0)
            } else {
                (
                    c.col(j)[i],
                    c.col(j + 1)[i],
                    c.col(j + 2)[i],
                    c.col(j + 3)[i],
                )
            };
            for t in t0..t1 {
                let av = a.col(t)[i];
                let bc = b.col(t);
                s0 = fma_f64(av, bc[j], s0);
                s1 = fma_f64(av, bc[j + 1], s1);
                s2 = fma_f64(av, bc[j + 2], s2);
                s3 = fma_f64(av, bc[j + 3], s3);
            }
            c.col_mut(j)[i] = s0;
            c.col_mut(j + 1)[i] = s1;
            c.col_mut(j + 2)[i] = s2;
            c.col_mut(j + 3)[i] = s3;
            i += 1;
        }
        j += 4;
    }
    while j < j1 {
        let cj = c.col_mut(j);
        let mut i = i0;
        while i + 8 <= i1 {
            let mut acc = if init_zero {
                E::splat(0.0)
            } else {
                load8::<E>(cj, i)
            };
            for t in t0..t1 {
                acc = load8::<E>(a.col(t), i).fma(E::splat(b.col(t)[j]), acc);
            }
            store8(acc, cj, i);
            i += 8;
        }
        if i + 4 <= i1 {
            let mut acc = if init_zero {
                E::Half::splat(0.0)
            } else {
                load4::<E::Half>(cj, i)
            };
            for t in t0..t1 {
                acc = load4::<E::Half>(a.col(t), i).fma(E::Half::splat(b.col(t)[j]), acc);
            }
            store4(acc, cj, i);
            i += 4;
        }
        while i < i1 {
            let mut acc = if init_zero { 0.0 } else { cj[i] };
            for t in t0..t1 {
                acc = fma_f64(a.col(t)[i], b.col(t)[j], acc);
            }
            cj[i] = acc;
            i += 1;
        }
        j += 1;
    }
}

#[inline]
fn gemm_nt(a: ColRef<'_>, b: ColRef<'_>, c: ColMut<'_>, replace: bool, cfg: &GthConfig) {
    dispatch(GemmNtJob {
        a,
        b,
        c,
        replace,
        mc: cfg.mc,
        kc: cfg.kc,
        nc: cfg.nc,
    });
}

/// Strict lower triangle `i > j` of `C (+)= W * diag(d)^{-1} * W^T` for
/// columns `col_offset..col_offset + c_strip.ncols` of an `n x n` symmetric
/// matrix `C`.
///
/// Computes `l_panel[t][r] = W[j + r, t] / d[t]` using direct IEEE-754
/// division (never forming `1.0 / d[t]`) so stiff 300-decade rates never
/// overflow or underflow.
struct SyrkLowerDiagJob<'a> {
    w: ColRef<'a>,
    d: &'a [f64],
    c_strip: ColMut<'a>,
    col_offset: usize,
    replace: bool,
    mc: usize,
    kc: usize,
}

impl Job for SyrkLowerDiagJob<'_> {
    type Out = ();

    #[inline(always)]
    fn run<E: Eight>(mut self) {
        let n = self.c_strip.nrows;
        let n_cols = self.c_strip.ncols;
        let k = self.w.ncols;
        if n == 0 || n_cols == 0 {
            return;
        }
        if self.replace {
            for local_j in 0..n_cols {
                let global_j = self.col_offset + local_j;
                let end = (global_j + 1).min(n);
                self.c_strip.col_mut(local_j)[..end].fill(0.0);
            }
        }
        if k == 0 {
            if self.replace {
                for local_j in 0..n_cols {
                    let global_j = self.col_offset + local_j;
                    if global_j + 1 < n {
                        self.c_strip.col_mut(local_j)[global_j + 1..n].fill(0.0);
                    }
                }
            }
            return;
        }

        let kc = self.kc.min(MAX_SYRK_KC);
        let mc = self.mc;
        let mut l_panel = [[0.0f64; 4]; MAX_SYRK_KC];

        let mut local_j = 0;
        while local_j < n_cols {
            let width = (n_cols - local_j).min(4);
            let global_j = self.col_offset + local_j;
            let row_rect = (global_j + width).min(n);

            let mut t0 = 0;
            while t0 < k {
                let t1 = (t0 + kc).min(k);
                let kb = t1 - t0;
                let init_zero = self.replace && t0 == 0;

                for (idx, t) in (t0..t1).enumerate() {
                    let dt = self.d[t];
                    let wc = self.w.col(t);
                    for (r, slot) in l_panel[idx].iter_mut().enumerate().take(width) {
                        *slot = wc[global_j + r] / dt;
                    }
                }

                // Small strict-lower triangular corner: rows global_j + 1 .. row_rect.
                for r in 0..width {
                    let start = global_j + r + 1;
                    if start < row_rect {
                        syrk_rect_1::<E>(
                            self.w,
                            &l_panel[..kb],
                            r,
                            self.c_strip.col_mut(local_j + r),
                            start,
                            row_rect,
                            t0,
                            init_zero,
                        );
                    }
                }

                // Full rectangular body below the corner: rows row_rect .. n.
                if row_rect < n {
                    let mut i0 = row_rect;
                    while i0 < n {
                        let i1 = (i0 + mc).min(n);
                        if width == 4 {
                            syrk_rect_4::<E>(
                                self.w,
                                &l_panel[..kb],
                                self.c_strip.rb_mut(),
                                local_j,
                                i0,
                                i1,
                                t0,
                                init_zero,
                            );
                        } else {
                            for r in 0..width {
                                syrk_rect_1::<E>(
                                    self.w,
                                    &l_panel[..kb],
                                    r,
                                    self.c_strip.col_mut(local_j + r),
                                    i0,
                                    i1,
                                    t0,
                                    init_zero,
                                );
                            }
                        }
                        i0 = i1;
                    }
                }
                t0 = t1;
            }
            local_j += width;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn syrk_rect_4<E: Eight>(
    w: ColRef<'_>,
    l_panel: &[[f64; 4]],
    mut c: ColMut<'_>,
    j: usize,
    i0: usize,
    i1: usize,
    t0: usize,
    init_zero: bool,
) {
    let mut i = i0;
    if E::REGISTERS >= 16 {
        while i + 16 <= i1 {
            let (mut c00, mut c01, mut c02, mut c03, mut c10, mut c11, mut c12, mut c13) =
                if init_zero {
                    let z = E::splat(0.0);
                    (z, z, z, z, z, z, z, z)
                } else {
                    (
                        load8::<E>(c.col(j), i),
                        load8::<E>(c.col(j + 1), i),
                        load8::<E>(c.col(j + 2), i),
                        load8::<E>(c.col(j + 3), i),
                        load8::<E>(c.col(j), i + 8),
                        load8::<E>(c.col(j + 1), i + 8),
                        load8::<E>(c.col(j + 2), i + 8),
                        load8::<E>(c.col(j + 3), i + 8),
                    )
                };
            for (idx, lp) in l_panel.iter().enumerate() {
                let wc = w.col(t0 + idx);
                let w0 = load8::<E>(wc, i);
                let w1 = load8::<E>(wc, i + 8);
                let l0 = E::splat(lp[0]);
                let l1 = E::splat(lp[1]);
                let l2 = E::splat(lp[2]);
                let l3 = E::splat(lp[3]);
                c00 = w0.fma(l0, c00);
                c01 = w0.fma(l1, c01);
                c02 = w0.fma(l2, c02);
                c03 = w0.fma(l3, c03);
                c10 = w1.fma(l0, c10);
                c11 = w1.fma(l1, c11);
                c12 = w1.fma(l2, c12);
                c13 = w1.fma(l3, c13);
            }
            store8(c00, c.col_mut(j), i);
            store8(c01, c.col_mut(j + 1), i);
            store8(c02, c.col_mut(j + 2), i);
            store8(c03, c.col_mut(j + 3), i);
            store8(c10, c.col_mut(j), i + 8);
            store8(c11, c.col_mut(j + 1), i + 8);
            store8(c12, c.col_mut(j + 2), i + 8);
            store8(c13, c.col_mut(j + 3), i + 8);
            i += 16;
        }
    }
    while i + 8 <= i1 {
        let (mut c0, mut c1, mut c2, mut c3) = if init_zero {
            let z = E::splat(0.0);
            (z, z, z, z)
        } else {
            (
                load8::<E>(c.col(j), i),
                load8::<E>(c.col(j + 1), i),
                load8::<E>(c.col(j + 2), i),
                load8::<E>(c.col(j + 3), i),
            )
        };
        for (idx, lp) in l_panel.iter().enumerate() {
            let w0 = load8::<E>(w.col(t0 + idx), i);
            c0 = w0.fma(E::splat(lp[0]), c0);
            c1 = w0.fma(E::splat(lp[1]), c1);
            c2 = w0.fma(E::splat(lp[2]), c2);
            c3 = w0.fma(E::splat(lp[3]), c3);
        }
        store8(c0, c.col_mut(j), i);
        store8(c1, c.col_mut(j + 1), i);
        store8(c2, c.col_mut(j + 2), i);
        store8(c3, c.col_mut(j + 3), i);
        i += 8;
    }
    if i + 4 <= i1 {
        let (mut c0, mut c1, mut c2, mut c3) = if init_zero {
            let z = E::Half::splat(0.0);
            (z, z, z, z)
        } else {
            (
                load4::<E::Half>(c.col(j), i),
                load4::<E::Half>(c.col(j + 1), i),
                load4::<E::Half>(c.col(j + 2), i),
                load4::<E::Half>(c.col(j + 3), i),
            )
        };
        for (idx, lp) in l_panel.iter().enumerate() {
            let w0 = load4::<E::Half>(w.col(t0 + idx), i);
            c0 = w0.fma(E::Half::splat(lp[0]), c0);
            c1 = w0.fma(E::Half::splat(lp[1]), c1);
            c2 = w0.fma(E::Half::splat(lp[2]), c2);
            c3 = w0.fma(E::Half::splat(lp[3]), c3);
        }
        store4(c0, c.col_mut(j), i);
        store4(c1, c.col_mut(j + 1), i);
        store4(c2, c.col_mut(j + 2), i);
        store4(c3, c.col_mut(j + 3), i);
        i += 4;
    }
    while i < i1 {
        let (mut s0, mut s1, mut s2, mut s3) = if init_zero {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            (
                c.col(j)[i],
                c.col(j + 1)[i],
                c.col(j + 2)[i],
                c.col(j + 3)[i],
            )
        };
        for (idx, lp) in l_panel.iter().enumerate() {
            let wv = w.col(t0 + idx)[i];
            s0 = fma_f64(wv, lp[0], s0);
            s1 = fma_f64(wv, lp[1], s1);
            s2 = fma_f64(wv, lp[2], s2);
            s3 = fma_f64(wv, lp[3], s3);
        }
        c.col_mut(j)[i] = s0;
        c.col_mut(j + 1)[i] = s1;
        c.col_mut(j + 2)[i] = s2;
        c.col_mut(j + 3)[i] = s3;
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn syrk_rect_1<E: Eight>(
    w: ColRef<'_>,
    l_panel: &[[f64; 4]],
    r: usize,
    cj: &mut [f64],
    i0: usize,
    i1: usize,
    t0: usize,
    init_zero: bool,
) {
    let mut i = i0;
    while i + 8 <= i1 {
        let mut acc = if init_zero {
            E::splat(0.0)
        } else {
            load8::<E>(cj, i)
        };
        for (idx, lp) in l_panel.iter().enumerate() {
            acc = load8::<E>(w.col(t0 + idx), i).fma(E::splat(lp[r]), acc);
        }
        store8(acc, cj, i);
        i += 8;
    }
    if i + 4 <= i1 {
        let mut acc = if init_zero {
            E::Half::splat(0.0)
        } else {
            load4::<E::Half>(cj, i)
        };
        for (idx, lp) in l_panel.iter().enumerate() {
            acc = load4::<E::Half>(w.col(t0 + idx), i).fma(E::Half::splat(lp[r]), acc);
        }
        store4(acc, cj, i);
        i += 4;
    }
    while i < i1 {
        let mut acc = if init_zero { 0.0 } else { cj[i] };
        for (idx, lp) in l_panel.iter().enumerate() {
            acc = fma_f64(w.col(t0 + idx)[i], lp[r], acc);
        }
        cj[i] = acc;
        i += 1;
    }
}

/// Parallel equal-triangle-area lower-triangle SYRK:
/// `C_lo (+)= W * diag(d)^{-1} * W^T`.
fn syrk_lower_diag(w: ColRef<'_>, d: &[f64], c: ColMut<'_>, replace: bool, cfg: &GthConfig) {
    fn recurse(
        w: ColRef<'_>,
        d: &[f64],
        c_strip: ColMut<'_>,
        a: usize,
        depth: usize,
        replace: bool,
        cfg: &GthConfig,
    ) {
        let n = c_strip.nrows;
        let len = c_strip.ncols;
        let b = a + len;
        let ha = n - a;
        let hb = n - b;
        let area = ha.saturating_mul(ha).saturating_sub(hb.saturating_mul(hb)) / 2;
        let work = area.saturating_mul(w.ncols);
        if depth == 0 || len < 8 || work < 2 * cfg.grain {
            dispatch(SyrkLowerDiagJob {
                w,
                d,
                c_strip,
                col_offset: a,
                replace,
                mc: cfg.mc,
                kc: cfg.kc,
            });
            return;
        }
        // Equal-area split of lower triangle columns a..b:
        // ha^2 - hm^2 = hm^2 - hb^2 => hm = isqrt((ha^2 + hb^2) / 2).
        let hm = ((ha as u128 * ha as u128 + hb as u128 * hb as u128) / 2).isqrt() as usize;
        let raw_mid = n.saturating_sub(hm);
        let mid = ((raw_mid + 2) & !3).clamp(a + 4, b - 4);
        let (left, right) = c_strip.split_at_col_mut(mid - a);
        join_tasks(
            cfg.parallel,
            || recurse(w, d, left, a, depth - 1, replace, cfg),
            || recurse(w, d, right, mid, depth - 1, replace, cfg),
        );
    }

    let max_depth = (cfg.max_strips.ilog2() as usize).min(6);
    recurse(w, d, c, 0, max_depth, replace, cfg);
}

// ---------------------------------------------------------------------------
// Input validation & pivot guard
// ---------------------------------------------------------------------------

#[inline]
fn check_pivot(index: usize, pivot: f64, min_pivot: f64) -> Result<(), GthError> {
    if !pivot.is_finite() {
        return Err(GthError::PivotOverflow { index, pivot });
    }
    if pivot <= 0.0 || pivot < min_pivot {
        return Err(GthError::PivotTooSmall {
            index,
            pivot,
            min_pivot,
        });
    }
    Ok(())
}

#[inline]
fn validate_nonneg_slice(slice: &[f64]) -> Result<(), GthError> {
    for &v in slice {
        if !v.is_finite() {
            return Err(GthError::NonFiniteInput);
        }
        if v < 0.0 {
            return Err(GthError::NegativeInput);
        }
    }
    Ok(())
}

#[inline]
fn validate_finite_slice(slice: &[f64]) -> Result<(), GthError> {
    for &v in slice {
        if !v.is_finite() {
            return Err(GthError::NonFiniteInput);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Zero-allocation parallel strip partitioning
// ---------------------------------------------------------------------------

#[inline]
fn strip_width(n: usize, each: usize, cfg: &GthConfig) -> usize {
    (cfg.grain / each.max(1))
        .max(n.div_ceil(cfg.max_strips))
        .max(1)
        .next_multiple_of(cfg.strip)
}

fn col_strips(
    b: ColMut<'_>,
    c: ColMut<'_>,
    width: usize,
    pool: &mut [f64],
    slot_len: usize,
    parallel: bool,
    f: &(impl Fn(ColMut<'_>, ColMut<'_>, &mut [f64]) + Sync),
) {
    let count = b.ncols.div_ceil(width);
    if count <= 1 {
        f(b, c, &mut pool[..slot_len]);
        return;
    }
    let half_strips = count.div_ceil(2);
    let half_cols = half_strips * width;
    let (b1, b2) = b.split_at_col_mut(half_cols);
    let (c1, c2) = c.split_at_col_mut(half_cols);
    let (p1, p2) = pool.split_at_mut(half_strips * slot_len);
    join_tasks(
        parallel,
        || col_strips(b1, c1, width, p1, slot_len, parallel, f),
        || col_strips(b2, c2, width, p2, slot_len, parallel, f),
    );
}

fn row_strips(
    b: ColMut<'_>,
    width: usize,
    pool: &mut [f64],
    slot_len: usize,
    parallel: bool,
    f: &(impl Fn(ColMut<'_>, &mut [f64]) + Sync),
) {
    let count = b.nrows.div_ceil(width);
    if count <= 1 {
        f(b, &mut pool[..slot_len]);
        return;
    }
    let half_strips = count.div_ceil(2);
    let half_rows = half_strips * width;
    let (b1, b2) = b.split_at_row_mut(half_rows);
    let (p1, p2) = pool.split_at_mut(half_strips * slot_len);
    join_tasks(
        parallel,
        || row_strips(b1, width, p1, slot_len, parallel, f),
        || row_strips(b2, width, p2, slot_len, parallel, f),
    );
}

/// Copies `part` (`rows x cols`) into `strip[..rows * cols]` and replaces
/// `part` with `product(part, copy)`.
#[inline]
fn replace_block(
    mut part: ColMut<'_>,
    strip: &mut [f64],
    product: impl FnOnce(ColMut<'_>, ColRef<'_>),
) {
    let (rows, cols) = (part.nrows, part.ncols);
    if rows == 0 || cols == 0 {
        return;
    }
    let buf = &mut strip[..rows * cols];
    for (j, dst) in buf.chunks_exact_mut(rows).enumerate() {
        dst.copy_from_slice(part.col(j));
    }
    let copy = ColRef::from_slice_strided(buf, rows, cols, rows);
    product(part.rb_mut(), copy);
}

// ---------------------------------------------------------------------------
// Triangular inverse application helpers (left, right, right_inv_lt)
// ---------------------------------------------------------------------------

/// `b <- (I - L)^{-1} b` where `a` (`p x p`) holds `L` strictly below the
/// diagonal and `inverse` holds `(I - L)^{-1}` of each leaf tile at stride
/// `inv_stride_tiles * block * block`.
fn left_inv_l(
    a: ColRef<'_>,
    inverse: &[f64],
    mut b: ColMut<'_>,
    strip: &mut [f64],
    inv_tiles_per_block: usize,
    cfg: &GthConfig,
) {
    let p = a.nrows;
    let block = cfg.block;
    if p <= block {
        let tile = block * block;
        let below = ColRef::from_slice_strided(&inverse[..tile], p, p, block);
        let n = b.ncols;
        let mut j = 0;
        while j < n {
            let take = cfg.strip.min(n - j);
            let part = b.subcols_mut(j, take);
            replace_block(part, strip, |part, copy| {
                gemm_nn(below, copy, part, true, cfg);
            });
            j += take;
        }
        return;
    }
    let h = gth_block_half(p, block);
    let (a11, _, a21, a22) = a.split_at(h, h);
    let (inv1, inv2) = inverse.split_at(inv_tiles_per_block * block * h);
    let (mut b1, mut b2) = b.split_at_row_mut(h);
    left_inv_l(a11, inv1, b1.rb_mut(), strip, inv_tiles_per_block, cfg);
    gemm_nn(a21, b1.rb(), b2.rb_mut(), false, cfg);
    left_inv_l(a22, inv2, b2, strip, inv_tiles_per_block, cfg);
}

/// `b <- b (S - U)^{-1}` for nonsymmetric GTH.
fn right_inv_su(
    a: ColRef<'_>,
    inverse: &[f64],
    mut b: ColMut<'_>,
    strip: &mut [f64],
    cfg: &GthConfig,
) {
    let p = a.nrows;
    let block = cfg.block;
    if p <= block {
        let tile = block * block;
        let above = ColRef::from_slice_strided(&inverse[tile..2 * tile], p, p, block);
        let n = b.nrows;
        let mut i = 0;
        while i < n {
            let take = cfg.strip.min(n - i);
            let part = b.subrows_mut(i, take);
            replace_block(part, strip, |part, copy| {
                gemm_nn(copy, above, part, true, cfg);
            });
            i += take;
        }
        return;
    }
    let h = gth_block_half(p, block);
    let (a11, a12, _, a22) = a.split_at(h, h);
    let (inv1, inv2) = inverse.split_at(2 * block * h);
    let (mut b1, mut b2) = b.split_at_col_mut(h);
    right_inv_su(a11, inv1, b1.rb_mut(), strip, cfg);
    gemm_nn(b1.rb(), a12, b2.rb_mut(), false, cfg);
    right_inv_su(a22, inv2, b2, strip, cfg);
}

/// Parallel row-strip [`right_inv_su`].
fn rights_inv_su(a: ColRef<'_>, inverse: &[f64], b: ColMut<'_>, pool: &mut [f64], cfg: &GthConfig) {
    let (n, p) = (b.nrows, a.nrows);
    let wide = strip_width(n, (p * p / 2).max(1), cfg);
    let slot_len = cfg.block * cfg.strip;
    row_strips(b, wide, pool, slot_len, cfg.parallel, &|part, strip| {
        right_inv_su(a, inverse, part, strip, cfg);
    });
}

/// `b <- b (I - L)^{-T}` for symmetric conductance GTH.
fn right_inv_lt(
    a: ColRef<'_>,
    inverse: &[f64],
    mut b: ColMut<'_>,
    strip: &mut [f64],
    cfg: &GthConfig,
) {
    let p = a.nrows;
    let block = cfg.block;
    if p <= block {
        let tile = block * block;
        let inv_l = ColRef::from_slice_strided(&inverse[..tile], p, p, block);
        let n = b.nrows;
        let mut i = 0;
        while i < n {
            let take = cfg.strip.min(n - i);
            let part = b.subrows_mut(i, take);
            replace_block(part, strip, |part, copy| {
                // copy * inv_l^T = copy * (I - L)^{-T}
                gemm_nt(copy, inv_l, part, true, cfg);
            });
            i += take;
        }
        return;
    }
    let h = gth_block_half(p, block);
    let (a11, _, a21, a22) = a.split_at(h, h);
    let (inv1, inv2) = inverse.split_at(block * h);
    let (mut b1, mut b2) = b.split_at_col_mut(h);
    right_inv_lt(a11, inv1, b1.rb_mut(), strip, cfg);
    // b2 += b1 * L_21^T where L_21 is stored in a21 ((p - h) x h).
    gemm_nt(b1.rb(), a21, b2.rb_mut(), false, cfg);
    right_inv_lt(a22, inv2, b2, strip, cfg);
}

/// Parallel row-strip [`right_inv_lt`].
fn rights_inv_lt(a: ColRef<'_>, inverse: &[f64], b: ColMut<'_>, pool: &mut [f64], cfg: &GthConfig) {
    let (n, p) = (b.nrows, a.nrows);
    let wide = strip_width(n, (p * p / 2).max(1), cfg);
    let slot_len = cfg.block * cfg.strip;
    row_strips(b, wide, pool, slot_len, cfg.parallel, &|part, strip| {
        right_inv_lt(a, inverse, part, strip, cfg);
    });
}

// ---------------------------------------------------------------------------
// Leaf diagonal-block elimination & inversion (nonsymmetric and symmetric)
// ---------------------------------------------------------------------------

struct TileScratch<'a> {
    t: &'a mut [f64],
    l: &'a mut [f64],
    u: &'a mut [f64],
    past: &'a mut [f64],
    x: &'a mut [f64],
}

struct TileNonsymJob<'a> {
    a: ColMut<'a>,
    out: &'a [f64],
    pivot: &'a mut [f64],
    inverse: &'a mut [f64],
    block: usize,
    piv_offset: usize,
    min_pivot: f64,
    scratch: TileScratch<'a>,
}

impl Job for TileNonsymJob<'_> {
    type Out = Result<(), GthError>;

    #[inline(always)]
    fn run<E: Eight>(mut self) -> Result<(), GthError> {
        let p = self.pivot.len();
        let b = self.block;
        let tile = b * b;
        let t_buf = &mut self.scratch.t[..tile];
        let l_buf = &mut self.scratch.l[..tile];
        let u_buf = &mut self.scratch.u[..tile];
        let past = &mut self.scratch.past[..b];
        let x = &mut self.scratch.x[..b];

        t_buf.fill(0.0);
        l_buf.fill(0.0);
        u_buf.fill(0.0);
        past.fill(0.0);

        for j in 0..p {
            t_buf[j * b..j * b + p].copy_from_slice(self.a.col(j));
        }
        past[..p].copy_from_slice(self.out);

        for k in 0..p {
            let (mut sum, mut rest) = (past[k], 0.0);
            for j in k + 1..p {
                let (total, lost) = two_sum(sum, t_buf[j * b + k]);
                sum = total;
                rest += lost;
            }
            let s = sum + rest;
            check_pivot(self.piv_offset + k, s, self.min_pivot)?;
            self.pivot[k] = s;

            let tk = &mut t_buf[k * b..(k + 1) * b];
            let lk = &mut l_buf[k * b..(k + 1) * b];
            let uk = &mut u_buf[k * b..(k + 1) * b];
            for i in 0..p {
                let rate = tk[i];
                if i > k {
                    let lv = rate / s;
                    lk[i] = lv;
                    tk[i] = lv;
                } else if i < k {
                    uk[i] = rate;
                }
            }

            let lk_ref = &l_buf[k * b..(k + 1) * b];
            for j in k + 1..p {
                let rate = t_buf[j * b + k];
                add_scaled_vec::<E>(&mut t_buf[j * b..(j + 1) * b], lk_ref, rate);
            }
            let rate = past[k];
            add_scaled_vec::<E>(past, lk_ref, rate);
        }

        for j in 0..p {
            self.a.col_mut(j).copy_from_slice(&t_buf[j * b..j * b + p]);
        }

        let (below, above) = self.inverse[..2 * tile].split_at_mut(tile);
        for j in 0..p {
            x.fill(0.0);
            x[j] = 1.0;
            for k in j..p {
                let scale = x[k];
                add_scaled_vec::<E>(x, &l_buf[k * b..(k + 1) * b], scale);
            }
            below[j * b..(j + 1) * b].copy_from_slice(x);

            x.fill(0.0);
            x[j] = 1.0;
            for k in (0..=j).rev() {
                x[k] /= self.pivot[k];
                let scale = x[k];
                add_scaled_vec::<E>(x, &u_buf[k * b..(k + 1) * b], scale);
            }
            above[j * b..(j + 1) * b].copy_from_slice(x);
        }
        Ok(())
    }
}

struct TileSymJob<'a> {
    a: ColMut<'a>,
    out: &'a [f64],
    pivot: &'a mut [f64],
    inverse: &'a mut [f64],
    block: usize,
    piv_offset: usize,
    min_pivot: f64,
    t: &'a mut [f64],
    l: &'a mut [f64],
    past: &'a mut [f64],
    x: &'a mut [f64],
}

impl Job for TileSymJob<'_> {
    type Out = Result<(), GthError>;

    #[inline(always)]
    fn run<E: Eight>(mut self) -> Result<(), GthError> {
        let p = self.pivot.len();
        let b = self.block;
        let tile = b * b;
        let t_buf = &mut self.t[..tile];
        let l_buf = &mut self.l[..tile];
        let past = &mut self.past[..b];
        let x = &mut self.x[..b];

        t_buf.fill(0.0);
        l_buf.fill(0.0);
        past.fill(0.0);

        for j in 0..p {
            let src = self.a.col(j);
            if j + 1 < p {
                t_buf[j * b + j + 1..j * b + p].copy_from_slice(&src[j + 1..p]);
            }
        }
        past[..p].copy_from_slice(self.out);

        for k in 0..p {
            let (mut sum, mut rest) = (past[k], 0.0);
            for &v in &t_buf[k * b + k + 1..k * b + p] {
                let (total, lost) = two_sum(sum, v);
                sum = total;
                rest += lost;
            }
            let d = sum + rest;
            check_pivot(self.piv_offset + k, d, self.min_pivot)?;
            self.pivot[k] = d;

            // Keep unscaled C_{jk} in `x` while writing `L_{ik} = C_{ik} / d`.
            let tk = &mut t_buf[k * b..(k + 1) * b];
            let lk = &mut l_buf[k * b..(k + 1) * b];
            for i in k + 1..p {
                let w = tk[i];
                x[i] = w;
                let lv = w / d;
                lk[i] = lv;
                tk[i] = lv;
            }

            let lk_ref = &l_buf[k * b..(k + 1) * b];
            for j in k + 1..p {
                let rate = x[j];
                add_scaled_vec::<E>(&mut t_buf[j * b..(j + 1) * b], lk_ref, rate);
            }
            let rate = past[k];
            add_scaled_vec::<E>(past, lk_ref, rate);
        }

        // Write back only the strict lower triangle `i > j`.
        for j in 0..p {
            if j + 1 < p {
                self.a.col_mut(j)[j + 1..p].copy_from_slice(&t_buf[j * b + j + 1..j * b + p]);
            }
        }

        // Form `(I - L)^{-1}` in `inverse[..tile]`.
        let below = &mut self.inverse[..tile];
        for j in 0..p {
            x.fill(0.0);
            x[j] = 1.0;
            for k in j..p {
                let scale = x[k];
                add_scaled_vec::<E>(x, &l_buf[k * b..(k + 1) * b], scale);
            }
            below[j * b..(j + 1) * b].copy_from_slice(x);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Recursive blocked elimination (nonsymmetric & symmetric)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn in_blocks_nonsym(
    mut a: ColMut<'_>,
    out: &mut [f64],
    pivot: &mut [f64],
    inverse: &mut [f64],
    rec_past: &mut [f64],
    rec_rest: &mut [f64],
    strip_pool: &mut [f64],
    tile_t: &mut [f64],
    tile_l: &mut [f64],
    tile_u: &mut [f64],
    tile_past: &mut [f64],
    tile_x: &mut [f64],
    piv_offset: usize,
    cfg: &GthConfig,
) -> Result<(), GthError> {
    let p = a.nrows;
    let block = cfg.block;
    if p <= block {
        return dispatch(TileNonsymJob {
            a,
            out,
            pivot,
            inverse,
            block,
            piv_offset,
            min_pivot: cfg.min_pivot,
            scratch: TileScratch {
                t: tile_t,
                l: tile_l,
                u: tile_u,
                past: tile_past,
                x: tile_x,
            },
        });
    }

    let h = gth_block_half(p, block);
    let (mut a11, a12, mut a21, mut a22) = a.rb_mut().split_at_mut(h, h);
    let (out1, out2) = out.split_at_mut(h);
    let (pivot1, pivot2) = pivot.split_at_mut(h);
    let (inv1, inv2) = inverse.split_at_mut(2 * block * h);

    let (past, next_rec_past) = rec_past.split_at_mut(h);
    let (rest, next_rec_rest) = rec_rest.split_at_mut(h);
    past.copy_from_slice(out1);
    rest.fill(0.0);
    for j in 0..p - h {
        add_slice_sum2(past, rest, a12.col(j));
    }
    for (s, &r) in past.iter_mut().zip(rest.iter()) {
        *s += r;
    }

    in_blocks_nonsym(
        a11.rb_mut(),
        past,
        pivot1,
        inv1,
        next_rec_past,
        next_rec_rest,
        strip_pool,
        tile_t,
        tile_l,
        tile_u,
        tile_past,
        tile_x,
        piv_offset,
        cfg,
    )?;

    let (a11_ref, inv1_ref) = (a11.rb(), &*inv1);
    rights_inv_su(a11_ref, inv1_ref, a21.rb_mut(), strip_pool, cfg);
    let a21_ref = a21.rb();

    let wide = strip_width(p - h, (h * (h / 2 + p - h)).max(1), cfg);
    let slot_len = block * cfg.strip;
    col_strips(
        a12,
        a22.rb_mut(),
        wide,
        strip_pool,
        slot_len,
        cfg.parallel,
        &|mut b, c, strip| {
            left_inv_l(a11_ref, inv1_ref, b.rb_mut(), strip, 2, cfg);
            gemm_nn(a21_ref, b.rb(), c, false, cfg);
        },
    );

    let mut out1_mat = ColMut::from_slice(out1, h, 1);
    left_inv_l(
        a11_ref,
        inv1_ref,
        out1_mat.rb_mut(),
        &mut strip_pool[..slot_len],
        2,
        cfg,
    );
    let out2_mat = ColMut::from_slice(out2, p - h, 1);
    gemm_nn(a21_ref, out1_mat.rb(), out2_mat, false, cfg);

    in_blocks_nonsym(
        a22,
        out2,
        pivot2,
        inv2,
        rec_past,
        rec_rest,
        strip_pool,
        tile_t,
        tile_l,
        tile_u,
        tile_past,
        tile_x,
        piv_offset + h,
        cfg,
    )
}

#[allow(clippy::too_many_arguments)]
fn in_blocks_sym(
    mut a: ColMut<'_>,
    out: &mut [f64],
    pivot: &mut [f64],
    inverse: &mut [f64],
    rec_past: &mut [f64],
    strip_pool: &mut [f64],
    tile_t: &mut [f64],
    tile_l: &mut [f64],
    tile_past: &mut [f64],
    tile_x: &mut [f64],
    piv_offset: usize,
    cfg: &GthConfig,
) -> Result<(), GthError> {
    let p = a.nrows;
    let block = cfg.block;
    if p <= block {
        return dispatch(TileSymJob {
            a,
            out,
            pivot,
            inverse,
            block,
            piv_offset,
            min_pivot: cfg.min_pivot,
            t: tile_t,
            l: tile_l,
            past: tile_past,
            x: tile_x,
        });
    }

    let h = gth_block_half(p, block);
    let (mut a11, _, mut a21, mut a22) = a.rb_mut().split_at_mut(h, h);
    let (out1, out2) = out.split_at_mut(h);
    let (pivot1, pivot2) = pivot.split_at_mut(h);
    let (inv1, inv2) = inverse.split_at_mut(block * h);

    // Total conductance out of `a11` equals `out1[k] + sum_i a21[i, k]`.
    let (past, next_rec_past) = rec_past.split_at_mut(h);
    for (k, slot) in past.iter_mut().enumerate() {
        let col_sum = sum_nonneg(a21.col(k));
        let (s, e) = two_sum(out1[k], col_sum);
        *slot = s + e;
    }

    in_blocks_sym(
        a11.rb_mut(),
        past,
        pivot1,
        inv1,
        next_rec_past,
        strip_pool,
        tile_t,
        tile_l,
        tile_past,
        tile_x,
        piv_offset,
        cfg,
    )?;

    let (a11_ref, inv1_ref) = (a11.rb(), &*inv1);
    // W_21 = C_21 * (I - L_11)^{-T}
    rights_inv_lt(a11_ref, inv1_ref, a21.rb_mut(), strip_pool, cfg);
    // C_22_lo += W_21 * D_11^{-1} * W_21^T (strict lower triangle only)
    syrk_lower_diag(a21.rb(), pivot1, a22.rb_mut(), false, cfg);
    // L_21 = W_21 * D_11^{-1}
    for (k, &dk) in pivot1.iter().enumerate() {
        for v in a21.col_mut(k) {
            *v /= dk;
        }
    }

    let a21_ref = a21.rb();
    let slot_len = block * cfg.strip;
    let mut out1_mat = ColMut::from_slice(out1, h, 1);
    left_inv_l(
        a11_ref,
        inv1_ref,
        out1_mat.rb_mut(),
        &mut strip_pool[..slot_len],
        1,
        cfg,
    );
    let out2_mat = ColMut::from_slice(out2, p - h, 1);
    gemm_nn(a21_ref, out1_mat.rb(), out2_mat, false, cfg);

    in_blocks_sym(
        a22,
        out2,
        pivot2,
        inv2,
        rec_past,
        strip_pool,
        tile_t,
        tile_l,
        tile_past,
        tile_x,
        piv_offset + h,
        cfg,
    )
}

// ---------------------------------------------------------------------------
// Direct pivot-by-pivot elimination for small fronts (`p <= FEW_PIVOTS`)
// ---------------------------------------------------------------------------

fn one_by_one_nonsym(
    low: &mut [f64],
    up: &mut [f64],
    pivot: &mut [f64],
    out: &mut [f64],
    min_pivot: f64,
) -> Result<(), GthError> {
    let p = pivot.len();
    let m = low.len() / p;
    for k in 0..p {
        let (done, later) = low.split_at_mut((k + 1) * m);
        let (mut sum, mut rest) = (out[k], 0.0);
        for column in later.chunks_exact(m) {
            let (total, lost) = two_sum(sum, column[k]);
            sum = total;
            rest += lost;
        }
        let s = sum + rest;
        check_pivot(k, s, min_pivot)?;
        pivot[k] = s;
        let l = &mut done[k * m + k + 1..];
        for rate in l.iter_mut() {
            *rate /= s;
        }
        for column in later.chunks_exact_mut(m) {
            let rate = column[k];
            for (dst, &lv) in column[k + 1..].iter_mut().zip(&*l) {
                *dst = fma_f64(lv, rate, *dst);
            }
        }
        let own = out[k];
        for (dst, &lv) in out[k + 1..].iter_mut().zip(&*l) {
            *dst = fma_f64(lv, own, *dst);
        }
    }
    for column in up.chunks_exact_mut(p) {
        for k in 0..p - 1 {
            let rate = column[k];
            for i in k + 1..p {
                column[i] = fma_f64(low[k * m + i], rate, column[i]);
            }
        }
    }
    Ok(())
}

fn one_by_one_sym(
    low: &mut [f64],
    up: &mut [f64],
    pivot: &mut [f64],
    out: &mut [f64],
    next_low: &mut [f64],
    next_up: &mut [f64],
    min_pivot: f64,
) -> Result<(), GthError> {
    let p = pivot.len();
    let m = low.len() / p;
    let c = m - p;
    let cols = up.len() / p;
    next_low.fill(0.0);

    let mut w_piv = [0.0f64; FEW_PIVOTS];
    for k in 0..p {
        let (done, later) = low.split_at_mut((k + 1) * m);
        let col_k = &mut done[k * m..(k + 1) * m];
        let (mut sum, mut rest) = (out[k], 0.0);
        for &v in &col_k[k + 1..p] {
            let (total, lost) = two_sum(sum, v);
            sum = total;
            rest += lost;
        }
        let d = sum + rest;
        check_pivot(k, d, min_pivot)?;
        pivot[k] = d;

        // Save unscaled pivot-to-pivot conductances before dividing column k.
        for j in k + 1..p {
            w_piv[j - k - 1] = col_k[j];
            col_k[j] /= d;
        }

        // Update strict lower triangle of later pivot columns using unscaled `w_piv`
        // on pivot rows and unscaled `col_k[p..m]` / `d` on border rows.
        for (rel_j, later_col) in later.chunks_exact_mut(m).enumerate() {
            let j = k + 1 + rel_j;
            let wj = w_piv[rel_j];
            for i in j + 1..p {
                later_col[i] = fma_f64(col_k[i], wj, later_col[i]);
            }
            let lj = col_k[j];
            for i in p..m {
                // `col_k[i]` is still unscaled `w_i`, and `lj = w_j / d`.
                later_col[i] = fma_f64(col_k[i], lj, later_col[i]);
            }
        }

        // Update `out` for later pivots.
        let own = out[k];
        for i in k + 1..p {
            out[i] = fma_f64(col_k[i], own, out[i]);
        }

        // Update border-to-border strict lower triangle `next_low` and scale
        // border rows of column `k` in-place to `L_{p+j, k} = w_j / d`.
        for j in 0..c {
            let lj = col_k[p + j] / d;
            col_k[p + j] = lj;
            let dst_col = &mut next_low[j * c..(j + 1) * c];
            for i in j + 1..c {
                // `col_k[p + i]` is still unscaled `w_i`.
                dst_col[i] = fma_f64(col_k[p + i], lj, dst_col[i]);
            }
        }
    }

    if cols > 0 {
        for (q, up_col) in up.chunks_exact_mut(p).enumerate() {
            for k in 0..p - 1 {
                let rate = up_col[k];
                for i in k + 1..p {
                    up_col[i] = fma_f64(low[k * m + i], rate, up_col[i]);
                }
            }
            if c > 0 {
                let dst = &mut next_up[q * c..(q + 1) * c];
                dst.fill(0.0);
                for (k, &rate) in up_col.iter().enumerate() {
                    let l_border = &low[k * m + p..(k + 1) * m];
                    for (d_slot, &lv) in dst.iter_mut().zip(l_border) {
                        *d_slot = fma_f64(lv, rate, *d_slot);
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Public Dense GTH & Symmetric Conductance Frontal Elimination API
// ---------------------------------------------------------------------------

/// Eliminates one dense nonsymmetric front of `p = pivot.len()` pivots and `c`
/// border states without subtraction, factoring `M = (I - L)(S - U)`.
///
/// # Layout (column-major)
///
/// - `low` has length `(p + c) * p`: column `j` (`0..p`) holds rates into pivot
///   `j` from all `p + c` states. On return, `low[0..p, 0..p]` holds `L_11`
///   strictly below the diagonal, self-return rates on the diagonal, and `U_11`
///   strictly above it; `low[p..p + c, 0..p]` holds `L_21`.
/// - `up` has length `p * cols`: the first `out_cols` columns (`0..out_cols`)
///   hold nonnegative outgoing rates from the `p` pivots past the pivots (for
///   example `c` border columns plus absorbing exit columns); the remaining
///   `cols - out_cols` columns hold right-hand sides (which may be signed) that
///   enter no pivot. On return, `up` is replaced by `(I - L_11)^{-1} up`.
/// - `pivot` has length `p`: on return, holds the positive diagonal sums `s_k`.
/// - `next` has length `c * cols`: on return, overwritten with `L_21 * up_new`,
///   the Schur complement update to the border rates and border right-hand sides.
///
/// # Errors
///
/// Returns [`GthError::ShapeMismatch`], [`GthError::NonFiniteInput`],
/// [`GthError::NegativeInput`], [`GthError::PivotTooSmall`], or
/// [`GthError::PivotOverflow`].
#[allow(clippy::too_many_arguments)]
pub fn gth_eliminate_front(
    low: &mut [f64],
    up: &mut [f64],
    out_cols: usize,
    pivot: &mut [f64],
    next: &mut [f64],
    config: &GthConfig,
    work: &mut GthWork,
) -> Result<(), GthError> {
    let p = pivot.len();
    if p == 0 {
        return if low.is_empty() && up.is_empty() && next.is_empty() && out_cols == 0 {
            Ok(())
        } else {
            Err(GthError::ShapeMismatch)
        };
    }
    if !low.len().is_multiple_of(p) || !up.len().is_multiple_of(p) {
        return Err(GthError::ShapeMismatch);
    }
    let m = low.len() / p;
    if m < p {
        return Err(GthError::ShapeMismatch);
    }
    let c = m - p;
    let cols = up.len() / p;
    if out_cols > cols || next.len() != c * cols {
        return Err(GthError::ShapeMismatch);
    }

    validate_nonneg_slice(low)?;
    validate_nonneg_slice(&up[..p * out_cols])?;
    validate_finite_slice(&up[p * out_cols..])?;

    let cfg = config.sanitized();
    work.ensure(p, &cfg, false);

    let GthWork {
        inverse,
        strip_pool,
        out,
        rest,
        rec_past,
        rec_rest,
        tile_t,
        tile_l,
        tile_u,
        tile_past,
        tile_x,
    } = work;

    for col in up[..p * out_cols].chunks_exact(p) {
        add_slice_sum2(out, rest, col);
    }
    for (s, &r) in out.iter_mut().zip(rest.iter()) {
        *s += r;
    }

    let few = p <= FEW_PIVOTS;
    if few {
        one_by_one_nonsym(low, up, pivot, out, cfg.min_pivot)?;
    }

    let mut low_mat = ColMut::from_slice_strided(low, m, p, m);
    let (mut own, mut below) = low_mat.rb_mut().split_at_row_mut(p);
    if !few {
        in_blocks_nonsym(
            own.rb_mut(),
            out,
            pivot,
            inverse,
            rec_past,
            rec_rest,
            strip_pool,
            tile_t,
            tile_l,
            tile_u,
            tile_past,
            tile_x,
            0,
            &cfg,
        )?;
        if c > 0 {
            rights_inv_su(own.rb(), inverse, below.rb_mut(), strip_pool, &cfg);
        }
    }

    if cols > 0 {
        let (own_ref, below_ref, inv_ref) = (own.rb(), below.rb(), &*inverse);
        let up_mat = ColMut::from_slice(up, p, cols);
        let next_mat = ColMut::from_slice(next, c, cols);
        let wide = strip_width(cols, (p * (p / 2 + c)).max(1), &cfg);
        let slot_len = cfg.block * cfg.strip;
        col_strips(
            up_mat,
            next_mat,
            wide,
            strip_pool,
            slot_len,
            cfg.parallel,
            &|mut up_s, next_s, strip| {
                if !few {
                    left_inv_l(own_ref, inv_ref, up_s.rb_mut(), strip, 2, &cfg);
                }
                if c > 0 {
                    gemm_nn(below_ref, up_s.rb(), next_s, true, &cfg);
                }
            },
        );
    }
    Ok(())
}

/// Eliminates one dense symmetric conductance front of `p = pivot.len()` pivots
/// and `c` border states without subtraction, factoring `H = (I - L) D (I - L)^T`.
///
/// # Layout (column-major, strict lower triangle)
///
/// - `low` has length `(p + c) * p`: column `j` (`0..p`) stores symmetric
///   nonnegative conductances `C_{i, j} = C_{j, i}` for `i > j` (rows `j+1..p`
///   are pivot-to-pivot conductances; rows `p..p+c` are border-to-pivot
///   conductances). Entries with `i <= j` are ignored and left untouched.
///   On return, strict lower entries `i > j` hold `L_11` (`i < p`) and `L_21`
///   (`i >= p`).
/// - `up` has length `p * cols`: the first `out_cols` columns hold nonnegative
///   external/absorbing exit conductances out of each pivot; the remaining
///   `cols - out_cols` columns hold right-hand sides (for example stationary
///   weights `pi`, entry indicators, or committor sinks). On return, `up` is
///   replaced by `(I - L_11)^{-1} up`.
/// - `pivot` has length `p`: on return, holds the positive diagonal pivots `d_k`.
/// - `next_low` has length `c * c`: on return, strict lower triangle `i > j` is
///   overwritten with `W_21 D_11^{-1} W_21^T` (the symmetric Schur update to
///   border conductances), and entries `i <= j` are zeroed.
/// - `next_up` has length `c * cols`: on return, overwritten with `L_21 * up_new`.
///
/// # Errors
///
/// Returns [`GthError::ShapeMismatch`], [`GthError::NonFiniteInput`],
/// [`GthError::NegativeInput`], [`GthError::PivotTooSmall`], or
/// [`GthError::PivotOverflow`].
#[allow(clippy::too_many_arguments)]
pub fn gth_sym_eliminate_front(
    low: &mut [f64],
    up: &mut [f64],
    out_cols: usize,
    pivot: &mut [f64],
    next_low: &mut [f64],
    next_up: &mut [f64],
    config: &GthConfig,
    work: &mut GthWork,
) -> Result<(), GthError> {
    let p = pivot.len();
    if p == 0 {
        return if low.is_empty()
            && up.is_empty()
            && next_low.is_empty()
            && next_up.is_empty()
            && out_cols == 0
        {
            Ok(())
        } else {
            Err(GthError::ShapeMismatch)
        };
    }
    if !low.len().is_multiple_of(p) || !up.len().is_multiple_of(p) {
        return Err(GthError::ShapeMismatch);
    }
    let m = low.len() / p;
    if m < p {
        return Err(GthError::ShapeMismatch);
    }
    let c = m - p;
    let cols = up.len() / p;
    if out_cols > cols || next_low.len() != c * c || next_up.len() != c * cols {
        return Err(GthError::ShapeMismatch);
    }

    // Validate only the strict lower triangle `i > j` of `low`.
    for j in 0..p {
        validate_nonneg_slice(&low[j * m + j + 1..(j + 1) * m])?;
    }
    validate_nonneg_slice(&up[..p * out_cols])?;
    validate_finite_slice(&up[p * out_cols..])?;

    let cfg = config.sanitized();
    work.ensure(p, &cfg, true);

    let GthWork {
        inverse,
        strip_pool,
        out,
        rest,
        rec_past,
        tile_t,
        tile_l,
        tile_past,
        tile_x,
        ..
    } = work;

    // External exit conductances `up[0..out_cols]` plus border conductances `low[p..m, 0..p]`.
    for col in up[..p * out_cols].chunks_exact(p) {
        add_slice_sum2(out, rest, col);
    }
    for (k, (s, &r)) in out.iter_mut().zip(rest.iter()).enumerate() {
        let exit_sum = *s + r;
        if c > 0 {
            let border_sum = sum_nonneg(&low[k * m + p..(k + 1) * m]);
            let (tot, lost) = two_sum(exit_sum, border_sum);
            *s = tot + lost;
        } else {
            *s = exit_sum;
        }
    }

    if p <= FEW_PIVOTS {
        return one_by_one_sym(low, up, pivot, out, next_low, next_up, cfg.min_pivot);
    }

    let mut low_mat = ColMut::from_slice_strided(low, m, p, m);
    let (mut own, mut below) = low_mat.rb_mut().split_at_row_mut(p);
    in_blocks_sym(
        own.rb_mut(),
        out,
        pivot,
        inverse,
        rec_past,
        strip_pool,
        tile_t,
        tile_l,
        tile_past,
        tile_x,
        0,
        &cfg,
    )?;

    if c > 0 {
        let (own_ref, inv_ref) = (own.rb(), &*inverse);
        // W_21 = C_21 * (I - L_11)^{-T}
        rights_inv_lt(own_ref, inv_ref, below.rb_mut(), strip_pool, &cfg);
        // next_low = strict lower triangle of W_21 * D_11^{-1} * W_21^T
        let next_low_mat = ColMut::from_slice(next_low, c, c);
        syrk_lower_diag(below.rb(), pivot, next_low_mat, true, &cfg);
        // L_21 = W_21 * D_11^{-1}
        for (k, &dk) in pivot.iter().enumerate() {
            for v in below.col_mut(k) {
                *v /= dk;
            }
        }
    }

    if cols > 0 {
        let (own_ref, below_ref, inv_ref) = (own.rb(), below.rb(), &*inverse);
        let up_mat = ColMut::from_slice(up, p, cols);
        let next_up_mat = ColMut::from_slice(next_up, c, cols);
        let wide = strip_width(cols, (p * (p / 2 + c)).max(1), &cfg);
        let slot_len = cfg.block * cfg.strip;
        col_strips(
            up_mat,
            next_up_mat,
            wide,
            strip_pool,
            slot_len,
            cfg.parallel,
            &|mut up_s, next_s, strip| {
                left_inv_l(own_ref, inv_ref, up_s.rb_mut(), strip, 1, &cfg);
                if c > 0 {
                    gemm_nn(below_ref, up_s.rb(), next_s, true, &cfg);
                }
            },
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Dense GTH & symmetric LDL^T triangular solves (multi-RHS, compensated Dot2)
// ---------------------------------------------------------------------------

/// Solves `M X = B` (`TriTrans::NoTrans`) or `M^T X = B` (`TriTrans::Trans`)
/// in-place on `b` using a nonsymmetric GTH factorization `M = (I - L)(S - U)`.
///
/// `low` is column-major with leading dimension `ld >= p`, holding `L` strictly
/// below the diagonal and `U` strictly above it; `pivot` has length `p`.
/// `b` is column-major `p x nrhs` with leading dimension `ldb >= p`.
#[allow(clippy::too_many_arguments)]
pub fn gth_solve_colmajor(
    low: &[f64],
    p: usize,
    ld: usize,
    pivot: &[f64],
    b: &mut [f64],
    nrhs: usize,
    ldb: usize,
    trans: TriTrans,
    work: &mut TrsmWork,
) -> Result<(), GthError> {
    if pivot.len() != p {
        return Err(GthError::ShapeMismatch);
    }
    if p == 0 || nrhs == 0 {
        return Ok(());
    }
    match trans {
        TriTrans::NoTrans => {
            trsm_dot2_colmajor_with_work(
                TriUpLo::Lower,
                TriDiag::Unit,
                TriTrans::NoTrans,
                TriSign::SubtractionFree,
                low,
                p,
                ld,
                None,
                b,
                nrhs,
                ldb,
                work,
            )?;
            trsm_dot2_colmajor_with_work(
                TriUpLo::Upper,
                TriDiag::NonUnit,
                TriTrans::NoTrans,
                TriSign::SubtractionFree,
                low,
                p,
                ld,
                Some(pivot),
                b,
                nrhs,
                ldb,
                work,
            )?;
        }
        TriTrans::Trans => {
            trsm_dot2_colmajor_with_work(
                TriUpLo::Upper,
                TriDiag::NonUnit,
                TriTrans::Trans,
                TriSign::SubtractionFree,
                low,
                p,
                ld,
                Some(pivot),
                b,
                nrhs,
                ldb,
                work,
            )?;
            trsm_dot2_colmajor_with_work(
                TriUpLo::Lower,
                TriDiag::Unit,
                TriTrans::Trans,
                TriSign::SubtractionFree,
                low,
                p,
                ld,
                None,
                b,
                nrhs,
                ldb,
                work,
            )?;
        }
    }
    Ok(())
}

/// Solves `H X = B` in-place on `b` using a symmetric conductance GTH
/// factorization `H = (I - L) D (I - L)^T`.
///
/// `low` is column-major with leading dimension `ld >= p` holding `L` strictly
/// below the diagonal; `pivot` holds `D` of length `p`.
/// `b` is column-major `p x nrhs` with leading dimension `ldb >= p`.
#[allow(clippy::too_many_arguments)]
pub fn gth_sym_solve_colmajor(
    low: &[f64],
    p: usize,
    ld: usize,
    pivot: &[f64],
    b: &mut [f64],
    nrhs: usize,
    ldb: usize,
    work: &mut TrsmWork,
) -> Result<(), GthError> {
    if pivot.len() != p || ld < p || ldb < p || b.len() < nrhs * ldb {
        return Err(GthError::ShapeMismatch);
    }
    if p == 0 || nrhs == 0 {
        return Ok(());
    }
    for (i, &d) in pivot.iter().enumerate() {
        check_pivot(i, d, 0.0)?;
    }
    trsm_dot2_colmajor_with_work(
        TriUpLo::Lower,
        TriDiag::Unit,
        TriTrans::NoTrans,
        TriSign::SubtractionFree,
        low,
        p,
        ld,
        None,
        b,
        nrhs,
        ldb,
        work,
    )?;
    for r in 0..nrhs {
        let col = &mut b[r * ldb..r * ldb + p];
        for (x, &d) in col.iter_mut().zip(pivot) {
            *x /= d;
        }
    }
    trsm_dot2_colmajor_with_work(
        TriUpLo::Lower,
        TriDiag::Unit,
        TriTrans::Trans,
        TriSign::SubtractionFree,
        low,
        p,
        ld,
        None,
        b,
        nrhs,
        ldb,
        work,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// 4-lane and 8-lane AoSoA SIMD-batched GTH & symmetric LDL^T kernels
// ---------------------------------------------------------------------------

#[inline]
fn validate_nonneg_lanes<const W: usize>(slice: &[[f64; W]]) -> Result<(), GthError> {
    for row in slice {
        for &v in row {
            if !v.is_finite() {
                return Err(GthError::NonFiniteInput);
            }
            if v < 0.0 {
                return Err(GthError::NegativeInput);
            }
        }
    }
    Ok(())
}

#[inline]
fn validate_finite_lanes<const W: usize>(slice: &[[f64; W]]) -> Result<(), GthError> {
    for row in slice {
        for &v in row {
            if !v.is_finite() {
                return Err(GthError::NonFiniteInput);
            }
        }
    }
    Ok(())
}

#[inline]
fn check_pivot_lanes<const W: usize>(
    index: usize,
    piv: [f64; W],
    min_pivot: f64,
) -> Result<(), GthError> {
    for v in piv {
        check_pivot(index, v, min_pivot)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn batched_gth_nonsym_impl<L: Lanes, const W: usize>(
    low: &mut [[f64; W]],
    up: &mut [[f64; W]],
    out_cols: usize,
    pivot: &mut [[f64; W]],
    next: &mut [[f64; W]],
    out_buf: &mut [[f64; W]],
    min_pivot: f64,
    load: impl Fn(&[f64; W]) -> L + Copy,
    store: impl Fn(L, &mut [f64; W]) + Copy,
) -> Result<(), GthError> {
    let p = pivot.len();
    let m = low.len() / p;
    let c = m - p;
    let cols = up.len() / p;

    for i in 0..p {
        let mut acc = Acc::<L, false>::new(L::splat(0.0));
        for q in 0..out_cols {
            acc = acc.add(load(&up[q * p + i]));
        }
        store(acc.value(), &mut out_buf[i]);
    }

    for k in 0..p {
        let mut acc = Acc::<L, false>::new(load(&out_buf[k]));
        for j in k + 1..p {
            acc = acc.add(load(&low[j * m + k]));
        }
        let s_v = acc.value();
        store(s_v, &mut pivot[k]);
        check_pivot_lanes(k, pivot[k], min_pivot)?;

        let (done, later) = low.split_at_mut((k + 1) * m);
        let l = &mut done[k * m + k + 1..];
        for slot in l.iter_mut() {
            store(load(slot) / s_v, slot);
        }
        for col in later.chunks_exact_mut(m) {
            let rate = load(&col[k]);
            for (dst, lv) in col[k + 1..].iter_mut().zip(&*l) {
                store(load(lv).fma(rate, load(dst)), dst);
            }
        }
        let own = load(&out_buf[k]);
        for (dst, lv) in out_buf[k + 1..p].iter_mut().zip(&*l) {
            store(load(lv).fma(own, load(dst)), dst);
        }
    }

    for q in 0..cols {
        let up_col = &mut up[q * p..(q + 1) * p];
        for k in 0..p - 1 {
            let rate = load(&up_col[k]);
            for i in k + 1..p {
                let lv = load(&low[k * m + i]);
                store(lv.fma(rate, load(&up_col[i])), &mut up_col[i]);
            }
        }
        if c > 0 {
            let dst = &mut next[q * c..(q + 1) * c];
            for slot in dst.iter_mut() {
                *slot = [0.0; W];
            }
            for (k, uk) in up_col.iter().enumerate() {
                let rate = load(uk);
                let l_border = &low[k * m + p..(k + 1) * m];
                for (d_slot, lv) in dst.iter_mut().zip(l_border) {
                    store(load(lv).fma(rate, load(d_slot)), d_slot);
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn batched_gth_sym_impl<L: Lanes, const W: usize>(
    low: &mut [[f64; W]],
    up: &mut [[f64; W]],
    out_cols: usize,
    pivot: &mut [[f64; W]],
    next_low: &mut [[f64; W]],
    next_up: &mut [[f64; W]],
    out_buf: &mut [[f64; W]],
    w_buf: &mut [[f64; W]],
    min_pivot: f64,
    load: impl Fn(&[f64; W]) -> L + Copy,
    store: impl Fn(L, &mut [f64; W]) + Copy,
) -> Result<(), GthError> {
    let p = pivot.len();
    let m = low.len() / p;
    let c = m - p;
    let cols = up.len() / p;

    for slot in next_low.iter_mut() {
        *slot = [0.0; W];
    }

    for k in 0..p {
        let mut acc = Acc::<L, false>::new(L::splat(0.0));
        for q in 0..out_cols {
            acc = acc.add(load(&up[q * p + k]));
        }
        for v in &low[k * m + p..(k + 1) * m] {
            acc = acc.add(load(v));
        }
        store(acc.value(), &mut out_buf[k]);
    }

    for k in 0..p {
        let (done, later) = low.split_at_mut((k + 1) * m);
        let col_k = &mut done[k * m..(k + 1) * m];
        let mut acc = Acc::<L, false>::new(load(&out_buf[k]));
        for v in &col_k[k + 1..p] {
            acc = acc.add(load(v));
        }
        let d_v = acc.value();
        store(d_v, &mut pivot[k]);
        check_pivot_lanes(k, pivot[k], min_pivot)?;

        for j in k + 1..p {
            let wj = load(&col_k[j]);
            store(wj, &mut w_buf[j]);
            store(wj / d_v, &mut col_k[j]);
        }

        for (rel_j, later_col) in later.chunks_exact_mut(m).enumerate() {
            let j = k + 1 + rel_j;
            let wj = load(&w_buf[j]);
            for i in j + 1..p {
                store(
                    load(&col_k[i]).fma(wj, load(&later_col[i])),
                    &mut later_col[i],
                );
            }
            let lj = load(&col_k[j]);
            for i in p..m {
                store(
                    load(&col_k[i]).fma(lj, load(&later_col[i])),
                    &mut later_col[i],
                );
            }
        }

        let own = load(&out_buf[k]);
        for i in k + 1..p {
            store(load(&col_k[i]).fma(own, load(&out_buf[i])), &mut out_buf[i]);
        }

        for j in 0..c {
            let lj = load(&col_k[p + j]) / d_v;
            store(lj, &mut col_k[p + j]);
            let dst_col = &mut next_low[j * c..(j + 1) * c];
            for i in j + 1..c {
                store(
                    load(&col_k[p + i]).fma(lj, load(&dst_col[i])),
                    &mut dst_col[i],
                );
            }
        }
    }

    for q in 0..cols {
        let up_col = &mut up[q * p..(q + 1) * p];
        for k in 0..p - 1 {
            let rate = load(&up_col[k]);
            for i in k + 1..p {
                store(
                    load(&low[k * m + i]).fma(rate, load(&up_col[i])),
                    &mut up_col[i],
                );
            }
        }
        if c > 0 {
            let dst = &mut next_up[q * c..(q + 1) * c];
            for slot in dst.iter_mut() {
                *slot = [0.0; W];
            }
            for (k, uk) in up_col.iter().enumerate() {
                let rate = load(uk);
                let l_border = &low[k * m + p..(k + 1) * m];
                for (d_slot, lv) in dst.iter_mut().zip(l_border) {
                    store(load(lv).fma(rate, load(d_slot)), d_slot);
                }
            }
        }
    }
    Ok(())
}

struct GthBatched4Job<'a> {
    low: &'a mut [[f64; 4]],
    up: &'a mut [[f64; 4]],
    out_cols: usize,
    pivot: &'a mut [[f64; 4]],
    next: &'a mut [[f64; 4]],
    out_buf: &'a mut [[f64; 4]],
    min_pivot: f64,
}

impl Job4 for GthBatched4Job<'_> {
    type Out = Result<(), GthError>;

    #[inline(always)]
    fn run<F: Four>(self) -> Result<(), GthError> {
        batched_gth_nonsym_impl::<F, 4>(
            self.low,
            self.up,
            self.out_cols,
            self.pivot,
            self.next,
            self.out_buf,
            self.min_pivot,
            F::load,
            F::store,
        )
    }
}

struct GthBatched8Job<'a> {
    low: &'a mut [[f64; 8]],
    up: &'a mut [[f64; 8]],
    out_cols: usize,
    pivot: &'a mut [[f64; 8]],
    next: &'a mut [[f64; 8]],
    out_buf: &'a mut [[f64; 8]],
    min_pivot: f64,
}

impl Job for GthBatched8Job<'_> {
    type Out = Result<(), GthError>;

    #[inline(always)]
    fn run<E: Eight>(self) -> Result<(), GthError> {
        batched_gth_nonsym_impl::<E, 8>(
            self.low,
            self.up,
            self.out_cols,
            self.pivot,
            self.next,
            self.out_buf,
            self.min_pivot,
            E::load,
            E::store,
        )
    }
}

struct GthSymBatched4Job<'a> {
    low: &'a mut [[f64; 4]],
    up: &'a mut [[f64; 4]],
    out_cols: usize,
    pivot: &'a mut [[f64; 4]],
    next_low: &'a mut [[f64; 4]],
    next_up: &'a mut [[f64; 4]],
    out_buf: &'a mut [[f64; 4]],
    w_buf: &'a mut [[f64; 4]],
    min_pivot: f64,
}

impl Job4 for GthSymBatched4Job<'_> {
    type Out = Result<(), GthError>;

    #[inline(always)]
    fn run<F: Four>(self) -> Result<(), GthError> {
        batched_gth_sym_impl::<F, 4>(
            self.low,
            self.up,
            self.out_cols,
            self.pivot,
            self.next_low,
            self.next_up,
            self.out_buf,
            self.w_buf,
            self.min_pivot,
            F::load,
            F::store,
        )
    }
}

struct GthSymBatched8Job<'a> {
    low: &'a mut [[f64; 8]],
    up: &'a mut [[f64; 8]],
    out_cols: usize,
    pivot: &'a mut [[f64; 8]],
    next_low: &'a mut [[f64; 8]],
    next_up: &'a mut [[f64; 8]],
    out_buf: &'a mut [[f64; 8]],
    w_buf: &'a mut [[f64; 8]],
    min_pivot: f64,
}

impl Job for GthSymBatched8Job<'_> {
    type Out = Result<(), GthError>;

    #[inline(always)]
    fn run<E: Eight>(self) -> Result<(), GthError> {
        batched_gth_sym_impl::<E, 8>(
            self.low,
            self.up,
            self.out_cols,
            self.pivot,
            self.next_low,
            self.next_up,
            self.out_buf,
            self.w_buf,
            self.min_pivot,
            E::load,
            E::store,
        )
    }
}

/// 4-lane AoSoA SIMD-batched nonsymmetric GTH frontal elimination using a
/// caller-owned [`GthBatchWork`].
#[allow(clippy::too_many_arguments)]
pub fn gth_eliminate_batched_4_with_scratch(
    low: &mut [[f64; 4]],
    up: &mut [[f64; 4]],
    out_cols: usize,
    pivot: &mut [[f64; 4]],
    next: &mut [[f64; 4]],
    min_pivot: f64,
    work: &mut GthBatchWork,
) -> Result<(), GthError> {
    let p = pivot.len();
    if p == 0 {
        return if low.is_empty() && up.is_empty() && next.is_empty() && out_cols == 0 {
            Ok(())
        } else {
            Err(GthError::ShapeMismatch)
        };
    }
    if !low.len().is_multiple_of(p) || !up.len().is_multiple_of(p) {
        return Err(GthError::ShapeMismatch);
    }
    let m = low.len() / p;
    if m < p {
        return Err(GthError::ShapeMismatch);
    }
    let c = m - p;
    let cols = up.len() / p;
    if out_cols > cols || next.len() != c * cols {
        return Err(GthError::ShapeMismatch);
    }
    validate_nonneg_lanes(low)?;
    validate_nonneg_lanes(&up[..p * out_cols])?;
    validate_finite_lanes(&up[p * out_cols..])?;

    if work.out4.len() < p {
        work.out4.resize(p, [0.0; 4]);
    }
    dispatch4(GthBatched4Job {
        low,
        up,
        out_cols,
        pivot,
        next,
        out_buf: &mut work.out4[..p],
        min_pivot,
    })
}

/// 4-lane AoSoA SIMD-batched nonsymmetric GTH frontal elimination.
pub fn gth_eliminate_batched_4(
    low: &mut [[f64; 4]],
    up: &mut [[f64; 4]],
    out_cols: usize,
    pivot: &mut [[f64; 4]],
    next: &mut [[f64; 4]],
    min_pivot: f64,
) -> Result<(), GthError> {
    let mut work = GthBatchWork::new();
    gth_eliminate_batched_4_with_scratch(low, up, out_cols, pivot, next, min_pivot, &mut work)
}

/// 8-lane AoSoA SIMD-batched nonsymmetric GTH frontal elimination using a
/// caller-owned [`GthBatchWork`].
#[allow(clippy::too_many_arguments)]
pub fn gth_eliminate_batched_8_with_scratch(
    low: &mut [[f64; 8]],
    up: &mut [[f64; 8]],
    out_cols: usize,
    pivot: &mut [[f64; 8]],
    next: &mut [[f64; 8]],
    min_pivot: f64,
    work: &mut GthBatchWork,
) -> Result<(), GthError> {
    let p = pivot.len();
    if p == 0 {
        return if low.is_empty() && up.is_empty() && next.is_empty() && out_cols == 0 {
            Ok(())
        } else {
            Err(GthError::ShapeMismatch)
        };
    }
    if !low.len().is_multiple_of(p) || !up.len().is_multiple_of(p) {
        return Err(GthError::ShapeMismatch);
    }
    let m = low.len() / p;
    if m < p {
        return Err(GthError::ShapeMismatch);
    }
    let c = m - p;
    let cols = up.len() / p;
    if out_cols > cols || next.len() != c * cols {
        return Err(GthError::ShapeMismatch);
    }
    validate_nonneg_lanes(low)?;
    validate_nonneg_lanes(&up[..p * out_cols])?;
    validate_finite_lanes(&up[p * out_cols..])?;

    if work.out8.len() < p {
        work.out8.resize(p, [0.0; 8]);
    }
    dispatch(GthBatched8Job {
        low,
        up,
        out_cols,
        pivot,
        next,
        out_buf: &mut work.out8[..p],
        min_pivot,
    })
}

/// 8-lane AoSoA SIMD-batched nonsymmetric GTH frontal elimination.
pub fn gth_eliminate_batched_8(
    low: &mut [[f64; 8]],
    up: &mut [[f64; 8]],
    out_cols: usize,
    pivot: &mut [[f64; 8]],
    next: &mut [[f64; 8]],
    min_pivot: f64,
) -> Result<(), GthError> {
    let mut work = GthBatchWork::new();
    gth_eliminate_batched_8_with_scratch(low, up, out_cols, pivot, next, min_pivot, &mut work)
}

/// 4-lane AoSoA SIMD-batched symmetric conductance GTH frontal elimination
/// using a caller-owned [`GthBatchWork`].
#[allow(clippy::too_many_arguments)]
pub fn gth_sym_eliminate_batched_4_with_scratch(
    low: &mut [[f64; 4]],
    up: &mut [[f64; 4]],
    out_cols: usize,
    pivot: &mut [[f64; 4]],
    next_low: &mut [[f64; 4]],
    next_up: &mut [[f64; 4]],
    min_pivot: f64,
    work: &mut GthBatchWork,
) -> Result<(), GthError> {
    let p = pivot.len();
    if p == 0 {
        return if low.is_empty()
            && up.is_empty()
            && next_low.is_empty()
            && next_up.is_empty()
            && out_cols == 0
        {
            Ok(())
        } else {
            Err(GthError::ShapeMismatch)
        };
    }
    if !low.len().is_multiple_of(p) || !up.len().is_multiple_of(p) {
        return Err(GthError::ShapeMismatch);
    }
    let m = low.len() / p;
    if m < p {
        return Err(GthError::ShapeMismatch);
    }
    let c = m - p;
    let cols = up.len() / p;
    if out_cols > cols || next_low.len() != c * c || next_up.len() != c * cols {
        return Err(GthError::ShapeMismatch);
    }
    for j in 0..p {
        validate_nonneg_lanes(&low[j * m + j + 1..(j + 1) * m])?;
    }
    validate_nonneg_lanes(&up[..p * out_cols])?;
    validate_finite_lanes(&up[p * out_cols..])?;

    if work.out4.len() < p {
        work.out4.resize(p, [0.0; 4]);
    }
    if work.w4.len() < p {
        work.w4.resize(p, [0.0; 4]);
    }
    dispatch4(GthSymBatched4Job {
        low,
        up,
        out_cols,
        pivot,
        next_low,
        next_up,
        out_buf: &mut work.out4[..p],
        w_buf: &mut work.w4[..p],
        min_pivot,
    })
}

/// 4-lane AoSoA SIMD-batched symmetric conductance GTH frontal elimination.
#[allow(clippy::too_many_arguments)]
pub fn gth_sym_eliminate_batched_4(
    low: &mut [[f64; 4]],
    up: &mut [[f64; 4]],
    out_cols: usize,
    pivot: &mut [[f64; 4]],
    next_low: &mut [[f64; 4]],
    next_up: &mut [[f64; 4]],
    min_pivot: f64,
) -> Result<(), GthError> {
    let mut work = GthBatchWork::new();
    gth_sym_eliminate_batched_4_with_scratch(
        low, up, out_cols, pivot, next_low, next_up, min_pivot, &mut work,
    )
}

/// 8-lane AoSoA SIMD-batched symmetric conductance GTH frontal elimination
/// using a caller-owned [`GthBatchWork`].
#[allow(clippy::too_many_arguments)]
pub fn gth_sym_eliminate_batched_8_with_scratch(
    low: &mut [[f64; 8]],
    up: &mut [[f64; 8]],
    out_cols: usize,
    pivot: &mut [[f64; 8]],
    next_low: &mut [[f64; 8]],
    next_up: &mut [[f64; 8]],
    min_pivot: f64,
    work: &mut GthBatchWork,
) -> Result<(), GthError> {
    let p = pivot.len();
    if p == 0 {
        return if low.is_empty()
            && up.is_empty()
            && next_low.is_empty()
            && next_up.is_empty()
            && out_cols == 0
        {
            Ok(())
        } else {
            Err(GthError::ShapeMismatch)
        };
    }
    if !low.len().is_multiple_of(p) || !up.len().is_multiple_of(p) {
        return Err(GthError::ShapeMismatch);
    }
    let m = low.len() / p;
    if m < p {
        return Err(GthError::ShapeMismatch);
    }
    let c = m - p;
    let cols = up.len() / p;
    if out_cols > cols || next_low.len() != c * c || next_up.len() != c * cols {
        return Err(GthError::ShapeMismatch);
    }
    for j in 0..p {
        validate_nonneg_lanes(&low[j * m + j + 1..(j + 1) * m])?;
    }
    validate_nonneg_lanes(&up[..p * out_cols])?;
    validate_finite_lanes(&up[p * out_cols..])?;

    if work.out8.len() < p {
        work.out8.resize(p, [0.0; 8]);
    }
    if work.w8.len() < p {
        work.w8.resize(p, [0.0; 8]);
    }
    dispatch(GthSymBatched8Job {
        low,
        up,
        out_cols,
        pivot,
        next_low,
        next_up,
        out_buf: &mut work.out8[..p],
        w_buf: &mut work.w8[..p],
        min_pivot,
    })
}

/// 8-lane AoSoA SIMD-batched symmetric conductance GTH frontal elimination.
#[allow(clippy::too_many_arguments)]
pub fn gth_sym_eliminate_batched_8(
    low: &mut [[f64; 8]],
    up: &mut [[f64; 8]],
    out_cols: usize,
    pivot: &mut [[f64; 8]],
    next_low: &mut [[f64; 8]],
    next_up: &mut [[f64; 8]],
    min_pivot: f64,
) -> Result<(), GthError> {
    let mut work = GthBatchWork::new();
    gth_sym_eliminate_batched_8_with_scratch(
        low, up, out_cols, pivot, next_low, next_up, min_pivot, &mut work,
    )
}

/// 4-lane AoSoA SIMD-batched nonsymmetric GTH triangular solve (`M X = B` or
/// `M^T X = B`).
#[allow(clippy::too_many_arguments)]
pub fn gth_solve_batched_4(
    low: &[[f64; 4]],
    p: usize,
    ld: usize,
    pivot: &[[f64; 4]],
    b: &mut [[f64; 4]],
    nrhs: usize,
    ldb: usize,
    trans: TriTrans,
    work: &mut GthBatchWork,
) -> Result<(), GthError> {
    if pivot.len() != p {
        return Err(GthError::ShapeMismatch);
    }
    if p == 0 || nrhs == 0 {
        return Ok(());
    }
    match trans {
        TriTrans::NoTrans => {
            trsm_dot2_batched_4_colmajor_with_work(
                TriUpLo::Lower,
                TriDiag::Unit,
                TriTrans::NoTrans,
                TriSign::SubtractionFree,
                low,
                p,
                ld,
                None,
                b,
                nrhs,
                ldb,
                &mut work.trsm,
            )?;
            trsm_dot2_batched_4_colmajor_with_work(
                TriUpLo::Upper,
                TriDiag::NonUnit,
                TriTrans::NoTrans,
                TriSign::SubtractionFree,
                low,
                p,
                ld,
                Some(pivot),
                b,
                nrhs,
                ldb,
                &mut work.trsm,
            )?;
        }
        TriTrans::Trans => {
            trsm_dot2_batched_4_colmajor_with_work(
                TriUpLo::Upper,
                TriDiag::NonUnit,
                TriTrans::Trans,
                TriSign::SubtractionFree,
                low,
                p,
                ld,
                Some(pivot),
                b,
                nrhs,
                ldb,
                &mut work.trsm,
            )?;
            trsm_dot2_batched_4_colmajor_with_work(
                TriUpLo::Lower,
                TriDiag::Unit,
                TriTrans::Trans,
                TriSign::SubtractionFree,
                low,
                p,
                ld,
                None,
                b,
                nrhs,
                ldb,
                &mut work.trsm,
            )?;
        }
    }
    Ok(())
}

/// 8-lane AoSoA SIMD-batched nonsymmetric GTH triangular solve (`M X = B` or
/// `M^T X = B`).
#[allow(clippy::too_many_arguments)]
pub fn gth_solve_batched_8(
    low: &[[f64; 8]],
    p: usize,
    ld: usize,
    pivot: &[[f64; 8]],
    b: &mut [[f64; 8]],
    nrhs: usize,
    ldb: usize,
    trans: TriTrans,
    work: &mut GthBatchWork,
) -> Result<(), GthError> {
    if pivot.len() != p {
        return Err(GthError::ShapeMismatch);
    }
    if p == 0 || nrhs == 0 {
        return Ok(());
    }
    match trans {
        TriTrans::NoTrans => {
            trsm_dot2_batched_8_colmajor_with_work(
                TriUpLo::Lower,
                TriDiag::Unit,
                TriTrans::NoTrans,
                TriSign::SubtractionFree,
                low,
                p,
                ld,
                None,
                b,
                nrhs,
                ldb,
                &mut work.trsm,
            )?;
            trsm_dot2_batched_8_colmajor_with_work(
                TriUpLo::Upper,
                TriDiag::NonUnit,
                TriTrans::NoTrans,
                TriSign::SubtractionFree,
                low,
                p,
                ld,
                Some(pivot),
                b,
                nrhs,
                ldb,
                &mut work.trsm,
            )?;
        }
        TriTrans::Trans => {
            trsm_dot2_batched_8_colmajor_with_work(
                TriUpLo::Upper,
                TriDiag::NonUnit,
                TriTrans::Trans,
                TriSign::SubtractionFree,
                low,
                p,
                ld,
                Some(pivot),
                b,
                nrhs,
                ldb,
                &mut work.trsm,
            )?;
            trsm_dot2_batched_8_colmajor_with_work(
                TriUpLo::Lower,
                TriDiag::Unit,
                TriTrans::Trans,
                TriSign::SubtractionFree,
                low,
                p,
                ld,
                None,
                b,
                nrhs,
                ldb,
                &mut work.trsm,
            )?;
        }
    }
    Ok(())
}

/// 4-lane AoSoA SIMD-batched symmetric conductance GTH solve
/// `(I - L) D (I - L)^T X = B`.
#[allow(clippy::too_many_arguments)]
pub fn gth_sym_solve_batched_4(
    low: &[[f64; 4]],
    p: usize,
    ld: usize,
    pivot: &[[f64; 4]],
    b: &mut [[f64; 4]],
    nrhs: usize,
    ldb: usize,
    work: &mut GthBatchWork,
) -> Result<(), GthError> {
    if pivot.len() != p || ld < p || ldb < p || b.len() < nrhs * ldb {
        return Err(GthError::ShapeMismatch);
    }
    if p == 0 || nrhs == 0 {
        return Ok(());
    }
    for (i, &piv) in pivot.iter().enumerate() {
        check_pivot_lanes(i, piv, 0.0)?;
    }
    trsm_dot2_batched_4_colmajor_with_work(
        TriUpLo::Lower,
        TriDiag::Unit,
        TriTrans::NoTrans,
        TriSign::SubtractionFree,
        low,
        p,
        ld,
        None,
        b,
        nrhs,
        ldb,
        &mut work.trsm,
    )?;
    for r in 0..nrhs {
        let col = &mut b[r * ldb..r * ldb + p];
        for (slot, piv) in col.iter_mut().zip(pivot) {
            for (x, &d) in slot.iter_mut().zip(piv) {
                *x /= d;
            }
        }
    }
    trsm_dot2_batched_4_colmajor_with_work(
        TriUpLo::Lower,
        TriDiag::Unit,
        TriTrans::Trans,
        TriSign::SubtractionFree,
        low,
        p,
        ld,
        None,
        b,
        nrhs,
        ldb,
        &mut work.trsm,
    )?;
    Ok(())
}

/// 8-lane AoSoA SIMD-batched symmetric conductance GTH solve
/// `(I - L) D (I - L)^T X = B`.
#[allow(clippy::too_many_arguments)]
pub fn gth_sym_solve_batched_8(
    low: &[[f64; 8]],
    p: usize,
    ld: usize,
    pivot: &[[f64; 8]],
    b: &mut [[f64; 8]],
    nrhs: usize,
    ldb: usize,
    work: &mut GthBatchWork,
) -> Result<(), GthError> {
    if pivot.len() != p || ld < p || ldb < p || b.len() < nrhs * ldb {
        return Err(GthError::ShapeMismatch);
    }
    if p == 0 || nrhs == 0 {
        return Ok(());
    }
    for (i, &piv) in pivot.iter().enumerate() {
        check_pivot_lanes(i, piv, 0.0)?;
    }
    trsm_dot2_batched_8_colmajor_with_work(
        TriUpLo::Lower,
        TriDiag::Unit,
        TriTrans::NoTrans,
        TriSign::SubtractionFree,
        low,
        p,
        ld,
        None,
        b,
        nrhs,
        ldb,
        &mut work.trsm,
    )?;
    for r in 0..nrhs {
        let col = &mut b[r * ldb..r * ldb + p];
        for (slot, piv) in col.iter_mut().zip(pivot) {
            for (x, &d) in slot.iter_mut().zip(piv) {
                *x /= d;
            }
        }
    }
    trsm_dot2_batched_8_colmajor_with_work(
        TriUpLo::Lower,
        TriDiag::Unit,
        TriTrans::Trans,
        TriSign::SubtractionFree,
        low,
        p,
        ld,
        None,
        b,
        nrhs,
        ldb,
        &mut work.trsm,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// General Triplet M-Matrix (N, u, v), Opinion Dynamics, Certified Interval
// GTH, and High-Relative-Accuracy Graph-Laplacian Effective Resistance
// ---------------------------------------------------------------------------

/// Compute `2^shift * a * b` without intermediate overflow or subnormal loss.
#[inline]
fn safe_mul_pow2(a: f64, b: f64, shift: i32) -> f64 {
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    if shift == 0 {
        let ea = frexp_exp(a);
        let eb = frexp_exp(b);
        if (-400..=400).contains(&ea) && (-400..=400).contains(&eb) {
            return a * b;
        }
    }
    let ea = frexp_exp(a);
    let eb = frexp_exp(b);
    let an = ldexp_f64(a, -ea);
    let bn = ldexp_f64(b, -eb);
    ldexp_f64(an * bn, ea.saturating_add(eb).saturating_add(shift))
}

/// Subtraction-free blocked GTH factorization of a general triplet M-matrix
/// `(N, u, v)`.
///
/// The represented matrix is
/// `A = diag((N_off u + v) / u) - N_off`,
/// where `N_off` has nonnegative off-diagonal entries (`N_{ij} >= 0` for `i != j`,
/// diagonal ignored), `u > 0` is strictly positive, and `v >= 0` is the
/// nonnegative exit/sink vector satisfying `A u = v` identically
/// (Alfa, Xue & Ye, *SIAM J. Matrix Anal. Appl.* 24(2), 515--529, 2002).
///
/// Internally factors the exact power-of-two equilibrated matrix
/// `M_eq = 2^{shift_m} A diag(u) = (I - L)(S - U)` with zero subtractions via
/// [`gth_eliminate_front`].
#[derive(Clone, Debug)]
pub struct GthTripletFactor {
    n: usize,
    low: Vec<f64>,
    pivot: Vec<f64>,
    u: Vec<f64>,
    shift_m: i32,
    block: usize,
}

impl GthTripletFactor {
    /// Dimension `n` of the factored `n x n` triplet M-matrix.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.n
    }

    /// Certified upper bound on floating-point rounding steps along the longest
    /// dependency path of this factorization.
    #[must_use]
    pub fn rounding_count(&self) -> u64 {
        gth_front_rounding_count(self.n, 0, self.block)
    }

    /// Solve `A x = b` using the subtraction-free GTH triplet factorization and
    /// compensated `Dot2` triangular solves.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>, GthError> {
        if b.len() != self.n {
            return Err(GthError::ShapeMismatch);
        }
        let mut x = b.to_vec();
        self.solve_multi_colmajor(&mut x, 1, self.n, TriTrans::NoTrans)?;
        Ok(x)
    }

    /// Solve `A^T y = b` using the subtraction-free GTH triplet factorization
    /// and compensated `Dot2` triangular solves.
    pub fn solve_transpose(&self, b: &[f64]) -> Result<Vec<f64>, GthError> {
        if b.len() != self.n {
            return Err(GthError::ShapeMismatch);
        }
        let mut y = b.to_vec();
        self.solve_multi_colmajor(&mut y, 1, self.n, TriTrans::Trans)?;
        Ok(y)
    }

    /// Solve `A X = B` (`TriTrans::NoTrans`) or `A^T X = B` (`TriTrans::Trans`)
    /// in-place on column-major `b` (`n x nrhs`, leading dimension `ldb >= n`).
    pub fn solve_multi_colmajor(
        &self,
        b: &mut [f64],
        nrhs: usize,
        ldb: usize,
        trans: TriTrans,
    ) -> Result<(), GthError> {
        let n = self.n;
        if n == 0 || nrhs == 0 {
            return Ok(());
        }
        if ldb < n || b.len() < nrhs * ldb {
            return Err(GthError::ShapeMismatch);
        }
        for r in 0..nrhs {
            validate_finite_slice(&b[r * ldb..r * ldb + n])?;
        }
        let mut trsm_work = TrsmWork::new();
        match trans {
            TriTrans::NoTrans => {
                if self.shift_m != 0 {
                    for r in 0..nrhs {
                        for v in &mut b[r * ldb..r * ldb + n] {
                            *v = ldexp_f64(*v, self.shift_m);
                        }
                    }
                }
                gth_solve_colmajor(
                    &self.low,
                    n,
                    n,
                    &self.pivot,
                    b,
                    nrhs,
                    ldb,
                    TriTrans::NoTrans,
                    &mut trsm_work,
                )?;
                for r in 0..nrhs {
                    let col = &mut b[r * ldb..r * ldb + n];
                    for (xi, &ui) in col.iter_mut().zip(&self.u) {
                        *xi *= ui;
                    }
                }
            }
            TriTrans::Trans => {
                for r in 0..nrhs {
                    let col = &mut b[r * ldb..r * ldb + n];
                    for (bi, &ui) in col.iter_mut().zip(&self.u) {
                        *bi = safe_mul_pow2(*bi, ui, self.shift_m);
                    }
                }
                gth_solve_colmajor(
                    &self.low,
                    n,
                    n,
                    &self.pivot,
                    b,
                    nrhs,
                    ldb,
                    TriTrans::Trans,
                    &mut trsm_work,
                )?;
            }
        }
        Ok(())
    }
}

/// Factor a general triplet M-matrix `(n_mat, u, v)` (`n_mat` row-major `n x n`,
/// diagonal ignored) without subtraction via blocked GTH elimination.
pub fn gth_triplet_factor(
    n_mat: &[f64],
    u: &[f64],
    v: &[f64],
    n: usize,
    config: &GthConfig,
) -> Result<GthTripletFactor, GthError> {
    let nn = n.checked_mul(n).ok_or(GthError::ShapeMismatch)?;
    if n_mat.len() != nn || u.len() != n || v.len() != n {
        return Err(GthError::ShapeMismatch);
    }
    let cfg = config.sanitized();
    if n == 0 {
        return Ok(GthTripletFactor {
            n: 0,
            low: Vec::new(),
            pivot: Vec::new(),
            u: Vec::new(),
            shift_m: 0,
            block: cfg.block,
        });
    }
    let mut eu = vec![0i32; n];
    for (i, &ui) in u.iter().enumerate() {
        if !ui.is_finite() {
            return Err(GthError::NonFiniteInput);
        }
        if ui < 0.0 {
            return Err(GthError::NegativeInput);
        }
        if ui == 0.0 {
            return Err(GthError::PivotTooSmall {
                index: i,
                pivot: 0.0,
                min_pivot: 0.0,
            });
        }
        eu[i] = frexp_exp(ui);
    }
    let mut max_exp: Option<i32> = None;
    for &vi in v {
        if !vi.is_finite() {
            return Err(GthError::NonFiniteInput);
        }
        if vi < 0.0 {
            return Err(GthError::NegativeInput);
        }
        if vi > 0.0 {
            let ev = frexp_exp(vi);
            max_exp = Some(max_exp.map_or(ev, |cur| cur.max(ev)));
        }
    }
    for i in 0..n {
        let row = &n_mat[i * n..(i + 1) * n];
        for (j, &val) in row.iter().enumerate() {
            if !val.is_finite() {
                return Err(GthError::NonFiniteInput);
            }
            if i != j {
                if val < 0.0 {
                    return Err(GthError::NegativeInput);
                }
                if val > 0.0 {
                    let e = frexp_exp(val).saturating_add(eu[j]);
                    max_exp = Some(max_exp.map_or(e, |cur| cur.max(e)));
                }
            }
        }
    }
    let Some(me) = max_exp else {
        return Err(GthError::PivotTooSmall {
            index: 0,
            pivot: 0.0,
            min_pivot: cfg.min_pivot,
        });
    };
    let shift_m = if (-350..=350).contains(&me) { 0 } else { -me };

    let mut low = vec![0.0_f64; nn];
    let mut up = vec![0.0_f64; n];
    for i in 0..n {
        up[i] = ldexp_f64(v[i], shift_m);
        let row = &n_mat[i * n..(i + 1) * n];
        for (j, &val) in row.iter().enumerate() {
            if i != j && val > 0.0 {
                low[j * n + i] = safe_mul_pow2(val, u[j], shift_m);
            }
        }
    }

    let mut pivot = vec![0.0_f64; n];
    let mut work = GthWork::new();
    gth_eliminate_front(&mut low, &mut up, 1, &mut pivot, &mut [], &cfg, &mut work)?;

    Ok(GthTripletFactor {
        n,
        low,
        pivot,
        u: u.to_vec(),
        shift_m,
        block: cfg.block,
    })
}

/// Solve `A x = b` for a general triplet M-matrix `(n_mat, u, v)` (`n_mat`
/// row-major `n x n`, `A u = v`) without subtraction.
pub fn gth_triplet_solve(
    n_mat: &[f64],
    u: &[f64],
    v: &[f64],
    b: &[f64],
    n: usize,
) -> Result<Vec<f64>, GthError> {
    let factor = gth_triplet_factor(n_mat, u, v, n, &GthConfig::default())?;
    factor.solve(b)
}

/// Solve `A^T y = b` for a general triplet M-matrix `(n_mat, u, v)` (`n_mat`
/// row-major `n x n`, `A u = v`) without subtraction.
pub fn gth_triplet_solve_transpose(
    n_mat: &[f64],
    u: &[f64],
    v: &[f64],
    b: &[f64],
    n: usize,
) -> Result<Vec<f64>, GthError> {
    let factor = gth_triplet_factor(n_mat, u, v, n, &GthConfig::default())?;
    factor.solve_transpose(b)
}

/// Subtraction-free Friedkin--Johnsen opinion dynamics equilibrium solve:
/// `(I - (I - diag(anchor)) W) x = diag(anchor) s0`.
///
/// `w` is an `n x n` row-major nonnegative row-stochastic (or substochastic,
/// `sum_j w_{ij} <= 1`) influence matrix, `anchor` holds anchoring weights in
/// `[0, 1]`, and `s0` holds initial/innate opinions. Even for extreme anchor
/// stiffness (`anchor_i ~ 1e-15`) and multi-decade edge weights, the triplet
/// identity `(I - (I - diag(anchor)) W) * 1 = anchor` eliminates diagonal
/// cancellation.
pub fn gth_friedkin_johnsen_solve(
    w: &[f64],
    anchor: &[f64],
    s0: &[f64],
    n: usize,
) -> Result<Vec<f64>, GthError> {
    let nn = n.checked_mul(n).ok_or(GthError::ShapeMismatch)?;
    if w.len() != nn || anchor.len() != n || s0.len() != n {
        return Err(GthError::ShapeMismatch);
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    validate_nonneg_slice(w)?;
    validate_finite_slice(anchor)?;
    validate_finite_slice(s0)?;
    for &a in anchor {
        if !(0.0..=1.0).contains(&a) {
            return Err(GthError::NegativeInput);
        }
    }

    let tol = 64.0 * (n as f64) * f64::EPSILON;
    let mut n_mat = vec![0.0_f64; nn];
    let mut v = vec![0.0_f64; n];
    let mut b = vec![0.0_f64; n];
    let ones = vec![1.0_f64; n];

    for i in 0..n {
        let row = &w[i * n..(i + 1) * n];
        let row_sum = repro_sum(row);
        if !row_sum.is_finite() {
            return Err(GthError::NonFiniteInput);
        }
        if row_sum > 1.0 + tol {
            return Err(GthError::NegativeInput);
        }
        let leak = if (1.0 - row_sum).abs() <= tol {
            0.0
        } else {
            one_minus_sum(row).max(0.0)
        };
        let a = anchor[i];
        let one_m_a = 1.0 - a;
        v[i] = fma_f64(one_m_a, leak, a);
        b[i] = a * s0[i];
        for j in 0..n {
            if i != j {
                n_mat[i * n + j] = one_m_a * row[j];
            }
        }
    }

    gth_triplet_solve(&n_mat, &ones, &v, &b, n)
}

/// Subtraction-free Grassmann--Taksar--Heyman stationary distribution
/// `pi^T (I - W) = 0`, `pi >= 0`, `sum_i pi_i = 1` for an irreducible `n x n`
/// row-major nonnegative transition matrix `W` (or continuous-time generator
/// off-diagonal rate matrix; diagonal entries are ignored).
///
/// Eliminates `n - 1` states with the strongest-incoming state held as the
/// single border state (`c = 1`), then solves `(I - L_11)^T pi_1 = L_21^T`
/// without subtraction and normalizes via [`repro_sum`].
pub fn gth_degroot_stationary(w: &[f64], n: usize) -> Result<Vec<f64>, GthError> {
    let nn = n.checked_mul(n).ok_or(GthError::ShapeMismatch)?;
    if w.len() != nn {
        return Err(GthError::ShapeMismatch);
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    validate_nonneg_slice(w)?;
    if n == 1 {
        return Ok(vec![1.0]);
    }

    // Select the border state with maximum incoming off-diagonal weight so its
    // stationary mass is well separated from zero whenever the chain is stiff.
    let mut best_col = n - 1;
    let mut best_in = -1.0_f64;
    let mut max_w = 0.0_f64;
    for j in 0..n {
        let mut acc = ReproAcc::new();
        for i in 0..n {
            if i != j {
                let val = w[i * n + j];
                if val > max_w {
                    max_w = val;
                }
                acc.add(val);
            }
        }
        let col_in = acc.finalize();
        if col_in > best_in {
            best_in = col_in;
            best_col = j;
        }
    }
    if max_w == 0.0 {
        return Err(GthError::PivotTooSmall {
            index: 0,
            pivot: 0.0,
            min_pivot: GTH_DEFAULT_MIN_PIVOT,
        });
    }

    let mut perm: Vec<usize> = (0..n).collect();
    perm.swap(best_col, n - 1);

    let s_w = equilibrate_pow2(max_w);
    let p = n - 1;
    let mut low = vec![0.0_f64; n * p];
    let mut up = vec![0.0_f64; p];
    for j in 0..p {
        let orig_j = perm[j];
        for i in 0..n {
            if i != j {
                low[j * n + i] = w[perm[i] * n + orig_j] * s_w;
            }
        }
    }
    let orig_border = perm[p];
    for i in 0..p {
        up[i] = w[perm[i] * n + orig_border] * s_w;
    }

    let cfg = GthConfig::default();
    let mut pivot = vec![0.0_f64; p];
    let mut next = vec![0.0_f64; 1];
    let mut work = GthWork::new();
    gth_eliminate_front(&mut low, &mut up, 1, &mut pivot, &mut next, &cfg, &mut work)?;

    let mut rhs = vec![0.0_f64; p];
    let mut max_l21 = 0.0_f64;
    for j in 0..p {
        let val = low[j * n + p];
        if val > max_l21 {
            max_l21 = val;
        }
        rhs[j] = val;
    }
    let pi_scale = if max_l21 > 1.0e100 {
        equilibrate_pow2(max_l21)
    } else {
        1.0
    };
    if pi_scale != 1.0 {
        for slot in &mut rhs {
            *slot *= pi_scale;
        }
    }

    let mut trsm_work = TrsmWork::new();
    trsm_dot2_colmajor_with_work(
        TriUpLo::Lower,
        TriDiag::Unit,
        TriTrans::Trans,
        TriSign::SubtractionFree,
        &low,
        p,
        n,
        None,
        &mut rhs,
        1,
        p,
        &mut trsm_work,
    )?;

    let mut unnorm = vec![0.0_f64; n];
    for j in 0..p {
        unnorm[perm[j]] = rhs[j];
    }
    unnorm[orig_border] = pi_scale;

    let total = repro_sum(&unnorm);
    if !total.is_finite() || total <= 0.0 {
        return Err(GthError::PivotOverflow {
            index: p,
            pivot: total,
        });
    }
    for slot in &mut unnorm {
        *slot /= total;
    }
    Ok(unnorm)
}

/// Certified outward interval enclosure `[lo, hi]` for the solution set of an
/// interval triplet M-matrix linear system `A(N, v) x = b`.
#[derive(Clone, Debug, PartialEq)]
pub struct GthIntervalSolution {
    /// Guaranteed componentwise lower bounds.
    pub lo: Vec<f64>,
    /// Guaranteed componentwise upper bounds.
    pub hi: Vec<f64>,
    /// Componentwise Krawczyk contraction ratio `max_i (G w)_i / w_i` (`< 1`
    /// proves nonsingularity of every matrix in the interval box).
    pub contraction_ratio: f64,
    /// `true` iff Brouwer's fixed-point containment `|r| + G w < w` succeeded
    /// under directed outward IEEE-754 rounding.
    pub certified: bool,
}

/// Compute a mathematically rigorous outward interval enclosure `[lo, hi]`
/// containing `A(N, v)^{-1} b` for every triplet M-matrix `N in [n_lo, n_hi]`,
/// `v in [v_lo, v_hi]`, and right-hand side `b in [rhs_lo, rhs_hi]` with
/// positive scaling vector `u > 0`.
///
/// Uses a subtraction-free GTH midpoint preconditioner `Z ~ A_mid^{-1}`,
/// dependency-free triplet residual evaluation
/// `(A(N, v) x)_i = (v_i / u_i) x_i + sum_{j != i} N_{ij} ((u_j / u_i) x_i - x_j)`,
/// and Rump's componentwise Krawczyk fixed-point verification (`|r| + G w < w`)
/// in directed outward rounding. Works for both point inputs (certifying GTH
/// rounding error to `O(u)`) and genuine interval uncertainty.
#[allow(clippy::too_many_arguments)]
pub fn gth_triplet_interval_certify(
    n_lo: &[f64],
    n_hi: &[f64],
    u: &[f64],
    v_lo: &[f64],
    v_hi: &[f64],
    rhs_lo: &[f64],
    rhs_hi: &[f64],
    n: usize,
) -> Result<GthIntervalSolution, GthError> {
    let nn = n.checked_mul(n).ok_or(GthError::ShapeMismatch)?;
    if n_lo.len() != nn
        || n_hi.len() != nn
        || u.len() != n
        || v_lo.len() != n
        || v_hi.len() != n
        || rhs_lo.len() != n
        || rhs_hi.len() != n
    {
        return Err(GthError::ShapeMismatch);
    }
    if n == 0 {
        return Ok(GthIntervalSolution {
            lo: Vec::new(),
            hi: Vec::new(),
            contraction_ratio: 0.0,
            certified: true,
        });
    }

    for (i, &ui) in u.iter().enumerate() {
        if !ui.is_finite() {
            return Err(GthError::NonFiniteInput);
        }
        if ui < 0.0 {
            return Err(GthError::NegativeInput);
        }
        if ui == 0.0 {
            return Err(GthError::PivotTooSmall {
                index: i,
                pivot: 0.0,
                min_pivot: 0.0,
            });
        }
    }
    for i in 0..n {
        if !v_lo[i].is_finite()
            || !v_hi[i].is_finite()
            || !rhs_lo[i].is_finite()
            || !rhs_hi[i].is_finite()
        {
            return Err(GthError::NonFiniteInput);
        }
        if v_lo[i] < 0.0 || v_hi[i] < v_lo[i] || rhs_hi[i] < rhs_lo[i] {
            return Err(GthError::NegativeInput);
        }
        for j in 0..n {
            let idx = i * n + j;
            if !n_lo[idx].is_finite() || !n_hi[idx].is_finite() {
                return Err(GthError::NonFiniteInput);
            }
            if i != j && (n_lo[idx] < 0.0 || n_hi[idx] < n_lo[idx]) {
                return Err(GthError::NegativeInput);
            }
        }
    }

    let mut n_mid = vec![0.0_f64; nn];
    let mut v_mid = vec![0.0_f64; n];
    let mut b_mid = vec![0.0_f64; n];
    for i in 0..n {
        v_mid[i] = v_lo[i].midpoint(v_hi[i]);
        b_mid[i] = rhs_lo[i].midpoint(rhs_hi[i]);
        for j in 0..n {
            if i != j {
                let idx = i * n + j;
                n_mid[idx] = n_lo[idx].midpoint(n_hi[idx]);
            }
        }
    }

    let factor = gth_triplet_factor(&n_mid, u, &v_mid, n, &GthConfig::default())?;
    let mut x_mid = factor.solve(&b_mid)?;

    // Build column-major approximate inverse Z ~ A_mid^{-1} (Z_{k,p} = z_cm[p*n + k]).
    let mut z_cm = vec![0.0_f64; nn];
    for p in 0..n {
        z_cm[p * n + p] = 1.0;
    }
    factor.solve_multi_colmajor(&mut z_cm, n, n, TriTrans::NoTrans)?;

    // One exact midpoint iterative refinement pass tightens point-input bounds to ~1-2 ULPs.
    {
        let mut res_mid = vec![0.0_f64; n];
        for p in 0..n {
            let mut acc = ReproAcc::new();
            acc.add(b_mid[p]);
            let xp_over_up = x_mid[p] / u[p];
            acc.add_prod(-v_mid[p], xp_over_up);
            for q in 0..n {
                if q != p {
                    let npq = n_mid[p * n + q];
                    if npq != 0.0 {
                        let diff = fma_f64(u[q], xp_over_up, -x_mid[q]);
                        acc.add_prod(-npq, diff);
                    }
                }
            }
            res_mid[p] = acc.finalize();
        }
        let mut z_row = vec![0.0_f64; n];
        let mut x_refined = vec![0.0_f64; n];
        let mut all_finite = true;
        for k in 0..n {
            for p in 0..n {
                z_row[p] = z_cm[p * n + k];
            }
            let cand = x_mid[k] + dot2(&z_row, &res_mid);
            if !cand.is_finite() {
                all_finite = false;
                break;
            }
            x_refined[k] = cand;
        }
        if all_finite {
            x_mid = x_refined;
        }
    }

    // Dependency-free outward interval residual d_iv[p] enclosing (b - A(N, v) x_mid)_p.
    let mut d_iv = vec![Interval::point(0.0); n];
    for p in 0..n {
        let ratio_p = Interval::point(x_mid[p]).div_scalar(u[p]);
        let mut ax_p = Interval::new(v_lo[p], v_hi[p]) * ratio_p;
        for q in 0..n {
            if q != p {
                let idx = p * n + q;
                if n_hi[idx] != 0.0 || n_lo[idx] != 0.0 {
                    let pot_diff = Interval::point(u[q]) * ratio_p - Interval::point(x_mid[q]);
                    ax_p = ax_p + Interval::new(n_lo[idx], n_hi[idx]) * pot_diff;
                }
            }
        }
        d_iv[p] = Interval::new(rhs_lo[p], rhs_hi[p]) - ax_p;
    }

    // Preconditioned residual r_iv[k] enclosing (Z (b - A(N, v) x_mid))_k.
    let mut r_iv = vec![Interval::point(0.0); n];
    let mut r_abs = vec![0.0_f64; n];
    for k in 0..n {
        let mut acc = Interval::point(0.0);
        for p in 0..n {
            let z_kp = z_cm[p * n + k];
            if z_kp != 0.0 {
                acc = acc + Interval::point(z_kp) * d_iv[p];
            }
        }
        if !acc.is_finite() {
            return Ok(GthIntervalSolution {
                lo: vec![f64::NEG_INFINITY; n],
                hi: vec![f64::INFINITY; n],
                contraction_ratio: f64::INFINITY,
                certified: false,
            });
        }
        r_iv[k] = acc;
        r_abs[k] = acc.lo.abs().max(acc.hi.abs());
    }

    // Outward entrywise upper bound G_{k,j} >= sup_{N, v} |(I - Z A(N, v))_{k,j}|.
    let mut g_mat = vec![0.0_f64; nn];
    for j in 0..n {
        let mut num_mid = Interval::point(v_mid[j]);
        let mut dnum = sub_up(v_hi[j], v_mid[j]).max(sub_up(v_mid[j], v_lo[j]));
        for (q, &uq) in u.iter().enumerate() {
            if q != j {
                let idx = j * n + q;
                num_mid = num_mid + Interval::point(n_mid[idx]) * Interval::point(uq);
                let dn = sub_up(n_hi[idx], n_mid[idx]).max(sub_up(n_mid[idx], n_lo[idx]));
                if dn != 0.0 {
                    dnum = add_up(dnum, mul_up(dn, uq));
                }
            }
        }
        let d_mid_j = num_mid.div_scalar(u[j]);
        let dd_j = div_up(dnum, u[j]);

        for k in 0..n {
            let z_kj = z_cm[j * n + k];
            let mut za_iv = Interval::point(z_kj) * d_mid_j;
            let mut pert = mul_up(z_kj.abs(), dd_j);
            for p in 0..n {
                if p != j {
                    let z_kp = z_cm[p * n + k];
                    let idx = p * n + j;
                    if z_kp != 0.0 {
                        za_iv = za_iv - Interval::point(z_kp) * Interval::point(n_mid[idx]);
                        let dn = sub_up(n_hi[idx], n_mid[idx]).max(sub_up(n_mid[idx], n_lo[idx]));
                        if dn != 0.0 {
                            pert = add_up(pert, mul_up(z_kp.abs(), dn));
                        }
                    }
                }
            }
            let eye = if k == j {
                Interval::point(1.0)
            } else {
                Interval::point(0.0)
            };
            let rem = eye - za_iv;
            let r_mid_kj = rem.lo.abs().max(rem.hi.abs());
            let g_kj = add_up(r_mid_kj, pert);
            if !g_kj.is_finite() {
                return Ok(GthIntervalSolution {
                    lo: vec![f64::NEG_INFINITY; n],
                    hi: vec![f64::INFINITY; n],
                    contraction_ratio: f64::INFINITY,
                    certified: false,
                });
            }
            g_mat[k * n + j] = g_kj;
        }
    }

    let matvec_up = |vec_in: &[f64], vec_out: &mut [f64]| {
        for k in 0..n {
            let mut s = 0.0_f64;
            let row = &g_mat[k * n..(k + 1) * n];
            for j in 0..n {
                let g_kj = row[j];
                if g_kj != 0.0 && vec_in[j] != 0.0 {
                    s = add_up(s, mul_up(g_kj, vec_in[j]));
                }
            }
            vec_out[k] = s;
        }
    };

    // Componentwise Krawczyk fixed-point verification with epsilon-inflation:
    // if r_abs + G w_cand < w_cand strictly componentwise with w_cand > 0, then
    // rho(G) < 1, every A(N, v) in the box is nonsingular, and every exact
    // solution satisfies x - x_mid in [-w_new, w_new].
    let eta_floor = f64::MIN_POSITIVE * 4096.0;
    let mut w = r_abs.clone();
    let mut gw = vec![0.0_f64; n];
    let mut w_cand = vec![0.0_f64; n];
    let mut w_new = vec![0.0_f64; n];
    let mut certified = false;
    let mut contraction_ratio = f64::INFINITY;

    for _iter in 0..48 {
        // Evolve w toward (I - G)^{-1} (r_abs + tiny positive eps) so even
        // components with r_abs[k] == 0 obtain strict margin w_cand - w_new > 0.
        for k in 0..n {
            let eps_k = add_up(mul_up(w[k].max(r_abs[k]), 1.0e-2), eta_floor);
            w_cand[k] = add_up(w[k], eps_k);
        }
        matvec_up(&w_cand, &mut gw);
        let mut all_strict = true;
        let mut any_nonfinite = false;
        let mut max_ratio = 0.0_f64;
        for k in 0..n {
            let wn = add_up(r_abs[k], gw[k]);
            w_new[k] = wn;
            if !wn.is_finite() || !w_cand[k].is_finite() {
                any_nonfinite = true;
                break;
            }
            if wn >= w_cand[k] {
                all_strict = false;
            }
            if w_cand[k] > 0.0 {
                let ratio = div_up(gw[k], w_cand[k]);
                if ratio > max_ratio {
                    max_ratio = ratio;
                }
            }
        }
        if any_nonfinite {
            break;
        }
        if all_strict {
            certified = true;
            contraction_ratio = max_ratio;
            break;
        }
        for k in 0..n {
            let eps_k = add_up(mul_up(w_new[k].max(r_abs[k]), 1.0e-3), eta_floor);
            w[k] = add_up(w_new[k], eps_k);
        }
    }

    if !certified {
        let mut g_inf = 0.0_f64;
        for k in 0..n {
            let mut row_s = 0.0_f64;
            for j in 0..n {
                row_s = add_up(row_s, g_mat[k * n + j]);
            }
            if row_s > g_inf {
                g_inf = row_s;
            }
        }
        return Ok(GthIntervalSolution {
            lo: vec![f64::NEG_INFINITY; n],
            hi: vec![f64::INFINITY; n],
            contraction_ratio: g_inf,
            certified: false,
        });
    }

    // Two valid Krawczyk tightening sweeps inside the certified box [-w_new, w_new].
    let mut w_tight = w_new;
    for _ in 0..2 {
        matvec_up(&w_tight, &mut gw);
        for k in 0..n {
            w_tight[k] = add_up(r_abs[k], gw[k]);
        }
    }
    matvec_up(&w_tight, &mut gw);

    let nonneg_rhs = rhs_lo.iter().all(|&v| v >= 0.0);
    let mut lo = vec![0.0_f64; n];
    let mut hi = vec![0.0_f64; n];
    for k in 0..n {
        let y_lo = sub_down(r_iv[k].lo, gw[k]);
        let y_hi = add_up(r_iv[k].hi, gw[k]);
        let mut x_lo = add_down(x_mid[k], y_lo);
        let x_hi = add_up(x_mid[k], y_hi);
        if nonneg_rhs && x_lo < 0.0 {
            x_lo = 0.0;
        }
        lo[k] = x_lo;
        hi[k] = x_hi;
    }

    Ok(GthIntervalSolution {
        lo,
        hi,
        contraction_ratio,
        certified: true,
    })
}

/// High-relative-accuracy (HRA) effective resistance `R_eff(s, t)` on a
/// symmetric undirected graph with nonnegative edge conductances
/// `conductances[i * n + j] = C_{ij} >= 0` (row-major `n x n`, diagonal ignored).
///
/// Grounds node `t`, restricts to the connected component `K` containing `t`
/// (returning `+inf` if `s` and `t` are disconnected and `0.0` if `s == t`),
/// orders `s` last in `K \ {t}`, and performs subtraction-free symmetric
/// conductance GTH Kron reduction via [`gth_sym_eliminate_front`]. The final
/// pivot equals the exact effective conductance `C_eff(s, t)`, yielding
/// `R_eff(s, t) = 1 / C_eff(s, t)` with zero subtractions across arbitrary
/// conductance stiffness.
pub fn graph_laplacian_effective_resistance(
    conductances: &[f64],
    n: usize,
    s: usize,
    t: usize,
) -> Result<f64, GthError> {
    let nn = n.checked_mul(n).ok_or(GthError::ShapeMismatch)?;
    if conductances.len() != nn || s >= n || t >= n {
        return Err(GthError::ShapeMismatch);
    }
    for i in 0..n {
        for j in 0..n {
            let cij = conductances[i * n + j];
            if !cij.is_finite() {
                return Err(GthError::NonFiniteInput);
            }
            if i != j {
                if cij < 0.0 {
                    return Err(GthError::NegativeInput);
                }
                if j > i {
                    let cji = conductances[j * n + i];
                    if !cji.is_finite() {
                        return Err(GthError::NonFiniteInput);
                    }
                    if cji < 0.0 {
                        return Err(GthError::NegativeInput);
                    }
                    let scale = cij.max(cji);
                    if (cij - cji).abs() > 16.0 * f64::EPSILON * scale {
                        return Err(GthError::ShapeMismatch);
                    }
                }
            }
        }
    }
    if s == t {
        return Ok(0.0);
    }

    let c_sym =
        |i: usize, j: usize| -> f64 { 0.5 * (conductances[i * n + j] + conductances[j * n + i]) };

    // BFS from `t` over strictly positive conductances to isolate its component.
    let mut visited = vec![false; n];
    let mut queue = Vec::with_capacity(n);
    visited[t] = true;
    queue.push(t);
    let mut head = 0usize;
    while head < queue.len() {
        let u_node = queue[head];
        head += 1;
        for (v_node, vis) in visited.iter_mut().enumerate() {
            if !*vis && v_node != u_node && c_sym(u_node, v_node) > 0.0 {
                *vis = true;
                queue.push(v_node);
            }
        }
    }
    if !visited[s] {
        return Ok(f64::INFINITY);
    }

    // Place all interior nodes in K \ {s, t} first and `s` last (index p - 1).
    let mut nodes = Vec::with_capacity(queue.len() - 1);
    for &u_node in &queue {
        if u_node != t && u_node != s {
            nodes.push(u_node);
        }
    }
    nodes.push(s);
    let p = nodes.len();

    let mut max_c = 0.0_f64;
    for i in 0..p {
        let ct = c_sym(nodes[i], t);
        if ct > max_c {
            max_c = ct;
        }
        for j in (i + 1)..p {
            let cij = c_sym(nodes[i], nodes[j]);
            if cij > max_c {
                max_c = cij;
            }
        }
    }
    if max_c == 0.0 {
        return Ok(f64::INFINITY);
    }

    let ec = frexp_exp(max_c);
    let shift_c = if (-350..=350).contains(&ec) { 0 } else { -ec };

    let mut low = vec![0.0_f64; p * p];
    let mut up = vec![0.0_f64; p];
    for j in 0..p {
        let nj = nodes[j];
        up[j] = ldexp_f64(c_sym(nj, t), shift_c);
        for i in (j + 1)..p {
            low[j * p + i] = ldexp_f64(c_sym(nodes[i], nj), shift_c);
        }
    }

    let cfg = GthConfig::default();
    let mut pivot = vec![0.0_f64; p];
    let mut work = GthWork::new();
    gth_sym_eliminate_front(
        &mut low,
        &mut up,
        1,
        &mut pivot,
        &mut [],
        &mut [],
        &cfg,
        &mut work,
    )?;

    Ok(ldexp_f64(1.0 / pivot[p - 1], shift_c))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::packed::testing::{on_every_isa, on_every_isa4};

    fn next_rate(seed: &mut u64, decades: f64) -> f64 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let x = (*seed >> 33) as f64 / (1u64 << 31) as f64;
        if x < 0.2 {
            0.0
        } else {
            // Avoid `f64::powf` so unit tests compile under `--no-default-features` (`no_std`).
            let exp_bits = (-(decades * core::f64::consts::LOG2_10 * (x - 0.2))) as i32;
            let mant = 1.0 + ((*seed & 0xffff) as f64) * (1.0 / 65536.0);
            mant * crate::elem::pow2_normal(exp_bits.clamp(-900, 0))
        }
    }

    fn make_nonsym_front(
        p: usize,
        c: usize,
        out_cols: usize,
        rhs_cols: usize,
        decades: f64,
        seed0: u64,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut seed = seed0;
        let m = p + c;
        let cols = out_cols + rhs_cols;
        let mut low = vec![0.0; m * p];
        for j in 0..p {
            for i in 0..m {
                if i != j {
                    low[j * m + i] = next_rate(&mut seed, decades);
                }
            }
        }
        let mut up = vec![0.0; p * cols];
        for v in &mut up[..p * out_cols] {
            *v = next_rate(&mut seed, decades);
        }
        if out_cols > 0 {
            for i in 0..p {
                up[(out_cols - 1) * p + i] += 1e-12;
            }
        }
        for r in 0..rhs_cols {
            for i in 0..p {
                up[(out_cols + r) * p + i] = 0.5 + ((i + r) as f64) * 0.1;
            }
        }
        (low, up)
    }

    fn make_sym_front(
        p: usize,
        c: usize,
        out_cols: usize,
        rhs_cols: usize,
        decades: f64,
        seed0: u64,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut seed = seed0;
        let m = p + c;
        let cols = out_cols + rhs_cols;
        let mut low = vec![0.0; m * p];
        for j in 0..p {
            for i in j + 1..m {
                low[j * m + i] = next_rate(&mut seed, decades);
            }
        }
        let mut up = vec![0.0; p * cols];
        for v in &mut up[..p * out_cols] {
            *v = next_rate(&mut seed, decades);
        }
        if out_cols > 0 {
            for i in 0..p {
                up[(out_cols - 1) * p + i] += 1e-12;
            }
        } else if c > 0 {
            for j in 0..p {
                low[j * m + p] += 1e-12;
            }
        }
        for r in 0..rhs_cols {
            for i in 0..p {
                up[(out_cols + r) * p + i] = 0.25 + ((i + r) as f64) * 0.05;
            }
        }
        (low, up)
    }

    fn plain_nonsym(
        low: &mut [f64],
        up: &mut [f64],
        p: usize,
        c: usize,
        out_cols: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let m = p + c;
        let cols = up.len() / p;
        let mut next = vec![0.0; c * cols];
        let mut pivot = vec![0.0; p];
        for k in 0..p {
            let mut s = 0.0;
            for j in k + 1..p {
                s += low[j * m + k];
            }
            for j in 0..out_cols {
                s += up[j * p + k];
            }
            pivot[k] = s;
            for i in k + 1..m {
                low[k * m + i] /= s;
                let lv = low[k * m + i];
                for j in k + 1..p {
                    low[j * m + i] += lv * low[j * m + k];
                }
                for j in 0..cols {
                    let term = lv * up[j * p + k];
                    if i < p {
                        up[j * p + i] += term;
                    } else {
                        next[j * c + (i - p)] += term;
                    }
                }
            }
        }
        (pivot, next)
    }

    fn plain_sym(
        low: &mut [f64],
        up: &mut [f64],
        p: usize,
        c: usize,
        out_cols: usize,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let m = p + c;
        let cols = up.len() / p;
        let mut next_low = vec![0.0; c * c];
        let mut next_up = vec![0.0; c * cols];
        let mut pivot = vec![0.0; p];
        for k in 0..p {
            let mut d = 0.0;
            for i in k + 1..m {
                d += low[k * m + i];
            }
            for j in 0..out_cols {
                d += up[j * p + k];
            }
            pivot[k] = d;
            let w: Vec<f64> = (k + 1..m).map(|i| low[k * m + i]).collect();
            for i in k + 1..m {
                low[k * m + i] /= d;
            }
            for j in k + 1..m {
                let lj = low[k * m + j];
                for i in j + 1..m {
                    let wi = w[i - k - 1];
                    if j < p {
                        low[j * m + i] += wi * lj;
                    } else {
                        next_low[(j - p) * c + (i - p)] += wi * lj;
                    }
                }
            }
            for q in 0..cols {
                let uk = up[q * p + k];
                for i in k + 1..p {
                    up[q * p + i] += low[k * m + i] * uk;
                }
                for b in 0..c {
                    next_up[q * c + b] += low[k * m + p + b] * uk;
                }
            }
        }
        (pivot, next_low, next_up)
    }

    fn assert_rel_close(got: &[f64], want: &[f64], tol: f64, label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        for (idx, (&a, &b)) in got.iter().zip(want).enumerate() {
            let scale = b.abs().max(1e-300);
            assert!(
                (a - b).abs() <= tol * scale,
                "{label}[{idx}]: got={a:e} want={b:e} rel={:e}",
                (a - b).abs() / scale
            );
        }
    }

    #[test]
    fn nonsym_blocks_match_plain_across_shapes_and_decades() {
        let mut work = GthWork::new();
        let cfg = GthConfig::canonical().with_block(16);
        for p in [1, 2, 6, 7, 15, 16, 17, 32, 33, 50] {
            for (c, out_cols, rhs_cols) in
                [(0, 1, 1), (1, 2, 2), (5, 6, 1), (20, 21, 3), (12, 13, 0)]
            {
                for decades in [3.0, 50.0] {
                    let (mut low, mut up) = make_nonsym_front(
                        p,
                        c,
                        out_cols,
                        rhs_cols,
                        decades,
                        (p * 997 + c * 31 + out_cols * 7 + rhs_cols) as u64 + 1,
                    );
                    let (mut low_ref, mut up_ref) = (low.clone(), up.clone());
                    let mut pivot = vec![0.0; p];
                    let mut next = vec![f64::NAN; c * (out_cols + rhs_cols)];
                    gth_eliminate_front(
                        &mut low, &mut up, out_cols, &mut pivot, &mut next, &cfg, &mut work,
                    )
                    .unwrap();
                    let (piv_ref, next_ref) =
                        plain_nonsym(&mut low_ref, &mut up_ref, p, c, out_cols);
                    assert_rel_close(&pivot, &piv_ref, 1e-12, "nonsym pivot");
                    assert_rel_close(&low, &low_ref, 1e-12, "nonsym low");
                    assert_rel_close(&up, &up_ref, 1e-12, "nonsym up");
                    assert_rel_close(&next, &next_ref, 1e-12, "nonsym next");
                }
            }
        }
    }

    #[test]
    fn sym_blocks_match_plain_across_shapes_and_decades() {
        let mut work = GthWork::new();
        let cfg = GthConfig::canonical().with_block(16);
        for p in [1, 2, 6, 7, 15, 16, 17, 32, 33, 50] {
            for (c, out_cols, rhs_cols) in [(0, 1, 1), (1, 1, 2), (5, 2, 1), (19, 1, 3), (11, 0, 0)]
            {
                for decades in [3.0, 50.0] {
                    let (mut low, mut up) = make_sym_front(
                        p,
                        c,
                        out_cols,
                        rhs_cols,
                        decades,
                        (p * 1301 + c * 43 + out_cols * 11 + rhs_cols) as u64 + 7,
                    );
                    let (mut low_ref, mut up_ref) = (low.clone(), up.clone());
                    let mut pivot = vec![0.0; p];
                    let mut next_low = vec![f64::NAN; c * c];
                    let mut next_up = vec![f64::NAN; c * (out_cols + rhs_cols)];
                    gth_sym_eliminate_front(
                        &mut low,
                        &mut up,
                        out_cols,
                        &mut pivot,
                        &mut next_low,
                        &mut next_up,
                        &cfg,
                        &mut work,
                    )
                    .unwrap();
                    let (piv_ref, nl_ref, nu_ref) =
                        plain_sym(&mut low_ref, &mut up_ref, p, c, out_cols);
                    assert_rel_close(&pivot, &piv_ref, 1e-12, "sym pivot");
                    assert_rel_close(&low, &low_ref, 1e-12, "sym low");
                    assert_rel_close(&up, &up_ref, 1e-12, "sym up");
                    assert_rel_close(&next_low, &nl_ref, 1e-12, "sym next_low");
                    assert_rel_close(&next_up, &nu_ref, 1e-12, "sym next_up");
                }
            }
        }
    }

    #[test]
    fn tile_and_gemm_are_bit_identical_across_every_isa_and_cache_tile() {
        let (p, c, out_cols, rhs_cols) = (40, 21, 22, 2);
        let (low0, up0) = make_nonsym_front(p, c, out_cols, rhs_cols, 20.0, 4242);

        let mut low_a = low0.clone();
        let mut up_a = up0.clone();
        let mut piv_a = vec![0.0; p];
        let mut next_a = vec![0.0; c * (out_cols + rhs_cols)];
        let cfg_a = GthConfig::canonical().with_parallel(false);
        gth_eliminate_front(
            &mut low_a,
            &mut up_a,
            out_cols,
            &mut piv_a,
            &mut next_a,
            &cfg_a,
            &mut GthWork::new(),
        )
        .unwrap();

        let mut cfg_b = GthConfig::canonical().with_parallel(true);
        cfg_b.mc = 24;
        cfg_b.kc = 17;
        cfg_b.nc = 20;
        cfg_b.strip = 16;
        cfg_b.grain = 64;
        let mut low_b = low0;
        let mut up_b = up0;
        let mut piv_b = vec![0.0; p];
        let mut next_b = vec![0.0; c * (out_cols + rhs_cols)];
        gth_eliminate_front(
            &mut low_b,
            &mut up_b,
            out_cols,
            &mut piv_b,
            &mut next_b,
            &cfg_b,
            &mut GthWork::new(),
        )
        .unwrap();

        for (x, y) in piv_a.iter().zip(&piv_b) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        for (x, y) in low_a.iter().zip(&low_b) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        for (x, y) in up_a.iter().zip(&up_b) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        for (x, y) in next_a.iter().zip(&next_b) {
            assert_eq!(x.to_bits(), y.to_bits());
        }

        // Verify batched 4/8 jobs produce identical bits across every ISA on this host.
        #[derive(Clone, Copy)]
        struct Check4;
        impl Job4 for Check4 {
            type Out = [u64; 4];
            #[inline(always)]
            fn run<F: Four>(self) -> [u64; 4] {
                let mut low = [[0.0; 4]; 6];
                low[1] = [0.5, 0.25, 1.0, 0.125];
                low[2] = [0.25, 0.5, 0.5, 0.25];
                low[3] = [0.1, 0.2, 0.3, 0.4];
                low[5] = [0.4, 0.3, 0.2, 0.1];
                let mut up = [[1.0, 2.0, 3.0, 4.0], [0.5, 1.5, 2.5, 3.5]];
                let mut piv = [[0.0; 4]; 2];
                let mut next = [[0.0; 4]; 1];
                let mut out_buf = [[0.0; 4]; 2];
                batched_gth_nonsym_impl::<F, 4>(
                    &mut low,
                    &mut up,
                    1,
                    &mut piv,
                    &mut next,
                    &mut out_buf,
                    0.0,
                    F::load,
                    F::store,
                )
                .unwrap();
                next[0].map(f64::to_bits)
            }
        }
        let r4 = on_every_isa4(Check4);
        for (isa, bits) in &r4[1..] {
            assert_eq!(bits, &r4[0].1, "ISA {isa} differed from plain");
        }

        #[derive(Clone, Copy)]
        struct Check8;
        impl Job for Check8 {
            type Out = [u64; 8];
            #[inline(always)]
            fn run<E: Eight>(self) -> [u64; 8] {
                let mut low = [[0.0; 8]; 6];
                low[1] = [0.5, 0.25, 1.0, 0.125, 0.75, 0.2, 0.3, 0.9];
                low[2] = [0.25, 0.5, 0.5, 0.25, 0.1, 0.8, 0.4, 0.2];
                low[3] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
                low[5] = [0.4, 0.3, 0.2, 0.1, 0.9, 0.5, 0.2, 0.6];
                let mut up = [
                    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                    [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5],
                ];
                let mut piv = [[0.0; 8]; 2];
                let mut next = [[0.0; 8]; 1];
                let mut out_buf = [[0.0; 8]; 2];
                batched_gth_nonsym_impl::<E, 8>(
                    &mut low,
                    &mut up,
                    1,
                    &mut piv,
                    &mut next,
                    &mut out_buf,
                    0.0,
                    E::load,
                    E::store,
                )
                .unwrap();
                next[0].map(f64::to_bits)
            }
        }
        let r8 = on_every_isa(Check8);
        for (isa, bits) in &r8[1..] {
            assert_eq!(bits, &r8[0].1, "ISA {isa} differed from plain");
        }
    }

    #[test]
    fn equilibrate_pow2_maps_normals_into_unit_binade() {
        assert_eq!(equilibrate_pow2(0.0), 1.0);
        assert_eq!(equilibrate_pow2(-5.0), 1.0);
        assert_eq!(equilibrate_pow2(f64::NAN), 1.0);
        assert_eq!(equilibrate_pow2(f64::INFINITY), 1.0);
        for v in [1e-300, 1e-100, 1e-12, 0.75, 1.0, 1.99, 1e12, 1e100, 1e300] {
            let s = equilibrate_pow2(v);
            assert_eq!(s.to_bits() & ((1u64 << 52) - 1), 0, "not a power of two");
            let scaled = v * s;
            assert!((1.0..2.0).contains(&scaled), "v={v:e} scaled={scaled:e}");
        }
    }

    #[test]
    fn rounding_counts_match_canonical_and_sym_is_tighter() {
        assert_eq!(gth_front_rounding_count(0, 10, 32), 0);
        assert_eq!(gth_sym_front_rounding_count(0, 10, 32), 0);
        for (p, c) in [(1, 0), (16, 8), (32, 16), (65, 30), (130, 40)] {
            let ns = gth_front_rounding_count(p, c, 32);
            let sy = gth_sym_front_rounding_count(p, c, 32);
            assert!(ns > 0 && sy > 0);
            assert!(sy <= ns, "p={p} c={c}: sym={sy} > nonsym={ns}");
        }
    }

    #[test]
    fn triplet_solve_and_transpose_preserve_hra_across_decades_and_blocking() {
        for n in [4usize, 40usize] {
            let mut n_mat = vec![0.0_f64; n * n];
            let mut u = vec![0.0_f64; n];
            let mut v = vec![0.0_f64; n];
            let mut seed = 0x51a7_9c33_1024_0001u64 ^ (n as u64);
            for i in 0..n {
                // Multi-decade u_i spanning 2^-16 .. 2^+16.
                let e = ((i as i32) % 9 - 4) * 4;
                u[i] = ldexp_f64(1.0 + (i as f64) * 0.03125, e);
                v[i] = if i % 5 == 0 {
                    next_rate(&mut seed, 12.0).max(1.0e-12)
                } else {
                    0.0
                };
                for j in 0..n {
                    if i != j {
                        let r = next_rate(&mut seed, 12.0);
                        n_mat[i * n + j] = if j == (i + 1) % n { r.max(1.0e-12) } else { r };
                    }
                }
            }
            // Exact identity: A u = v => A^{-1} v == u.
            let x = gth_triplet_solve(&n_mat, &u, &v, &v, n).unwrap();
            for i in 0..n {
                let rel = (x[i] - u[i]).abs() / u[i];
                assert!(
                    rel < 1.0e-13,
                    "n={n} i={i}: got {} want {} rel={rel:e}",
                    x[i],
                    u[i]
                );
            }

            // Transpose HRA check on the same 12-decade stiff matrix with nonnegative RHS b_t > 0:
            // A u = v => v^T y = u^T b_t holds exactly, and every entry has tiny componentwise
            // backward residual without diagonal cancellation.
            let mut b_pos = vec![0.0_f64; n];
            for (j, slot) in b_pos.iter_mut().enumerate() {
                *slot = 1.0 + 0.125 * (j as f64);
            }
            let y_pos = gth_triplet_solve_transpose(&n_mat, &u, &v, &b_pos, n).unwrap();
            let mut lhs_acc = ReproAcc::new();
            let mut rhs_acc = ReproAcc::new();
            for i in 0..n {
                assert!(
                    y_pos[i] >= 0.0 && y_pos[i].is_finite(),
                    "n={n} i={i} y={}",
                    y_pos[i]
                );
                lhs_acc.add_prod(v[i], y_pos[i]);
                rhs_acc.add_prod(u[i], b_pos[i]);
            }
            let lhs = lhs_acc.finalize();
            let rhs = rhs_acc.finalize();
            let cons_rel = (lhs - rhs).abs() / rhs.abs();
            assert!(
                cons_rel < 1.0e-13,
                "trans conservation n={n}: lhs={lhs:e} rhs={rhs:e} rel={cons_rel:e}"
            );

            // Transpose forward recovery check with well-anchored positive v_pos so both row
            // sums and column sums keep b_t = A^T y_true strictly positive without RHS rounding
            // cancellation before entering solve_transpose.
            let mut y_true = vec![0.0_f64; n];
            for (i, slot) in y_true.iter_mut().enumerate() {
                *slot = 1.0 + 0.125 * (i as f64);
            }
            let mut d_diag = vec![0.0_f64; n];
            let mut v_pos = vec![0.0_f64; n];
            for j in 0..n {
                let mut row_acc = ReproAcc::new();
                let mut col_acc = ReproAcc::new();
                for k in 0..n {
                    if k != j {
                        row_acc.add_prod(n_mat[j * n + k], u[k]);
                        col_acc.add_prod(n_mat[k * n + j], y_true[k]);
                    }
                }
                let off_u = row_acc.finalize();
                let col_y = col_acc.finalize();
                v_pos[j] = v[j]
                    .max(0.5 * off_u)
                    .max(1.5 * col_y * u[j] / y_true[j])
                    .max(1.0e-12);
                row_acc.add(v_pos[j]);
                d_diag[j] = row_acc.finalize() / u[j];
            }
            let mut b_t = vec![0.0_f64; n];
            for j in 0..n {
                let mut acc = ReproAcc::new();
                acc.add_prod(d_diag[j], y_true[j]);
                for i in 0..n {
                    if i != j {
                        acc.add_prod(-n_mat[i * n + j], y_true[i]);
                    }
                }
                b_t[j] = acc.finalize();
                assert!(b_t[j] > 0.0, "trans b_t n={n} j={j}: b_t={}", b_t[j]);
            }
            let y = gth_triplet_solve_transpose(&n_mat, &u, &v_pos, &b_t, n).unwrap();
            for i in 0..n {
                let rel = (y[i] - y_true[i]).abs() / y_true[i];
                assert!(rel < 1.0e-12, "trans n={n} i={i}: rel={rel:e}");
            }
        }
    }

    #[test]
    fn friedkin_johnsen_and_degroot_stationary_match_analytic_stiff_cases() {
        // Friedkin-Johnsen with self-loops, extreme 1e-14 anchor stiffness, and constant s0.
        let w = [
            0.2, 0.8, 0.0, //
            0.1, 0.3, 0.6, //
            0.5, 0.5, 0.0,
        ];
        let anchor = [1.0e-14, 1.0e-14, 1.0e-14];
        let s_const = [42.25, 42.25, 42.25];
        let x_const = gth_friedkin_johnsen_solve(&w, &anchor, &s_const, 3).unwrap();
        for &xi in &x_const {
            assert!((xi - 42.25).abs() <= 1.0e-12, "xi={xi}");
        }

        // Exact 2-node analytical FJ: W = [[0, 1], [1, 0]], anchor = [a0, a1], s0 = [1, -1].
        let w2 = [0.0, 1.0, 1.0, 0.0];
        let a2 = [0.25, 0.5];
        let s2 = [1.0, -1.0];
        let x2 = gth_friedkin_johnsen_solve(&w2, &a2, &s2, 2).unwrap();
        // x0 = 0.25 + 0.75 x1, x1 = -0.5 + 0.5 x0 => 0.625 x0 = -0.125 => x0 = -0.2, x1 = -0.6.
        assert!((x2[0] - (-0.2)).abs() < 1.0e-15, "x0={}", x2[0]);
        assert!((x2[1] - (-0.6)).abs() < 1.0e-15, "x1={}", x2[1]);

        // DeGroot exact 3-state chain: pi = [12/53, 20/53, 21/53].
        let w3 = [0.0, 0.5, 0.5, 0.25, 0.0, 0.75, 1.0 / 3.0, 2.0 / 3.0, 0.0];
        let pi3 = gth_degroot_stationary(&w3, 3).unwrap();
        let want3 = [12.0 / 53.0, 20.0 / 53.0, 21.0 / 53.0];
        for i in 0..3 {
            assert!(
                (pi3[i] - want3[i]).abs() < 1.0e-15,
                "i={i} got={} want={}",
                pi3[i],
                want3[i]
            );
        }

        // Stiff 5-state birth-death chain with 1e-4 step ratio (16 decades across chain).
        let n = 5;
        let mut bd = vec![0.0_f64; n * n];
        let ratio = 1.0e-4_f64;
        for i in 0..n {
            if i + 1 < n {
                bd[i * n + (i + 1)] = ratio;
            }
            if i > 0 {
                bd[i * n + (i - 1)] = 1.0;
            }
        }
        let pi_bd = gth_degroot_stationary(&bd, n).unwrap();
        for i in 1..n {
            let got_ratio = pi_bd[i] / pi_bd[i - 1];
            let rel = (got_ratio - ratio).abs() / ratio;
            assert!(rel < 1.0e-14, "i={i} ratio={got_ratio:e} rel={rel:e}");
        }
    }

    #[test]
    fn triplet_interval_certify_encloses_point_and_interval_realizations() {
        // Point input: certifies exact solution u to ~1e-14 relative width.
        let n_mat = [
            0.0, 0.4, 0.1, //
            0.2, 0.0, 0.5, //
            0.3, 0.2, 0.0,
        ];
        let u = [1.0, 2.0, 0.5];
        let v = [0.25, 0.1, 0.75];
        let sol_pt = gth_triplet_interval_certify(&n_mat, &n_mat, &u, &v, &v, &v, &v, 3).unwrap();
        assert!(sol_pt.certified && sol_pt.contraction_ratio < 1.0e-10);
        for i in 0..3 {
            assert!(
                sol_pt.lo[i] <= u[i] && u[i] <= sol_pt.hi[i],
                "i={i}: u={} not in [{}, {}]",
                u[i],
                sol_pt.lo[i],
                sol_pt.hi[i]
            );
            assert!((sol_pt.hi[i] - sol_pt.lo[i]) / u[i] < 1.0e-13);
        }

        // Genuine interval uncertainty: verify 64 corner/random realizations lie inside [lo, hi].
        let n_lo: Vec<f64> = n_mat.iter().map(|&x| x * 0.99).collect();
        let n_hi: Vec<f64> = n_mat.iter().map(|&x| x * 1.01).collect();
        let v_lo: Vec<f64> = v.iter().map(|&x| x * 0.98).collect();
        let v_hi: Vec<f64> = v.iter().map(|&x| x * 1.02).collect();
        let b_lo = [0.9, -0.5, 0.4];
        let b_hi = [1.1, 0.5, 0.6];
        let sol_iv =
            gth_triplet_interval_certify(&n_lo, &n_hi, &u, &v_lo, &v_hi, &b_lo, &b_hi, 3).unwrap();
        assert!(sol_iv.certified && sol_iv.contraction_ratio < 1.0);

        let mut seed = 0x1234_5678_9abc_def0u64;
        for sample in 0..64 {
            let mut pick = |lo: f64, hi: f64| -> f64 {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let t = if sample < 16 {
                    if (seed >> 63) == 0 { 0.0 } else { 1.0 }
                } else {
                    ((seed >> 32) as f64) / ((1u64 << 32) as f64)
                };
                lo + t * (hi - lo)
            };
            let ns: Vec<f64> = n_lo.iter().zip(&n_hi).map(|(&a, &b)| pick(a, b)).collect();
            let vs: Vec<f64> = v_lo.iter().zip(&v_hi).map(|(&a, &b)| pick(a, b)).collect();
            let bs: Vec<f64> = b_lo.iter().zip(&b_hi).map(|(&a, &b)| pick(a, b)).collect();
            let xs = gth_triplet_solve(&ns, &u, &vs, &bs, 3).unwrap();
            for i in 0..3 {
                assert!(
                    sol_iv.lo[i] <= xs[i] && xs[i] <= sol_iv.hi[i],
                    "sample={sample} i={i}: xs={} outside [{}, {}]",
                    xs[i],
                    sol_iv.lo[i],
                    sol_iv.hi[i]
                );
            }
        }
    }

    #[test]
    fn graph_laplacian_effective_resistance_hra_series_bridge_complete_and_disconnected() {
        // 3-node series circuit with 20-decade conductance stiffness: R = 1/c01 + 1/c12.
        let c01 = 1.0e-10;
        let c12 = 1.0e+10;
        let series = [
            0.0, c01, 0.0, //
            c01, 0.0, c12, //
            0.0, c12, 0.0,
        ];
        let r_ser = graph_laplacian_effective_resistance(&series, 3, 0, 2).unwrap();
        let want_ser = 1.0 / c01 + 1.0 / c12;
        assert!(((r_ser - want_ser) / want_ser).abs() < 1.0e-15);

        // Extreme sub-scale series circuit: c01 = c12 = 2^-700 => R = 2^701.
        let tiny = ldexp_f64(1.0, -700);
        let series_tiny = [
            0.0, tiny, 0.0, //
            tiny, 0.0, tiny, //
            0.0, tiny, 0.0,
        ];
        let r_tiny = graph_laplacian_effective_resistance(&series_tiny, 3, 0, 2).unwrap();
        let want_tiny = ldexp_f64(1.0, 701);
        assert!(((r_tiny - want_tiny) / want_tiny).abs() < 1.0e-15);

        // Unbalanced Wheatstone bridge (nodes 0=s, 1=top, 2=bot, 3=t):
        // g01=1, g02=2, g13=3, g23=4, bridge g12=5.
        // Exact R_eff = (g01+g02+g13+g23 ...): analytic Kron gives C_eff = 205/91 => R = 91/205?
        // Verify directly by delta-Y:
        // Left delta (0,1,2) with g01=1, g02=2, g12=5 => R01=1, R02=1/2, R12=1/5.
        // Let's check with exact balanced bridge (g01=2, g02=4, g13=3, g23=6, g12=100):
        // no current flows in g12 => R_eff = 1 / (1/(1/2 + 1/3) + 1/(1/4 + 1/6)) = 1 / (6/5 + 12/5) = 5/18.
        let bridge = [
            0.0, 2.0, 4.0, 0.0, //
            2.0, 0.0, 100.0, 3.0, //
            4.0, 100.0, 0.0, 6.0, //
            0.0, 3.0, 6.0, 0.0,
        ];
        let r_br = graph_laplacian_effective_resistance(&bridge, 4, 0, 3).unwrap();
        assert!((r_br - 5.0 / 18.0).abs() < 1.0e-15, "r_br={r_br}");

        // Complete graph K_n with edge conductance c = 3.0: R_eff(s, t) = 2 / (n * c).
        for n in [10usize, 40usize] {
            let mut kn = vec![3.0_f64; n * n];
            for i in 0..n {
                kn[i * n + i] = 0.0;
            }
            let r_kn = graph_laplacian_effective_resistance(&kn, n, 0, n - 1).unwrap();
            let want_kn = 2.0 / (3.0 * n as f64);
            assert!(
                ((r_kn - want_kn) / want_kn).abs() < 1.0e-13,
                "n={n} r={r_kn}"
            );
        }

        // Disconnected graph returns +inf; identical endpoints return 0.0.
        let disc = [
            0.0, 1.0, 0.0, 0.0, //
            1.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 0.0, 2.0, //
            0.0, 0.0, 2.0, 0.0,
        ];
        assert!(
            graph_laplacian_effective_resistance(&disc, 4, 0, 3)
                .unwrap()
                .is_infinite()
        );
        assert_eq!(
            graph_laplacian_effective_resistance(&disc, 4, 2, 2).unwrap(),
            0.0
        );
        assert!(
            (graph_laplacian_effective_resistance(&disc, 4, 2, 3).unwrap() - 0.5).abs() < 1e-15
        );
    }
}

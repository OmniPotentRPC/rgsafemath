// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Optional kernels.
//!
//! Each entry point is a separate choice.
//! [`crate::blue_norm2`], [`crate::dot2`], and [`crate::angle_rad`] stay the
//! certified defaults.
//! Face-neighbor stencils are optional.
//! Pairwise and fused stencil bodies can change bits.

mod angle;
mod layout;
mod place;
mod plain;
mod reduce_par;
mod walk;

pub use angle::angle_rad_plain;
pub use layout::{
    Boundary, DEFAULT_STENCIL_CHUNK_CELLS, GridLayout, GridNeighbors, GridOrder, MAX_STENCIL_STEPS,
    StencilBody, StencilMemory, StencilOptions, StencilTable, StencilThreads, VectorLayout,
    hilbert2, hilbert2_cell, hilbert3, hilbert3_cell, l1_stream_elems, l1d_bytes, morton2,
    morton2_cell, morton3, morton3_cell, peano2, peano2_cell, peano3, peano3_cell,
};
pub use place::place_local;
pub use plain::{dot_plain_simd, norm2_plain};
pub use reduce_par::{
    DEFAULT_TWOSUM_PREFIX, LONG_TWOSUM_PREFIX, ProductFloor, ReduceLaneSplit, ReduceMerge,
    ReduceNormTail, ReduceOptions, ReducePrefetch, ReduceProof, ReduceShare, blue_norm2_with,
    dot2_with,
};
pub use walk::{
    DEFAULT_CHUNK_ELEMS, DEFAULT_PARALLEL_THRESHOLD, MemoryWalk, PrefetchDistance, WalkOptions,
    dot_plain_masked, dot_plain_par, dot_plain_unguarded3, dot_plain_walk, norm2_plain_masked,
    norm2_plain_par, norm2_plain_unguarded3, norm2_plain_walk,
};

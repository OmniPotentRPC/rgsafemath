// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! How a grid is cut into tiles.

use super::sheet::LONGEST;
use super::{Stencil, StencilMemory};

/// Tiles and steps that go together. The result does not depend on them.
#[derive(Clone, Copy, Debug)]
pub(super) struct Plan {
    /// Most steps of one sweep.
    pub(super) steps: usize,
    /// Planes, rows, and cells of a row in a tile. The last number is a multiple of eight, or the
    /// tile has whole rows.
    pub(super) tile: [usize; 3],
    /// Planes that a step computes before the next step goes on.
    pub(super) band: usize,
    /// Whether the last step writes past the caches.
    pub(super) stream: bool,
}

impl Plan {
    pub(super) fn new(stencil: &Stencil, steps: usize) -> Self {
        let [planes, rows, cells] = stencil.bricks.size;
        let together = steps.min(8);
        let most = LONGEST / stencil.kind.width;
        let mut tile = [planes, rows, cells];
        if cells > most {
            tile[2] = (most - 2 * together.next_multiple_of(8)) / 8 * 8;
        }
        if stencil.opts.chunk_cells > 0 {
            tile[0] = stencil.opts.chunk_cells.div_ceil(rows * cells).min(planes);
        }
        Self {
            steps: together,
            tile,
            band: if together == 1 && !stencil.kind.three {
                tile[0]
            } else {
                4
            },
            stream: stencil.opts.memory == StencilMemory::Streaming,
        }
    }
}

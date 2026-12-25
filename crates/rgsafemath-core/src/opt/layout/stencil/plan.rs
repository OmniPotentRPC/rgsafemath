// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! How a grid is cut into tiles.

use super::sheet::LONGEST;
use super::sweep::Pace;
use super::{Stencil, StencilMemory};

/// Tiles and steps that go together. The result does not depend on them.
#[derive(Clone, Copy, Debug)]
pub(super) struct Plan {
    /// Most steps of one sweep.
    pub(super) steps: usize,
    /// Planes, rows, and cells of a row in a tile. The last number is a multiple of eight, or the
    /// tile has whole rows.
    pub(super) tile: [usize; 3],
    pub(super) pace: Pace,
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
        let threads = stencil.threads();
        if stencil.opts.chunk_cells > 0 {
            tile[0] = stencil.opts.chunk_cells.div_ceil(rows * cells).min(planes);
        } else if threads > 1 {
            // The steps compute the planes near the border of two tiles twice.
            let fair = planes.div_ceil(threads);
            tile[0] = planes.div_ceil(4 * threads).max(8 * together).min(fair);
        }
        let stream = stencil.opts.memory == StencilMemory::Streaming;
        let band = if stencil.kind.three {
            1
        } else if together == 1 && !stream {
            tile[0]
        } else {
            8
        };
        Self {
            steps: together,
            tile,
            pace: Pace {
                group: together,
                few: band,
                band,
            },
            stream,
        }
    }
}

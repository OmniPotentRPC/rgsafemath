// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Distances and wraps on four rows at a time.
//!
//! The last group of a batch ends at its last row and repeats rows of the group before it when
//! the length is no multiple of four. A batch has at least four rows.

use super::{
    BELOW_HALF, BLOCK, INTEGRAL, LANE_IMAGES, SAME_IMAGE, Start, dist2_ortho_one, steps,
    wrap_ortho_one,
};
use crate::lanes::packed::{Eight, Four, Job};
use alloc::vec::Vec;

#[inline(always)]
fn splat<V: Four>([x, y, z]: [f64; 3]) -> [V; 3] {
    [V::splat(x), V::splat(y), V::splat(z)]
}

#[inline(always)]
fn minus<V: Four>(a: [V; 3], b: [V; 3]) -> [V; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
fn abs<V: Four>([x, y, z]: [V; 3]) -> [V; 3] {
    [x.abs(), y.abs(), z.abs()]
}

#[inline(always)]
fn norm2<V: Four>([x, y, z]: [V; 3]) -> V {
    (x * x + y * y) + z * z
}

/// Four rows from row `i` on, in packed form.
#[inline(always)]
fn load<V: Four>(rows: &[[f64; 3]], i: usize) -> [V; 3] {
    let (v, _) = rows[i..i + 4].as_flattened().as_chunks();
    [V::load(&v[0]), V::load(&v[1]), V::load(&v[2])]
}

/// Writes four rows in packed form.
#[inline(always)]
fn store<V: Four>([p, q, r]: [V; 3], rows: &mut [[f64; 3]], i: usize) {
    let (v, _) = rows[i..i + 4].as_flattened_mut().as_chunks_mut();
    v[0] = p.array();
    v[1] = q.array();
    v[2] = r.array();
}

/// `v m`, where `m[i]` is row `i` of the matrix.
#[inline(always)]
fn times<V: Four>([x, y, z]: [V; 3], m: &[[f64; 3]; 3]) -> [V; 3] {
    let [a, b, c] = [splat::<V>(m[0]), splat(m[1]), splat(m[2])];
    [
        (a[0] * x + b[0] * y) + c[0] * z,
        (a[1] * x + b[1] * y) + c[1] * z,
        (a[2] * x + b[2] * y) + c[2] * z,
    ]
}

/// `v` minus the nearest integers, with halves rounded away from zero.
#[inline(always)]
fn fraction<V: Four>(v: V) -> V {
    let half = v.and_mask(1 << 63).add_bits(V::splat(BELOW_HALF));
    // The integer zero has no sign, so `-0.0` stays `-0.0`.
    v - ((v + half).trunc() + V::splat(0.0))
}

/// A cell that folds differences.
pub(super) trait Cell: Copy {
    /// The squared lengths of the images of four differences, which come as columns.
    fn dist2<V: Four>(self, d: [V; 3]) -> V;
}

/// No cell at all.
#[derive(Clone, Copy)]
pub(super) struct Open;

impl Cell for Open {
    #[inline(always)]
    fn dist2<V: Four>(self, d: [V; 3]) -> V {
        norm2(d)
    }
}

/// An orthorhombic cell.
#[derive(Clone, Copy)]
pub(super) struct Ortho {
    edges: [f64; 3],
    /// Boxes in one unit of length.
    boxes: [f64; 3],
    steps: [f64; 3],
}

impl Ortho {
    #[inline(always)]
    pub(super) fn new(edges: [f64; 3]) -> Self {
        Self {
            edges,
            boxes: edges.map(|edge| 1.0 / edge),
            steps: steps(edges),
        }
    }
}

impl Cell for Ortho {
    #[inline(always)]
    fn dist2<V: Four>(self, d: [V; 3]) -> V {
        let edges = splat::<V>(self.edges);
        let a = abs(d);
        let b = minus(edges, a);
        if !V::any_sign(b) {
            // Every difference is inside one box.
            return norm2([b[0].min(a[0]), b[1].min(a[1]), b[2].min(a[2])]);
        }
        let (w, known) = images(a, edges, splat(self.boxes), splat(self.steps));
        if known {
            return norm2(w);
        }
        let [x, y, z] = [d[0].array(), d[1].array(), d[2].array()];
        let mut d2 = [0.0; 4];
        for (i, d2) in d2.iter_mut().enumerate() {
            *d2 = dist2_ortho_one(self.edges, [x[i], y[i], z[i]]);
        }
        V::load(&d2)
    }
}

/// The differences minus the nearest number of steps, and whether a division names the same
/// numbers in all lanes. It can name others for a lane that is too far away or too close to half
/// a box.
#[inline(always)]
fn images<V: Four>(d: [V; 3], edges: [V; 3], boxes: [V; 3], steps: [V; 3]) -> ([V; 3], bool) {
    // The doubles next to this number are the integers.
    let shift = V::splat(1.5 * INTEGRAL);
    let mut w = d;
    let mut k = 0;
    while k < 3 {
        let n = (d[k] * boxes[k] + shift) - shift;
        // The sum with zero makes `+0.0` of `-0.0`, as the selects of the scalar form do.
        w[k] = (d[k] - steps[k] * n) + V::splat(0.0);
        k += 1;
    }
    let (same, far) = (V::splat(SAME_IMAGE), V::splat(LANE_IMAGES));
    let most = [edges[0] * same, edges[1] * same, edges[2] * same];
    let last = [edges[0] * far, edges[1] * far, edges[2] * far];
    let known = !V::any_sign(minus(most, abs(w))) && !V::any_sign(minus(last, abs(d)));
    (w, known)
}

/// A general cell. `h[i]` is lattice vector `i`, and `hinv` the inverse of this matrix.
#[derive(Clone, Copy)]
pub(super) struct General<'a> {
    pub(super) h: &'a [[f64; 3]; 3],
    pub(super) hinv: &'a [[f64; 3]; 3],
}

impl General<'_> {
    #[inline(always)]
    fn wrap<V: Four>(self, d: [V; 3]) -> [V; 3] {
        let [x, y, z] = times(d, self.hinv);
        times([fraction(x), fraction(y), fraction(z)], self.h)
    }
}

impl Cell for General<'_> {
    #[inline(always)]
    fn dist2<V: Four>(self, d: [V; 3]) -> V {
        norm2(self.wrap(d))
    }
}

/// Squared distances in a cell.
pub(super) struct Distances<'a, C> {
    pub(super) cell: C,
    pub(super) from: Start<'a>,
    pub(super) to: &'a [[f64; 3]],
    pub(super) out: &'a mut [f64],
}

impl<C: Cell> Job for Distances<'_, C> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        let n = self.to.len();
        let mut i = 0;
        loop {
            let to = E::Half::columns(load(self.to, i));
            let from = match self.from {
                Start::Point(p) => splat(p),
                Start::Rows(rows) => E::Half::columns(load(rows, i)),
            };
            let d2 = self.cell.dist2(minus(to, from));
            self.out[i..i + 4].copy_from_slice(&d2.array());
            if i + 4 == n {
                return;
            }
            i = (i + 4).min(n - 4);
        }
    }
}

/// Images of differences in a general cell.
pub(super) struct Wraps<'a> {
    pub(super) cell: General<'a>,
    pub(super) diffs: &'a [[f64; 3]],
    pub(super) out: &'a mut [[f64; 3]],
}

impl Job for Wraps<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        let n = self.diffs.len();
        let mut i = 0;
        loop {
            let d = E::Half::columns(load(self.diffs, i));
            store(E::Half::packed(self.cell.wrap(d)), self.out, i);
            if i + 4 == n {
                return;
            }
            i = (i + 4).min(n - 4);
        }
    }
}

/// Images of differences in an orthorhombic cell.
pub(super) struct OrthoWraps<'a> {
    pub(super) cell: Ortho,
    pub(super) diffs: &'a [[f64; 3]],
    pub(super) out: &'a mut [[f64; 3]],
}

/// Four times the same row, in packed form.
#[inline(always)]
fn repeat<V: Four>([x, y, z]: [f64; 3]) -> [V; 3] {
    [
        V::load(&[x, y, z, x]),
        V::load(&[y, z, x, y]),
        V::load(&[z, x, y, z]),
    ]
}

impl Job for OrthoWraps<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        // Every axis goes by itself, so the rows stay in packed form.
        let cell = self.cell;
        let half = cell.edges.map(|edge| 0.5 * edge);
        let low = repeat::<E::Half>(half.map(|half| -half));
        let below = repeat::<E::Half>(half.map(f64::next_down));
        let edges = repeat::<E::Half>(cell.edges);
        let (boxes, steps) = (repeat(cell.boxes), repeat(cell.steps));
        let n = self.diffs.len();
        let mut i = 0;
        loop {
            let d = load::<E::Half>(self.diffs, i);
            let mut w = d;
            let mut known = !E::Half::any_sign(minus(edges, abs(d)));
            if known {
                // Inside one box, at most one step leads to `[-half, half)`.
                let mut k = 0;
                while k < 3 {
                    let up = d[k] + edges[k].where_less(d[k], low[k]);
                    w[k] = up - edges[k].where_less(below[k], up);
                    k += 1;
                }
            } else {
                (w, known) = images(d, edges, boxes, steps);
            }
            if known {
                store(w, self.out, i);
            } else {
                for k in i..i + 4 {
                    self.out[k] = wrap_ortho_one(cell.edges, self.diffs[k]);
                }
            }
            if i + 4 == n {
                return;
            }
            i = (i + 4).min(n - 4);
        }
    }
}

/// The distances between all points.
pub(super) struct Pairs<'a> {
    pub(super) points: &'a [[f64; 3]],
    pub(super) out: &'a mut [f64],
}

impl Job for Pairs<'_> {
    type Out = ();
    #[inline(always)]
    fn run<E: Eight>(self) {
        let n = self.points.len();
        let all = n.next_multiple_of(4);
        let mut few = [0.0; 3 * 16];
        let mut many = Vec::new();
        let axes = if all <= 16 {
            &mut few[..3 * all]
        } else {
            many.resize(3 * all, 0.0);
            &mut many[..]
        };
        for i in (0..n).step_by(4) {
            let mut rows = [[0.0; 3]; 4];
            let live = (n - i).min(4);
            rows[..live].copy_from_slice(&self.points[i..i + live]);
            let columns = E::Half::columns(load(&rows, 0));
            for (k, column) in columns.into_iter().enumerate() {
                axes[k * all + i..][..4].copy_from_slice(&column.array());
            }
        }
        for a in (0..n).step_by(BLOCK) {
            for b in (a..n).step_by(BLOCK) {
                for i in (a..n.min(a + BLOCK)).step_by(4) {
                    for j in (b.max(i)..n.min(b + BLOCK)).step_by(4) {
                        let tile = [
                            distances::<E::Half>(axes, all, i, j),
                            distances(axes, all, i + 1, j),
                            distances(axes, all, i + 2, j),
                            distances(axes, all, i + 3, j),
                        ];
                        put(tile, self.out, n, i, j);
                        if i != j {
                            // The two entries of a pair square the same three differences.
                            put(E::Half::transpose(tile), self.out, n, j, i);
                        }
                    }
                }
            }
        }
    }
}

/// The distances of point `i` to the four points from `j` on. `axes` has a run of `all` numbers
/// for each axis.
#[inline(always)]
fn distances<V: Four>(axes: &[f64], all: usize, i: usize, j: usize) -> V {
    let mut d = [V::splat(0.0); 3];
    let mut k = 0;
    while k < 3 {
        let axis = &axes[k * all..][..all];
        let (to, _) = axis[j..j + 4].as_chunks();
        d[k] = V::splat(axis[i]) - V::load(&to[0]);
        k += 1;
    }
    norm2(d).sqrt()
}

/// Writes a tile to row `i` and column `j` of a matrix with `n` columns, without the rows and
/// columns past its end.
#[inline(always)]
fn put<V: Four>(tile: [V; 4], out: &mut [f64], n: usize, i: usize, j: usize) {
    let (rows, live) = ((n - i).min(4), (n - j).min(4));
    let out = &mut out[i * n + j..];
    if [rows, live] == [4, 4] {
        out[..4].copy_from_slice(&tile[0].array());
        out[n..][..4].copy_from_slice(&tile[1].array());
        out[2 * n..][..4].copy_from_slice(&tile[2].array());
        out[3 * n..][..4].copy_from_slice(&tile[3].array());
        return;
    }
    for (q, row) in tile.into_iter().enumerate().take(rows) {
        out[q * n..][..live].copy_from_slice(&row.array()[..live]);
    }
}

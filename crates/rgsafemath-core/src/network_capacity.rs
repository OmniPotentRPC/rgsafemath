// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Certified reversible network capacity bounds via complementary Dirichlet /
//! Thomson variational brackets, adaptive goal-driven PCG, and subtraction-free
//! star-mesh elimination with an output-relative Rayleigh rounding ledger.
//!
//! For an undirected reversible graph with positive edge conductances `c_e > 0`
//! and vertex boundary labels `boundary[i]` in:
//! - `-1`: interior vertex
//! - `0`: low boundary (`h = 0`)
//! - `1`: high boundary (`h = 1`)
//!
//! every trial potential `h` matching the boundary values gives a rigorous
//! enclosure `[lo, hi]` of the exact effective capacity `C = h_*^T L h_*`
//! using any boundary-rooted spanning forest for the dual current correction,
//! with zero reliance on solver convergence heuristics.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;

use crate::Interval;
use crate::binary128::{Binary128, Binary128Interval};
use crate::elem::abs_f64;
use crate::outward::{add_down, add_up, div_down, div_up, mul_down, mul_up, sub_down, sub_up};

/// Binary128 unit roundoff `2^-113` (`exp = 16383 - 113 = 16270 = 0x3f8e`).
const U_F128: Binary128 = Binary128::from_bits(0, 0x3f8e_0000_0000_0000);
/// Binary64 unit roundoff `2^-53` (`exp = 16383 - 53 = 16330 = 0x3fca`) in binary128.
const U_F64_IN_F128: Binary128 = Binary128::from_bits(0, 0x3fca_0000_0000_0000);

/// Error returned by reversible network capacity routines.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NetworkCapacityError {
    /// Invalid graph dimensions, slice lengths, vertex indices, or self-loop edge.
    InvalidGraph,
    /// Non-finite or non-positive conductances, invalid boundary labels, or mismatched boundary potential.
    InvalidValue,
    /// Spanning forest is invalid, cyclic, disconnected from boundary, or reuses an edge.
    InvalidForest,
    /// Outward arithmetic overflowed, hit subnormal guard (in Rayleigh ledger), or exceeded budget.
    ArithmeticBound,
}

impl core::fmt::Display for NetworkCapacityError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidGraph => f.write_str("invalid reversible network topology"),
            Self::InvalidValue => f.write_str("invalid conductance, boundary label, or potential"),
            Self::InvalidForest => f.write_str("invalid or disconnected spanning forest"),
            Self::ArithmeticBound => {
                f.write_str("capacity certificate arithmetic bound overflowed or left normal range")
            }
        }
    }
}

impl core::error::Error for NetworkCapacityError {}

/// Boundary-rooted spanning forest on the interior vertices of a reversible graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanningForest {
    /// For each vertex `v`, `Some(edge_idx)` for interior vertices pointing toward
    /// the boundary root, and `None` for boundary vertices (`boundary[v] >= 0`).
    pub parent_edge: Vec<Option<usize>>,
    /// Interior vertices in leaf-to-root elimination order.
    pub postorder: Vec<usize>,
}

/// Rigorous complementary Dirichlet / Thomson capacity enclosure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapacityBracket {
    /// Certified binary64 enclosure `[lo, hi]` with `0 <= lo <= C <= hi`.
    pub interval: Interval,
    /// Thomson dual lower bound `T^2 / F` (zero if dual pass was disabled or `F == 0`).
    pub thomson_lo: f64,
    /// Upper bound on tree residual energy `D = sum_e delta_e^2 / c_e`.
    pub dual_defect_hi: f64,
}

impl CapacityBracket {
    /// Check `(hi - lo)_up <= (rel_tol * lo)_down` with `lo > 0` and finite `hi`.
    #[inline]
    #[must_use]
    pub fn relative_ok(self, rel_tol: f64) -> bool {
        self.interval.lo > 0.0
            && self.interval.hi.is_finite()
            && self.interval.hi >= self.interval.lo
            && rel_tol > 0.0
            && rel_tol.is_finite()
            && sub_up(self.interval.hi, self.interval.lo) <= mul_down(rel_tol, self.interval.lo)
    }
}

/// Preconditioner choice for [`solve_capacity_pcg`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PcgPreconditioner {
    /// Exact spanning-forest inverse (`M = L_T`).
    SpanningTree,
    /// Diagonal (Jacobi) preconditioner (`M = diag(L)`).
    Jacobi,
}

/// Configuration for [`solve_capacity_pcg`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PcgConfig {
    /// Target certified relative capacity width `(hi - lo) / lo <= rel_tol`.
    pub rel_tol: f64,
    /// Maximum PCG iterations.
    pub max_iters: usize,
    /// Fixed check cadence (`0` = adaptive tree-energy proxy trigger).
    pub check_period: usize,
    /// Preconditioner choice.
    pub preconditioner: PcgPreconditioner,
}

/// Outcome of [`solve_capacity_pcg`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapacitySolveResult {
    /// Final rigorous capacity enclosure (valid even if `certified == false`).
    pub bracket: CapacityBracket,
    /// Number of PCG iterations performed.
    pub iterations: usize,
    /// Number of rigorous bracket evaluations executed (DP + QP).
    pub checks: usize,
    /// Whether `bracket.relative_ok(config.rel_tol)` was achieved.
    pub certified: bool,
}

/// Output of minimum-degree star-mesh elimination routines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarMeshResult {
    /// Certified binary64 enclosure `[lo, hi]` of the exact effective capacity.
    pub interval: Interval,
    /// Number of fill-pair edge updates performed during elimination.
    pub fill_updates: u64,
    /// Binary64 rounding-factor budget (0 for pure interval elimination).
    pub narrow_work: u64,
    /// Extended (`Binary128`) rounding-factor budget (non-zero for mixed ledger).
    pub wide_work: u64,
}

#[inline]
fn validate_graph(
    n: usize,
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
) -> Result<usize, NetworkCapacityError> {
    let m = u.len();
    if n < 2 || m == 0 || v.len() != m || c.len() != m || boundary.len() != n {
        return Err(NetworkCapacityError::InvalidGraph);
    }
    let mut n_low = 0usize;
    let mut n_high = 0usize;
    let mut n_int = 0usize;
    for &b in boundary {
        match b {
            -1 => n_int += 1,
            0 => n_low += 1,
            1 => n_high += 1,
            _ => return Err(NetworkCapacityError::InvalidValue),
        }
    }
    if n_low == 0 || n_high == 0 {
        return Err(NetworkCapacityError::InvalidValue);
    }
    for i in 0..m {
        if u[i] >= n || v[i] >= n || u[i] == v[i] {
            return Err(NetworkCapacityError::InvalidGraph);
        }
        if !c[i].is_finite() || c[i] <= 0.0 {
            return Err(NetworkCapacityError::InvalidValue);
        }
    }
    Ok(n_int)
}

/// Build a shortest-resistance spanning forest rooted at all boundary vertices
/// (`boundary[i] >= 0`) using multi-source Dijkstra on edge resistances `1 / c_e`
/// with deterministic index tie-breaking.
pub fn shortest_resistance_forest(
    n: usize,
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
) -> Result<SpanningForest, NetworkCapacityError> {
    let n_int = validate_graph(n, u, v, c, boundary)?;
    let m = u.len();

    // CSR adjacency lists.
    let mut deg = vec![0usize; n];
    for i in 0..m {
        deg[u[i]] += 1;
        deg[v[i]] += 1;
    }
    let mut ptr = vec![0usize; n + 1];
    for i in 0..n {
        ptr[i + 1] = ptr[i] + deg[i];
    }
    let mut at = ptr[..n].to_vec();
    let mut adj = vec![0usize; 2 * m];
    let mut eid = vec![0usize; 2 * m];
    for i in 0..m {
        let a = u[i];
        let b = v[i];
        adj[at[a]] = b;
        eid[at[a]] = i;
        at[a] += 1;
        adj[at[b]] = a;
        eid[at[b]] = i;
        at[b] += 1;
    }

    // Indexed binary min-heap on (dist[v], v).
    let mut dist = vec![f64::INFINITY; n];
    let mut seen = vec![false; n];
    let mut parent_edge: Vec<Option<usize>> = vec![None; n];
    let mut heap: Vec<usize> = Vec::with_capacity(n);
    let mut pos: Vec<usize> = vec![usize::MAX; n];

    let less = |dist: &[f64], a: usize, b: usize| -> bool {
        dist[a] < dist[b] || (dist[a] == dist[b] && a < b)
    };
    let swap = |heap: &mut [usize], pos: &mut [usize], p: usize, q: usize| {
        heap.swap(p, q);
        pos[heap[p]] = p;
        pos[heap[q]] = q;
    };
    let sift_up = |dist: &[f64], heap: &mut [usize], pos: &mut [usize], mut idx: usize| {
        while idx > 0 {
            let p = (idx - 1) / 2;
            if !less(dist, heap[idx], heap[p]) {
                break;
            }
            swap(heap, pos, idx, p);
            idx = p;
        }
    };
    let sift_down = |dist: &[f64], heap: &mut [usize], pos: &mut [usize], mut idx: usize| {
        let len = heap.len();
        loop {
            let left = 2 * idx + 1;
            if left >= len {
                break;
            }
            let mut best = left;
            if left + 1 < len && less(dist, heap[left + 1], heap[left]) {
                best = left + 1;
            }
            if !less(dist, heap[best], heap[idx]) {
                break;
            }
            swap(heap, pos, best, idx);
            idx = best;
        }
    };

    for i in 0..n {
        if boundary[i] >= 0 {
            dist[i] = 0.0;
            let idx = heap.len();
            heap.push(i);
            pos[i] = idx;
            sift_up(&dist, &mut heap, &mut pos, idx);
        }
    }

    let mut settled_interior = Vec::with_capacity(n_int);
    while !heap.is_empty() {
        let curr = heap[0];
        seen[curr] = true;
        pos[curr] = usize::MAX;
        let last = heap.pop().unwrap();
        if !heap.is_empty() {
            heap[0] = last;
            pos[last] = 0;
            sift_down(&dist, &mut heap, &mut pos, 0);
        }
        if boundary[curr] < 0 {
            settled_interior.push(curr);
        }
        for idx in ptr[curr]..ptr[curr + 1] {
            let nxt = adj[idx];
            let e = eid[idx];
            if seen[nxt] || boundary[nxt] >= 0 {
                continue;
            }
            let cand = dist[curr] + 1.0 / c[e];
            if cand < dist[nxt] {
                dist[nxt] = cand;
                parent_edge[nxt] = Some(e);
                if pos[nxt] == usize::MAX {
                    let hidx = heap.len();
                    heap.push(nxt);
                    pos[nxt] = hidx;
                    sift_up(&dist, &mut heap, &mut pos, hidx);
                } else {
                    let hidx = pos[nxt];
                    sift_up(&dist, &mut heap, &mut pos, hidx);
                }
            }
        }
    }

    if settled_interior.len() != n_int {
        return Err(NetworkCapacityError::InvalidForest);
    }
    settled_interior.reverse();
    Ok(SpanningForest {
        parent_edge,
        postorder: settled_interior,
    })
}

/// Outward binary64 interval helper for positive-scalar operations in [`capacity_bracket_f64`].
#[derive(Clone, Copy)]
struct Iv64 {
    lo: f64,
    hi: f64,
}

impl Iv64 {
    const ZERO: Self = Self { lo: 0.0, hi: 0.0 };

    #[inline]
    fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        if self.lo == 0.0 && self.hi == 0.0 {
            return rhs;
        }
        if rhs.lo == 0.0 && rhs.hi == 0.0 {
            return self;
        }
        Self {
            lo: add_down(self.lo, rhs.lo),
            hi: add_up(self.hi, rhs.hi),
        }
    }

    #[inline]
    fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        if self.lo == self.hi && rhs.lo == rhs.hi && self.lo == rhs.lo {
            return Self::ZERO;
        }
        self.add(rhs.neg())
    }

    #[inline]
    fn mul_pos(self, s: f64) -> Self {
        if self.lo == 0.0 && self.hi == 0.0 {
            return Self::ZERO;
        }
        Self {
            lo: mul_down(self.lo, s),
            hi: mul_up(self.hi, s),
        }
    }

    #[inline]
    fn square(self) -> Self {
        let mut al = 0.0f64;
        if self.lo > 0.0 {
            al = self.lo;
        }
        if self.hi < 0.0 {
            al = -self.hi;
        }
        let ah = abs_f64(self.lo).max(abs_f64(self.hi));
        if ah == 0.0 {
            return Self::ZERO;
        }
        Self {
            lo: mul_down(al, al).max(0.0),
            hi: mul_up(ah, ah),
        }
    }

    #[inline]
    fn div_pos(self, s: f64) -> Self {
        Self {
            lo: div_down(self.lo, s).max(0.0),
            hi: div_up(self.hi, s),
        }
    }

    #[inline]
    fn good(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite() && self.lo <= self.hi
    }
}

/// Outward binary64 complementary Dirichlet / Thomson capacity bracket.
///
/// Validates boundary values and spanning forest integrity before certifying.
/// When `compute_dual == false`, computes `[max(0, E_lo - D_hi), E_hi]` in one
/// linear pass; when `compute_dual == true`, additionally evaluates the
/// conserved flow `f = j - delta` and incorporates the Thomson lower bound
/// `T^2 / F_hi`.
#[allow(clippy::too_many_arguments)]
pub fn capacity_bracket_f64(
    n: usize,
    u: &[usize],
    v: &[usize],
    c: &[f64],
    h: &[f64],
    boundary: &[i8],
    forest: &SpanningForest,
    compute_dual: bool,
) -> Result<CapacityBracket, NetworkCapacityError> {
    let n_int = validate_graph(n, u, v, c, boundary)?;
    let m = u.len();
    if h.len() != n || forest.parent_edge.len() != n || forest.postorder.len() != n_int {
        return Err(NetworkCapacityError::InvalidForest);
    }
    for i in 0..n {
        if !h[i].is_finite() {
            return Err(NetworkCapacityError::InvalidValue);
        }
        if boundary[i] >= 0 && h[i] != f64::from(boundary[i]) {
            return Err(NetworkCapacityError::InvalidValue);
        }
    }

    let mut j = vec![Iv64::ZERO; m];
    let mut r = vec![Iv64::ZERO; n];
    let mut corr = vec![Iv64::ZERO; m];
    let mut e = Iv64::ZERO;

    for i in 0..m {
        let a = u[i];
        let b = v[i];
        let delta = Iv64::point(h[a]).sub(Iv64::point(h[b]));
        e = e.add(delta.square().mul_pos(c[i]));
        let ji = delta.mul_pos(c[i]);
        j[i] = ji;
        if boundary[a] == -1 {
            r[a] = r[a].add(ji);
        }
        if boundary[b] == -1 {
            r[b] = r[b].sub(ji);
        }
    }

    let mut done = vec![false; n];
    let mut used = vec![false; m];
    let mut d = Iv64::ZERO;

    for &node in &forest.postorder {
        if node >= n || done[node] || boundary[node] != -1 {
            return Err(NetworkCapacityError::InvalidForest);
        }
        let ed = forest.parent_edge[node].ok_or(NetworkCapacityError::InvalidForest)?;
        if ed >= m || used[ed] {
            return Err(NetworkCapacityError::InvalidForest);
        }
        let p = if u[ed] == node {
            corr[ed] = r[node];
            v[ed]
        } else if v[ed] == node {
            corr[ed] = r[node].neg();
            u[ed]
        } else {
            return Err(NetworkCapacityError::InvalidForest);
        };
        if done[p] {
            return Err(NetworkCapacityError::InvalidForest);
        }
        used[ed] = true;
        done[node] = true;
        if boundary[p] == -1 {
            r[p] = r[p].add(r[node]);
        }
        d = d.add(r[node].square().div_pos(c[ed]));
    }
    for i in 0..n {
        if boundary[i] == -1 && !done[i] {
            return Err(NetworkCapacityError::InvalidForest);
        }
    }

    let mut t = Iv64::ZERO;
    let mut f = Iv64::ZERO;
    if compute_dual {
        for i in 0..m {
            let a = j[i].sub(corr[i]);
            f = f.add(a.square().div_pos(c[i]));
            if boundary[u[i]] == 1 {
                t = t.add(a);
            }
            if boundary[v[i]] == 1 {
                t = t.sub(a);
            }
        }
    }

    if !(e.good() && d.good() && t.good() && f.good()) {
        return Err(NetworkCapacityError::ArithmeticBound);
    }

    let mut s = sub_down(e.lo, d.hi).max(0.0);
    let mut thomson_lo = 0.0f64;
    if compute_dual && f.hi > 0.0 {
        let t2 = t.square();
        if !t2.good() {
            return Err(NetworkCapacityError::ArithmeticBound);
        }
        let lower = t2.div_pos(f.hi);
        if !lower.good() {
            return Err(NetworkCapacityError::ArithmeticBound);
        }
        thomson_lo = lower.lo;
        s = s.max(lower.lo);
    }

    let lo = s.max(0.0);
    let hi = e.hi;
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err(NetworkCapacityError::ArithmeticBound);
    }
    Ok(CapacityBracket {
        interval: Interval { lo, hi },
        thomson_lo,
        dual_defect_hi: d.hi,
    })
}

/// Outward binary128 complementary Dirichlet / Thomson capacity bracket,
/// narrowed outwardly to binary64.
///
/// Immune to binary64 cancellation on deep/stiff networks and completely
/// portable across architectures (pure software IEEE 754 binary128).
#[allow(clippy::too_many_arguments)]
pub fn capacity_bracket_f128(
    n: usize,
    u: &[usize],
    v: &[usize],
    c: &[f64],
    h: &[f64],
    boundary: &[i8],
    forest: &SpanningForest,
    compute_dual: bool,
) -> Result<CapacityBracket, NetworkCapacityError> {
    let n_int = validate_graph(n, u, v, c, boundary)?;
    let m = u.len();
    if h.len() != n || forest.parent_edge.len() != n || forest.postorder.len() != n_int {
        return Err(NetworkCapacityError::InvalidForest);
    }
    for i in 0..n {
        if !h[i].is_finite() {
            return Err(NetworkCapacityError::InvalidValue);
        }
        if boundary[i] >= 0 && h[i] != f64::from(boundary[i]) {
            return Err(NetworkCapacityError::InvalidValue);
        }
    }

    let square_q = |a: Binary128Interval| -> Binary128Interval {
        let mut al = Binary128::ZERO;
        if a.lo.gt(Binary128::ZERO) {
            al = a.lo;
        }
        if a.hi.lt(Binary128::ZERO) {
            al = a.hi.neg();
        }
        let abs_lo = if a.lo.sign_bit() != 0 {
            a.lo.neg()
        } else {
            a.lo
        };
        let abs_hi = if a.hi.sign_bit() != 0 {
            a.hi.neg()
        } else {
            a.hi
        };
        let ah = abs_lo.max(abs_hi);
        if ah.is_zero() {
            return Binary128Interval::ZERO;
        }
        let lo_sq = al.mul(al).next_down();
        Binary128Interval::new(
            if lo_sq.lt(Binary128::ZERO) {
                Binary128::ZERO
            } else {
                lo_sq
            },
            ah.mul(ah).next_up(),
        )
    };

    let mul_pos_q = |a: Binary128Interval, s: Binary128| -> Binary128Interval {
        if a.lo.is_zero() && a.hi.is_zero() {
            return Binary128Interval::ZERO;
        }
        Binary128Interval::new(a.lo.mul(s).next_down(), a.hi.mul(s).next_up())
    };

    let div_pos_q = |a: Binary128Interval, s: Binary128| -> Binary128Interval {
        let lo = a.lo.div(s).next_down();
        Binary128Interval::new(
            if lo.lt(Binary128::ZERO) {
                Binary128::ZERO
            } else {
                lo
            },
            a.hi.div(s).next_up(),
        )
    };

    let mut j = vec![Binary128Interval::ZERO; m];
    let mut r = vec![Binary128Interval::ZERO; n];
    let mut corr = vec![Binary128Interval::ZERO; m];
    let mut e = Binary128Interval::ZERO;

    for i in 0..m {
        let a = u[i];
        let b = v[i];
        let cc = Binary128::from_f64(c[i]);
        let delta = if h[a] == h[b] {
            Binary128Interval::ZERO
        } else {
            Binary128Interval::from_f64(h[a]).sub(Binary128Interval::from_f64(h[b]))
        };
        e = e.add(mul_pos_q(square_q(delta), cc));
        let ji = mul_pos_q(delta, cc);
        j[i] = ji;
        if boundary[a] == -1 {
            r[a] = r[a].add(ji);
        }
        if boundary[b] == -1 {
            r[b] = r[b].sub(ji);
        }
    }

    let mut done = vec![false; n];
    let mut used = vec![false; m];
    let mut d = Binary128Interval::ZERO;

    for &node in &forest.postorder {
        if node >= n || done[node] || boundary[node] != -1 {
            return Err(NetworkCapacityError::InvalidForest);
        }
        let ed = forest.parent_edge[node].ok_or(NetworkCapacityError::InvalidForest)?;
        if ed >= m || used[ed] {
            return Err(NetworkCapacityError::InvalidForest);
        }
        let p = if u[ed] == node {
            corr[ed] = r[node];
            v[ed]
        } else if v[ed] == node {
            corr[ed] = r[node].negate();
            u[ed]
        } else {
            return Err(NetworkCapacityError::InvalidForest);
        };
        if done[p] {
            return Err(NetworkCapacityError::InvalidForest);
        }
        used[ed] = true;
        done[node] = true;
        if boundary[p] == -1 {
            r[p] = r[p].add(r[node]);
        }
        d = d.add(div_pos_q(square_q(r[node]), Binary128::from_f64(c[ed])));
    }
    for i in 0..n {
        if boundary[i] == -1 && !done[i] {
            return Err(NetworkCapacityError::InvalidForest);
        }
    }

    let mut t = Binary128Interval::ZERO;
    let mut f = Binary128Interval::ZERO;
    if compute_dual {
        for i in 0..m {
            let a = j[i].sub(corr[i]);
            f = f.add(div_pos_q(square_q(a), Binary128::from_f64(c[i])));
            if boundary[u[i]] == 1 {
                t = t.add(a);
            }
            if boundary[v[i]] == 1 {
                t = t.sub(a);
            }
        }
    }

    let good_q = |x: Binary128Interval| x.is_finite() && x.lo.le(x.hi);
    if !(good_q(e) && good_q(d) && good_q(t) && good_q(f)) {
        return Err(NetworkCapacityError::ArithmeticBound);
    }

    let mut s = e.lo.sub(d.hi).next_down();
    if s.lt(Binary128::ZERO) {
        s = Binary128::ZERO;
    }
    let mut thomson_lo = 0.0f64;
    if compute_dual && f.hi.gt(Binary128::ZERO) {
        let t2 = square_q(t);
        if !good_q(t2) {
            return Err(NetworkCapacityError::ArithmeticBound);
        }
        let lower = div_pos_q(t2, f.hi);
        if !good_q(lower) {
            return Err(NetworkCapacityError::ArithmeticBound);
        }
        thomson_lo = lower.lo.to_f64_down().max(0.0);
        if lower.lo.gt(s) {
            s = lower.lo;
        }
    }

    let lo = s.to_f64_down().max(0.0);
    let hi = e.hi.to_f64_up();
    let du = d.hi.to_f64_up();
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err(NetworkCapacityError::ArithmeticBound);
    }
    Ok(CapacityBracket {
        interval: Interval { lo, hi },
        thomson_lo,
        dual_defect_hi: du,
    })
}

fn matvec_grounded(u: &[usize], v: &[usize], c: &[f64], x: &[f64], boundary: &[i8], y: &mut [f64]) {
    y.fill(0.0);
    for i in 0..u.len() {
        let a = u[i];
        let b = v[i];
        let flux = c[i] * (x[a] - x[b]);
        if boundary[a] == -1 {
            y[a] += flux;
        }
        if boundary[b] == -1 {
            y[b] -= flux;
        }
    }
}

fn tree_precond_apply(
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
    forest: &SpanningForest,
    r: &[f64],
    z: &mut [f64],
) {
    z.copy_from_slice(r);
    for &node in &forest.postorder {
        let e = forest.parent_edge[node].unwrap();
        let p = u[e] + v[e] - node;
        if boundary[p] == -1 {
            z[p] += z[node];
        }
    }
    for &node in forest.postorder.iter().rev() {
        let e = forest.parent_edge[node].unwrap();
        let p = u[e] + v[e] - node;
        z[node] /= c[e];
        if boundary[p] == -1 {
            z[node] += z[p];
        }
    }
}

/// Untrusted cheap trigger: leaf-to-root subtree residual energy `sum R_e^2 / c_e`.
fn tree_energy_proxy(
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
    forest: &SpanningForest,
    r: &[f64],
    work: &mut [f64],
) -> f64 {
    work.copy_from_slice(r);
    let mut d = 0.0f64;
    for &node in &forest.postorder {
        let e = forest.parent_edge[node].unwrap();
        let p = u[e] + v[e] - node;
        let zv = work[node];
        d += (zv / c[e]) * zv;
        if boundary[p] == -1 {
            work[p] += zv;
        }
    }
    d
}

/// Goal-driven certified PCG solver for reversible network capacity.
///
/// Uses PCG with either [`PcgPreconditioner::SpanningTree`] or
/// [`PcgPreconditioner::Jacobi`] purely for trial potential generation.
/// Stopping is governed exclusively by rigorous outward capacity brackets
/// ([`capacity_bracket_f64`] with automatic [`capacity_bracket_f128`] escalation).
#[allow(clippy::too_many_arguments)]
pub fn solve_capacity_pcg(
    n: usize,
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
    forest: &SpanningForest,
    h: &mut [f64],
    config: PcgConfig,
) -> Result<CapacitySolveResult, NetworkCapacityError> {
    if !config.rel_tol.is_finite() || config.rel_tol <= 0.0 {
        return Err(NetworkCapacityError::InvalidValue);
    }

    // Validate all inputs and check initial trial potential via fast f64 bracket.
    let mut checks = 1usize;
    let init = capacity_bracket_f64(n, u, v, c, h, boundary, forest, false);
    let (mut last_bracket, mut trigger) = match init {
        Ok(b) => {
            if b.relative_ok(config.rel_tol) {
                return Ok(CapacitySolveResult {
                    bracket: b,
                    iterations: 0,
                    checks,
                    certified: true,
                });
            }
            let sc = if b.interval.lo > 0.0 {
                b.interval.lo
            } else {
                b.interval.hi
            };
            (Some(b), config.rel_tol * sc)
        }
        Err(NetworkCapacityError::ArithmeticBound) => (None, 0.0),
        Err(e) => return Err(e),
    };

    let mut diag = vec![0.0f64; n];
    for i in 0..u.len() {
        diag[u[i]] += c[i];
        diag[v[i]] += c[i];
    }
    for i in 0..n {
        if boundary[i] >= 0 {
            diag[i] = 1.0;
        }
    }

    let mut r = vec![0.0f64; n];
    let mut z = vec![0.0f64; n];
    let mut p = vec![0.0f64; n];
    let mut ap = vec![0.0f64; n];
    let mut tz = vec![0.0f64; n];

    matvec_grounded(u, v, c, h, boundary, &mut r);
    for val in &mut r {
        *val = -*val;
    }
    match config.preconditioner {
        PcgPreconditioner::SpanningTree => {
            tree_precond_apply(u, v, c, boundary, forest, &r, &mut z)
        }
        PcgPreconditioner::Jacobi => {
            for i in 0..n {
                z[i] = r[i] / diag[i];
            }
        }
    }
    p.copy_from_slice(&z);
    let mut rho: f64 = r.iter().zip(z.iter()).map(|(&a, &b)| a * b).sum();
    let mut final_it = 0usize;

    for it in 0..=config.max_iters {
        final_it = it;
        let mut check_now = it > 0 && (it == config.max_iters || !rho.is_finite() || rho <= 0.0);
        let mut proxy = 0.0f64;
        if config.check_period > 0 {
            if it > 0 && it.is_multiple_of(config.check_period) {
                check_now = true;
            }
        } else if it > 0 {
            proxy = match config.preconditioner {
                PcgPreconditioner::SpanningTree => rho,
                PcgPreconditioner::Jacobi => {
                    tree_energy_proxy(u, v, c, boundary, forest, &r, &mut tz)
                }
            };
            if proxy <= trigger {
                check_now = true;
            }
        }

        if check_now {
            checks += 1;
            if let Ok(b) = capacity_bracket_f64(n, u, v, c, h, boundary, forest, false) {
                last_bracket = Some(b);
                if b.relative_ok(config.rel_tol) {
                    return Ok(CapacitySolveResult {
                        bracket: b,
                        iterations: it,
                        checks,
                        certified: true,
                    });
                }
                if config.check_period == 0 {
                    if b.interval.lo > 0.0 && b.dual_defect_hi <= config.rel_tol * b.interval.lo {
                        checks += 1;
                        if let Ok(bq) = capacity_bracket_f128(n, u, v, c, h, boundary, forest, true)
                        {
                            last_bracket = Some(bq);
                            if bq.relative_ok(config.rel_tol) {
                                return Ok(CapacitySolveResult {
                                    bracket: bq,
                                    iterations: it,
                                    checks,
                                    certified: true,
                                });
                            }
                        }
                    }
                    let scale = if b.interval.lo > 0.0 {
                        b.interval.lo
                    } else {
                        b.interval.hi
                    };
                    trigger = (config.rel_tol * scale).min(0.5 * proxy.max(0.0));
                }
            }
            if it == config.max_iters || !rho.is_finite() || rho <= 0.0 {
                break;
            }
        }
        if it == config.max_iters || !rho.is_finite() || rho <= 0.0 {
            break;
        }

        matvec_grounded(u, v, c, &p, boundary, &mut ap);
        let den: f64 = p.iter().zip(ap.iter()).map(|(&a, &b)| a * b).sum();
        if !den.is_finite() || den <= 0.0 {
            break;
        }
        let alpha = rho / den;
        for i in 0..n {
            h[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        match config.preconditioner {
            PcgPreconditioner::SpanningTree => {
                tree_precond_apply(u, v, c, boundary, forest, &r, &mut z)
            }
            PcgPreconditioner::Jacobi => {
                for i in 0..n {
                    z[i] = r[i] / diag[i];
                }
            }
        }
        let old = rho;
        rho = r.iter().zip(z.iter()).map(|(&a, &b)| a * b).sum();
        if old == 0.0 {
            break;
        }
        let beta = rho / old;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
    }

    checks += 1;
    let final_bracket = match capacity_bracket_f128(n, u, v, c, h, boundary, forest, true) {
        Ok(bq) => bq,
        Err(e) => match last_bracket {
            Some(prev) => {
                return Ok(CapacitySolveResult {
                    bracket: prev,
                    iterations: final_it,
                    checks,
                    certified: prev.relative_ok(config.rel_tol),
                });
            }
            None => return Err(e),
        },
    };
    let certified = final_bracket.relative_ok(config.rel_tol);
    Ok(CapacitySolveResult {
        bracket: final_bracket,
        iterations: final_it,
        checks,
        certified,
    })
}

#[inline]
fn is_strict_normal_f64(x: f64) -> bool {
    x.is_normal() && x > f64::MIN_POSITIVE
}

#[inline]
fn is_strict_normal_f128(x: Binary128) -> bool {
    if x.sign_bit() != 0 {
        return false;
    }
    let exp = (x.hi >> 48) & 0x7fff;
    if exp == 0 || exp == 0x7fff {
        return false;
    }
    !(exp == 1 && (x.hi & 0x0000_ffff_ffff_ffff) == 0 && x.lo == 0)
}

/// Minimum-degree subtraction-free star-mesh elimination in outward binary64
/// intervals.
pub fn star_mesh_capacity_interval_f64(
    n: usize,
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
) -> Result<StarMeshResult, NetworkCapacityError> {
    let _ = validate_graph(n, u, v, c, boundary)?;
    let vertex = |i: usize| -> usize {
        if boundary[i] < 0 {
            i
        } else {
            n + (boundary[i] as usize)
        }
    };

    let mut g: Vec<BTreeMap<usize, Iv64>> = vec![BTreeMap::new(); n + 2];
    for i in 0..u.len() {
        let a = vertex(u[i]);
        let b = vertex(v[i]);
        if a == b {
            continue;
        }
        let prev = g[a].get(&b).copied().unwrap_or(Iv64::ZERO);
        let nv = prev.add(Iv64::point(c[i]));
        if !nv.good() {
            return Err(NetworkCapacityError::ArithmeticBound);
        }
        g[a].insert(b, nv);
        g[b].insert(a, nv);
    }

    let mut q: BTreeSet<(usize, usize)> = BTreeSet::new();
    for i in 0..n {
        if boundary[i] < 0 {
            q.insert((g[i].len(), i));
        }
    }

    let mut fill = 0u64;
    while let Some((_, k)) = q.pop_first() {
        if g[k].is_empty() {
            return Err(NetworkCapacityError::InvalidForest);
        }
        let neighbors: Vec<(usize, Iv64)> = g[k].iter().map(|(&nb, &w)| (nb, w)).collect();
        let mut pivot = Iv64::ZERO;
        for &(_, w) in &neighbors {
            pivot = pivot.add(w);
        }
        if !(pivot.lo > 0.0 && pivot.good()) {
            return Err(NetworkCapacityError::ArithmeticBound);
        }
        for &(nb, _) in &neighbors {
            if nb < n {
                q.remove(&(g[nb].len(), nb));
            }
            g[nb].remove(&k);
        }
        for i in 0..neighbors.len() {
            let (ui, wi) = neighbors[i];
            let l = div_down(wi.lo, pivot.hi).max(0.0);
            let h = div_up(wi.hi, pivot.lo);
            for &(vj, wj) in &neighbors[(i + 1)..] {
                let share = Iv64 {
                    lo: mul_down(l, wj.lo).max(0.0),
                    hi: mul_up(h, wj.hi),
                };
                let prev = g[ui].get(&vj).copied().unwrap_or(Iv64::ZERO);
                let val = prev.add(share);
                if !val.good() {
                    return Err(NetworkCapacityError::ArithmeticBound);
                }
                g[ui].insert(vj, val);
                g[vj].insert(ui, val);
                fill += 1;
            }
        }
        for &(nb, _) in &neighbors {
            if nb < n {
                q.insert((g[nb].len(), nb));
            }
        }
        g[k].clear();
    }

    let r = g[n].get(&(n + 1)).copied().unwrap_or(Iv64::ZERO);
    if !r.good() {
        return Err(NetworkCapacityError::ArithmeticBound);
    }
    Ok(StarMeshResult {
        interval: Interval {
            lo: r.lo.max(0.0),
            hi: r.hi,
        },
        fill_updates: fill,
        narrow_work: 0,
        wide_work: 0,
    })
}

/// Minimum-degree subtraction-free star-mesh elimination in outward IEEE binary128
/// intervals, narrowed outwardly to binary64.
pub fn star_mesh_capacity_interval_f128(
    n: usize,
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
) -> Result<StarMeshResult, NetworkCapacityError> {
    let _ = validate_graph(n, u, v, c, boundary)?;
    let vertex = |i: usize| -> usize {
        if boundary[i] < 0 {
            i
        } else {
            n + (boundary[i] as usize)
        }
    };

    let mut g: Vec<BTreeMap<usize, Binary128Interval>> = vec![BTreeMap::new(); n + 2];
    for i in 0..u.len() {
        let a = vertex(u[i]);
        let b = vertex(v[i]);
        if a == b {
            continue;
        }
        let prev = g[a].get(&b).copied().unwrap_or(Binary128Interval::ZERO);
        let nv = prev.add(Binary128Interval::from_f64(c[i]));
        if !nv.is_finite() {
            return Err(NetworkCapacityError::ArithmeticBound);
        }
        g[a].insert(b, nv);
        g[b].insert(a, nv);
    }

    let mut q: BTreeSet<(usize, usize)> = BTreeSet::new();
    for i in 0..n {
        if boundary[i] < 0 {
            q.insert((g[i].len(), i));
        }
    }

    let mut fill = 0u64;
    while let Some((_, k)) = q.pop_first() {
        if g[k].is_empty() {
            return Err(NetworkCapacityError::InvalidForest);
        }
        let neighbors: Vec<(usize, Binary128Interval)> =
            g[k].iter().map(|(&nb, &w)| (nb, w)).collect();
        let mut pivot = Binary128Interval::ZERO;
        for &(_, w) in &neighbors {
            pivot = pivot.add(w);
        }
        if !(pivot.lo.gt(Binary128::ZERO) && pivot.is_finite()) {
            return Err(NetworkCapacityError::ArithmeticBound);
        }
        for &(nb, _) in &neighbors {
            if nb < n {
                q.remove(&(g[nb].len(), nb));
            }
            g[nb].remove(&k);
        }
        for i in 0..neighbors.len() {
            let (ui, wi) = neighbors[i];
            let ratio = wi.pdiv(pivot);
            for &(vj, wj) in &neighbors[(i + 1)..] {
                let share = ratio.pmul(wj);
                let prev = g[ui].get(&vj).copied().unwrap_or(Binary128Interval::ZERO);
                let val = prev.add(share);
                if !val.is_finite() {
                    return Err(NetworkCapacityError::ArithmeticBound);
                }
                g[ui].insert(vj, val);
                g[vj].insert(ui, val);
                fill += 1;
            }
        }
        for &(nb, _) in &neighbors {
            if nb < n {
                q.insert((g[nb].len(), nb));
            }
        }
        g[k].clear();
    }

    let r = g[n]
        .get(&(n + 1))
        .copied()
        .unwrap_or(Binary128Interval::ZERO);
    let lo = r.lo.to_f64_down().max(0.0);
    let hi = r.hi.to_f64_up();
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err(NetworkCapacityError::ArithmeticBound);
    }
    Ok(StarMeshResult {
        interval: Interval { lo, hi },
        fill_updates: fill,
        narrow_work: 0,
        wide_work: 0,
    })
}

/// Output-relative Rayleigh multiplicative rounding ledger for star-mesh
/// elimination in binary64.
///
/// Avoids interval-dependency inflation across shared pivot denominators by
/// applying Rayleigh monotonicity + positive homogeneity to each local
/// elimination step. Every intermediate value is guarded strictly above
/// `f64::MIN_POSITIVE`.
pub fn star_mesh_capacity_ledger_f64(
    n: usize,
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
) -> Result<StarMeshResult, NetworkCapacityError> {
    let _ = validate_graph(n, u, v, c, boundary)?;
    let vertex = |i: usize| -> usize {
        if boundary[i] < 0 {
            i
        } else {
            n + (boundary[i] as usize)
        }
    };

    let mut g: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n + 2];
    let mut budget = 0u64;
    for i in 0..u.len() {
        let a = vertex(u[i]);
        let b = vertex(v[i]);
        if a == b {
            continue;
        }
        let prev = g[a].get(&b).copied().unwrap_or(0.0);
        let val = prev + c[i];
        if !is_strict_normal_f64(val) {
            return Err(NetworkCapacityError::ArithmeticBound);
        }
        g[a].insert(b, val);
        g[b].insert(a, val);
        budget += 1;
    }

    let mut q: BTreeSet<(usize, usize)> = BTreeSet::new();
    for i in 0..n {
        if boundary[i] < 0 {
            q.insert((g[i].len(), i));
        }
    }

    let mut fill = 0u64;
    while let Some((_, k)) = q.pop_first() {
        if g[k].is_empty() {
            return Err(NetworkCapacityError::InvalidForest);
        }
        let neighbors: Vec<(usize, f64)> = g[k].iter().map(|(&nb, &w)| (nb, w)).collect();
        let mut p = 0.0f64;
        for &(_, w) in &neighbors {
            p += w;
        }
        if !is_strict_normal_f64(p) {
            return Err(NetworkCapacityError::ArithmeticBound);
        }
        budget += neighbors.len() as u64 + 2;
        for &(nb, _) in &neighbors {
            if nb < n {
                q.remove(&(g[nb].len(), nb));
            }
            g[nb].remove(&k);
        }
        for i in 0..neighbors.len() {
            let (ui, wi) = neighbors[i];
            let ratio = wi / p;
            if !is_strict_normal_f64(ratio) {
                return Err(NetworkCapacityError::ArithmeticBound);
            }
            for &(vj, wj) in &neighbors[(i + 1)..] {
                let prod = ratio * wj;
                if !is_strict_normal_f64(prod) {
                    return Err(NetworkCapacityError::ArithmeticBound);
                }
                let prev = g[ui].get(&vj).copied().unwrap_or(0.0);
                let val = prev + prod;
                if !is_strict_normal_f64(val) {
                    return Err(NetworkCapacityError::ArithmeticBound);
                }
                g[ui].insert(vj, val);
                g[vj].insert(ui, val);
                fill += 1;
            }
        }
        for &(nb, _) in &neighbors {
            if nb < n {
                q.insert((g[nb].len(), nb));
            }
        }
        g[k].clear();
    }

    let x = g[n].get(&(n + 1)).copied().unwrap_or(0.0);
    if !is_strict_normal_f64(x) || budget > (1u64 << 52) {
        return Err(NetworkCapacityError::ArithmeticBound);
    }
    let r = (budget as f64) * (f64::EPSILON * 0.5);
    if r >= 1.0 || r.is_nan() {
        return Err(NetworkCapacityError::ArithmeticBound);
    }
    let fac = sub_down(1.0, r);
    let lo = mul_down(x, fac).max(0.0);
    let hi = div_up(x, fac);
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err(NetworkCapacityError::ArithmeticBound);
    }
    Ok(StarMeshResult {
        interval: Interval { lo, hi },
        fill_updates: fill,
        narrow_work: budget,
        wide_work: 0,
    })
}

/// Output-relative Rayleigh multiplicative rounding ledger in full IEEE
/// binary128 arithmetic, narrowed outwardly to binary64.
pub fn star_mesh_capacity_ledger_f128(
    n: usize,
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
) -> Result<StarMeshResult, NetworkCapacityError> {
    let _ = validate_graph(n, u, v, c, boundary)?;
    let vertex = |i: usize| -> usize {
        if boundary[i] < 0 {
            i
        } else {
            n + (boundary[i] as usize)
        }
    };

    let mut g: Vec<BTreeMap<usize, Binary128>> = vec![BTreeMap::new(); n + 2];
    let mut budget = 0u64;
    for i in 0..u.len() {
        let a = vertex(u[i]);
        let b = vertex(v[i]);
        if a == b {
            continue;
        }
        let prev = g[a].get(&b).copied().unwrap_or(Binary128::ZERO);
        let val = prev.add(Binary128::from_f64(c[i]));
        if !is_strict_normal_f128(val) {
            return Err(NetworkCapacityError::ArithmeticBound);
        }
        g[a].insert(b, val);
        g[b].insert(a, val);
        budget += 1;
    }

    let mut q: BTreeSet<(usize, usize)> = BTreeSet::new();
    for i in 0..n {
        if boundary[i] < 0 {
            q.insert((g[i].len(), i));
        }
    }

    let mut fill = 0u64;
    while let Some((_, k)) = q.pop_first() {
        if g[k].is_empty() {
            return Err(NetworkCapacityError::InvalidForest);
        }
        let neighbors: Vec<(usize, Binary128)> = g[k].iter().map(|(&nb, &w)| (nb, w)).collect();
        let mut p = Binary128::ZERO;
        for &(_, w) in &neighbors {
            p = p.add(w);
        }
        if !is_strict_normal_f128(p) {
            return Err(NetworkCapacityError::ArithmeticBound);
        }
        budget += neighbors.len() as u64 + 2;
        for &(nb, _) in &neighbors {
            if nb < n {
                q.remove(&(g[nb].len(), nb));
            }
            g[nb].remove(&k);
        }
        for i in 0..neighbors.len() {
            let (ui, wi) = neighbors[i];
            let ratio = wi.div(p);
            if !is_strict_normal_f128(ratio) {
                return Err(NetworkCapacityError::ArithmeticBound);
            }
            for &(vj, wj) in &neighbors[(i + 1)..] {
                let prod = ratio.mul(wj);
                if !is_strict_normal_f128(prod) {
                    return Err(NetworkCapacityError::ArithmeticBound);
                }
                let prev = g[ui].get(&vj).copied().unwrap_or(Binary128::ZERO);
                let val = prev.add(prod);
                if !is_strict_normal_f128(val) {
                    return Err(NetworkCapacityError::ArithmeticBound);
                }
                g[ui].insert(vj, val);
                g[vj].insert(ui, val);
                fill += 1;
            }
        }
        for &(nb, _) in &neighbors {
            if nb < n {
                q.insert((g[nb].len(), nb));
            }
        }
        g[k].clear();
    }

    let x = g[n].get(&(n + 1)).copied().unwrap_or(Binary128::ZERO);
    if !is_strict_normal_f128(x) || budget > (1u64 << 52) {
        return Err(NetworkCapacityError::ArithmeticBound);
    }
    let r = Binary128::from_u64(budget).mul(U_F128);
    if !r.lt(Binary128::ONE) {
        return Err(NetworkCapacityError::ArithmeticBound);
    }
    let fac = Binary128::ONE.sub(r).next_down();
    let l = x.mul(fac).next_down();
    let h = x.div(fac).next_up();
    let lo = l.to_f64_down().max(0.0);
    let hi = h.to_f64_up();
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err(NetworkCapacityError::ArithmeticBound);
    }
    Ok(StarMeshResult {
        interval: Interval { lo, hi },
        fill_updates: fill,
        narrow_work: 0,
        wide_work: budget,
    })
}

/// Mixed-precision output-relative Rayleigh ledger: keeps all graph weights and
/// edge updates in binary64, accumulating only each vertex's pivot degree sum
/// in IEEE binary128 (`u_wide = 2^-113`), tracking narrow (`u_64`) and wide
/// (`u_128`) rounding factors separately.
pub fn star_mesh_capacity_ledger_mixed(
    n: usize,
    u: &[usize],
    v: &[usize],
    c: &[f64],
    boundary: &[i8],
) -> Result<StarMeshResult, NetworkCapacityError> {
    let _ = validate_graph(n, u, v, c, boundary)?;
    let vertex = |i: usize| -> usize {
        if boundary[i] < 0 {
            i
        } else {
            n + (boundary[i] as usize)
        }
    };

    let mut g: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n + 2];
    let mut budget = 0u64;
    let mut wide_budget = 0u64;
    for i in 0..u.len() {
        let a = vertex(u[i]);
        let b = vertex(v[i]);
        if a == b {
            continue;
        }
        let prev = g[a].get(&b).copied().unwrap_or(0.0);
        let val = prev + c[i];
        if !is_strict_normal_f64(val) {
            return Err(NetworkCapacityError::ArithmeticBound);
        }
        g[a].insert(b, val);
        g[b].insert(a, val);
        budget += 1;
    }

    let mut q: BTreeSet<(usize, usize)> = BTreeSet::new();
    for i in 0..n {
        if boundary[i] < 0 {
            q.insert((g[i].len(), i));
        }
    }

    let mut fill = 0u64;
    while let Some((_, k)) = q.pop_first() {
        if g[k].is_empty() {
            return Err(NetworkCapacityError::InvalidForest);
        }
        let neighbors: Vec<(usize, f64)> = g[k].iter().map(|(&nb, &w)| (nb, w)).collect();
        let mut wp = Binary128::ZERO;
        for &(_, w) in &neighbors {
            wp = wp.add(Binary128::from_f64(w));
        }
        let p = wp.to_f64();
        if !is_strict_normal_f64(p) {
            return Err(NetworkCapacityError::ArithmeticBound);
        }
        // 1 conversion factor (wp -> f64) + 3 binary64 ops (div, mul, add);
        // deg - 1 binary128 pivot additions.
        budget += 4;
        wide_budget += neighbors.len().saturating_sub(1) as u64;

        for &(nb, _) in &neighbors {
            if nb < n {
                q.remove(&(g[nb].len(), nb));
            }
            g[nb].remove(&k);
        }
        for i in 0..neighbors.len() {
            let (ui, wi) = neighbors[i];
            let ratio = wi / p;
            if !is_strict_normal_f64(ratio) {
                return Err(NetworkCapacityError::ArithmeticBound);
            }
            for &(vj, wj) in &neighbors[(i + 1)..] {
                let prod = ratio * wj;
                if !is_strict_normal_f64(prod) {
                    return Err(NetworkCapacityError::ArithmeticBound);
                }
                let prev = g[ui].get(&vj).copied().unwrap_or(0.0);
                let val = prev + prod;
                if !is_strict_normal_f64(val) {
                    return Err(NetworkCapacityError::ArithmeticBound);
                }
                g[ui].insert(vj, val);
                g[vj].insert(ui, val);
                fill += 1;
            }
        }
        for &(nb, _) in &neighbors {
            if nb < n {
                q.insert((g[nb].len(), nb));
            }
        }
        g[k].clear();
    }

    let x = g[n].get(&(n + 1)).copied().unwrap_or(0.0);
    if !is_strict_normal_f64(x) || budget > (1u64 << 52) || wide_budget > (1u64 << 52) {
        return Err(NetworkCapacityError::ArithmeticBound);
    }
    // Exact dyadic products; sum rounded upward in binary128 then narrowed upward to f64.
    let term_narrow = Binary128::from_u64(budget).mul(U_F64_IN_F128);
    let term_wide = Binary128::from_u64(wide_budget).mul(U_F128);
    let r_wide = term_narrow.add(term_wide).next_up();
    let r = r_wide.to_f64_up();
    if r >= 1.0 || r.is_nan() {
        return Err(NetworkCapacityError::ArithmeticBound);
    }
    let fac = sub_down(1.0, r);
    let lo = mul_down(x, fac).max(0.0);
    let hi = div_up(x, fac);
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err(NetworkCapacityError::ArithmeticBound);
    }
    Ok(StarMeshResult {
        interval: Interval { lo, hi },
        fill_updates: fill,
        narrow_work: budget,
        wide_work: wide_budget,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_and_cyclic_bridge_capacities_agree_across_all_methods() {
        // Wheatstone bridge: 0 (low) -- 1,2 (interior) -- 3 (high), plus cross edge 1-2.
        // Conductances: (0,1)=2, (0,2)=3, (1,3)=5, (2,3)=7, (1,2)=11.
        // Exact rational capacity:
        // Solve L h = 0 for h1, h2:
        // 18 h1 - 11 h2 = 5
        // -11 h1 + 21 h2 = 7
        // det = 378 - 121 = 257; h1 = (105 + 77)/257 = 182/257; h2 = (126 + 55)/257 = 181/257.
        // C = 5*(1 - h1) + 7*(1 - h2) = 5*(75/257) + 7*(76/257) = (375 + 532)/257 = 907/257.
        let exact = 907.0 / 257.0;
        let u = [0, 0, 1, 2, 1];
        let v = [1, 2, 3, 3, 2];
        let c = [2.0, 3.0, 5.0, 7.0, 11.0];
        let boundary = [0i8, -1, -1, 1];

        let forest = shortest_resistance_forest(4, &u, &v, &c, &boundary).unwrap();
        let mut h = [0.0, 0.5, 0.5, 1.0];
        let res = solve_capacity_pcg(
            4,
            &u,
            &v,
            &c,
            &boundary,
            &forest,
            &mut h,
            PcgConfig {
                rel_tol: 1e-12,
                max_iters: 50,
                check_period: 0,
                preconditioner: PcgPreconditioner::Jacobi,
            },
        )
        .unwrap();
        assert!(res.certified);
        assert!(res.bracket.interval.lo <= exact && exact <= res.bracket.interval.hi);

        let b_f128 = capacity_bracket_f128(4, &u, &v, &c, &h, &boundary, &forest, true).unwrap();
        assert!(b_f128.interval.lo <= exact && exact <= b_f128.interval.hi);

        for sm in [
            star_mesh_capacity_interval_f64(4, &u, &v, &c, &boundary).unwrap(),
            star_mesh_capacity_interval_f128(4, &u, &v, &c, &boundary).unwrap(),
            star_mesh_capacity_ledger_f64(4, &u, &v, &c, &boundary).unwrap(),
            star_mesh_capacity_ledger_f128(4, &u, &v, &c, &boundary).unwrap(),
            star_mesh_capacity_ledger_mixed(4, &u, &v, &c, &boundary).unwrap(),
        ] {
            assert!(sm.interval.lo <= exact && exact <= sm.interval.hi);
        }
    }

    #[test]
    fn thomson_recovers_positive_lower_bound_for_poor_trial_potential() {
        // 3-node path 0 --(1)-- 1 --(1)-- 2; exact capacity = 0.5.
        // Trial potential h = [0, 0.9, 1.0]: E = 0.81 + 0.01 = 0.82, r1 = 0.8, D = 0.64.
        // Wait: make h1 = 5.0 so E = 25 + 16 = 41, r1 = 9, D = 81 => E - D < 0,
        // while Thomson bound with exact flow recovers > 0!
        let u = [0, 1];
        let v = [1, 2];
        let c = [1.0, 1.0];
        let boundary = [0i8, -1, 1];
        let forest = shortest_resistance_forest(3, &u, &v, &c, &boundary).unwrap();
        let h = [0.0, 5.0, 1.0];
        let basic = capacity_bracket_f64(3, &u, &v, &c, &h, &boundary, &forest, false).unwrap();
        assert_eq!(basic.interval.lo, 0.0);
        let full = capacity_bracket_f64(3, &u, &v, &c, &h, &boundary, &forest, true).unwrap();
        assert!(full.thomson_lo > 0.49 && full.interval.lo <= 0.5 && 0.5 <= full.interval.hi);
    }

    #[test]
    fn rejects_invalid_forest_and_boundary_mismatch() {
        let u = [0, 1];
        let v = [1, 2];
        let c = [1.0, 1.0];
        let boundary = [0i8, -1, 1];
        let forest = shortest_resistance_forest(3, &u, &v, &c, &boundary).unwrap();
        // Wrong boundary value h[2] = 0.9 != 1.0.
        assert_eq!(
            capacity_bracket_f64(3, &u, &v, &c, &[0.0, 0.5, 0.9], &boundary, &forest, false),
            Err(NetworkCapacityError::InvalidValue)
        );
        // Corrupt forest (missing parent edge).
        let bad_forest = SpanningForest {
            parent_edge: vec![None, None, None],
            postorder: vec![1],
        };
        assert_eq!(
            capacity_bracket_f64(
                3,
                &u,
                &v,
                &c,
                &[0.0, 0.5, 1.0],
                &boundary,
                &bad_forest,
                false
            ),
            Err(NetworkCapacityError::InvalidForest)
        );
    }
}

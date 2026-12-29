// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Feedback-cycle log-determinant and inertia certificates via outward-positive
//! Schur elimination on strongly connected components.
//!
//! For a base nonsingular matrix `H_0` with approximate inverse `Z` satisfying
//! `||H_0^-1 - Z||_inf <= inv_error` (certified by [`inverse_residual_bound`])
//! and block-diagonal symmetric perturbation `E`, forms a signed block
//! pre-product profile (`feedback_form`) and certifies `ln|det(I + alpha H_0^-1 E)|`
//! and inertia preservation along any ray `alpha >= 0` (`feedback_scaled_gate`).
//!
//! Uses iterative Tarjan strongly connected component decomposition so large
//! interaction graphs never overflow the call stack, and outward-positive
//! Schur elimination inside each non-trivial SCC accumulating centered
//! `phi(p) = -ln(1 - p) - p` and diagonal fill directly without cancellation.
//!
//! All matrices use **row-major** storage.

use alloc::vec;
use alloc::vec::Vec;

use crate::binary128::Binary128Interval;
use crate::elem::abs_f64;
use crate::outward::{add_up, div_up, mul_up, sqrt_up, sub_down, sub_up};

const MAX_FEEDBACK_DIM: usize = 46_340;
const SUBMIN: f64 = f64::from_bits(1);

/// Error returned by the feedback-cycle determinant / inertia routines.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FeedbackError {
    /// Incompatible slice lengths or invalid dimensions (`n > 46340`, `n * d > 46340`).
    Shape,
    /// Non-finite or negative entries where nonnegative values are required.
    InvalidValue,
    /// Positive Schur elimination hit a pivot `p >= 1`, or `||I - A Z||_inf >= 1`.
    NotContracting,
    /// Intermediate or final outward bound overflowed to non-finite.
    Overflow,
}

impl core::fmt::Display for FeedbackError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("incompatible feedback-logdet dimensions or slice lengths"),
            Self::InvalidValue => f.write_str("invalid non-finite or negative feedback input"),
            Self::NotContracting => {
                f.write_str("contraction condition failed (Schur pivot >= 1 or residual >= 1)")
            }
            Self::Overflow => f.write_str("outward bound overflowed binary64 range"),
        }
    }
}

impl core::error::Error for FeedbackError {}

/// Output of [`feedback_gate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeedbackGateResult {
    /// Outward upper bound on `sum_{i,j} B_{i,j} Z_{j,i}`.
    pub first: f64,
    /// Outward upper bound on the centered closed-walk remainder `>= |ln|det(I + M)| - tr(M)|`.
    pub remainder: f64,
    /// Number of strongly connected components in the support of `B * F`.
    pub components: usize,
    /// Vertex count of the largest strongly connected component.
    pub largest_component: usize,
    /// Number of nonzero positive Schur fill updates executed.
    pub work: u64,
}

/// Reusable signed block pre-product profile produced by [`feedback_form`].
///
/// Can be evaluated along arbitrarily many ray factors `alpha >= 0` with
/// [`feedback_scaled_gate`] without recomputing `Z * E`.
#[derive(Clone, Debug, PartialEq)]
pub struct FeedbackProfile {
    /// Number of blocks `n`.
    pub n: usize,
    /// Block size `d`.
    pub d: usize,
    /// Approximate signed trace center `tr(Z E)`.
    pub center: f64,
    /// Outward upper bound on `|tr(H_0^-1 E) - center|`.
    pub trace_radius: f64,
    /// Nonnegative `n x n` row-major block-norm upper bound matrix `M`.
    pub block_norms: Vec<f64>,
}

/// Output of [`feedback_scaled_gate`] and [`feedback_direct`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeedbackScaledResult {
    /// Scaled trace center `alpha * base_center`.
    pub center: f64,
    /// Outward upper bound on `|alpha * tr(H_0^-1 E) - center|`.
    pub trace_radius: f64,
    /// Outward upper bound on the centered remainder `>= |ln|det(I + alpha H_0^-1 E)| - alpha tr(H_0^-1 E)|`.
    pub remainder: f64,
    /// Number of SCCs in the scaled support graph.
    pub components: usize,
    /// Largest SCC vertex count.
    pub largest_component: usize,
    /// Number of positive Schur fill updates executed.
    pub work: u64,
}

impl FeedbackScaledResult {
    /// Total symmetric radius `trace_radius + remainder` around `center`
    /// enclosing `ln|det(I + alpha H_0^-1 E)|`.
    #[inline]
    #[must_use]
    pub fn total_radius(&self) -> f64 {
        add_up(self.trace_radius, self.remainder)
    }
}

/// Output of [`inverse_residual_bound`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InverseResidualBound {
    /// Outward upper bound on `||I - A Z||_inf` (strictly `< 1`).
    pub r_inf: f64,
    /// Outward upper bound on `||Z||_inf`.
    pub z_inf: f64,
    /// Certified upper bound on `||A^-1 - Z||_inf <= z_inf * r_inf / (1 - r_inf)`.
    pub inv_error: f64,
}

/// Outward upper bound on `phi(q) = -ln(1 - q) - q` for `0 <= q < 1`, without
/// cancellation for small `q`.
#[must_use]
pub fn feedback_phi_upper(q: f64) -> f64 {
    if !(0.0..1.0).contains(&q) {
        return f64::INFINITY;
    }
    if q == 0.0 {
        return 0.0;
    }
    if q <= 0.5 {
        let mut p = mul_up(q, q);
        let mut s = div_up(p, 2.0);
        for k in 3..=32 {
            p = mul_up(p, q);
            s = add_up(s, div_up(p, k as f64));
        }
        p = mul_up(p, q);
        let tail = div_up(div_up(p, 33.0), sub_down(1.0, q));
        add_up(s, tail)
    } else {
        // Compute -ln(1 - q) - q in outward Binary128Interval and round upward to f64.
        let q128 = Binary128Interval::from_f64(q);
        let one_minus_q = Binary128Interval::ONE.sub(q128);
        let Some(ln_iv) = one_minus_q.ln() else {
            return f64::INFINITY;
        };
        let phi_iv = ln_iv.negate().sub(q128);
        phi_iv.hi.to_f64_up().max(0.0)
    }
}

/// Iterative Tarjan SCC decomposition on a dense `n x n` boolean adjacency matrix.
fn tarjan_scc_iterative(n: usize, edge: &[bool]) -> (Vec<usize>, usize) {
    let mut index = vec![0usize; n];
    let mut lowlink = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack = Vec::with_capacity(n);
    let mut comp = vec![0usize; n];
    let mut call_stack: Vec<(usize, usize)> = Vec::with_capacity(n);
    let mut tick = 0usize;
    let mut num_comp = 0usize;

    for start in 0..n {
        if index[start] != 0 {
            continue;
        }
        tick += 1;
        index[start] = tick;
        lowlink[start] = tick;
        tarjan_stack.push(start);
        on_stack[start] = true;
        call_stack.push((start, 0));

        while let Some((v, next_w)) = call_stack.last_mut() {
            let v_val = *v;
            let mut descended = false;
            while *next_w < n {
                let w = *next_w;
                *next_w += 1;
                if !edge[v_val * n + w] {
                    continue;
                }
                if index[w] == 0 {
                    tick += 1;
                    index[w] = tick;
                    lowlink[w] = tick;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    call_stack.push((w, 0));
                    descended = true;
                    break;
                } else if on_stack[w] && index[w] < lowlink[v_val] {
                    lowlink[v_val] = index[w];
                }
            }
            if !descended {
                let (finished, _) = call_stack.pop().unwrap();
                if let Some(&(parent, _)) = call_stack.last()
                    && lowlink[finished] < lowlink[parent]
                {
                    lowlink[parent] = lowlink[finished];
                }
                if lowlink[finished] == index[finished] {
                    num_comp += 1;
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp[w] = num_comp;
                        if w == finished {
                            break;
                        }
                    }
                }
            }
        }
    }
    (comp, num_comp)
}

/// Outward-positive Schur elimination determinant/inertia gate on nonnegative
/// `n x n` row-major matrices `B`, `Z`, `F`.
pub fn feedback_gate(
    n: usize,
    b: &[f64],
    z: &[f64],
    f: &[f64],
) -> Result<FeedbackGateResult, FeedbackError> {
    if n > MAX_FEEDBACK_DIM {
        return Err(FeedbackError::Shape);
    }
    let nn = n.checked_mul(n).ok_or(FeedbackError::Shape)?;
    if b.len() != nn || z.len() != nn || f.len() != nn {
        return Err(FeedbackError::Shape);
    }
    if n == 0 {
        return Ok(FeedbackGateResult {
            first: 0.0,
            remainder: 0.0,
            components: 0,
            largest_component: 0,
            work: 0,
        });
    }
    for i in 0..nn {
        if !(b[i] >= 0.0 && b[i].is_finite())
            || !(z[i] >= 0.0 && z[i].is_finite())
            || !(f[i] >= 0.0 && f[i].is_finite())
        {
            return Err(FeedbackError::InvalidValue);
        }
    }

    let mut first = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            first = add_up(first, mul_up(b[i * n + j], z[j * n + i]));
        }
    }

    // Build support graph of B * F (no inter-SCC products needed).
    let mut edge = vec![false; nn];
    for k in 0..n {
        for j in 0..n {
            if f[k * n + j] == 0.0 {
                continue;
            }
            for i in 0..n {
                if b[i * n + k] > 0.0 {
                    edge[i * n + j] = true;
                }
            }
        }
    }

    let (comp, nc) = tarjan_scc_iterative(n, &edge);

    // Form M = B * F strictly inside each SCC.
    let mut m = vec![0.0_f64; nn];
    for k in 0..n {
        for j in 0..n {
            let val = f[k * n + j];
            if val == 0.0 {
                continue;
            }
            for i in 0..n {
                if comp[i] != comp[j] {
                    continue;
                }
                let bik = b[i * n + k];
                if bik == 0.0 {
                    continue;
                }
                m[i * n + j] = add_up(m[i * n + j], mul_up(bik, val));
            }
        }
    }

    let mut rem = 0.0_f64;
    let mut largest = 0usize;
    let mut work = 0u64;
    let mut ids = Vec::with_capacity(n);

    for c in 1..=nc {
        ids.clear();
        for (i, &ci) in comp.iter().enumerate() {
            if ci == c {
                ids.push(i);
            }
        }
        let r = ids.len();
        if r > largest {
            largest = r;
        }
        if r == 1 && !edge[ids[0] * n + ids[0]] {
            continue;
        }
        for a in 0..r {
            let k = ids[a];
            let p = m[k * n + k];
            if p >= 1.0 || p.is_nan() {
                return Err(FeedbackError::NotContracting);
            }
            rem = add_up(rem, feedback_phi_upper(p));
            let den = sub_down(1.0, p);
            if den <= 0.0 || den.is_nan() {
                return Err(FeedbackError::NotContracting);
            }
            for &i in &ids[(a + 1)..] {
                let mik = m[i * n + k];
                if mik == 0.0 {
                    continue;
                }
                for &j in &ids[(a + 1)..] {
                    let mkj = m[k * n + j];
                    if mkj == 0.0 {
                        continue;
                    }
                    let inc = div_up(mul_up(mik, mkj), den);
                    m[i * n + j] = add_up(m[i * n + j], inc);
                    if i == j {
                        rem = add_up(rem, inc);
                    }
                    work += 1;
                }
            }
        }
    }

    if !first.is_finite() || !rem.is_finite() {
        return Err(FeedbackError::Overflow);
    }
    Ok(FeedbackGateResult {
        first,
        remainder: rem,
        components: nc,
        largest_component: largest,
        work,
    })
}

/// Form a reusable signed block pre-product profile `Z * E` for `n` blocks of
/// dimension `d x d`.
///
/// - `z`: `(n*d) x (n*d)` row-major approximate inverse of `H_0`.
/// - `e`: `n` contiguous `d x d` row-major diagonal perturbation blocks (`len == n * d * d`).
/// - `inv_error`: certified upper bound `>= ||H_0^-1 - Z||_inf` (or operator 2-norm bound).
pub fn feedback_form(
    n: usize,
    d: usize,
    z: &[f64],
    e: &[f64],
    inv_error: f64,
) -> Result<FeedbackProfile, FeedbackError> {
    if n == 0 || d == 0 || n > MAX_FEEDBACK_DIM {
        return Err(FeedbackError::Shape);
    }
    let p = n.checked_mul(d).ok_or(FeedbackError::Shape)?;
    if p > MAX_FEEDBACK_DIM {
        return Err(FeedbackError::Shape);
    }
    let pp = p.checked_mul(p).ok_or(FeedbackError::Shape)?;
    let ndd = p.checked_mul(d).ok_or(FeedbackError::Shape)?;
    if z.len() != pp || e.len() != ndd {
        return Err(FeedbackError::Shape);
    }
    if !(inv_error >= 0.0 && inv_error.is_finite()) {
        return Err(FeedbackError::InvalidValue);
    }

    let u = 0.5 * f64::EPSILON;
    let under = mul_up((4 * d + 16) as f64, SUBMIN);
    let tx = mul_up((2 * d + 4) as f64, u);
    let g = div_up(tx, sub_down(1.0, tx));
    let tx_p = mul_up((2 * p + 4) as f64, u);
    let gtag = div_up(tx_p, sub_down(1.0, tx_p));
    let g_den = sub_down(1.0, g);
    let sqrt_d = sqrt_up(d as f64);

    let mut fn_norm = vec![0.0_f64; n];
    let mut trace_radius = 0.0_f64;
    for i in 0..n {
        let mut sq = 0.0_f64;
        let block = &e[i * d * d..(i + 1) * d * d];
        for &ev in block {
            let mag = abs_f64(ev);
            if !mag.is_finite() {
                return Err(FeedbackError::InvalidValue);
            }
            sq = add_up(sq, mul_up(mag, mag));
        }
        if sq > 0.0 {
            fn_norm[i] = sqrt_up(sq);
        }
        let nu = mul_up(sqrt_d, fn_norm[i]);
        trace_radius = add_up(trace_radius, mul_up(inv_error, nu));
    }

    let mut block_norms = vec![0.0_f64; n * n];
    let mut center = 0.0_f64;
    let mut total_abs = 0.0_f64;

    for j in 0..n {
        let fnj = fn_norm[j];
        if fnj == 0.0 {
            continue;
        }
        let inv_fnj = mul_up(inv_error, fnj);
        for i in 0..n {
            let mut sq = 0.0_f64;
            for a in 0..d {
                let z_row_base = (i * d + a) * p + j * d;
                for b_idx in 0..d {
                    let mut s = 0.0_f64;
                    let mut sa = 0.0_f64;
                    for k in 0..d {
                        let zv = z[z_row_base + k];
                        let ev = e[j * d * d + k * d + b_idx];
                        let pr = zv * ev;
                        s += pr;
                        sa += abs_f64(pr);
                    }
                    if !s.is_finite() || !sa.is_finite() {
                        return Err(FeedbackError::InvalidValue);
                    }
                    let er = add_up(mul_up(g, div_up(add_up(sa, under), g_den)), under);
                    let mag = add_up(abs_f64(s), er);
                    sq = add_up(sq, mul_up(mag, mag));
                    if i == j && a == b_idx {
                        center += s;
                        total_abs = add_up(total_abs, abs_f64(s));
                        trace_radius = add_up(trace_radius, er);
                    }
                }
            }
            block_norms[i * n + j] = if sq > 0.0 {
                add_up(sqrt_up(sq), inv_fnj)
            } else {
                inv_fnj
            };
        }
    }

    trace_radius = add_up(
        trace_radius,
        add_up(mul_up(gtag, total_abs), mul_up((4 * p + 16) as f64, SUBMIN)),
    );
    if !center.is_finite()
        || !trace_radius.is_finite()
        || !block_norms.iter().all(|w| w.is_finite())
    {
        return Err(FeedbackError::Overflow);
    }

    Ok(FeedbackProfile {
        n,
        d,
        center,
        trace_radius,
        block_norms,
    })
}

/// Evaluate a precomputed [`FeedbackProfile`] at ray scaling factor `alpha >= 0`.
pub fn feedback_scaled_gate(
    profile: &FeedbackProfile,
    alpha: f64,
) -> Result<FeedbackScaledResult, FeedbackError> {
    let n = profile.n;
    if n == 0 || n > MAX_FEEDBACK_DIM || profile.block_norms.len() != n * n {
        return Err(FeedbackError::Shape);
    }
    if !(alpha >= 0.0 && alpha.is_finite())
        || !(profile.trace_radius >= 0.0 && profile.trace_radius.is_finite())
        || !profile.center.is_finite()
    {
        return Err(FeedbackError::InvalidValue);
    }

    let mut scaled = vec![0.0_f64; n * n];
    let mut ident = vec![0.0_f64; n * n];
    let zeros = vec![0.0_f64; n * n];
    for i in 0..n {
        ident[i * n + i] = 1.0;
    }
    for i in 0..(n * n) {
        let mi = profile.block_norms[i];
        if !(mi >= 0.0 && mi.is_finite()) {
            return Err(FeedbackError::InvalidValue);
        }
        scaled[i] = if alpha == 1.0 { mi } else { mul_up(alpha, mi) };
    }

    let center = alpha * profile.center;
    if !center.is_finite() {
        return Err(FeedbackError::Overflow);
    }
    let mul_err = if alpha == 0.0 || profile.center == 0.0 || alpha == 1.0 {
        0.0
    } else {
        let ac = abs_f64(center);
        sub_up(ac.next_up(), ac).max(SUBMIN)
    };
    let trace_radius = add_up(mul_up(alpha, profile.trace_radius), mul_err);
    if !trace_radius.is_finite() {
        return Err(FeedbackError::Overflow);
    }

    let gate = feedback_gate(n, &ident, &zeros, &scaled)?;
    Ok(FeedbackScaledResult {
        center,
        trace_radius,
        remainder: gate.remainder,
        components: gate.components,
        largest_component: gate.largest_component,
        work: gate.work,
    })
}

/// One-shot convenience combining [`feedback_form`] and [`feedback_scaled_gate`] at `alpha = 1`.
pub fn feedback_direct(
    n: usize,
    d: usize,
    z: &[f64],
    e: &[f64],
    inv_error: f64,
) -> Result<FeedbackScaledResult, FeedbackError> {
    let profile = feedback_form(n, d, z, e, inv_error)?;
    feedback_scaled_gate(&profile, 1.0)
}

/// Certify `||I - A Z||_inf < 1` and return an outward upper bound on
/// `||A^-1 - Z||_inf <= ||Z||_inf ||I - A Z||_inf / (1 - ||I - A Z||_inf)`.
///
/// Exploits row sparsity in `A` to tighten the per-row error factor `gamma`.
pub fn inverse_residual_bound(
    n: usize,
    a: &[f64],
    z: &[f64],
) -> Result<InverseResidualBound, FeedbackError> {
    if n == 0 || n > MAX_FEEDBACK_DIM {
        return Err(FeedbackError::Shape);
    }
    let nn = n.checked_mul(n).ok_or(FeedbackError::Shape)?;
    if a.len() != nn || z.len() != nn {
        return Err(FeedbackError::Shape);
    }

    let u = 0.5 * f64::EPSILON;
    let mut vals = Vec::with_capacity(n);
    let mut cols = Vec::with_capacity(n);
    let mut r_inf = 0.0_f64;
    let mut z_inf = 0.0_f64;

    for i in 0..n {
        vals.clear();
        cols.clear();
        let mut zn = 0.0_f64;
        for k in 0..n {
            let aik = a[i * n + k];
            let zik = z[i * n + k];
            if !aik.is_finite() || !zik.is_finite() {
                return Err(FeedbackError::InvalidValue);
            }
            if aik != 0.0 {
                vals.push(aik);
                cols.push(k);
            }
            zn = add_up(zn, abs_f64(zik));
        }
        if zn > z_inf {
            z_inf = zn;
        }
        let nz = vals.len();
        let tx = mul_up((2 * nz + 4) as f64, u);
        let g = div_up(tx, sub_down(1.0, tx));
        let g_den = sub_down(1.0, g);
        let under = mul_up((4 * nz + 16) as f64, SUBMIN);
        let mut rr = 0.0_f64;
        for j in 0..n {
            let mut s = 0.0_f64;
            let mut sa = 0.0_f64;
            for idx in 0..nz {
                let pr = vals[idx] * z[cols[idx] * n + j];
                s += pr;
                sa += abs_f64(pr);
            }
            if !s.is_finite() || !sa.is_finite() {
                return Err(FeedbackError::InvalidValue);
            }
            let er = add_up(mul_up(g, div_up(add_up(sa, under), g_den)), under);
            let mag = if i == j {
                sub_up(1.0, s).max(sub_up(s, 1.0))
            } else {
                abs_f64(s)
            };
            rr = add_up(rr, add_up(mag, er));
        }
        if rr > r_inf {
            r_inf = rr;
        }
    }

    if r_inf >= 1.0 || r_inf.is_nan() {
        return Err(FeedbackError::NotContracting);
    }
    let inv_error = div_up(mul_up(z_inf, r_inf), sub_down(1.0, r_inf));
    if !inv_error.is_finite() {
        return Err(FeedbackError::Overflow);
    }
    Ok(InverseResidualBound {
        r_inf,
        z_inf,
        inv_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phi_upper_matches_minus_ln_one_minus_q_minus_q() {
        use crate::binary128::Binary128Interval;

        assert_eq!(feedback_phi_upper(0.0), 0.0);
        for &q in &[1e-12, 1e-6, 0.1, 0.5, 0.75, 0.99] {
            let q128 = Binary128Interval::from_f64(q);
            // Compute exact -ln(1-q)-q in binary128 without catastrophic cancellation:
            // use direct positive power series for small q <= 0.1, closed form otherwise.
            let exact = if q <= 0.1 {
                let mut sum = Binary128Interval::ZERO;
                let mut qk = q128.pmul(q128);
                for k in 2u64..=36 {
                    sum = sum.add(qk.pdiv(Binary128Interval::from_u64(k)));
                    qk = qk.pmul(q128);
                }
                let tail =
                    qk.pdiv(Binary128Interval::from_u64(37).pmul(Binary128Interval::ONE.sub(q128)));
                Binary128Interval::new(sum.lo, sum.hi.add(tail.hi).next_up())
            } else {
                let ln_1mq = Binary128Interval::ONE.sub(q128).ln().expect("1 - q > 0");
                ln_1mq.negate().sub(q128)
            };
            let exact_f64 = exact.to_f64_interval();
            let upper = feedback_phi_upper(q);
            assert!(
                upper >= exact_f64.hi,
                "q={q}: upper={upper:e} < exact_hi={:e}",
                exact_f64.hi
            );
            assert!(upper <= exact_f64.hi * (1.0 + 1e-11) + 1e-30);
        }
    }

    #[test]
    fn certifies_dag_zero_remainder_and_feedback_cycle() {
        // Strictly upper triangular 3x3 M (DAG): zero closed walks -> remainder == 0!
        let ident = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let zeros = [0.0; 9];
        let dag = [0.0, 10.0, 5.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0];
        let res = feedback_gate(3, &ident, &zeros, &dag).unwrap();
        assert_eq!(res.remainder, 0.0);
        assert_eq!(res.components, 3);
        assert_eq!(res.largest_component, 1);

        // 2x2 cycle M = [[0, 0.4], [0.5, 0]] -> det(I - M) = 1 - 0.2 = 0.8
        // Remainder encloses -ln(0.8) = 0.2231435513142097...
        let cyc = [0.0, 0.4, 0.5, 0.0];
        let id2 = [1.0, 0.0, 0.0, 1.0];
        let z2 = [0.0; 4];
        let res_cyc = feedback_gate(2, &id2, &z2, &cyc).unwrap();
        let exact = -(0.8_f64).ln();
        assert!(res_cyc.remainder >= exact);
        assert!((res_cyc.remainder - exact).abs() < 1e-12);
        assert_eq!(res_cyc.components, 1);
        assert_eq!(res_cyc.largest_component, 2);
    }

    #[test]
    fn inverse_residual_and_reusable_profile_enclose_perturbation_ray() {
        // H0 = [[4, 1], [1, 3]], det = 11, H0^-1 = [[3/11, -1/11], [-1/11, 4/11]]
        let h0 = [4.0, 1.0, 1.0, 3.0];
        let z = [3.0 / 11.0, -1.0 / 11.0, -1.0 / 11.0, 4.0 / 11.0];
        let inv_b = inverse_residual_bound(2, &h0, &z).unwrap();
        assert!(inv_b.r_inf < 1e-13);
        assert!(inv_b.inv_error < 1e-13);

        // Perturbation E = diag(0.2, -0.3) -> 2 blocks of 1x1
        let e = [0.2, -0.3];
        let prof = feedback_form(2, 1, &z, &e, inv_b.inv_error).unwrap();
        for &alpha in &[0.0, 0.5, 1.0, 2.0] {
            let r = feedback_scaled_gate(&prof, alpha).unwrap();
            let det_new = (4.0 + alpha * 0.2) * (3.0 - alpha * 0.3) - 1.0;
            let exact = (det_new / 11.0).ln();
            let rad = r.total_radius();
            assert!(
                r.center - rad <= exact && exact <= r.center + rad,
                "alpha={alpha}: exact={exact} outside [{}, {}]",
                r.center - rad,
                r.center + rad
            );
        }
    }
}

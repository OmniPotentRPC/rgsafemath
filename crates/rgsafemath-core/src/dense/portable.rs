// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The matrix product without instruction-set extensions.

use super::View;

/// Rows of `C` that one pass over `A` and `B` updates. The rows of `A` that the pass reads
/// then stay in the cache while the columns of `C` go by, and their sums of products fit
/// on the stack.
const ROWS: usize = 256;

/// `C <- alpha * A * B + beta * C`, one column of `A` at a time.
///
/// The products of an entry of `C` are added in the order of `p`, each with a rounding of
/// the product and of the sum, and `alpha` multiplies the finished sum. With `beta == 0` a
/// sum that is exactly zero gives `+0` for every `alpha`.
///
/// # Safety
///
/// The `m` by `k` view `a` and the `k` by `n` view `b` are readable. The `m` by `n` matrix
/// at `c` with leading dimension `ldc` is writable and overlaps neither.
pub(super) unsafe fn gemm(
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: View,
    b: View,
    beta: f64,
    c: *mut f64,
    ldc: usize,
) {
    let mut sums = [0.0_f64; ROWS];
    let mut i0 = 0;
    while i0 < m {
        let rows = (m - i0).min(ROWS);
        let sums = &mut sums[..rows];
        for j in 0..n {
            sums.fill(0.0);
            for p in 0..k {
                // SAFETY: entry `(p, j)` of `b` is readable.
                let factor = unsafe { *b.at(p, j) };
                if a.rs == 1 {
                    // SAFETY: rows `i0 .. i0 + rows` of column `p` of `a` are contiguous
                    // and readable.
                    let source = unsafe { core::slice::from_raw_parts(a.at(i0, p), rows) };
                    for (sum, &entry) in sums.iter_mut().zip(source) {
                        *sum += entry * factor;
                    }
                } else {
                    for (i, sum) in sums.iter_mut().enumerate() {
                        // SAFETY: entry `(i0 + i, p)` of `a` is readable.
                        *sum += unsafe { *a.at(i0 + i, p) } * factor;
                    }
                }
            }
            // SAFETY: rows `i0 .. i0 + rows` of column `j` of `C` are writable, and no other
            // reference to them is live.
            let column = unsafe { core::slice::from_raw_parts_mut(c.add(i0 + j * ldc), rows) };
            if beta == 0.0 {
                for (entry, &sum) in column.iter_mut().zip(sums.iter()) {
                    *entry = alpha * sum + 0.0;
                }
            } else if beta == 1.0 {
                for (entry, &sum) in column.iter_mut().zip(sums.iter()) {
                    *entry += alpha * sum;
                }
            } else {
                for (entry, &sum) in column.iter_mut().zip(sums.iter()) {
                    *entry = beta * *entry + alpha * sum;
                }
            }
        }
        i0 += rows;
    }
}

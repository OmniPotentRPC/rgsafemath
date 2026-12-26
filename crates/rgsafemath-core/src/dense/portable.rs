// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The matrix product without instruction-set extensions.

use super::View;

/// Rows of `C` that one pass over `A` and `B` updates. The rows of `A` that the pass reads
/// then stay in the cache while the columns of `C` go by.
const ROWS: usize = 256;

/// `C <- alpha * A * B + beta * C`, one column of `A` at a time.
///
/// Every entry of `C` receives its products in the order of `p`, each as
/// `C[i, j] += (alpha * B[p, j]) * A[i, p]` with a rounding of each product and of the
/// sum. For operands that are not transposed this is the order of the reference BLAS, so
/// the bits agree with a reference BLAS built without fused multiply-adds.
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
    // SAFETY: the caller gives a writable `C`.
    unsafe { super::scale(m, n, beta, c, ldc) };
    let mut i0 = 0;
    while i0 < m {
        let rows = (m - i0).min(ROWS);
        for j in 0..n {
            // SAFETY: rows `i0 .. i0 + rows` of column `j` of `C` are writable, and no other
            // reference to them is live.
            let column = unsafe { core::slice::from_raw_parts_mut(c.add(i0 + j * ldc), rows) };
            for p in 0..k {
                // SAFETY: entry `(p, j)` of `b` is readable.
                let scaled = alpha * unsafe { *b.at(p, j) };
                if a.rs == 1 {
                    // SAFETY: rows `i0 .. i0 + rows` of column `p` of `a` are contiguous
                    // and readable.
                    let source = unsafe { core::slice::from_raw_parts(a.at(i0, p), rows) };
                    for (entry, &factor) in column.iter_mut().zip(source) {
                        *entry += scaled * factor;
                    }
                } else {
                    for (i, entry) in column.iter_mut().enumerate() {
                        // SAFETY: entry `(i0 + i, p)` of `a` is readable.
                        *entry += scaled * unsafe { *a.at(i0 + i, p) };
                    }
                }
            }
        }
        i0 += rows;
    }
}

// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Plain dense kernels in working precision.
//!
//! These are the operations of the BLAS without compensation or certification. Each
//! floating-point operation rounds once. A result differs from that of the reference BLAS
//! through the order of the additions, through fused multiply-adds and through the place of
//! the scalar `alpha`, which the section on scalars below states. They are the fast tier
//! under the compensated and exact kernels of this crate.
//!
//! A result depends on the shapes, the values and the instruction set of the CPU. It does
//! not depend on the addresses or the alignment of the operands, so one call gives the same
//! bits on every run on one machine.
//!
//! Matrices are column-major. A matrix with `r` rows, `c` columns and leading dimension
//! `ld` keeps entry `(i, j)` at index `i + j * ld` and occupies `ld * (c - 1) + r` numbers.
//!
//! | Level | Operations |
//! |---|---|
//! | 1 | [`dot`], [`sum`], [`asum`], [`nrm2`], [`axpy`], [`scal`] |
//! | 2 | [`gemv`] |
//! | 3 | [`gemm`], [`syrk`], [`trsm`] |
//!
//! Each operation on slices has a twin by address with the suffix `_raw`, which takes the
//! steps of its vectors and serves the BLAS interfaces.
//!
//! # Scalars, zeros and exceptions
//!
//! [`gemm`] and [`syrk`] multiply the finished sum of products by `alpha`. [`gemv`] follows
//! the reference BLAS: for `A * x` it multiplies each number of `x` by `alpha` before the
//! products, and for `A^T * x` it multiplies each finished sum. The reference DGEMM and
//! DSYRK scale before the products when `A` is not transposed. Their results therefore
//! differ from those of this module when the products leave the range of the numbers and
//! the scaled products do not, or the other way round. The error bounds of the three
//! routines hold while no product and no partial sum overflows or falls below the normal
//! numbers.
//!
//! [`trsm`] multiplies each number of `B` by `alpha` before the solve. The reference DTRSM
//! does the same in most of its cases and scales the solved numbers in the others.
//!
//! With an infinite or NaN `alpha` an entry of a result is an infinity or a NaN, but not
//! always the same one of the two as in the reference BLAS.
//!
//! With `beta == 0` an entry whose sum of products is exactly zero is `+0` for every
//! `alpha`. The reference stores `-0` there for a negative `alpha` and a transposed `A`.
//! A nonzero entry that underflows to zero may have either sign.
//!
//! No kernel multiplies a number that the operands do not hold by one that they do, so a
//! place past the end of an operand raises no floating-point exception. With eight or more
//! numbers in a column or a vector, the register of the last ones is moved back so that it
//! ends at the last number. With fewer, the loads are masked and every factor holds zero in
//! the same places, where a product is then `0 * 0`. The compiler is free to leave the mask
//! of an instruction out, so the kernels do not rely on one for this. [`nrm2`] is the one
//! kernel that raises flags which the reference avoids: its first pass squares the numbers
//! as they are.
//!
//! # Example
//!
//! ```
//! use rgsafemath_core::dense::{Op, gemm};
//!
//! // [1 3]   [5 7]   [23 31]
//! // [2 4] * [6 8] = [34 46]
//! let a = [1.0, 2.0, 3.0, 4.0];
//! let b = [5.0, 6.0, 7.0, 8.0];
//! let mut c = [0.0; 4];
//! gemm(Op::NoTrans, Op::NoTrans, 2, 2, 2, 1.0, &a, 2, &b, 2, 0.0, &mut c, 2);
//! assert_eq!(c, [23.0, 34.0, 31.0, 46.0]);
//! ```

#![allow(clippy::too_many_arguments)]

#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod avx2;
#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod avx512;
#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod avx512_gemv;
#[cfg(all(feature = "std", target_arch = "x86_64"))]
mod buffers;
mod level1;
mod level2;
mod level3;
mod portable;
mod triangular;

pub use level1::{
    asum, asum_raw, axpy, axpy_raw, dot, dot_raw, nrm2, nrm2_raw, scal, scal_raw, sum, sum_raw,
};
#[doc(hidden)]
pub use level2::{GemvTuning, gemv_raw_with};
pub use level2::{gemv, gemv_raw};
#[doc(hidden)]
pub use level3::syrk_raw_with;
pub use level3::{Uplo, syrk, syrk_raw};
pub use triangular::{Diag, Side, trsm, trsm_raw};
#[doc(hidden)]
pub use triangular::{TrsmTuning, trsm_raw_with};

/// Whether an operand enters a product as stored or transposed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Op {
    /// The matrix as stored.
    NoTrans,
    /// The transpose of the stored matrix.
    Trans,
}

/// A matrix operand by address: entry `(i, j)` is at `ptr + i * rs + j * cs`.
#[derive(Clone, Copy)]
pub(crate) struct View {
    pub(crate) ptr: *const f64,
    pub(crate) rs: isize,
    pub(crate) cs: isize,
}

impl View {
    /// The operand `op(X)` of a column-major matrix `X` with leading dimension `ld`.
    fn of(op: Op, ptr: *const f64, ld: usize) -> Self {
        match op {
            Op::NoTrans => Self {
                ptr,
                rs: 1,
                cs: ld as isize,
            },
            Op::Trans => Self {
                ptr,
                rs: ld as isize,
                cs: 1,
            },
        }
    }

    /// Address of entry `(i, j)`. The address is formed without a claim that it is in bounds.
    #[inline(always)]
    pub(crate) fn at(self, i: usize, j: usize) -> *const f64 {
        self.ptr
            .wrapping_offset(i as isize * self.rs + j as isize * self.cs)
    }
}

/// Block sizes and switches of [`gemm`].
///
/// For tests and tuning sweeps. The fields and their meaning change between releases.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GemmTuning {
    /// Columns of `op(A)` in one packed block.
    pub kc: usize,
    /// Rows of `op(A)` in one packed block.
    pub mc: usize,
    /// Columns of `op(B)` in one packed block.
    pub nc: usize,
    /// Operands of at most this many numbers each are multiplied where they lie.
    pub unpacked: usize,
    /// Whether full tiles run the kernel written in assembly.
    pub asm: bool,
    /// Whether the kernels with AVX-512 run on a CPU that has it.
    pub avx512: bool,
}

impl GemmTuning {
    /// Block sizes for a core with 1 MiB of second-level cache.
    pub const DEFAULT: Self = Self {
        kc: 256,
        mc: 288,
        nc: 4096,
        unpacked: 65_536,
        asm: true,
        avx512: true,
    };

    /// The largest block size that [`Self::normalized`] keeps.
    pub const LIMIT: usize = 1 << 20;

    /// The same tuning with block sizes that the kernels accept: each at least 1 and at
    /// most [`Self::LIMIT`], then `mc` rounded up to a multiple of 24 and `nc` to a multiple
    /// of 8.
    #[must_use]
    pub fn normalized(self) -> Self {
        Self {
            kc: self.kc.clamp(1, Self::LIMIT),
            mc: self.mc.clamp(1, Self::LIMIT).div_ceil(24) * 24,
            nc: self.nc.clamp(1, Self::LIMIT).div_ceil(8) * 8,
            unpacked: self.unpacked,
            asm: self.asm,
            avx512: self.avx512,
        }
    }

    /// The tuning of this process.
    ///
    /// The row block and the size of the operands that are multiplied where they lie follow
    /// the second-level cache of the core. The variable `RGSAFEMATH_GEMM` replaces fields, as
    /// in `kc=192,mc=384,nc=4096,unpacked=8192,asm=0,avx512=0`. It is read once.
    #[cfg(feature = "std")]
    pub fn current() -> Self {
        static TUNING: std::sync::OnceLock<GemmTuning> = std::sync::OnceLock::new();
        *TUNING.get_or_init(|| {
            let mut tuning = Self::DEFAULT;
            let l2 = crate::hwtopo::HardwareTopology::detect_core().l2_bytes;
            // Nine sixteenths of the cache hold the packed block of `A`.
            let rows = l2 / 16 * 9 / (8 * tuning.kc);
            tuning.mc = (rows / 24 * 24).clamp(48, 960);
            // Every few columns of `C` take one pass over all of `A`. A long leading
            // dimension puts the columns of `A` into few sets of the cache, which then
            // serves those passes for an operand of up to half of its size.
            tuning.unpacked = l2 / 16;
            if let Ok(text) = std::env::var("RGSAFEMATH_GEMM") {
                for field in text.split(',') {
                    let Some((name, value)) = field.split_once('=') else {
                        continue;
                    };
                    let Ok(value) = value.trim().parse::<usize>() else {
                        continue;
                    };
                    match name.trim() {
                        "kc" => tuning.kc = value,
                        "mc" => tuning.mc = value,
                        "nc" => tuning.nc = value,
                        "unpacked" => tuning.unpacked = value,
                        "asm" => tuning.asm = value != 0,
                        "avx512" => tuning.avx512 = value != 0,
                        _ => {}
                    }
                }
            }
            tuning.normalized()
        })
    }

    /// The tuning of this process.
    #[cfg(not(feature = "std"))]
    pub fn current() -> Self {
        Self::DEFAULT
    }
}

/// `C <- beta * C` for an `m` by `n` matrix. With `beta == 0` the old entries are not read.
///
/// # Safety
///
/// The `m` by `n` matrix at `c` with leading dimension `ldc` is writable.
unsafe fn scale(m: usize, n: usize, beta: f64, c: *mut f64, ldc: usize) {
    if beta == 1.0 {
        return;
    }
    for j in 0..n {
        // SAFETY: column `j` holds `m` writable numbers.
        let column = unsafe { core::slice::from_raw_parts_mut(c.add(j * ldc), m) };
        if beta == 0.0 {
            column.fill(0.0);
        } else {
            for entry in column {
                *entry *= beta;
            }
        }
    }
}

/// What a sum over no products leaves: `C <- alpha * 0 + beta * C` for an `m` by `n`
/// matrix. With `beta == 0` the old entries are not read, and with `beta == 1` nothing is
/// written, as in the reference BLAS.
///
/// # Safety
///
/// The `m` by `n` matrix at `c` with leading dimension `ldc` is writable.
unsafe fn empty(m: usize, n: usize, alpha: f64, beta: f64, c: *mut f64, ldc: usize) {
    if beta == 1.0 {
        return;
    }
    let nothing = alpha * 0.0;
    for j in 0..n {
        // SAFETY: column `j` holds `m` writable numbers.
        let column = unsafe { core::slice::from_raw_parts_mut(c.add(j * ldc), m) };
        if beta == 0.0 {
            column.fill(nothing + 0.0);
        } else {
            for entry in column {
                *entry = nothing + beta * *entry;
            }
        }
    }
}

/// `C <- alpha * op(A) * op(B) + beta * C` by address, with a given tuning.
///
/// For tests and tuning sweeps. Every tuning is valid: the block sizes go through
/// [`GemmTuning::normalized`].
///
/// # Safety
///
/// As for [`gemm_raw`].
#[doc(hidden)]
pub unsafe fn gemm_raw_with(
    tuning: &GemmTuning,
    op_a: Op,
    op_b: Op,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: *const f64,
    lda: usize,
    b: *const f64,
    ldb: usize,
    beta: f64,
    c: *mut f64,
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    if alpha == 0.0 || k == 0 {
        // SAFETY: the caller gives a writable `C`.
        unsafe {
            if alpha != 0.0 && op_a == Op::Trans {
                // The reference multiplies the empty sum by `alpha` for a transposed `A`.
                empty(m, n, alpha, beta, c, ldc);
            } else {
                scale(m, n, beta, c, ldc);
            }
        }
        return;
    }
    let a = View::of(op_a, a, lda);
    let b = View::of(op_b, b, ldb);
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if tuning.avx512 && std::is_x86_feature_detected!("avx512f") {
            let tuning = tuning.normalized();
            // SAFETY: the CPU has AVX-512F and the caller upholds the contract of `gemm_raw`.
            unsafe { avx512::gemm(&tuning, m, n, k, alpha, a, b, beta, c, ldc as isize) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let tuning = tuning.normalized();
            // SAFETY: the CPU has AVX2 and FMA, and the caller upholds the contract of
            // `gemm_raw`.
            unsafe { avx2::gemm(&tuning, m, n, k, alpha, a, b, beta, c, ldc as isize) };
            return;
        }
    }
    let _ = tuning;
    // SAFETY: the caller upholds the contract of `gemm_raw`.
    unsafe { portable::gemm(m, n, k, alpha, a, b, beta, c, ldc) };
}

/// `C <- alpha * op(A) * op(B) + beta * C` by address.
///
/// `op(A)` is `m` by `k`, `op(B)` is `k` by `n` and `C` is `m` by `n`, all column-major.
/// With `alpha == 0` or `k == 0` neither `A` nor `B` is read, and with `beta == 0` the old
/// entries of `C` are not read. With `k == 0` the result is `beta * C`, except that a
/// transposed `A` gives `alpha * 0 + beta * C` as in the reference BLAS, which is a NaN for
/// an infinite or NaN `alpha`.
///
/// # Safety
///
/// Each of `a`, `b` and `c` addresses a column-major matrix of the stated shape with the
/// stated leading dimension, which is at least the row count of the stored matrix and at
/// least 1. `A` and `B` are readable, `C` is writable and overlaps neither of them. Every
/// index into a matrix fits `isize`.
pub unsafe fn gemm_raw(
    op_a: Op,
    op_b: Op,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: *const f64,
    lda: usize,
    b: *const f64,
    ldb: usize,
    beta: f64,
    c: *mut f64,
    ldc: usize,
) {
    // SAFETY: the caller upholds the same contract.
    unsafe {
        gemm_raw_with(
            &GemmTuning::current(),
            op_a,
            op_b,
            m,
            n,
            k,
            alpha,
            a,
            lda,
            b,
            ldb,
            beta,
            c,
            ldc,
        );
    }
}

/// Numbers that a column-major matrix with `rows` rows, `cols` columns and leading
/// dimension `ld` occupies, after a check of `ld`. A panic names `routine` and the matrix.
fn extent(routine: &str, name: &str, rows: usize, cols: usize, ld: usize) -> usize {
    assert!(
        ld >= rows.max(1),
        "{routine}: the leading dimension of {name} is {ld}, below its {rows} rows"
    );
    if rows == 0 || cols == 0 {
        return 0;
    }
    (cols - 1)
        .checked_mul(ld)
        .and_then(|span| span.checked_add(rows))
        .filter(|&len| len <= isize::MAX as usize / 8)
        .unwrap_or_else(|| panic!("{routine}: the extent of {name} overflows"))
}

/// `C <- alpha * op(A) * op(B) + beta * C` for column-major matrices.
///
/// `op(A)` is `m` by `k`, `op(B)` is `k` by `n` and `C` is `m` by `n`. With `alpha == 0` or
/// `k == 0` neither `A` nor `B` is read, and with `beta == 0` the old entries of `C` are not
/// read, so `C` may then hold anything, a NaN included.
///
/// Each entry of the result is a sum of `k` rounded products in an order that the shapes
/// fix, and `alpha` multiplies the finished sum. With `u = 2^-53` and
/// `g = (k + 2) u / (1 - (k + 2) u)` the error of an entry is at most
/// `g * (|alpha| * |op(A)| * |op(B)| + |beta| * |C|)` entry by entry, while no product and
/// no partial sum overflows or falls below the normal numbers.
///
/// # Panics
///
/// When a leading dimension is below the row count of its stored matrix or below 1, or a
/// slice is shorter than its matrix.
pub fn gemm(
    op_a: Op,
    op_b: Op,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    let (a_rows, a_cols) = match op_a {
        Op::NoTrans => (m, k),
        Op::Trans => (k, m),
    };
    let (b_rows, b_cols) = match op_b {
        Op::NoTrans => (k, n),
        Op::Trans => (n, k),
    };
    let a_len = extent("dense::gemm", "A", a_rows, a_cols, lda);
    let b_len = extent("dense::gemm", "B", b_rows, b_cols, ldb);
    let c_len = extent("dense::gemm", "C", m, n, ldc);
    assert!(
        a.len() >= a_len,
        "dense::gemm: A holds {} numbers, below {a_len}",
        a.len()
    );
    assert!(
        b.len() >= b_len,
        "dense::gemm: B holds {} numbers, below {b_len}",
        b.len()
    );
    assert!(
        c.len() >= c_len,
        "dense::gemm: C holds {} numbers, below {c_len}",
        c.len()
    );
    // SAFETY: the slices cover the three matrices, and `c` is a unique borrow.
    unsafe {
        gemm_raw(
            op_a,
            op_b,
            m,
            n,
            k,
            alpha,
            a.as_ptr(),
            lda,
            b.as_ptr(),
            ldb,
            beta,
            c.as_mut_ptr(),
            ldc,
        );
    }
}

// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Coefficients and tables of [`crate::quick`].
//!
//! Written by `scripts/certify/kernel_tables_derive.py --write`. The errors of the polynomials
//! are in `scripts/certify/kernel_tables.json`.

/// The numbers with these bits.
const fn floats<const ROWS: usize, const COLUMNS: usize>(
    bits: [[u64; COLUMNS]; ROWS],
) -> [[f64; COLUMNS]; ROWS] {
    let mut out = [[0.0; COLUMNS]; ROWS];
    let mut i = 0;
    while i < ROWS {
        let mut k = 0;
        while k < COLUMNS {
            out[i][k] = f64::from_bits(bits[i][k]);
            k += 1;
        }
        i += 1;
    }
    out
}

/// Coefficients of `exp(r)` for `|r| <= ln(2) / 8192`, after `1 + r + r^2 / 2`.
pub(crate) const EXP_TAIL: [f64; 2] = [];

/// The same with one more term, for `exp(r) - 1`.
pub(crate) const EXPM1_TAIL: [f64; 3] = [];

/// Coefficients of `ln(1 + r)` for `|r| <= 2^-7`, after `r - r^2 / 2`.
pub(crate) const LN_TAIL: [f64; 6] = [];

/// Coefficients of `atan(t)` for `|t| <= 1 / 33`, after `t`.
pub(crate) const ATAN_TAIL: [f64; 4] = [];

/// Coefficients of `sqrt(pi) x erfcx(x)` for `x >= 27`, after `1 - 1 / (2 x^2)`.
pub(crate) const ERFCX_SERIES: [f64; 6] = [];

/// `2^(j / 64)` as a sum of two numbers, for `0 <= j < 64`.
pub(crate) static EXP2_COARSE: [[f64; 2]; 64] = floats([]);

/// `2^(j / 4096)` as a sum of two numbers, for `0 <= j < 64`.
pub(crate) static EXP2_FINE: [[f64; 2]; 64] = floats([]);

/// `atan(c)` as a sum of two numbers. Entry `8 (e + 6) + j` belongs to the middle `c` of
/// the interval `2^e [1 + j / 8, 1 + (j + 1) / 8)`, for `-6 <= e < 6` and `0 <= j < 8`.
pub(crate) static ATAN: [[f64; 2]; 96] = floats([]);

/// Coefficients of `erf(i / 16 + t)` in powers of `t`, for `|t| <= 1 / 32` and `0 <= i < 95`.
/// The first two have two words each, and the last belongs to `t^10`.
///
/// Above `x = 17 / 32` the rows follow `1 - exp(-x^2) r(x)` with the rational `r` of
/// [`crate::special::erfcx_certified`], which is within `1.1e-18` of `erfcx`.
#[rustfmt::skip]
pub(crate) static ERF: [[f64; 13]; 95] = floats([]);

/// Coefficients of `r(i / 16 + t)` in the layout of [`ERF`], for the same rational `r` and
/// `0 <= i <= 8`.
#[rustfmt::skip]
pub(crate) static ERFCX_NEAR: [[f64; 13]; 9] = floats([]);

/// Coefficients of `r(c + t)` in the layout of [`ERF`]. Row `16 (e + 1) + j` belongs to the
/// middle `c` of `2^e [1 + j / 16, 1 + (j + 1) / 16)`, for `-1 <= e <= 4` and `x < 27`.
#[rustfmt::skip]
pub(crate) static ERFCX: [[f64; 13]; 91] = floats([]);

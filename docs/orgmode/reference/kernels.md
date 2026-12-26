# Kernel reference and benchmarks

## Speed of the functions

The tables compare v0.10.1 with v0.11.0 on one core. The times are in nanoseconds per number, with the speedup in parentheses. They are medians of interleaved rounds through the C ABI, with 1024 arguments from the given interval. `benchmarks/results/v0.10.1_to_v0.11.0` has the raw tables and says how they were measured.

Calls with one number:

| Function | Arguments | Ryzen 9 9950X | Xeon Gold 6248R | EPYC 7713 |
|----|----|----|----|----|
| `ln_certified` | 1e-6 to 1e6 | 29.6 to 6.13 (4.83) | 42.4 to 11.7 (3.63) | 42.0 to 12.4 (3.38) |
| `ln1p_certified` | -0.9 to 4 | 30.4 to 7.80 (3.90) | 41.9 to 13.0 (3.22) | 45.5 to 15.7 (2.90) |
| `log1mexp` | 1e-3 to 30 | 49.8 to 21.3 (2.34) | 75.9 to 38.2 (1.99) | 78.6 to 39.1 (2.01) |
| `log_sinh_positive` | 1e-3 to 30 | 50.9 to 23.4 (2.17) | 79.5 to 40.2 (1.98) | 86.5 to 46.1 (1.88) |
| `log_add_exp_certified` | -20 to 20 | 51.8 to 22.6 (2.30) | 73.6 to 39.4 (1.87) | 86.2 to 44.5 (1.94) |
| `exp_certified` | -30 to 30 | 24.8 to 4.39 (5.64) | 35.3 to 8.29 (4.25) | 43.5 to 10.1 (4.31) |
| `expm1_certified` | -4 to 4 | 14.6 to 11.3 (1.30) | 32.3 to 16.5 (1.96) | 29.7 to 27.6 (1.08) |
| `atan_certified` | -10 to 10 | 20.1 to 14.6 (1.37) | 40.0 to 24.3 (1.65) | 45.9 to 28.2 (1.63) |
| `half_minus_atan_over_pi` | -10 to 10 | 24.7 to 15.7 (1.58) | 47.0 to 27.1 (1.74) | 51.0 to 31.1 (1.64) |
| `erf_certified` | -3 to 3 | 122 to 57.0 (2.14) | 233 to 111 (2.10) | 275 to 173 (1.59) |
| `erfc_certified` | -2 to 10 | 135 to 69.5 (1.94) | 241 to 127 (1.90) | 288 to 154 (1.88) |
| `erfcx_certified` | 0 to 20 | 119 to 60.4 (1.96) | 215 to 110 (1.95) | 240 to 126 (1.91) |
| `lambert_w0_certified` | 1e-3 to 1e3 | 130 to 81.0 (1.60) | 221 to 116 (1.91) | 184 to 112 (1.64) |
| `lambert_wm1_certified` | -0.36 to -1e-6 | 161 to 106 (1.52) | 281 to 149 (1.89) | 219 to 130 (1.69) |
| `phi1_certified` | -4 to 4 | 21.3 to 13.6 (1.57) | 52.3 to 24.2 (2.16) | 31.6 to 18.6 (1.70) |
| `phi2_certified` | -4 to 4 | 25.1 to 15.1 (1.66) | 61.3 to 30.9 (1.98) | 46.9 to 22.0 (2.13) |
| `sinpi_certified` | -4 to 4 | 26.1 to 3.99 (6.54) | 40.3 to 7.81 (5.16) | 32.3 to 6.59 (4.90) |
| `cospi_certified` | -4 to 4 | 28.2 to 3.80 (7.44) | 37.4 to 7.97 (4.70) | 31.5 to 6.42 (4.90) |
| `sinhc_pair_certified` | -4 to 4 | 51.0 to 23.4 (2.18) | 88.4 to 46.7 (1.89) | 75.3 to 36.0 (2.09) |

Slices use AVX-512F on the first two CPUs, and AVX2 with FMA on the EPYC 7713:

| Function | Arguments | Ryzen 9 9950X | Xeon Gold 6248R | EPYC 7713 |
|----|----|----|----|----|
| `exp_certified_slice` | -30 to 30 | 0.98 to 0.57 (1.71) | 8.98 to 2.95 (3.04) | 2.04 to 1.55 (1.32) |
| `exp_certified_slice` | -760 to 30 | 4.08 to 3.29 (1.24) | 10.1 to 8.49 (1.19) | 4.77 to 4.31 (1.10) |
| `erfcx_certified_slice` | 0 to 20 | 8.90 to 6.63 (1.34) | 18.9 to 12.7 (1.48) | 25.7 to 17.8 (1.44) |
| `erfcx_certified_slice` | -26 to 30 | 96.2 to 41.9 (2.29) | 179 to 94.3 (1.90) | 114 to 65.2 (1.74) |
| `phi1_certified_slice` | -0.5 to 0.5 | 0.33 to 0.31 (1.07) | 0.56 to 0.46 (1.23) | 1.04 to 0.60 (1.75) |
| `phi1_certified_slice` | -4 to 4 | 19.8 to 11.5 (1.72) | 54.4 to 26.2 (2.08) | 30.9 to 19.6 (1.57) |
| `phi2_certified_slice` | -0.5 to 0.5 | 0.36 to 0.32 (1.14) | 0.62 to 0.48 (1.30) | 1.12 to 0.65 (1.73) |
| `phi2_certified_slice` | -4 to 4 | 25.8 to 14.7 (1.76) | 63.8 to 32.3 (1.98) | 46.0 to 23.6 (1.95) |
| `sinpi_certified_slice` | -4 to 4 | 1.08 to 0.52 (2.08) | 1.93 to 0.97 (1.99) | 3.13 to 1.52 (2.06) |
| `cospi_certified_slice` | -4 to 4 | 1.12 to 0.51 (2.19) | 1.93 to 0.92 (2.11) | 3.30 to 1.42 (2.32) |
| `sincospi_certified_slice` | -4 to 4 | 1.37 to 0.82 (1.67) | 2.25 to 1.37 (1.64) | 3.57 to 1.95 (1.83) |
| `log_sum_exp_certified` | -20 to 20 | 2.47 to 2.06 (1.20) | 5.36 to 3.21 (1.67) | 3.87 to 3.44 (1.12) |
| `sum2` | -1 to 1 | 0.12 to 0.12 (1.00) | 0.17 to 0.17 (1.00) | 0.25 to 0.25 (1.00) |
| `dot2` | -1 to 1 | 0.14 to 0.14 (1.00) | 0.26 to 0.26 (1.00) | 0.30 to 0.30 (1.00) |
| `repro_sum` | -1 to 1 | 0.20 to 0.21 (0.97) | 0.41 to 0.42 (0.98) | 1.79 to 1.79 (1.00) |
| `blue_norm2` | -1 to 1 | 0.16 to 0.16 (1.00) | 0.29 to 0.29 (1.00) | 0.36 to 0.36 (1.00) |

The vector code of the last four is the same in both versions.

## Speed of the reductions, products, and Gram kernels

These are Criterion medians on one core of a Ryzen 9 9950X with AVX-512F. Each is the median of three runs, while other jobs ran on the other cores. `criterion-ryzen-9950x.tsv` in the same directory has all runs.

| Kernel                              | Size     | Time    | Rate         |
|-------------------------------------|----------|---------|--------------|
| `sum_plain`, one number at a time   | 65536    | 31.3 us | 2.09 Gelem/s |
| `sum2_seq`, one number at a time    | 65536    | 71.7 us | 0.91 Gelem/s |
| `sum2`                              | 65536    | 7.46 us | 8.79 Gelem/s |
| `repro_sum`                         | 65536    | 9.72 us | 6.74 Gelem/s |
| `dot_plain`, one product at a time  | 65536    | 31.5 us | 2.08 Gelem/s |
| `dot2_seq`, one product at a time   | 65536    | 77.4 us | 0.85 Gelem/s |
| `dot2`                              | 65536    | 9.93 us | 6.60 Gelem/s |
| `repro_dot`                         | 65536    | 194 us  | 0.34 Gelem/s |
| `gemm_dot2`                         | 64x64x64 | 74.4 us | 3.52 Gelem/s |
| `ozaki2_gemm` with certified bounds | 64x64x64 | 223 us  | 1.18 Gelem/s |
| `gram_upper_u64`                    | 512x32   | 88.3 us |              |
| `gram_upper_f64`                    | 512x32   | 90.6 us |              |
| `gram_upper_f64_simd`               | 512x32   | 58.8 us |              |
| `gram_upper_ozaki_ii`               | 512x32   | 703 us  |              |

The rate counts numbers, or products of two numbers. `sum2` takes a quarter of the time of the plain sum, and `repro_sum` a third. `dot2` takes a third of the time of the plain dot product.

## Speed of the Cholesky factor

`SpdFactor` forms every inner product with twice the working precision. The table compares it with a loop over rows that uses ordinary products, on one core of a Xeon Platinum 8358. A time is the median of 201 interleaved rounds. The matrix has the entries `exp(-|i - j| / 10)`, with 0.1 added to the diagonal. The proof is `proves_positive_definite`.

| Order | Factor  | Factor, ordinary | Solution | Solution, ordinary | Proof   |
|-------|---------|------------------|----------|--------------------|---------|
| 3     | 149 ns  | 46 ns            | 164 ns   | 30 ns              | 83 ns   |
| 6     | 466 ns  | 124 ns           | 304 ns   | 72 ns              | 200 ns  |
| 10    | 1.04 us | 0.31 us          | 0.53 us  | 0.18 us            | 0.44 us |
| 20    | 3.93 us | 1.53 us          | 1.02 us  | 0.53 us            | 1.41 us |
| 50    | 24.4 us | 18.6 us          | 2.73 us  | 2.81 us            | 10.5 us |
| 100   | 118 us  | 153 us           | 7.12 us  | 11.2 us            | 60.6 us |
| 200   | 0.77 ms | 1.33 ms          | 43.2 us  | 46.1 us            | 0.44 ms |
| 400   | 5.53 ms | 11.3 ms          | 110 us   | 191 us             | 2.98 ms |

The bounds for the residual of the factor and for the residual of a solution do not grow with the order. With ordinary products both are proportional to it.

## Accuracy of the scalar kernels

The table lists the largest error that a search found, in ULP. It is a measurement, not a proved bound.

`scripts/certify/sweep_hard_cases.c` draws binary64 numbers uniformly from the bit patterns of an interval, so every binade gets the same share. It draws 10<sup>8</sup> numbers from each of 169 intervals. The intervals end where a kernel changes its algorithm. `hard_cases.json` keeps the worst inputs of each kernel.

Two scripts evaluate these inputs and a grid again, against 256-bit `mpmath`: `verify_ulp.py` for the elementary kernels and `audit_v020_binary_ulp.py` for the special kernels. They fail above the stated maximum. `tests/certified_hard_cases.rs` repeats the inputs in `cargo test`.

`sweep_statistics.c` searches the functions with two and three arguments. It draws 10<sup>7</sup> to 10<sup>8</sup> samples from each of 45 boxes.

`statistics_oracles.py` computes further values of the functions in `statistics` with 256-bit `mpmath`. They cover the worst samples of that search, subnormal and huge arguments, the neighbours of zeros and poles, and probabilities down to the smallest binary64 number. `tests/statistics_oracle.rs` compares them, and checks identities such as the duplication formula of the gamma function.

| Kernel | Inputs searched | Largest error | Stated maximum |
|----|----|----|----|
| `ln_certified`, `ln_reduced` | every positive number | 0.5001 | 0.501 |
| `ln1p_certified` | above -1, from 2<sup>-30</sup> in magnitude | 0.5001 | 0.501 |
| `exp_certified` | -745.13 to 709.78 | 0.5013 | 0.502 |
| `expm1_certified` | -39 to 709.78 | 0.5013 | 0.502 |
| `atan_certified` | 2<sup>-54</sup> to 1e18 | 0.5002 | 0.501 |
| `half_minus_atan_over_pi` | -1e18 to the largest number | 0.5003 | 0.501 |
| `log1mexp` | 2<sup>-1022</sup> to 708 | 0.5013 | 0.502 |
| `log_sinh_positive` | every positive number outside 0.85 to 0.92 | 0.5001 | 0.501 |
| `log_add_exp_certified` | -745 to 745 and 2<sup>-6</sup> | 0.5001 | 0.501 |
| `erf_certified` | 2<sup>-1022</sup> to 6 | 0.5043 | 0.505 |
| `erfc_certified` | -6.5 to 27.22 | 0.5108 | 0.511 |
| `erfcx_certified` | -26.6 to 1e150 | 0.5098 | 0.510 |
| `erfcx_deriv_certified` | -26.55 to 4.77e161 | 0.5020 | 0.503 |
| `erfcx_deriv` | 10 to 1e152 | 0.5092 | 0.510 |
| `lambert_w0_certified` | -1/e to the largest number | 0.5186 | 0.519 |
| `lambert_wm1_certified` | -1/e to the largest negative number | 0.5087 | 0.509 |
| `phi1_certified` | -1e300 to 716.35 | 0.5182 | 0.519 |
| `phi2_certified` | -1e150 to 722.9 | 0.5077 | 0.508 |
| `sinpi_certified` | 2<sup>-1074</sup> to 2<sup>52</sup> | 0.5106 | 0.511 |
| `cospi_certified` | 2<sup>-54</sup> to 2<sup>52</sup> | 0.5108 | 0.511 |
| `sinhc_pair_certified`, sinh(x)/x | 2<sup>-30</sup> to 717 | 0.5135 | 0.514 |
| `sinhc_pair_certified`, (x cosh(x) - sinh(x))/x<sup>3</sup> | 2<sup>-30</sup> to 723.6 | 0.5092 | 0.510 |
| `ln_gamma_certified` | -2<sup>52</sup> to 2.5e305 | 0.5050 | 0.506 |
| `normal_sf_certified`, `normal_cdf_certified` | -8.3 to 38.48 | 0.5107 | 0.511 |
| `normal_pdf_certified` | 2<sup>-60</sup> to 38.57 | 0.5011 | 0.502 |
| `normal_quantile_certified`, `normal_isf_certified` | every probability | 0.5076 | 0.508 |
| `ln_beta_certified` | a and b every positive number | 0.5000 | 0.501 |
| `beta_inc_certified` | a and b 2<sup>-20</sup> to 2<sup>27</sup> | 0.5010 | 0.501 |
| `student_t_sf_certified`, `student_t_cdf_certified` | nu 2<sup>-20</sup> to 2<sup>28</sup> | 0.5002 | 0.501 |
| `student_t_quantile_certified` | nu 2<sup>-20</sup> to 2<sup>28</sup> | 0.5019 | 0.502 |

Some results have no such figure:

- `log_sinh_positive` is zero at asinh(1), about 0.8814, and `log_add_exp_certified` can cancel to zero. Near a zero the relative error is not bounded.
- `erfcx_deriv` subtracts two terms below 10. Its relative error there is at most 2e-16 for negative arguments. For positive ones it grows with the argument, to about 2e-14 at 10. `erfcx_deriv_certified` has no such region.
- `log_sum_exp_certified` rounds several times and can be off by a few ULP.
- `ln_gamma_certified` has two zeros between any two poles below -2. There an absolute error of 2<sup>-63</sup> comes on top.
- `ln_beta_certified` is zero on a curve through (1, 1). There an absolute error of 2<sup>-70</sup> comes on top.

The constants come from two places. `kernel_tables_derive.py` computes the logarithm table and the polynomials of `erf`, `phi1`, `phi2`, `sinpi`, `cospi`, `sinhc_pair` and `ln_gamma`. It also computes the nodes and the weights of the quadrature in `beta_inc`. It records their relative errors in `kernel_tables.json`. `remez_certify.py` does the same for `exp`, `expm1` and `atan` in `certificates.json`. The rational function of `erfcx` has a relative error below 1.1e-18, and that of its derivative one below 2.3e-19. `erfcx_mobius_certify.py` derives both. The start value of the normal quantile takes the published coefficients of the algorithm AS 241. Their relative error, at most 1.7e-16, is in `kernel_tables.json` as well.

## Statistics functions beside other libraries

The functions of `statistics` were timed on one core of a Xeon Platinum 8358. A time is the median of 401 interleaved rounds of 1024 calls, in nanoseconds per call.

| Function | Arguments | `rgsafemath` | `libm` 0.2.16 | glibc 2.43 | `statrs` 0.19.1 |
|----|----|----|----|----|----|
| `ln_gamma_certified` | 0.01 to 8 | 37.4 | 18.8 | 34.4 | 25.8 |
| `ln_gamma_certified` | 8 to 1e6 | 31.0 | 16.5 | 31.1 | 24.5 |
| `ln_gamma_certified` | -30 to -0.01 | 76.3 | 56.0 | 71.6 | 38.4 |
| `normal_sf_certified` | -0.7 to 0.7 | 15.6 | 8.0 | 36.2 | 14.1 |
| `normal_sf_certified` | 0.7 to 8 | 138 | 31.3 | 79.0 | 21.3 |
| `normal_pdf_certified` | -8 to 8 | 21.7 | 13.8 | `--` | 7.1 |
| `normal_isf_certified` | 0.075 to 0.925 | 88.6 | `--` | `--` | 17.6 |
| `normal_isf_certified` | 1e-300 to 0.075 | 187 | `--` | `--` | 26.4 |
| `ln_beta_certified` | a and b 0.01 to 8 | 406 | 56.5 | `--` | 71.2 |
| `ln_beta_certified` | a 0.01 to 8, b 8 to 1e6 | 312 | 48.4 | `--` | 70.2 |
| `ln_beta_certified` | a and b 8 to 1e6 | 125 | 44.5 | `--` | 68.6 |
| `beta_inc_certified` | a and b 0.5 to 8 | 952 | `--` | `--` | 252 |
| `beta_inc_certified` | a and b 8 to 1000 | 5062 | `--` | `--` | 277 |
| `student_t_sf_certified` | t 0 to 8, nu 1 to 30 | 1544 | `--` | `--` | 278 |
| `student_t_sf_certified` | t 0 to 8, nu 30 to 1e4 | 4439 | `--` | `--` | 384 |
| `student_t_quantile_certified` | p 0.001 to 0.999, nu 1 to 30 | 1065 | `--` | `--` | 1057 |
| `student_t_quantile_certified` | p 0.001 to 0.999, nu 30 to 1e4 | 1025 | `--` | `--` | 1218 |

`libm` and glibc have no normal distribution. Their columns take `erfc(x / sqrt(2)) / 2`, and `exp(-x^2 / 2)` times a constant. For `ln_beta` the column of `libm` takes three values of `lgamma`. The arguments x of `beta_inc` lie between 0.01 and 0.99.

Most of the other implementations take less time, and round more often. This table has the largest error in ULP at the reference values in `tests/data/statistics.tsv`. The rows of the beta function and of the Student t distribution take the values with parameters from 0.1 to 1e6 and a result of at least 1e-300, or 1e-6 for the logarithm:

| Function | `rgsafemath` | `libm` 0.2.16 | glibc 2.43 | `statrs` 0.19.1 |
|----|----|----|----|----|
| `ln_gamma_certified`, positive arguments | 0.50 | 1.06 | 0.50 | 2.8e16 |
| `normal_sf_certified` | 0.50 | 1428 | 1428 | 7.5e5 |
| `normal_pdf_certified` | 0.50 | 428 | `--` | 429 |
| `normal_isf_certified` | 0.50 | `--` | `--` | 2.37 |
| `ln_beta_certified` | 0.50 | 7.4e4 | `--` | 1.9e5 |
| `beta_inc_certified`, lower tail | 0.50 | `--` | `--` | 1.3e6 |
| `student_t_sf_certified` | 0.50 | `--` | `--` | 8.1e15 |
| `student_t_quantile_certified` | 0.50 | `--` | `--` | `--` |

The large error of `ln_gamma` in `statrs` lies beside the zeros at 1 and 2. The density, and the tail in `libm` and glibc, lose digits to the rounding of `x^2 / 2` and `x / sqrt(2)`, which counts more the larger `x` is. The three logarithms of `ln_beta` cancel for large parameters. In `statrs` the largest error of the Student t distribution is at t = 1e160, where the square of t overflows. Its quantile has no figure, because it stops with a panic at some of these values.

## Polyglot API parity

Rust (`rgsafemath_core`), C11 (`rgsafemath.h`), C++20 (`rgsafemath.hpp` with `std::span` overloads), and Python (`rgsafemath` with PEP 561 stubs and GIL-releasing kernels) export every family of this table. The functions of `statistics` and the Cholesky factor are in Rust, C11 and C++20. The Simpson rule is in Rust. Fortran 2008 (`rgsafemath.f90`) uses the same names where bound. A cell of `--` marks kernels not wrapped in Fortran.

| Family | Rust | C11 | C++20 | Fortran 2008 | Python |
|----|----|----|----|----|----|
| EFT | `sum2`, `dot2` | `rgsafemath_sum2` | `span` `sum2` | `sum2` | `sum2` |
| SIMD slice | `erfcx_certified_slice` | `rgsafemath_erfcx_slice` | `span` `erfcx_certified_slice` | `erfcx_certified_slice` | `erfcx_certified_slice` |
| Derivative | `erfcx_deriv_certified` | `rgsafemath_erfcx_deriv_certified` | `erfcx_deriv_certified` | `erfcx_deriv_certified` | `erfcx_deriv_certified` |
| Derivative slice | `erfcx_deriv_certified_slice` | `rgsafemath_erfcx_deriv_certified_slice` | `span` `erfcx_deriv_certified_slice` | `erfcx_deriv_certified_slice` | `erfcx_deriv_certified_slice` |
| Derivative from the value | `erfcx_deriv_slice` | `rgsafemath_erfcx_deriv_slice` | `span` `erfcx_deriv_slice` | `erfcx_deriv_slice` | `erfcx_deriv_slice` |
| sincospi slice | `sincospi_certified_slice` | `rgsafemath_sincospi_slice` | `span` `sincospi_certified_slice` | `sincospi_certified_slice` | `sincospi_certified_slice` |
| ReproAcc | `repro_sum` | `rgsafemath_repro_sum` | `span` `repro_sum` | `repro_sum` | `repro_sum` |
| Ozaki-II | `ozaki2_gemm` | `rgsafemath_ozaki2_gemm` | `ozaki2_gemm` | `ozaki2_dot` | `ozaki2_gemm` |
| Quadratic | `solve_quadratic_real` | `rgsafemath_solve_quadratic_real` | `solve_quadratic_real` | `solve_quadratic_real` | `solve_quadratic_real` |
| Angle | `angle_rad` | `rgsafemath_angle_rad` | `span` `angle_rad` | `--` | `angle_rad` |
| Welford | `welford_stats` | `rgsafemath_welford_variance_pop` | `span` `welford_variance_pop` | `--` | `welford_stats` |
| Ruiz | `ruiz_equilibrate` | `rgsafemath_ruiz_equilibrate` | `span` `ruiz_equilibrate` | `--` | `ruiz_equilibrate` |
| MGS2 | `mgs2_reorthogonalize` | `rgsafemath_mgs2_reorthogonalize` | `span` `mgs2_reorthogonalize` | `--` | `mgs2_reorthogonalize` |

## Module summary

- `rgsafemath_core::eft`: `two_sum`, `fast_two_sum`, `two_prod`, `two_prod_fma`. Also `exact_fma_ro`, `Sum2`, `Neumaier`, `sum2`, `dot2`, `sum_k`, `dot_k`. Matrix EFTs: `gemv_dot2`, `gemv_dot2_colmajor`, `gemm_dot2`, `gemm_dot2_colmajor`, and `csr_dot2_residual`. Runtime sentinel: `verify_no_fp_contraction`.
- `rgsafemath_core::ozaki`: `OzakiMode`, `OzakiGemm`, `ozaki2_gemm`, `ozaki2_gemm_colmajor`, `ozaki2_gemm_into`, `ozaki2_gemm_into_colmajor`, `ozaki2_dot`, `gram_upper_u64`, `gram_upper_f64`, `gram_upper_f64_simd`, `gram_upper_ozaki_ii`, `u64_values_fit_f64`.
- `rgsafemath_core::elem`: `ln_reduced`, `ln_certified`, `ln_certified_slice`, `ln_fast`, `ln_fast_slice`, `ln1p_certified`, `exp_certified`, `exp_certified_slice`, `expm1_certified`, `atan_certified`, `half_minus_atan_over_pi`, `one_minus_sum`.
- `rgsafemath_core::special`: `erfcx_certified` and `erfcx_certified_slice`. Its derivative: `erfcx_deriv_certified` and `erfcx_deriv_certified_slice`. From the value at hand: `erfcx_deriv` and `erfcx_deriv_slice`. Error functions: `erfc_certified` and `erf_certified`. Lambert W: `lambert_w0_certified` and `lambert_wm1_certified`. Exponential integrators: `phi1_certified` and `phi1_certified_slice`. Also `phi2_certified` and `phi2_certified_slice`. Trig: `sinpi_certified` and `sinpi_certified_slice`. Cosine: `cospi_certified` and `cospi_certified_slice`. Paired trig: `sincospi_certified` and `sincospi_certified_slice`. Hyperbolic and log-space: `sinhc_pair_certified`, `log_add_exp_certified`. Also `log_sum_exp_certified`.
- `rgsafemath_core::statistics`: `ln_gamma_certified`. Normal distribution: `normal_cdf_certified`, `normal_sf_certified`, `normal_pdf_certified`. Its inverses: `normal_quantile_certified` and `normal_isf_certified`. Beta function: `ln_beta_certified` and `beta_inc_certified`. Student t distribution: `student_t_sf_certified`, `student_t_cdf_certified`, `student_t_quantile_certified`.
- `rgsafemath_core::simpson`: `simpson_weights_certified`, `simpson_sum_certified`.
- `rgsafemath_core::frameops`: reductions of frames, which are slices of coordinate rows. Compensated: `frame_sum`, `frame_mean`, `frame_centroid`, `frame_covariance`, `frame_centered_covariance`, `frame_kinetic`. Correctly rounded: `frame_exact_sum`, `frame_exact_mean`, `frame_exact_centroid`, `frame_exact_covariance`, `frame_exact_kinetic`, `frame_exact_sqdist`. Two frames: `frame_rmsd`, `frame_rotate`, `frame_kabsch_rotation`, `frame_singular_values`.
- `rgsafemath_core::batchgeom`: squared distances and wraps of many rows. Open cell: `open_dist2_many` and `open_pair_distances`. Orthorhombic cell: `dist2_ortho_many`, `dist2_ortho_pairs`, `wrap_ortho_many`. General cell: `dist2_wrap_many`, `dist2_wrap_pairs`, `wrap_many`.
- `rgsafemath_core::spd`: `SpdFactor`, `SpdFactorError`, `StorageOrder`, `proves_positive_definite`.
- `rgsafemath_core::cert`: `gamma`, `ErrorClass`, `Interval`. Oracles: `exact_sum_f64` and `exact_dot_f64`. Finite `Interval` ops move \<= 1 ULP outward: `+`, `-`, `*`, `div_scalar`. Dependency-aware `square()` obeys the same 1 ULP bound. `Interval::widen` turns the rounded result of one operation into an enclosure. A zero becomes `[0, 5e-324]` and an infinity `[f64::MAX, inf]`. `Interval::point` is for a value that is exact. AVX-512F embedded rounding runs when compiled in with `portable` off. All other builds, including `no_std`, use the portable residual path.
- `rgsafemath_core::exact`: `gemm_exact_residual`, `gemm_exact_residual_colmajor`, `DenseResidualError`.
- `rgsafemath_core::goal_cert`: `goal_cert_gp_posterior`, `goal_cert_gp_posterior_colmajor`, `goal_cert_pcg_refine`, `goal_cert_pcg_refine_colmajor`, `GoalCertResult`, `GoalCertGpBounds`, `GoalCertRefineResult`, `GoalCertError`.
- `rgsafemath_core::centered_crt`: `CenterMode` and `ExactGemmSelect`. Integer CRT: `centered_crt_gemm_i64` and `centered_crt_recommended_mode`. Dispatch: `exact_gemm_dispatch`, `exact_gemm_dispatch_colmajor`, and `output_lattice_exact_gemm`. Both dispatch functions have an `_into` form that writes to a given slice. Residues: `output_lattice_pack_residues`, `output_lattice_mod_add_inplace`. Finalize: `output_lattice_finalize_from_residues`.
- `rgsafemath_core::tuned_profiles`: `CpuTunedProfile`, `GpuTunedProfile`, `default_cpu_profile`, `ZEN5_AVX512_PROFILE`, `X86_AVX2_PROFILE`, `ARM_NEON_PROFILE`, `PORTABLE_PROFILE`, `RTX5070_SM120_PROFILE`, `A100_SM80_PROFILE`.
- `rgsafemath_core::ordered`: opt-in `OrderedF64`, `OrderedOp`, `OrderedError` (logical-position balanced-tree reductions with RGO1 wire format).
- `rgsafemath_core::repro`: 552-byte `no_std`, `#[repr(C)]` `ReproAcc`. It is a signed radix-2<sup>32</sup> superaccumulator. Canonical quiet NaN is `0x7ff8_0000_0000_0000`. `repro_sum` is reproducible finite summation: one nearest-even rounding. It is invariant under permutation and partition. `repro_dot` rounds the exact dot once, to nearest even. It is not the 552-byte `repro_sum` partition. A compensated sum with a bound for its error decides most sums and dot products. The accumulators add up the others. There, ordinary products call `two_prod_fma` and then `ReproAcc` (hardware FMA under `std`, Veltkamp-Dekker `two_prod` under `no_std`). Products outside `[54, 2046]` use a lazy exact base-2<sup>-2148</sup> accumulator. The band includes subnormals, underflow, overflow, and cancellation. Under `no_std` the fast band is tighter. Biased operand exponents run from 1 through 2018. A rounded product exponent must stay below 2044. Both paths finish with one nearest-even rounding. Any NaN is the canonical quiet NaN. On AVX-512F hosts, `ReproAcc::add_slice` runs an adaptive 2-limb vector pass. That handles same-limb streams with signed-mantissa lanes. Mixed-exponent streams (`std`, \>= 2048 values left) use 4096 buckets. That bucket pass matches Neal's `xsum_large` parity. Receipt `benchmarks/results/xsum_parity_9950x.json` logs the 2026-12-18 run. Host: Ryzen 9 9950X, `N = 1000000`, one thread, best of 15, Slurm job 49952. All five distributions report `bit_exact` true. The fast path beats both `xsum_large` and `xsum_small` on every distribution. Versus `xsum_large`: `uniform_0_1` 0.1123 ms vs 0.9064 ms (8.07x). `narrow_signed` is 0.1137 ms vs 0.6091 ms (5.36x). `wide_mixed_exp_500` is 0.4333 ms vs 0.4357 ms. `wide_mixed_exp_1000` is 0.4496 ms vs 0.4550 ms. `adversarial_cancel` is 0.4921 ms vs 0.4983 ms. Matching `xsum_small` times are 1.2144, 1.1987, 1.3922, 1.3721, and 1.5239 ms. That yields 3.05x-10.81x over `xsum_small`.
- `rgsafemath_core::half`: IEEE-754 `f16` (`binary16`) and `bf16` (`bfloat16`). Covers conversions, compensated sums, and reproducible reductions. Sums: `sum_f16_certified`, `sum_bf16_certified`, `repro_sum_f16`. Also `repro_sum_bf16`, `dot_f16_certified`, and `dot_bf16_certified`. Matrices: `gemm_f16_certified` and `gemm_bf16_certified`.
- `rgsafemath_core::siam`: Kahan & SIAM safety primitives (256-bit MPFR audit). Scalars: `solve_quadratic_real`, `kahan_triangle_area`, `log1mexp`. Also `log_sinh_positive`, `asinc_certified`, `robust_complex_div`. Angles: `angle_rad`, `acute_angle_rad`, and `subspace_angles_rad`. Stats: `WelfordState`, `welford_stats`, and `chan_merge`. Polynomials: `comp_horner` and `comp_clenshaw`. The bound of `comp_clenshaw` includes underflow. Norms and scaling: `blue_norm2` (AVX-512F/AVX2+FMA with Blue fallback), `blue_norm2_rows`, `dot2_rows`, `ruiz_equilibrate`, and `ruiz_equilibrate_colmajor`. Orthogonalization: `safe_givens` and `mgs2_reorthogonalize`. Exact sums: `fast_acc_sum`, `exact_sum_sign`, and `fab_sum`.
- Multi-vendor `Q16.112` CRT engines (Layer 7 audit, v0.5.1 provenance, `integrations/gpu_ozaki/` & `integrations/gpridge/`): CUDA `IMMA`, HIP `MFMA`, Intel AMX (`_tile_dpbssd`), AMD Zen 5 VNNI (`_mm512_dpbusd_epi32`), Cauchy-Schwarz $`L_2`$ scaling, Kahan guards, and GPU-resident blocked Cholesky. See for the full 8-architecture benchmark table and hardware instruction matrix.

## Systems, HPC, Google Highway, Eigen3, and ML graph benchmarks (v0.4.0)

Measured on AMD Ryzen 9 9950X (OpenMPI 5 + UCX, GNU MPFR-106, Google Highway `AVX3_ZEN4`, Eigen 3, LLVM 21 + ClangEnzyme, Cap'n Proto 1.4, PyTorch 2.15, JAX 0.12):

| Benchmark | Configuration | Result | Reference / Verification |
|----|----|----|----|
| `repro_sum` (AVX-512F SIMD) | N=65,536 | 32.70 us (2.00 Gelem/s) | Faster than plain 53-bit sum (36.49 us); bit-exact |
| `ozaki2_gemm` (6x21-bit AVX-512F) | n=64 / n=128 | 341.6 us / 1.65 ms (131x vs MPFR-106) | max<sub>diff</sub> = 0 vs MPFR-106 |
| `erfcx_certified_slice` (AVX-512F / Hwy) | N=1,024 | 6.6 / 9.2 ns per value | Same bits |
| `exp_certified_slice` (AVX-512F / Hwy) | N=1,024 | 0.57 / 1.0 ns per value | Same bits |
| `phi1_certified_slice` (AVX-512F / Hwy) | N=1,024 | 0.31 / 0.29 ns per value | Same bits |
| `log_sum_exp_certified` (AVX-512F / Hwy) | N=1,024 | 2.1 / 1.9 ns per term | Same bits |
| `Eigen<dd64>` GEMM | n=128 | 13.06 ms (16.5x vs MPFR-106) | max<sub>diff</sub> = 0 vs MPFR-106 |
| Hilbert LU (`Eigen<dd64>`) | n=12, 14, 16 | 4.28e-17, 2.55e-14, 1.41e-10 | `Eigen<double>` fails (0.21–16.1) |
| `ReproAcc` `MPI_Op` scaling | N=16.8M, P=1..16 | 66.65 ms -\> 9.59 ms (6.95x) | Bit-exact `0x420861d10850d382` |
| `LD_PRELOAD` PMPI drop-in | P=1..16 | Exact pi (`0x400921fb54442d18`) | Plain binary gives 4.0 (27% err) |
| Direct UCX UCP (Tag + AM) | N=4.19M, P=1..16 | 3.585 ms AM at P=16 (\< MPI) | Bit-exact across all 3 transports |
| Cap'n Proto `ReproAccFrame` | 576 B wire | 161.5 ns / merge | Order-invariant 4-worker merge |
| Enzyme AD `d/dx erfcx(1e6)` | fwd & rev | 0.51 ULP at most | Naive AD rel err 4.56e-5 |
| JAX XLA FFI `sum2` (`jit`) | N=65,536 | 9.83 us (1.09x vs `jnp.sum`) | Bit-exact with `torch.compile` |

The rows of `erfcx`, `exp`, `phi1`, `log_sum_exp` and Enzyme are from v0.11.0. The first time comes from the table of the slices above. The second one is the median of three runs of the Highway test with GCC 16.2. The arguments lie in the range that the vector code covers. The `repro_sum` row is the v0.4.0 AVX-512F measurement at `N = 65536`. It is not the single-pass 4096-bucket comparison against Neal's `xsum_large`. That comparison is `benchmarks/results/xsum_parity_9950x.json`.

## Exact GEMM, centered CRT, and goal certificates

`exact_gemm_dispatch` rounds finite `A*B` once, to nearest even. Five selectors share that exact binary64 result. `BoundedLimb` is the dense engine, and `SparsePanel` is the packed one. See for how they add. `Auto` takes the way with the lowest expected time. For most products it is a sum with about twice the working precision, whose rounding is certified. An engine then computes only the outputs without a certificate. The last two selectors are `OutputLatticeCrt` and `OutputLatticeLowByte`. C `rgsafemath_exact_gemm` uses codes 0 through 4. Code 1 is `RGSAFEMATH_EXACT_GEMM_BOUNDED_LIMBS`. Code 4 is `RGSAFEMATH_EXACT_GEMM_SPARSE_PANEL`. Codes 2 and 3 are the output-lattice CRT, without and with the mod-256 channel. Python names are `auto`, `bounded_limbs`, `sparse_panel`, `output_lattice_crt`, and `output_lattice_sparse_low_byte`. `centered_crt_gemm_i64` is not one of those codes. `residue_gemm_mod_u8` is the VNNI residue microkernel. `integrations/autotune/` is an offline Kernel Tuner sweep. A tile is timed only after its oracle passes. Any deliberately lossy kernel must be rejected. `emit_profiles.py` writes `tuned_profiles`. `benchmarks/results/autotune_cpu_9950x.json` is the Ryzen 9 9950X AVX-512F sweep (`avx512f` true, lossy control rejected). At the largest length, `sum2` is 6.18x and `dot2` is 2.29x vs the untuned tile. The verified CPU `ozaki2_crt` tile (`m = n = 96`, `k = 256`, `s = 14`) is 1.38x. `ZEN5_AVX512_PROFILE` is that measurement (`sum2` unroll 32 / prefetch 256, `dot2` unroll 32 / prefetch 128, Ozaki `MR = 6`, `NR = 16`, `KC = 256`). `benchmarks/results/autotune_gpu_rtx5070.json` is the RTX 5070 (`sm_120`) Kernel Tuner sweep (lossy negative control rejected). The Ozaki-II CRT GPU kernel (`s = 14`, `128x128x256`) has 81 verified profiles. The winning tile is `(BLOCK_M = 32, BLOCK_N = 32, K_CHUNK = 128, CRT_UNROLL = 4)` at `0.724 ms`. The GPU `ReproAcc` 67-limb reduction (`N = 65536`) has 24 verified profiles. The winning config is `(BLOCK_SIZE = 512, ITEMS_PER_THREAD = 4, STAGE_STRATEGY = 0)` at `0.0487 ms`, bit-exact with CPU `repro_sum`. `RTX5070_SM120_PROFILE` in `tuned_profiles.rs` stores both winning configs. `X86_AVX2_PROFILE` stays a conservative AVX2 tile. `benchmarks/results/exact_gemm_9950x.json` is the Ryzen 9 9950X receipt (`bit_exact` true on every engine). With `std` and more than 16 outputs, `ExactGemmSelect::Auto` asks the process-wide `BayesianDispatcher` (`DispatchPolicy::BayesianLcb`, default `beta` 0.25). Its first choice follows from the expected times. Later ones also use the times that it has measured. `output_lattice_exact_gemm` asks it as well, and also returns the plan of the output lattice.

The receipt has these times in ms, for one core and as medians of seven calls:

| Product | bounded<sub>limbs</sub> | sparse<sub>panel</sub> | auto | gemm<sub>exactresidual</sub> | output<sub>latticecrt</sub> |
|----|----|----|----|----|----|
| dense, 96x768x96 | 2.20 | 3.66 | 2.48 | 2.28 | 12.5 |
| half dense, 96x768x96 | 1.29 | 1.30 | 1.56 | 1.31 | 9.19 |
| sparse, 96x96x96 | 0.197 | 0.191 | 0.223 | 0.201 | 5.60 |

`benchmarks/bench_compare.c` times 451 products with v0.10.1 and v0.11.0. They have up to 4096 rows, columns, or inner indices, and lattices of up to 1102 bits. The table has the geometric mean of the speedups, then the smallest one.

| CPU, threads | bounded<sub>limbs</sub> | sparse<sub>panel</sub> | gemm<sub>exactresidual</sub> |
|----|----|----|----|
| Ryzen 9 9950X, 1 | 5.27 (0.90) | 2.92 (0.94) | 3.20 (0.91) |
| Xeon Gold 6248R, 1 | 4.57 (0.78) | 2.90 (0.97) | 3.00 (1.03) |
| EPYC 7713, 1 | 4.76 (0.89) | 2.91 (0.97) | 3.13 (1.03) |
| Xeon Gold 6248R, 8 | 4.76 (1.14) | 3.13 (1.09) | 3.20 (1.06) |
| EPYC 7713, 8 | 5.64 (1.16) | 3.33 (0.87) | 3.55 (0.89) |

No output differs between the versions. The tiles that got slower take 2 to 11 us on one thread. With `auto`, the first products of a process are 19 to 28 times as fast. The receipts list these tiles, the choice of the engine, and the threads.

The context of the dispatcher contains the L2 size. A short probe reads it from sysfs. `HardwareTopology::detect` describes the whole machine. It loads `libhwloc` with `dlopen` and reads counts with `hwloc_get_type_depth` and `hwloc_get_nbobjs_by_depth`. Cache sizes come from sysfs. The fallback uses sysfs plus `available_parallelism`. On `no_std` or probe failure, `compile_time_default` runs. That reports `TopologySource::CompileTime`. `runtime_cpu_profile` picks Zen 5 AVX-512, AVX2, NEON, or portable tiles. Selection follows the detected ISA. C11 exposes `rgsafemath_hardware_topology` for topology snapshots. Its `source` is 0 compile time, 1 sysfs, or 2 hwloc. Its `simd_flags` bits are 0 avx512f, 1 avx512vnni, 2 avx2, 3 fma, 4 neon, and 5 simd128. C11 also exposes `rgsafemath_dispatcher_reset`. `rgsafemath_dispatcher_set_policy` takes 0 analytical or 1 Bayesian LCB. Code 2 selects Thompson sampling with seed `0x5A17C0DE`. Non-finite or negative `beta` is rejected. Python exposes `hardware_topology`, `dispatcher_stats`, `dispatcher_reset`. `dispatcher_set_policy` accepts `analytical` or `analytical_only`. It also accepts `bayesian_lcb`, `lcb`, or `thompson` (`beta` defaults to 0.25). Policies are `AnalyticalOnly`, `BayesianLcb`, and `Thompson`. Arms are `BoundedLimb`, `SparsePanel`, `OutputLatticeCrt`, and `OutputLatticeLowByte`.

`centered_crt_gemm_i64` returns one exact integer product. The six modes are `Zero`, `Fp32`, `Fp64`, `Mean`, `MeanFp32`, and `MeanFp64`. They change the proved radius, not the integer. `centered_crt_recommended_mode` picks the cheapest mode. The C ABI splits each i128 into `out_hi` and `out_lo`. Python returns a Python int, or an object array, plus the pass count.

`output_lattice_pack_residues` packs channel-major uint8 residues. `output_lattice_mod_add_inplace` adds them modulo an odd lattice modulus. Modulus 256 is wrapping byte addition. `output_lattice_finalize_from_residues` rounds once, to nearest even. `rgsafemath_mpi_reduce_output_lattice_residues` reduces those bytes. The `MPI_Op` is commutative. The root rounds only after that reduction. Garner reconstruction stays inside the finalize step.

`goal_cert_gp_posterior` returns outward-rounded Loewner intervals. The intervals cover the mean and the variance. It certifies an approximate solve of SPD `K >` diag(noise<sub>floor</sub>) \> 0=. A coarse Ozaki-II Cholesky factor is one allowed preconditioner. It does not have to be a factor of `K`. The residual is `gemm_exact_residual`. A residual that underflowed to zero still widens the interval. Grams and quadratic forms use `repro_dot`. The Python result stays a 5-tuple. `goal_cert_unfinished_queries` lists columns past `(tau_mu, tau_var)`. `goal_cert_pcg_refine` runs selective PCG on those columns under the same rule. Column 0 stays active only while a mean half-width still misses `tau_mu`. The C ABI can write an optional unfinished mask. A non-positive coarse pivot returns `RGSAFEMATH_ERR_PIVOT` and does not run PCG. `benchmarks/results/interval_tight_9950x.json` logs 82064 exact rational cases. All pass on Ryzen 9 9950X across 5 builds. Builds cover AVX-512F embedded rounding, plus portable and `no_std` Dekker. They also cover portable and `no_std` FMA residual intrinsics. `benchmarks/results/gpridge_e2e_rtx5070.json` logs `N = 1040`, `2048`, `4096`. `benchmarks/results/gpridge_e2e_n8192_rtx5070.json` logs `N = 8192`. Both are DD-verified RTX 5070 (`sm_120`, CUDA 13.4, 14 RHS) end-to-end runs. Baselines are cuSOLVER FP64 and RIKEN GEMMul8. They are separate from the older factor-only 3.17x–3.53x figure. All 52 method rows return `info` 0 and `mean_err_within_half` true, including `goal_cert_s8` at every size. Certified Cauchy-Schwarz scaling tightened Q16.112 `s = 12` `max_mean_err` to `5.864e-13`, `2.022e-13`, `7.371e-12`, and `1.157e-12`. Against the previous `N = 1040`, `2048`, and `4096` receipt (`2.865e-11`, `1.322e-11`, `6.325e-10`) that is 49x-86x. At `N = 8192`, Q16.112 `s = 14` is 167.360 ms with `max_mean_err` `1.575e-15`, against GEMMul8 `s = 14` fast 189.884 ms (`1.131e-14`) and accurate 197.231 ms (`1.270e-14`), and 2.76x faster than cuSOLVER FP64 at 461.251 ms. At `N = 8192`, `goal_cert_crt_pcg` takes 161.415 ms. It beats Q16.112 `s = 14` and every GEMMul8 setting. The fastest GEMMul8 row is `s = 12` fast at 175.232 ms. At `N = 4096` those four end-to-end times are 38.501 ms (Q16.112 `s = 14`), 71.357 ms (cuSOLVER FP64), 40.739 ms (GEMMul8 `s = 14` fast), and 42.353 ms (goal-certified CRT PCG).

`integrations/gpu_ozaki/rgsafemath_nvrtc_jit.hpp` (`rgsm::nvrtc_jit`) JIT-specializes Q16.112 panel quantize, the Q16.112 CRT epilogue, and the 67-limb `ReproAcc` row sum. `NvrtcJit` caches PTX in a process map and on disk under `$XDG_CACHE_HOME/rgsafemath/nvrtc_ptx` (or `/tmp/rgsafemath_nvrtc_cache`). `FetchMode::PreferCache` reuses either cache; `ForceNvrtc` compiles again. `GpuBayesianBandit` has 18 arms (block 128/256/512, items 4/8/16, stage 0/1). The context is `[1, ln(1+rows), ln(1+width), ln(1+rows*width)]`. The reward is `ln(elapsed_ms * 1e6)`. `select` is linear lower confidence bound with `beta = 1`. `benchmarks/results/gpu_nvrtc_cub_rtx5070.json` logs the RTX 5070 NVRTC runs. Warm quantize is 1.83x-1.89x faster than AOT at `s = 8, 10, 12, 14`. The CRT epilogue is 1.09x-1.16x faster than AOT, with 0 mismatches. Bandit `speedup_vs_default` is 1.87161725, 2.67281104, and 3.49229811 on `(1, 1000000)`, `(256, 4096)`, and `(4096, 256)`. CUB `cub::DeviceReduce::Sum` was tested with `gpu_to_gpu` determinism. Specifically, `cuda::execution::determinism::gpu_to_gpu` fails cancellation. It fails adversarial cancellation at `n = 100000`, `1000000`, and `10000000`. CUB returns `0x0000000000000000` with `cub_max_abs_err` `1e+16`. GPU `ReproAcc` stays at 0 ULP and order-invariant on every input.

`default_cpu_profile` reads compile-time target features, not CPUID. It selects `ZEN5_AVX512_PROFILE`, `X86_AVX2_PROFILE`, `ARM_NEON_PROFILE`, or `PORTABLE_PROFILE`. `sum2` and `dot2` keep their existing SIMD lane widths. A wider recorded tile only raises the short-vector floor and Ozaki padding. `RTX5070_SM120_PROFILE` stores the measured `autotune_gpu_rtx5070.json` winners. `A100_SM80_PROFILE` is the `sm_80` architectural default.

JAX row batches use `axis`, `keepdims`, `jit`, nested `vmap`, and `grad`. `mode`"repro"= and `mode`"accurate"= require strict `float64`. The CPU shared library is `integrations/jax_ffi/rgsafemath_jax_ffi.cpp`. It is not a default CMake or Meson target. JAX CUDA handlers live in `integrations/jax_ffi/rgsafemath_jax_cuda_ffi.cu`. Buffers stay device-resident float64, on the XLA platform stream. That unit does not stage through the host and does not call `cudaMemcpy`. PyTorch refuses a device with no native kernel via `DeviceContractError`. CUDA loads `librgsafemath_cuda_ops.so` through `register_cuda_ops`. CPU tensors use DLPack into the same Rust kernels.

## Correctly rounded dense residual

Use `gemm_exact_residual(A, B, C)` in Python or C++20. In C, call `rgsafemath_gemm_exact_residual`. It returns the nearest-even binary64 value of exact `C - A @ B`. This is a separate, opt-in CPU operation. `DeferredDense` takes a dot product for every output. It leaves a product to the packed engine if that should save 30 percent of the time. `SparseOuter` is the packed engine, which keeps only the nonzero entries. `Auto` takes the engine with the lower expected time. In contrast, `C - gemm_dot2(A, B)` rounds the product before subtracting. That intermediate rounding can lose the residual entirely.

The matrices have shapes `(m, k)`, `(k, n)`, and `(m, n)` respectively. Python converts inputs to finite binary64 and returns a new array. The C ABI accepts row-major binary64 and disallows overlap between its output and any input. Nonfinite inputs are rejected. An exact zero is positive zero. Final underflow and overflow round to nearest-even.

## Logical-order binary64 values (opt-in)

Order-independent `ReproAcc` / `repro_sum` remains the default reduction. Use opt-in `OrderedF64` only when explicit operand pairing order matters.

`OrderedF64` represents a partial reduction over a fixed logical index range. Use the same stream identifier, length, and operator in each language. Give every value its stable logical index, not its local arrival position. Ordinary `push` accepts binary64, and `push_bits` avoids input conversion. `push_span_bits` accepts a contiguous bit range efficiently. Partial states can be merged or transported in the little-endian RGO1 format.

Each node in the left-before-right balanced tree rounds once, nearest-even. Thus `sum` is not one exact sum rounded once. Likewise, `difference` is not a left fold. Logical indices fix pairing across insertion order, workers, or grouping. Duplicate indices, incomplete states, and incompatible streams error. NaNs are canonical. Signed zero and infinity follow the documented binary64 node rules. Finalizing a plain float discards ordering metadata.

The little-endian RGO1 buffer is that partial state across Python, the C++20 RAII wrapper (`rgsafemath::OrderedF64`), and the C ABI (`rgsafemath_ordered_*`). Each tree node rounds once, nearest even. That is not `repro_sum`, which rounds one exact sum. The three languages are backed by the same Rust engine. No BLAS, JAX, device execution, or compiler rewrite is involved here.

## Certified symmetric generalized eigenpairs and SPD refinement

The `eig_cert` module refines symmetric pencils `A x = lam B x`. `B` is symmetric positive definite. There is no binary64 Householder reduction. A column residual `r = (A - lam B) x` is an exact triple product. It is held in a 100-limb superaccumulator (base `3 * (-1074)`). Each product is split into 53-bit chunks, added with no intermediate rounding, and rounded once, nearest even. This is not `ReproAcc` and not `two_prod_fma`.

- `sym_gev_exact_residual` and `sym_gev_exact_residual_colmajor` (C11 `rgsafemath_sym_gev_exact_residual` and `_cm`): `R = A X - B X diag(lambda)` for row-major or column-major `X`.
- `sym_gev_exact_rayleigh` (C11 `rgsafemath_sym_gev_exact_rayleigh`): `(lambda, x^T A x, x^T B x)`. The quotient rounds once after the two exact forms.
- `sym_gev_b_orthonormalize_colmajor` (C11 `rgsafemath_sym_gev_b_orthonormalize_cm`, Fortran `sym_gev_b_orthonormalize`): two-pass modified Gram-Schmidt in the exact `B`-inner product.
- `sym_gev_subset_refine` and `sym_gev_subset_refine_colmajor` share one step. C11 is `rgsafemath_sym_gev_subset_refine_cm`. Fortran is `sym_gev_subset_refine`. Python is `sym_gev_subset_refine`. The step is an equilibrated bordered Newton update. Factorization is symmetric Bunch-Kaufman `LDL^T`. The kernel is `no_std + alloc` and uses no external BLAS.
- `sym_gev_subset_refine_block2_colmajor` uses the same bordered Newton step. `B` is `blkdiag(S11, S11)` with `n = 2 * nb`. C11 is `rgsafemath_sym_gev_subset_refine_block2_cm`. Fortran is `sym_gev_subset_refine_block2`. Python is `sym_gev_subset_refine_block2`. `l11_cm` is the column-major Cholesky factor of `D_s S11 D_s`. The full overlap is not allocated. A dense pivot panel uses a contiguous axpy. A full Newton step can reuse its `LDL^T` factor. Reuse applies when `lambda` stays within `1e-8`. The relative residual must also stay within `1e-8`.
- `ogita_aishima_sygev_refine` is full-spectrum Ogita-Aishima `RefSyGev`. `ogita_aishima_sygev_refine_colmajor` is the column-major form. C11 is `rgsafemath_ogita_aishima_sygev_refine_cm`. Projected products use `gemm_exact_residual`.
- `spd_solve_refine` and `spd_solve_refine_colmajor` refine `A X = B`. C11 is `rgsafemath_spd_solve_refine_cm`. The solver is equilibrated SPD Cholesky plus `gemm_exact_residual`. Every inner product in the factor is rounded once.

`GevRefineReport` is `iters_used`, `max_rel_residual`, `max_b_orth_err`, `weyl_eig_bounds` (`||r_k||_{B^{-1}}`), `kato_temple_bounds`, and `converged`. `ExactGevError` is `Shape`, `NonFinite`, `NonPositiveOverlap`, `PivotBreakdown`, or `NotConverged` (a zero bordered symmetric pivot). C++20 adds pointer and `std::span` overloads of the `_cm` entry points. Fortran 2008 (`use rgsafemath`) passes column-major arrays. Python takes row-major NumPy arrays and returns the same report fields.

## Optional binary128 path

The encoding is one sign bit, a 15-bit exponent, and a 113-bit significand. Platform `long double` is binary128 on aarch64 Linux. On x86<sub>64</sub>, `long double` is the 80-bit extended format. The stored binary128 value is this two-limb encoding on every platform. An invalid operation returns the positive canonical quiet NaN. Its bits are `0x7fff8000000000000000000000000000`. IEEE 754 leaves the sign of that NaN unspecified. libquadmath returns a negative canonical quiet NaN for the same operation. A NaN operand is returned with the quiet bit set. Its sign and payload stay as they were. The first NaN in operand order wins. Reductions keep the earliest NaN of their input in the same way. AVX2, AVX-512, and NEON add finite normals of either sign in registers. SSE2 loads and stores each value and adds finite normals with the scalar add. On x86<sub>64</sub>, a finite normal product stays in an SSE2, AVX2, or AVX-512 register. A subnormal product or a special input uses the scalar multiply for that lane. A fused addend more than 130 binades from the product stays in those registers. A closer addend, an opposite-sign tie, or a special uses the scalar kernel. AVX-512 square root shares the scalar triple-double residual across eight lanes. The other tiers call that scalar root. A short subnormal is normalized in registers before the odd shift. A root near an integer boundary is repaired from the exact square. Division takes one hardware quotient of the normalized significands. One rounding step finishes that quotient. The reproducible product keeps an exact 384-bit window and rounds once. A reproducible product whose exponents fit in one 384-bit window adds those exact products with AVX-512 IFMA on x86<sub>64</sub>. The rounded bits match the scalar window. A wide nonnegative reproducible dot whose largest product is at least 2<sup>16384</sup> is positive infinity. Toward zero, that dot is the largest finite value. A product whose least bits sit within the leading bins is summed exactly. A wider span uses the full bin array. The blocked reproducible product keeps that same window. The plain product applies one fused multiply-add per term, in `k` order. On x86<sub>64</sub> with AVX-512 IFMA, eight finite-normal columns share one product. A unit-binade product can use the BMI2 short dot when `k` is at most 1024. That short dot packs `B` by columns into panels of 16. A panel of 16 columns at `k = 1024` is 256 KiB. Each output stays one chain along `k`. An elementwise slice under 32768 per worker stays on the calling thread. Square root and a reduction use 4096 elements per worker. `share` selects either floor, and zero keeps the built-in value. Every tier returns the scalar bits. The compiler conversion uses the compiler's 113-bit binary128 type. GCC names that type `__float128` on x86 and `_Float128` elsewhere. Clang names `__float128` where that keyword exists. Clang on aarch64 Linux names `long double`.

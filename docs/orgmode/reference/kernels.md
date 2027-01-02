# Kernel reference and benchmarks

## Speed of the functions

### Exponential slices on a Xeon Gold 6248R

One block of 1024 arguments can give a misleading time. On the first block between -706 and 706, version 0.18.3 took 3.9% longer than 0.18.2. When we drew 63 more blocks it was faster on 58 of the 64. The median time per element fell by 3.7%.

| Function | Arguments      | 0.18.2 (ns) | 0.18.3 (ns) | Faster blocks out of 64 |
|----------|----------------|-------------|-------------|-------------------------|
| `exp`    | -706 to 706    | 0.960       | 0.925       | 58                      |
| `exp`    | -20 to 4       | 0.961       | 0.925       | 59                      |
| `exp`    | -745 to -708.4 | 63.18       | 23.84       | 64                      |
| `expm1`  | -0.02 to 0.02  | 1.487       | 1.278       | 51                      |
| `expm1`  | 45 to 80       | 11.26       | 1.977       | 64                      |

Each row gives the median across blocks on one physical core. Each block ran in both library orders. We averaged the two medians of 1001 rounds before comparing the times. `benchmarks/results/v0.18.2_to_v0.18.3` contains the commands and the raw times, including the slower blocks.

### Scalar and vector timings for versions 0.10.1 and 0.11.0

The tables compare v0.10.1 with v0.11.0 on one core. The times are in nanoseconds per number, with the speedup in parentheses. They are medians of interleaved rounds through the C ABI, with 1024 arguments from the given interval. v0.11.0 is from 23 December 2026. `benchmarks/results/v0.10.1_to_v0.11.0` has the raw tables and says how they were measured.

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

The next table compares the elementary functions with those of the Rust standard library, on one core of a Ryzen 9 9950X. With Rust 1.95 those call glibc 2.43, except that the library computes `asinh`, `acosh` and `atanh` with its `hypot`, `ln_1p` and `ln`. The times are in nanoseconds per number, over 1024 arguments. Each is the smallest of ten Criterion medians; other jobs ran on the other cores. The slices use AVX-512F. `benchmarks/results/beside-std` has all rounds.

| Function | Arguments                   | Standard library | Certified | Slice |
|----------|-----------------------------|------------------|-----------|-------|
| `exp`    | -30 to 30                   | 5.20             | 5.00      | 0.598 |
| `expm1`  | -4 to 4                     | 5.39             | 11.1      | 0.953 |
| `ln`     | 1e-6 to 1e6                 | 5.07             | 6.61      | 1.62  |
| `ln1p`   | -0.9 to 4                   | 5.64             | 7.92      | 3.35  |
| `sin`    | -10 to 10                   | 8.05             | 6.60      | 0.877 |
| `cos`    | -10 to 10                   | 8.62             | 6.66      | 0.803 |
| `tan`    | -10 to 10                   | 9.03             | 13.1      |       |
| `asin`   | -1 to 1                     | 5.51             | 16.7      | 4.93  |
| `acos`   | -1 to 1                     | 5.17             | 19.6      | 6.51  |
| `atan`   | -10 to 10                   | 7.68             | 14.9      | 3.01  |
| `sinh`   | -4 to 4                     | 9.65             | 12.5      | 1.29  |
| `cosh`   | -4 to 4                     | 5.29             | 10.4      | 1.13  |
| `tanh`   | -4 to 4                     | 8.61             | 14.1      | 1.25  |
| `asinh`  | -10 to 10                   | 17.9             | 11.5      |       |
| `acosh`  | 1 to 10                     | 5.39             | 12.8      |       |
| `atanh`  | -0.95 to 0.95               | 6.59             | 10.8      |       |
| `cbrt`   | -10 to 10                   | 10.9             | 9.80      |       |
| `pow`    | 0.1 to 10, exponent -3 to 3 | 8.20             | 33.7      |       |
| `hypot`  | 0.1 to 10, -3 to 3          | 5.53             | 7.44      |       |

For one number at a time, `exp`, `sin`, `cos`, `asinh` and `cbrt` take less time than the standard functions. The others take more: `pow` 4.1 times as long, `acos` 3.8 and `asin` 3.0 times. A slice takes between a tenth and six tenths of the standard time, except those of `asin` (0.9 times) and `acos` (1.3 times).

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

The rate counts numbers, or products of two numbers. `sum_plain` and `dot_plain` take one number at a time, from left to right. `sum2` takes a quarter of the time of this sum, and `repro_sum` a third. `dot2` takes a third of the time of this dot product. A plain dot product on vectors is faster than `dot2` as long as the numbers are in a cache. On one core of an Intel Xeon (family 6, model 207), `dot_plain_simd` takes 0.055 ns per product for 1000 of them, and `dot2` 0.224 ns. For 10<sup>6</sup> products it is 0.53 against 0.61 ns.

`benchmarks/results/xsum_parity_9950x.json` compares `repro_sum` with the two functions of `xsum` by Neal . All three return the same bits. The times are in ms for 1000000 numbers on one core of a Ryzen 9 9950X, each the shortest of 15 calls, from 18 December 2026:

| Numbers | `repro_sum` | `xsum_large` | `xsum_small` |
|----|----|----|----|
| between 0 and 1 | 0.112 | 0.906 | 1.214 |
| between -1 and 1 | 0.114 | 0.609 | 1.199 |
| of size 2<sup>-500</sup> to 2<sup>500</sup> | 0.433 | 0.436 | 1.392 |
| of size 2<sup>-1000</sup> to 2<sup>1000</sup> | 0.450 | 0.455 | 1.372 |
| 1e300, 1, -1e300, 1e-300, over and over | 0.492 | 0.498 | 1.524 |

With numbers spanning wide exponent ranges, `repro_sum` and `xsum_large` take the same time.

## Speed of the Cholesky factor

`SpdFactor` forms every inner product with twice the working precision. The table compares it with a loop over rows that uses ordinary products, on one core of a Xeon Platinum 8358. A time is the median of 201 interleaved rounds. The matrix has the entries `exp(-|i - j| / 10)`, with 0.1 added to the diagonal. The certificate is `proves_positive_definite`.

| Order | Factor  | Factor, ordinary | Solution | Solution, ordinary | Certificate |
|-------|---------|------------------|----------|--------------------|-------------|
| 3     | 149 ns  | 46 ns            | 164 ns   | 30 ns              | 83 ns       |
| 6     | 466 ns  | 124 ns           | 304 ns   | 72 ns              | 200 ns      |
| 10    | 1.04 us | 0.31 us          | 0.53 us  | 0.18 us            | 0.44 us     |
| 20    | 3.93 us | 1.53 us          | 1.02 us  | 0.53 us            | 1.41 us     |
| 50    | 24.4 us | 18.6 us          | 2.73 us  | 2.81 us            | 10.5 us     |
| 100   | 118 us  | 153 us           | 7.12 us  | 11.2 us            | 60.6 us     |
| 200   | 0.77 ms | 1.33 ms          | 43.2 us  | 46.1 us            | 0.44 ms     |
| 400   | 5.53 ms | 11.3 ms          | 110 us   | 191 us             | 2.98 ms     |

This table compares `SpdFactor` with `dpotrf`, `dpotrs` and `dtrtrs` of OpenBLAS 0.3.26, on one core of a Xeon with AVX-512. A time is the median of 15 interleaved rounds. The last two rows have as many right-hand sides as the matrix has rows. The input is row-major, and the times of LAPACK include the change of order.

| Work           | 10 rows | LAPACK  | 100 rows | LAPACK  | 1000 rows | LAPACK  |
|----------------|---------|---------|----------|---------|-----------|---------|
| Factor         | 0.89 us | 0.39 us | 71.5 us  | 36.9 us | 43.3 ms   | 16.4 ms |
| Solution       | 0.42 us | 0.29 us | 7.75 us  | 5.42 us | 684 us    | 653 us  |
| Solutions      | 2.02 us | 1.24 us | 373 us   | 198 us  | 290 ms    | 75.8 ms |
| Half solutions | 1.09 us | 0.73 us | 212 us   | 129 us  | 137 ms    | 45.4 ms |

The bounds for the residual of the factor and for the residual of a solution do not grow with the order. With ordinary products both are proportional to it.

## Accuracy of the scalar kernels

### The same exponential in a C pair loop and a Rust objective

For a Morse pair at distance `r`, evaluate `a = rgsafemath_exp_scalar(rho * (1.0 - r))` from `rgsafemath_exp.h`. The energy is `a * (a - 2)`. The force coefficient and Hessian must use the same `a`. A one-bit difference in `a` can change the line search.

The C99 and C++ header and Rust's `exp_certified` split the argument into a table index, a power of two and a remainder smaller than 0.011 in magnitude. They use the same degree-seven polynomial. For a normal result each kernel rounds the reduced significand with a margin of `2^-63` on either side. If the two roundings differ, it keeps the low part of the squared remainder and repeats the comparison with a margin of `2^-68`. A close call goes to a degree-twelve series with two binary64 words per term.

For a subnormal result both kernels start with the compensated polynomial. They count units of `2^-1074` and use the sign of the residual at a midpoint. An exact tie goes to the even integer. Rounding the significand before scaling it can lose this sign.

For arguments of magnitude at most `1/32`, `expm1_certified` can evaluate the series through degree ten directly. It retains two words through the cubic term. If the two roundings with a relative margin of `2^-66` disagree, or the vector also contains a larger argument, it uses the table. Subtracting one from the table value before adding the correction preserves the small remainder when the table value is one. For arguments of 45 and above, the subtracted unit weighs at most `2^-64` in the reduced significand. The scalar kernel first tries the exponential with twice its usual margin. If the roundings differ it keeps the subtraction below 80. There the unit weighs less than `2^-115` relative to the result.

Compile with binary64 round-to-nearest-even, gradual underflow and no reassociation. The kernels use explicit fused products. On x86 the header uses the FMA instruction if the CPU has it. That dispatch also applies in a build for any x86-64 CPU. On other CPUs the header computes the fused product in software. `rgsafemath_fma_scalar(a, b, c)` gives access to both versions. It rounds `a * b + c` once for every input, including subnormal results, overflow, infinities and NaN.

To evaluate many pairs, store the arguments in an array and call `rgsafemath_exp_array(x, out, n)`. Each value has the bits of `rgsafemath_exp_scalar`. That bitwise identity applies at any place in the array and on every CPU. `out` may be `x` itself. With AVX2 and FMA the function takes four values at a time.

Check the interval functions with the `interval_stream` example. The verifier rounds each MPFR answer down and up directly to binary64. It checks both ends and hashes the inputs and both output words.

``` shell
cargo build --locked --release -p rgsafemath-core --example interval_stream
uv run scripts/certify/interval_oracle.py target/release/examples/interval_stream --count 1000000
```

The baseline x86-64, x86-64-v3 and x86-64-v4 builds returned identical bounds on 1,012,589 logarithms and 2,398,924 exponentials. Every interval contained both directed MPFR results. The widest observed spans were eight and five binary64 steps, respectively. These are sample maxima.

`scripts/certify/exp_oracle.py` compares scalar and slice results with MPFR rounded directly to binary64. It checks both sides of the table transitions, subnormal midpoints, the cancellation region and saved hard cases. `scripts/certify/exp_subnormal_oracle.py` also samples both sides of every subnormal reduction boundary and every change in significant-bit width. Each digest covers input and result pairs in test order. The separate header test compares C with Rust. Matching bits on these inputs give evidence for the measured errors below. They do not establish correct rounding on every binary64 input.

### Measured scalar errors

The table lists the largest observed error in units of the last place (ULP). The last column gives the acceptance threshold. For the two exponential kernels we repeated the search in version 0.18.3. We checked the eight closest calls in each of twelve intervals with MPFR. The largest errors were 0.4999999968 ULP for `exp` and 0.4999999997 ULP for `expm1`.

The scripts of this section and their results are in `scripts/certify`. `sweep_hard_cases.c` draws binary64 numbers uniformly from the bit patterns of an interval, so every binade gets the same share. It draws 10<sup>8</sup> to 10<sup>9</sup> numbers from each of 241 intervals. The intervals end where a kernel changes its algorithm. `hard_cases.json` keeps the worst inputs of each kernel.

Two scripts evaluate these inputs and a grid again, against 256-bit `mpmath`: `verify_ulp.py` for the kernels of `elem` and `audit_v020_binary_ulp.py` for the others. They fail above the stated maximum. The test `certified_hard_cases` of `rgsafemath-core` repeats the inputs.

`sweep_statistics.c` searches the functions with two and three arguments. It draws 10<sup>7</sup> to 10<sup>8</sup> samples from each of 88 boxes.

`statistics_oracles.py` computes further values of the functions in `statistics` with 256-bit `mpmath`. They cover the worst samples of that search, subnormal and large-magnitude arguments, the neighbours of zeros and poles, and probabilities down to the smallest binary64 number. The test `statistics_oracle` compares them, and checks identities such as the duplication formula of the gamma function.

| Kernel | Inputs searched | Largest error | Stated maximum |
|----|----|----|----|
| `ln_certified`, `ln_reduced` | every positive number | 0.5001 | 0.501 |
| `ln1p_certified` | above -1, from 2<sup>-30</sup> in magnitude | 0.5001 | 0.501 |
| `log2_certified` | every positive number | 0.5000 | 0.501 |
| `log10_certified` | every positive number | 0.5001 | 0.501 |
| `exp_certified` | -745.13 to 709.78 | 0.5000 | 0.502 |
| `expm1_certified` | -39 to 709.78 | 0.5000 | 0.502 |
| `atan_certified` | 2<sup>-54</sup> to 1e18 | 0.5002 | 0.501 |
| `half_minus_atan_over_pi` | -1e18 to the largest number | 0.5003 | 0.501 |
| `asin_certified` | -1 to 1 | 0.5000 | 0.501 |
| `acos_certified` | -1 to 1 | 0.5000 | 0.501 |
| `log1mexp` | 2<sup>-1022</sup> to 708 | 0.5013 | 0.502 |
| `log_sigmoid_certified` | -745 to 745 | 0.5006 | 0.502 |
| `sigmoid_certified` | -745 to 745 | 0.5001 | 0.502 |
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
| `sin_certified` | every positive number | 0.5169 | 0.52 |
| `cos_certified` | from 2<sup>-30</sup> | 0.5152 | 0.52 |
| `tan_certified` | from 2<sup>-900</sup> | 0.5006 | 0.501 |
| `sinh_certified` | 2<sup>-900</sup> to 710.475 | 0.5011 | 0.502 |
| `cosh_certified` | 2<sup>-30</sup> to 710.475 | 0.5012 | 0.502 |
| `tanh_certified` | 2<sup>-900</sup> to 20 | 0.5001 | 0.501 |
| `asinh_certified` | from 2<sup>-900</sup> | 0.5000 | 0.501 |
| `acosh_certified` | from 1 | 0.5000 | 0.501 |
| `atanh_certified` | 2<sup>-900</sup> to 1 | 0.5001 | 0.501 |
| `cbrt_certified` | every positive number | 0.5000 | 0.501 |
| `pow_certified` | every positive base, exponents from 2<sup>-10</sup> to 64 in magnitude | 0.5000 | 0.501 |
|  | bases from 0.5 to 2, exponents up to 1000 in magnitude | 0.5000 | 0.501 |
|  | bases up to 1.0002, exponents up to 2<sup>22</sup> | 0.5000 | 0.501 |
| `hypot_certified` | every positive number | 0.5000 | 0.501 |
| `sinhc_pair_certified`, sinh(x)/x | 2<sup>-30</sup> to 717 | 0.5135 | 0.514 |
| `sinhc_pair_certified`, (x cosh(x) - sinh(x))/x<sup>3</sup> | 2<sup>-30</sup> to 723.6 | 0.5092 | 0.510 |
| `ln_gamma_certified` | -2<sup>52</sup> to 2.5e305 | 0.5050 | 0.506 |
| `normal_sf_certified`, `normal_cdf_certified` | -8.3 to 38.48 | 0.5107 | 0.511 |
| `normal_pdf_certified` | 2<sup>-60</sup> to 38.57 | 0.5011 | 0.502 |
| `normal_quantile_certified`, `normal_isf_certified` | every probability | 0.5076 | 0.508 |
| `ln_beta_certified` | a and b every positive number | 0.5000 | 0.501 |
| `beta_inc_certified` | a and b 2<sup>-20</sup> to 2<sup>27</sup> | 0.5010 | 0.501 |
| `beta_quantile_certified` | a and b 2<sup>-10</sup> to 2<sup>27</sup> | 0.5004 | 0.501 |
| `gamma_inc_certified` | a 2<sup>-20</sup> to 2<sup>27</sup> | 0.5011 | 0.502 |
| `student_t_sf_certified`, `student_t_cdf_certified` | nu 2<sup>-20</sup> to 2<sup>28</sup> | 0.5002 | 0.501 |
| `student_t_quantile_certified` | nu 2<sup>-20</sup> to 2<sup>28</sup> | 0.5019 | 0.502 |

The errors of `sin` and `cos` come from a search among angles near `pi / 4` whose reduced angle has a large low part. The random search found 0.5138 and 0.5142.

Some results have no such figure:

- `log_sinh_positive` is zero at asinh(1), about 0.8814, and `log_add_exp_certified` can cancel to zero. Near a zero the relative error is not bounded.
- `erfcx_deriv` subtracts two terms below 10. Its relative error there is at most 2e-16 for negative arguments. For positive ones it grows with the argument, to about 2e-14 at 10. `erfcx_deriv_certified` has no such region.
- `log_sum_exp_certified` rounds multiple times and can be off by a few ULP.
- `ln_gamma_certified` has two zeros between any two poles below -2. There an absolute error of 2<sup>-63</sup> comes on top.
- `ln_beta_certified` is zero on a curve through (1, 1). There an absolute error of 2<sup>-70</sup> comes on top.

The constants come from two places. `kernel_tables_derive.py` computes the logarithm table and the polynomials of `erf`, `phi1`, `phi2`, `sinpi`, `cospi`, `sinhc_pair` and `ln_gamma`. It also computes the nodes and the weights of the quadrature in `beta_inc`. `gamma_inc` takes the same nodes and weights. The constants of the logarithms to the bases 2 and 10 come from it too. It records the relative errors in `kernel_tables.json`. `remez_certify.py` does the same for `exp`, `expm1` and `atan` in `certificates.json`. The rational function of `erfcx` has a relative error below 1.1e-18, and that of its derivative one below 2.3e-19. `erfcx_mobius_certify.py` derives both. The start value of the normal quantile takes the published coefficients of the algorithm AS 241. Their relative error, at most 1.7e-16, is in `kernel_tables.json` as well.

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
| `beta_quantile_certified` | a and b 0.5 to 8 | 2084 | `--` | `--` | 964 |
| `beta_quantile_certified` | a and b 8 to 1000 | 9236 | `--` | `--` | 1642 |
| `gamma_inc_certified` | a 0.5 to 8 | 1512 | `--` | `--` | 115 |
| `gamma_inc_certified` | a 8 to 1000 | 2725 | `--` | `--` | 173 |
| `student_t_sf_certified` | t 0 to 8, nu 1 to 30 | 1544 | `--` | `--` | 278 |
| `student_t_sf_certified` | t 0 to 8, nu 30 to 1e4 | 4439 | `--` | `--` | 384 |
| `student_t_quantile_certified` | p 0.001 to 0.999, nu 1 to 30 | 1065 | `--` | `--` | 1057 |
| `student_t_quantile_certified` | p 0.001 to 0.999, nu 30 to 1e4 | 1025 | `--` | `--` | 1218 |

`libm` and glibc have no normal distribution. Their columns take `erfc(x / sqrt(2)) / 2`, and `exp(-x^2 / 2)` times a constant. For `ln_beta` the column of `libm` takes three values of `lgamma`. The arguments x of `beta_inc` lie between 0.01 and 0.99. Those of `gamma_inc` lie between a / 2 and 2 a. The probabilities of `beta_quantile` lie between 0.001 and 0.999. `statrs` takes `exp`, `log` and `pow` from glibc, of version 2.44 in the rows of `beta_quantile` and `gamma_inc`.

Most of the other implementations take less time, and round more often. This table has the largest error in ULP at the reference values in `tests/data/statistics.tsv`. The rows of the beta function, of the incomplete gamma function and of the Student t distribution take the values with parameters from 0.1 to 1e6 and a result of at least 1e-300, or 1e-6 for the logarithm:

| Function | `rgsafemath` | `libm` 0.2.16 | glibc 2.43 | `statrs` 0.19.1 |
|----|----|----|----|----|
| `ln_gamma_certified`, positive arguments | 0.50 | 1.06 | 0.50 | 2.8e16 |
| `normal_sf_certified` | 0.50 | 1428 | 1428 | 7.5e5 |
| `normal_pdf_certified` | 0.50 | 428 | `--` | 429 |
| `normal_isf_certified` | 0.50 | `--` | `--` | 2.37 |
| `ln_beta_certified` | 0.50 | 7.4e4 | `--` | 1.9e5 |
| `beta_inc_certified`, lower tail | 0.50 | `--` | `--` | 1.3e6 |
| `beta_quantile_certified`, x | 0.50 | `--` | `--` | `--` |
| `gamma_inc_certified`, lower tail | 0.50 | `--` | `--` | 7.0e15 |
| `student_t_sf_certified` | 0.50 | `--` | `--` | 8.1e15 |
| `student_t_quantile_certified` | 0.50 | `--` | `--` | `--` |

The large error of `ln_gamma` in `statrs` lies beside the zeros at 1 and 2. The density, and the tail in `libm` and glibc, lose digits to the rounding of `x^2 / 2` and `x / sqrt(2)`, which counts more the larger `x` is. The three logarithms of `ln_beta` cancel for large parameters. In `statrs` the largest error of the Student t distribution is at t = 1e160, where the square of t overflows. That of the incomplete gamma function is at x = 5e-324, where it returns 0. An infinite x, which it refuses, is left out for `statrs`. Both quantiles have no figure; they stop with a panic at some of these values.

## Polyglot API parity

Rust (`rgsafemath_core`), C11 (`rgsafemath.h`), C++20 (`rgsafemath.hpp` with `std::span` overloads), and Python (`rgsafemath` with PEP 561 stubs and GIL-releasing kernels) export every family of this table. Fortran 2008 (`rgsafemath.f90`) uses the same names where bound. A cell of `--` marks kernels not wrapped in Fortran.

Other parts of the library are not in every language:

- The functions of `statistics`, the Cholesky factor, the grids, their stencils, and the plain reductions are in Rust, C11 and C++20.
- `fused_norm_dot` and `place_local` are in Rust and C11.
- The functions for frames, the batches of distances, and the Simpson rule are in Rust.
- The Horn spectrum is in Rust only.
- Assignment is in Rust, C11, and Python.

| Family | Rust | C11 | C++20 | Fortran 2008 | Python |
|----|----|----|----|----|----|
| EFT | `sum2`, `dot2` | `rgsafemath_sum2` | `span` `sum2` | `sum2` | `sum2` |
| SIMD slice | `erfcx_certified_slice` | `rgsafemath_erfcx_slice` | `span` `erfcx_certified_slice` | `erfcx_certified_slice` | `erfcx_certified_slice` |
| Derivative | `erfcx_deriv_certified` | `rgsafemath_erfcx_deriv_certified` | `erfcx_deriv_certified` | `erfcx_deriv_certified` | `erfcx_deriv_certified` |
| Derivative slice | `erfcx_deriv_certified_slice` | `rgsafemath_erfcx_deriv_certified_slice` | `span` `erfcx_deriv_certified_slice` | `erfcx_deriv_certified_slice` | `erfcx_deriv_certified_slice` |
| Derivative from the value | `erfcx_deriv_slice` | `rgsafemath_erfcx_deriv_slice` | `span` `erfcx_deriv_slice` | `erfcx_deriv_slice` | `erfcx_deriv_slice` |
| sincospi slice | `sincospi_certified_slice` | `rgsafemath_sincospi_slice` | `span` `sincospi_certified_slice` | `sincospi_certified_slice` | `sincospi_certified_slice` |
| sincos slice | `sincos_certified_slice` | `rgsafemath_sincos_slice` | `span` `sincos_certified_slice` | `sincos_certified_slice` | `sincos_certified_slice` |
| sinhcosh slice | `sinhcosh_certified_slice` | `rgsafemath_sinhcosh_slice` | `span` `sinhcosh_certified_slice` | `sinhcosh_certified_slice` | `sinhcosh_certified_slice` |
| ReproAcc | `repro_sum` | `rgsafemath_repro_sum` | `span` `repro_sum` | `repro_sum` | `repro_sum` |
| Ozaki-II | `ozaki2_gemm` | `rgsafemath_ozaki2_gemm` | `ozaki2_gemm` | `ozaki2_gemm` | `ozaki2_gemm` |
| Quadratic | `solve_quadratic_real` | `rgsafemath_solve_quadratic_real` | `solve_quadratic_real` | `solve_quadratic_real` | `solve_quadratic_real` |
| Angle | `angle_rad` | `rgsafemath_angle_rad` | `span` `angle_rad` | `--` | `angle_rad` |
| Welford | `welford_stats` | `rgsafemath_welford_variance_pop` | `span` `welford_variance_pop` | `--` | `welford_stats` |
| Ruiz | `ruiz_equilibrate` | `rgsafemath_ruiz_equilibrate` | `span` `ruiz_equilibrate` | `ruiz_equilibrate` | `ruiz_equilibrate` |
| MGS2 | `mgs2_reorthogonalize` | `rgsafemath_mgs2_reorthogonalize` | `span` `mgs2_reorthogonalize` | `--` | `mgs2_reorthogonalize` |

## Module summary

The following types and functions are also exported from the root of `rgsafemath_core`. The functions of `frameops`, `batchgeom` and `binary128` are the exception.

- `rgsafemath_core::eft`: `two_sum`, `fast_two_sum`, `two_prod`, `two_prod_fma`. Also `exact_fma_ro`, `Sum2`, `Neumaier`, `sum2`, `dot2`, `sum_k`, `dot_k`. Matrix error-free transformations: `gemv_dot2`, `gemv_dot2_colmajor`, `gemm_dot2`, `gemm_dot2_colmajor`, and `csr_dot2_residual`. Loops over one number at a time: `sum_plain`, `dot_plain`, `sum2_seq`, `dot2_seq`, and `dot2_dekker`, which needs no fused multiply-add. Means and rows: `mean2`, `mean2_by`, `mean2_rows`, and `sum2_rows`. `sum2_acc` returns the pair of `sum2` before the last rounding. A mean rounds the pair over the count once, so an empty mean is NaN. Runtime sentinel: `verify_no_fp_contraction`. `unit_roundoff` is 2<sup>-53</sup>.
- `rgsafemath_core::double_double`: slices of pairs `[f64; 2]`, each the unevaluated sum of its two words. `dd_axpy` adds a multiple of a vector, `dd_divide` divides by a number, and `dd_dot` is the inner product.
- `rgsafemath_core::ozaki`: `OzakiMode`, `OzakiGemm`, `OzakiError`. Products: `ozaki2_gemm`, `ozaki2_gemm_colmajor`, `ozaki2_dot`. Into a given slice: `ozaki2_gemm_into` and `ozaki2_gemm_into_colmajor`. Gram matrices: `gram_upper_u64`, `gram_upper_f64`, `gram_upper_f64_simd`, `gram_upper_ozaki_ii`, `gram_upper_f32`, and `u64_values_fit_f64`.
- `rgsafemath_core::elem`: `ln_certified`, `ln_fast`, `ln_reduced`, `ln1p_certified`, `log2_certified`, `log10_certified`. Also `exp_certified`, `expm1_certified`, `atan_certified`, `half_minus_atan_over_pi`, `one_minus_sum`. Slices: `ln_certified_slice`, `ln_fast_slice`, `exp_certified_slice`. In place: `exp_certified_slice_inplace`. More slices: `ln1p_certified_slice`, `expm1_certified_slice`, `atan_certified_slice`. Of the inverse trigonometric functions in `siam`: `atan2_certified_slice`, `asin_certified_slice`, `acos_certified_slice`. These last six have a second form that shares the work between threads, such as `atan_certified_slice_parallel`.
- `rgsafemath_core::special`: `erfcx_certified` and `erfcx_certified_slice`. Its derivative: `erfcx_deriv_certified` and `erfcx_deriv_certified_slice`. From the value at hand: `erfcx_deriv` and `erfcx_deriv_slice`. Error functions: `erf_certified` and `erfc_certified`. Their slices `erf_certified_slice` and `erfc_certified_slice` also have a form that ends in `_parallel`. Lambert W: `lambert_w0_certified` and `lambert_wm1_certified`. Exponential integrators: `phi1_certified` and `phi1_certified_slice`. Also `phi2_certified` and `phi2_certified_slice`. Trig: `sinpi_certified` and `sinpi_certified_slice`. Cosine: `cospi_certified` and `cospi_certified_slice`. Paired trig: `sincospi_certified` and `sincospi_certified_slice`. Hyperbolic and log-space: `sinhc_pair_certified`, `log_add_exp_certified`. Also `log_sum_exp_certified`, `log_sum_exp_rows`, and `log_softmax_rows`.
- `rgsafemath_core::sigmoid`: the logistic function and its logarithm. Scalars: `sigmoid_certified` and `log_sigmoid_certified`. Slices: `sigmoid_certified_slice` and `log_sigmoid_certified_slice`. For `f32`: `sigmoid_f32_slice` and `log_sigmoid_f32_slice`.
- `rgsafemath_core::circular`: sine and cosine of an angle in radians. One of them: `sin_certified`, `cos_certified`, `sin_certified_slice`, `cos_certified_slice`. Both: `sincos_certified` and `sincos_certified_slice`. Their quotient: `tan_certified`.
- `rgsafemath_core::hyperbolic`: `sinh_certified`, `cosh_certified`, `sinhcosh_certified`, `tanh_certified`, each with a slice. Their inverses: `asinh_certified`, `acosh_certified`, `atanh_certified`.
- `rgsafemath_core::power`: `pow_certified`, `hypot_certified`, `cbrt_certified`.
- `rgsafemath_core::outward`: sums, products, quotients and roots rounded to one side: `add_up`, `sub_up`, `mul_up`, `div_up`, `sqrt_up`, and the same with `_down`.
- `rgsafemath_core::statistics`: `ln_gamma_certified`. Normal distribution: `normal_cdf_certified`, `normal_sf_certified`, `normal_pdf_certified`. Its inverses: `normal_quantile_certified` and `normal_isf_certified`. Beta function: `ln_beta_certified` and `beta_inc_certified`. Its inverse: `beta_quantile_certified`. Gamma function: `gamma_inc_certified`. Student t distribution: `student_t_sf_certified`, `student_t_cdf_certified`, `student_t_quantile_certified`.
- `rgsafemath_core::simpson`: `simpson_weights_certified`, `simpson_sum_certified`, `SimpsonError`.
- `rgsafemath_core::frameops`: reductions of frames, which are slices of coordinate rows. Compensated: `frame_sum`, `frame_mean`, `frame_centroid`, `frame_covariance`, `frame_centered_covariance`, `frame_kinetic`. Correctly rounded: `frame_exact_sum`, `frame_exact_mean`, `frame_exact_centroid`, `frame_exact_covariance`, `frame_exact_kinetic`, `frame_exact_sqdist`. Two frames: `frame_rmsd`, `frame_rotate`, `frame_kabsch_rotation`, `frame_singular_values`. Horn spectrum: `frame_horn_spectrum`, `FrameSpectrum`, `frame_quaternion_rotation`, and `frame_symmetric_eigen`. The Horn spectrum section below states the order and the NaN rule.
- `rgsafemath_core::batchgeom`: squared distances and wraps of many rows. Open cell: `open_dist2_many` and `open_pair_distances`. Orthorhombic cell: `dist2_ortho_many`, `dist2_ortho_pairs`, `wrap_ortho_many`. General cell: `dist2_wrap_many`, `dist2_wrap_pairs`, `wrap_many`.
- `rgsafemath_core::spd`: `SpdFactor`, `SpdFactorError`, `StorageOrder`. Certificate alone: `proves_positive_definite`.
- `rgsafemath_core::cert`: `gamma`, `ErrorClass`, `Interval`. Oracles: `exact_sum_f64` and `exact_dot_f64`. Finite `Interval` ops move \<= 1 ULP outward: `+`, `-`, `*`, `div_scalar`. Dependency-aware `square()` obeys the same 1 ULP bound. `Interval::widen` turns the rounded result of one operation into an enclosure. A zero becomes `[0, 5e-324]` and an infinity `[f64::MAX, inf]`. `Interval::point` is for a value that is exact. `Interval::ln` and `Interval::exp` evaluate monotone bounds at both ends. They require nearest-even arithmetic and gradual underflow. A logarithm at zero gives negative infinity. Negative logarithm inputs, reversed bounds and NaNs yield two NaNs. The series use directed arithmetic and bound the omitted terms. Their enclosures can span more than one ULP. AVX-512F embedded rounding runs when compiled in with `portable` off. All other builds, including `no_std`, use the portable residual path.
- `rgsafemath_core::exact`: `gemm_exact_residual`, `gemm_exact_residual_colmajor`, `DenseResidualError`.
- `rgsafemath_core::goal_cert`: `goal_cert_gp_posterior`, `goal_cert_gp_posterior_colmajor`, `goal_cert_pcg_refine`, `goal_cert_pcg_refine_colmajor`, `GoalCertResult`, `GoalCertGpBounds`, `GoalCertRefineResult`, `GoalCertError`.
- `rgsafemath_core::centered_crt`: `ExactGemmSelect`, `CenterMode`. Exact binary64 products: `exact_gemm_dispatch` and `exact_gemm_dispatch_colmajor`. Into a given slice: `exact_gemm_dispatch_into` and `exact_gemm_dispatch_colmajor_into`. With the plan of the lattice: `output_lattice_exact_gemm`. Exact integer products: `centered_crt_gemm_i64` and `centered_crt_recommended_mode`. For parts of the inner index: `output_lattice_split_k_partial`, which goes with `merge_output_lattice_partials`. For integers: `centered_crt_split_k_partial` with `merge_split_k_partials`. Plans: `plan_output_lattice` and `plan_output_lattice_with`. Residues: `output_lattice_crt_gemm`, `output_lattice_pack_residues`. Also `output_lattice_mod_add_inplace` and `residue_gemm_mod_u8`. Back to numbers: `output_lattice_finalize_from_residues` and `output_lattice_integer_from_residues`. Results of the lattice: `OutputLatticePlan`, `OutputLatticePacked`, `OutputLatticeSplitKPartial`. Results for integers: `CenteredCrtGemm` and `SplitKPartial`. The moduli are `ODD_LATTICE_MODULI` and `CENTERED_MODULI`.
- `rgsafemath_core::dispatch`: `BayesianDispatcher`, `DispatchPolicy`, `DispatcherStats`. Its arms and its context: `ExactGemmArm` and `context_features`. The dispatcher of the process: `global_dispatcher_select`, `global_dispatcher_observe`, `global_dispatcher_stats`, `global_dispatcher_reset`, `global_dispatcher_set_policy`.
- `rgsafemath_core::hwtopo`: `HardwareTopology` and `TopologySource`.
- `rgsafemath_core::tuned_profiles`: `CpuTunedProfile`, `GpuTunedProfile`, `default_cpu_profile`, `runtime_cpu_profile`. Profiles: `ZEN5_AVX512_PROFILE`, `X86_AVX2_PROFILE`, `ARM_NEON_PROFILE`, `PORTABLE_PROFILE`, `RTX5070_SM120_PROFILE`, `A100_SM80_PROFILE`.
- `rgsafemath_core::ordered`: opt-in `OrderedF64`, `OrderedOp`, `OrderedError` (logical-position balanced-tree reductions with RGO1 wire format).
- `rgsafemath_core::eig_cert`: exact residuals and refinement of generalized eigenpairs, and refined solutions of positive definite systems. The section on eigenpairs below names its functions.
- `rgsafemath_core::binary128`: `Binary128` and `Binary128Opts`, with the choices `Arith`, `Acc`, `Block` and `Tier`. Reductions and products: `sum`, `dot`, `norm2`, `gemv`, `gemm`. Slices: `add_slice`, `sub_slice`, `mul_slice`, `div_slice`, `sqrt_slice`, `fma_slice`. Their error is `Binary128Error`, and `selected_tier` tells the vectors in use. See .
- `rgsafemath_core::repro`: 552-byte `no_std`, `#[repr(C)]` `ReproAcc`. It is a signed radix-2<sup>32</sup> superaccumulator with `REPRO_LIMBS`, that is 67, limbs. Canonical quiet NaN is `0x7ff8_0000_0000_0000`. `repro_sum` is reproducible finite summation: one nearest-even rounding. It is invariant under permutation and partition. `repro_dot` rounds the exact dot once, to nearest even. It uses a dedicated product accumulator instead of the 552-byte `repro_sum` partition. `repro_dot_rows` is `repro_dot` on every row of a matrix. A compensated sum with a bound for its error decides most sums and dot products. The accumulators add up the others. There, ordinary products call `two_prod_fma` and then `ReproAcc` (hardware FMA under `std`, Veltkamp-Dekker `two_prod` under `no_std`). A product whose biased exponent is outside `[54, 2046]` goes to a lazy exact base-2<sup>-2148</sup> accumulator. The band includes subnormals, underflow, overflow, and cancellation. Under `no_std` the fast band is tighter. Biased operand exponents run from 1 through 2018. A rounded product exponent must stay below 2044. Both paths finish with one nearest-even rounding. Any NaN is the canonical quiet NaN. On AVX-512F hosts, `ReproAcc::add_slice` runs an adaptive 2-limb vector pass. That handles same-limb streams with signed-mantissa lanes. Mixed-exponent streams (`std`, \>= 2048 values left) use 4096 buckets, one for each sign and exponent.
- `rgsafemath_core::half`: IEEE-754 `f16` (`binary16`) and `bf16` (`bfloat16`). Conversions: `f16_to_f64`, `f64_to_f16`, `bf16_to_f64`, `f64_to_bf16`. Sums: `sum_f16_certified`, `sum_bf16_certified`, `repro_sum_f16`, `repro_sum_bf16`. Dot products: `dot_f16_certified` and `dot_bf16_certified`. Matrices: `gemm_f16_certified` and `gemm_bf16_certified`.
- `rgsafemath_core::siam`: functions for known traps of binary64 arithmetic. Unit tests take the hard inputs of the literature, such as needle triangles and nearly parallel vectors. Scalars: `solve_quadratic_real`, `kahan_triangle_area`, `log1mexp`. `log1mexp_slice` returns the bits of `log1mexp` for a whole slice. Also `log_sinh_positive`, `robust_complex_div`, `ldexp_f64`. Inverse trig: `acos_certified`, `asin_certified`, `atan2_certified`, `asinc_certified`, `asinc_deriv_certified`. Angles: `angle_rad`, `acute_angle_rad`, and `subspace_angles_rad`. With both norms: `angle_rad_with_norms` and `acute_angle_rad_with_norms`. Stats: `WelfordState`, `welford_stats`, and `chan_merge`. Polynomials: `comp_horner` and `comp_clenshaw`. The bound of `comp_clenshaw` includes underflow. Norms: `blue_norm2` (AVX-512F/AVX2+FMA with Blue fallback) and `blue_norm2_rows`. Two norms and a dot product in one pass: `fused_norm_dot` and `fused_norm_dot_parallel`. Scaling: `ruiz_equilibrate` and `ruiz_equilibrate_colmajor`. These also return the number of passes: `ruiz_equilibrate_with_iters` and `ruiz_equilibrate_with_iters_colmajor`. Orthogonalization: `safe_givens` and `mgs2_reorthogonalize`. Exact sums: `fast_acc_sum` and `exact_sum_sign`. Blocked sum: `fab_sum`.

These names have no public module of their own:

- Dot products of many rows: `dot2_rows`.
- Grids: `GridLayout` stores a grid by rows, in tiles, or along a Morton, Hilbert or Peano curve, as `GridOrder` and `VectorLayout` say. Its stencil adds the face neighbors of every cell and subtracts `2 * dim` times the cell. `StencilOptions`, `StencilBody`, `StencilMemory`, `StencilThreads`, `StencilTable` and `Boundary` choose how, and `GridNeighbors` keeps the table of the neighbors. Position of a cell on a curve: `morton2`, `morton3`, `hilbert2`, `hilbert3`, `peano2`, `peano3`. The way back has the suffix `_cell`, as in `hilbert3_cell`.
- Plain reductions, which do not keep what they round away: `norm2_plain`, `dot_plain_simd`, `angle_rad_plain`. For long vectors: `norm2_plain_walk` and `dot_plain_walk` with `WalkOptions`, `MemoryWalk` and `PrefetchDistance`, and `norm2_plain_par` and `dot_plain_par`. For short ones: `norm2_plain_masked`, `dot_plain_masked`, `norm2_plain_unguarded3`, `dot_plain_unguarded3`. `place_local` asks for memory next to the calling thread. `l1d_bytes` and `l1_stream_elems` tell the size of the L1 cache.

## C++ headers for pair loops and small matrices

These headers cover the arithmetic of particle codes. The first three need C++17 and no library.

- `rgsafemath_lanes.hpp` has loops over structure-of-arrays input. Distances come from `squares`, `within` and `farthest`. `wrap` is for straight and tilted cells, and `extent` gives the box. Histograms take `line_bins` or `periodic_bins`. `ascending` orders a short list of keys. The functions in `lanes` call the widest set of the processor. The sets `sse2`, `avx2` and `avx512` are namespaces, with `scalar` off x86. The type `Pack` of a set is for kernels of your own. Every set returns the same bits; no sum fuses with a product. `mul_add` and `mul_sub` round once in every set. `bytes_below` compares one byte for each lane. `store_positions` lists the lanes of a mask.
- `rgsafemath_lanes_each.hpp` compiles a file of the caller once per set. Define `RGSAFEMATH_LANES_EACH` as that file before the include. `RGSAFEMATH_LANES_PICK` then calls the widest set.
- `rgsafemath_geometry.hpp` has vectors, cells and small matrices. Products: `dot3`, `cross3`, `triple3` and `add_outer3`. Directions: `project3`, `reject3` and `move_along3`. `invert3` inverts a matrix, and `LowerCell` wraps into a tilted cell. `symmetric_eigen<N>` solves a small symmetric matrix by Jacobi rotations. `horn_matrix` and `quaternion_matrix` give a rotation fit. `matrix_quaternion` goes back to the quaternion. `LowerCell`, `squared3` and `norm3` have the bits of `rgsafemath_lanes.hpp`. The functions also run under CUDA and HIP. OpenMP offload code defines `RGSAFEMATH_OFFLOAD`. Its guards then store each product in memory, also on the host.
- `rgsafemath.hpp` has inline forms of functions that libm provides. A build without SSE4.1 has no rounding instruction, and `<cmath>` calls libm. With SSE4.1 and on 64-bit Arm these functions are that instruction. Rounding: `floor_inline`, `ceil_inline`, `trunc_inline`, `round_inline`. Rounding to even is `rint_inline`. Remainders: `fmod_inline` and `remainder_inline`. Exponents: `ldexp_inline` and `frexp_exponent_inline`. `sqrt_inline` is the square root. `split_inline` splits a repeated factor once. `two_prod_split_inline` gives the exact error of a product. `gemm_plain` is the matrix product in working precision. Its last bits depend on the processor, unlike those of `gemm_dot2`.

`benchmarks/bench_cpp_headers.cpp` times each kernel. Beside it runs the plain loop, the library function or the Eigen solver.

## Speed of the bindings and of the exchange between processes

These times come from a Ryzen 9 9950X. The last column names the version that was measured. v0.3.0 is from 15 December 2026, and v0.11.0 from 23 December 2026.

| Measurement | Size | Result | Version |
|----|----|----|----|
| `erfcx_certified_slice` in Rust and in Highway | 1024 | 6.6 and 9.2 ns per number | v0.11.0 |
| `exp_certified_slice` in Rust and in Highway | 1024 | 0.57 and 1.0 ns per number | v0.11.0 |
| `phi1_certified_slice` in Rust and in Highway | 1024 | 0.31 and 0.29 ns per number | v0.11.0 |
| `log_sum_exp_certified` in Rust and in Highway | 1024 | 2.1 and 1.9 ns per number | v0.11.0 |
| Product of two `dd64` matrices in Eigen | 128x128x128 | 13.06 ms | v0.3.0 |
| Exact sum over MPI, on 1 and on 16 ranks | 16777216 | 66.65 and 9.59 ms | v0.3.0 |
| Exact sum over UCX active messages, on 16 ranks | 4194304 | 3.585 ms | v0.3.0 |
| Read a `ReproAccFrame` of Cap'n Proto and merge it | 576 bytes | 161.5 ns | v0.3.0 |

The times of the Rust slices are those of the table above. The times in Highway are medians of three runs of its test with GCC 16.2. Their arguments lie in the range that the vector code covers, and both have the same bits.

Inside `jax.jit`, one core of an Intel Xeon (family 6, model 207) needs 16.6 us for `sum2` of 65536 numbers and 18.8 us for `repro_sum`. `jax.numpy.sum` needs 25.8 us there. These are medians from 25 December 2026 with JAX 0.12.2.

## Exact matrix products

`exact_gemm_dispatch` rounds finite `A*B` once, to nearest even. It has five selectors, and all of them return the same bits:

| Rust | C11 | Python | Way |
|----|----|----|----|
| `Auto` | 0 | `auto` | the one with the lowest expected time |
| `BoundedLimb` | 1 | `bounded_limbs` | a dot product for every output |
| `OutputLatticeCrt` | 2 | `output_lattice_crt` | residues modulo odd numbers |
| `OutputLatticeLowByte` | 3 | `output_lattice_sparse_low_byte` | residues modulo 256 and odd numbers |
| `SparsePanel` | 4 | `sparse_panel` | products of nonzero entries only |

The C codes have names that begin with `RGSAFEMATH_EXACT_GEMM_`. See for how each way adds. For most products, `Auto` takes a sum with about twice the working precision, whose rounding is certified. An engine then computes only the outputs without a certificate.

`benchmarks/results/exact_gemm_arms_9950x.tsv` has the times of 252 products on one core of a Ryzen 9 9950X, from 25 December 2026. Selected timings in microseconds:

| Product, nonzero entries | auto | bounded<sub>limbs</sub> | sparse<sub>panel</sub> | output<sub>latticecrt</sub> |
|----|----|----|----|----|
| 64x64x64, all | 14.9 | 298 | 345 | 228 |
| 64x64x64, half | 13.9 | 137 | 136 | 179 |
| 64x64x64, 3 percent | 14.4 | 13.3 | 13.8 | 99.7 |
| 96x768x96, all | 368 | 5933 | 7557 | 1421 |
| 96x768x96, half | 339 | 2374 | 2338 | 1462 |
| 96x768x96, 3 percent | 156 | 156 | 154 | 1356 |
| 256x256x256, all | 728 | 14031 | 17897 | 3868 |
| 256x256x256, half | 698 | 5428 | 5401 | 3849 |
| 256x256x256, 3 percent | 466 | 461 | 463 | 2825 |

Each nonzero entry is an integer of 53 bits times 2<sup>e</sup>, with e from -10 to 10. Each time is the shortest of repeated calls. Every way returns the same bits.

`benchmarks/bench_compare.c` times 451 products with v0.10.1 and v0.11.0. They have up to 4096 rows, columns, or inner indices, and lattices of up to 1102 bits. The table has the geometric mean of the speedups, then the smallest one.

| CPU, threads | bounded<sub>limbs</sub> | sparse<sub>panel</sub> | gemm<sub>exactresidual</sub> |
|----|----|----|----|
| Ryzen 9 9950X, 1 | 5.27 (0.90) | 2.92 (0.94) | 3.20 (0.91) |
| Xeon Gold 6248R, 1 | 4.57 (0.78) | 2.90 (0.97) | 3.00 (1.03) |
| EPYC 7713, 1 | 4.76 (0.89) | 2.91 (0.97) | 3.13 (1.03) |
| Xeon Gold 6248R, 8 | 4.76 (1.14) | 3.13 (1.09) | 3.20 (1.06) |
| EPYC 7713, 8 | 5.64 (1.16) | 3.33 (0.87) | 3.55 (0.89) |

No output differs between the versions. The tiles that got slower take 2 to 11 us on one thread. With `auto`, the first products of a process are 19 to 28 times as fast in v0.11.0, as a geometric mean on each CPU. The receipts list these tiles, the choice of the engine, and the threads.

## The dispatcher and the topology of the machine

With `std`, `ExactGemmSelect::Auto` asks a `BayesianDispatcher` which way to take. One dispatcher instance serves the whole process. A product does without it if it has at most 16 outputs, or if a sum with certificates is expected to be done before the dispatcher has an answer. The first choice of the dispatcher follows from the expected times. Later ones also use the times that it has measured. `output_lattice_exact_gemm` asks it as well, and also returns the plan of the output lattice.

Its arms are `BoundedLimb`, `SparsePanel`, `OutputLatticeCrt`, and `OutputLatticeLowByte`. Its policies are `AnalyticalOnly`, `BayesianLcb` with `beta` 0.25 as the default, and `Thompson`. C11 has `rgsafemath_dispatcher_reset` and `rgsafemath_dispatcher_set_policy`. The policy is 0 for the expected times alone, 1 for `BayesianLcb`, and 2 for `Thompson` with the seed `0x5A17C0DE`. A negative `beta` or one that is not finite is refused. Python has `dispatcher_stats`, `dispatcher_reset` and `dispatcher_set_policy`. The names of the policies there are `analytical` or `analytical_only`, `bayesian_lcb` or `lcb`, and `thompson`.

The context of the dispatcher contains the size of the L2 cache. A short probe reads it from sysfs. `HardwareTopology::detect` describes the whole machine. It loads `libhwloc` with `dlopen` and reads counts with `hwloc_get_type_depth` and `hwloc_get_nbobjs_by_depth`. Cache sizes come from sysfs. Without `libhwloc` it uses sysfs and `available_parallelism`. If that fails too, and with `no_std`, `compile_time_default` takes the features of the build. `TopologySource` says which way it was. C11 has `rgsafemath_hardware_topology`, and Python has `hardware_topology`. The field `source` is 0 for the build, 1 for sysfs, and 2 for hwloc. The bits of `simd_flags` are 0 avx512f, 1 avx512vnni, 2 avx2, 3 fma, 4 neon, and 5 simd128.

## Tuned profiles

`integrations/autotune/` is an offline Kernel Tuner sweep. A tile is timed only after its oracle passes. A kernel that loses digits on purpose has to be rejected. `emit_profiles.py` writes the profiles of `tuned_profiles` from the results.

`benchmarks/results/autotune_cpu_9950x.json` has the sweep of small C kernels on a Ryzen 9 9950X with AVX-512F, from 17 December 2026. At the largest length, `sum2` takes 6.18 times less time with the best tile than with the first one, and `dot2` 2.29 times less. For the CPU tile of the Ozaki-II product (`m = n = 96`, `k = 256`, `s = 14`) it is 1.38 times less. `ZEN5_AVX512_PROFILE` has these tiles. `X86_AVX2_PROFILE` and `ARM_NEON_PROFILE` are cautious defaults without a sweep.

`benchmarks/results/autotune_gpu_rtx5070.json` has the sweep on an RTX 5070 from the same day. The Ozaki-II kernel (`s = 14`, `128x128x256`) passes its oracle with 81 tiles. The best one takes 0.724 ms: `BLOCK_M = 32`, `BLOCK_N = 32`, `K_CHUNK = 128`, `CRT_UNROLL = 4`. The reduction of 65536 numbers into 67 limbs passes with 24 tiles. The best one takes 0.0487 ms: `BLOCK_SIZE = 512`, `ITEMS_PER_THREAD = 4`, `STAGE_STRATEGY = 0`. `RTX5070_SM120_PROFILE` has both, and `A100_SM80_PROFILE` is a default without a sweep.

The profiles are values that a program can read. The library itself takes two numbers from them. The walks of the plain reductions can prefetch at the distance of `runtime_cpu_profile`. The Ozaki-II product rounds the number of columns up to a multiple of 16, or of the tile in `default_cpu_profile` if that is wider. `default_cpu_profile` follows the target features of the build, and `runtime_cpu_profile` the CPU. `sum2` and `dot2` have fixed numbers of vector lanes.

## Integer products and residues

`centered_crt_gemm_i64` returns one exact integer product. The six modes are `Zero`, `Fp32`, `Fp64`, `Mean`, `MeanFp32`, and `MeanFp64`. They change the certified radius while leaving the integer unchanged. `centered_crt_recommended_mode` picks the cheapest mode. The C ABI splits each i128 into `out_hi` and `out_lo`. Python returns a Python int, or an object array, plus the pass count.

`residue_gemm_mod_u8` multiplies two matrices of residues modulo one number. `output_lattice_pack_residues` packs channel-major uint8 residues. `output_lattice_mod_add_inplace` adds them modulo an odd lattice modulus. Both bytes must be below that modulus, as packed residues are. Modulus 256 is wrapping byte addition. `output_lattice_finalize_from_residues` rounds once, to nearest even. `rgsafemath_mpi_reduce_output_lattice_residues` reduces those bytes. The `MPI_Op` is commutative. The root rounds only after that reduction. Only that last step needs all residues of an output.

## Goal certificates

`goal_cert_gp_posterior` returns outward-rounded Loewner intervals. The intervals cover the mean and the variance. It certifies an approximate solve of SPD `K >` diag(noise<sub>floor</sub>) \> 0=. A coarse Ozaki-II Cholesky factor is one allowed preconditioner. It does not have to be a factor of `K`. The residual is `gemm_exact_residual`. A residual that underflowed to zero still widens the interval. Grams and quadratic forms use `repro_dot`. The Python result stays a 5-tuple. `goal_cert_unfinished_queries` lists columns past `(tau_mu, tau_var)`. `goal_cert_pcg_refine` runs selective PCG on those columns under the same rule. Column 0 stays active only while a mean half-width still misses `tau_mu`. The C ABI can write an optional unfinished mask. A non-positive coarse pivot returns `RGSAFEMATH_ERR_PIVOT` and does not run PCG.

`benchmarks/results/interval_tight_9950x.json` logs 82064 exact rational cases. All pass on Ryzen 9 9950X across 5 builds. Builds cover AVX-512F embedded rounding, plus portable and `no_std` Dekker. They also cover portable and `no_std` FMA residual intrinsics.

## Kernels for GPUs

`integrations/gpu_ozaki/` and `integrations/gpridge/` hold Ozaki-II engines with Q16.112 fixed point for CUDA, HIP, Intel AMX and AVX-512 VNNI. See for their instructions and times. The standalone matrix examples recover the integer using one or two prefix fractions; see `tests/q112_recovery.cpp` for checks at every prefix, including the endpoint convention. For 24 moduli, `paired24.hpp` provides fixed two-sum conversions using 101 or 104 bits per weight, or 96 or 98 bits per table entry.

The benchmark `integrations/gpridge/rgsafemath_gpr_e2e_bench.cu` factorizes a covariance matrix of order N on the GPU and solves for 14 right-hand sides. Times in ms on an RTX 5070 with CUDA 13.4, from 18 December 2026 and v0.7.0:

| Method                                     | N=1040 | N=2048 | N=4096 | N=8192 |
|--------------------------------------------|--------|--------|--------|--------|
| cuSOLVER in binary64                       | 5.49   | 13.97  | 71.4   | 461    |
| blocked, with cuBLAS in binary64           | 7.55   | 19.66  | 81.5   | 482    |
| blocked, with Q16.112 and 14 moduli        | 7.10   | 13.05  | 38.5   | 167    |
| blocked, with Q16.112 and 12 moduli        | 7.05   | 12.73  | 36.4   | 152    |
| goal certificate, CRT matrix products      | 9.92   | 16.10  | 42.4   | 161    |
| blocked, with GEMMul8, 14 moduli, fast     | 7.03   | 12.95  | 40.7   | 190    |
| blocked, with GEMMul8, 14 moduli, accurate | 7.22   | 13.08  | 41.5   | 197    |
| blocked, with GEMMul8, 12 moduli, fast     | 6.99   | 12.89  | 39.1   | 175    |

The next table has the largest difference of a mean from the reference. The reference is the solution of cuSOLVER after three steps of refinement.

| Method                                     | N=1040  | N=2048  | N=4096  | N=8192  |
|--------------------------------------------|---------|---------|---------|---------|
| blocked, with cuBLAS in binary64           | 8.3e-17 | 5.6e-17 | 7.4e-16 | 2.6e-15 |
| blocked, with Q16.112 and 14 moduli        | 1.0e-16 | 1.8e-16 | 5.2e-15 | 1.6e-15 |
| blocked, with Q16.112 and 12 moduli        | 5.9e-13 | 2.0e-13 | 7.4e-12 | 1.2e-12 |
| goal certificate, CRT matrix products      | 7.7e-14 | 5.5e-12 | 1.2e-11 | 2.0e-12 |
| blocked, with GEMMul8, 14 moduli, fast     | 5.2e-16 | 1.1e-15 | 1.2e-15 | 1.1e-14 |
| blocked, with GEMMul8, 14 moduli, accurate | 9.0e-17 | 2.9e-15 | 1.0e-14 | 1.3e-14 |
| blocked, with GEMMul8, 12 moduli, fast     | 6.3e-15 | 2.7e-14 | 2.6e-13 | 8.8e-14 |

The GEMMul8 of these runs is v3.5.7 . The receipts are `gpridge_e2e_rtx5070.json` and `gpridge_e2e_n8192_rtx5070.json` in `benchmarks/results`, with more methods. In all of them each mean lies within its certified interval.

`benchmarks/results/gpu_nvrtc_cub_rtx5070.json` compares the exact sum with `cub::DeviceReduce::Sum` on the same GPU and day. Both get the numbers in three orders. CUB runs with the determinism `gpu_to_gpu`.

| Numbers             | Count    | exact sum | CUB      | error of CUB |
|---------------------|----------|-----------|----------|--------------|
| uniform             | 100000   | 0.132 ms  | 0.065 ms | none         |
| uniform             | 1000000  | 1.041 ms  | 0.133 ms | none         |
| uniform             | 10000000 | 15.57 ms  | 0.606 ms | none         |
| most of them cancel | 100000   | 0.140 ms  | 0.063 ms | 1e16         |
| most of them cancel | 1000000  | 1.097 ms  | 0.141 ms | 1e16         |
| most of them cancel | 10000000 | 15.67 ms  | 0.808 ms | 1e16         |

Both return the same bits for all three orders. CUB takes less time. In the last three rows it returns 0, and the sum is 1e16.

`integrations/gpu_ozaki/rgsafemath_nvrtc_jit.hpp` (`rgsm::nvrtc_jit`) JIT-specializes Q16.112 panel quantize, the Q16.112 CRT epilogue, and the 67-limb `ReproAcc` row sum. `NvrtcJit` caches PTX in a process map and on disk under `$XDG_CACHE_HOME/rgsafemath/nvrtc_ptx` (or `/tmp/rgsafemath_nvrtc_cache`). `FetchMode::PreferCache` reuses either cache; `ForceNvrtc` compiles again. `GpuBayesianBandit` has 18 arms (block 128/256/512, items 4/8/16, stage 0/1). The context is `[1, ln(1+rows), ln(1+width), ln(1+rows*width)]`. The reward is `ln(elapsed_ms * 1e6)`. `select` is linear lower confidence bound with `beta = 1`.

The same receipt has the times of these kernels. With 8, 10, 12 and 14 moduli, the specialized quantize step takes 1.83 to 1.89 times less time than the one that is compiled ahead. For the CRT epilogue it is 1.09 to 1.16 times less, and no output differs. The first call compiles for 19 to 123 ms. The arm that the bandit selects for the row sum takes 1.87, 2.67 and 3.49 times less time than the default arm, for `(1, 1000000)`, `(256, 4096)` and `(4096, 256)` rows and columns.

JAX and PyTorch call these kernels through the libraries of .

## Correctly rounded dense residual

Use `gemm_exact_residual(A, B, C)` in Python or C++20. In C, call `rgsafemath_gemm_exact_residual`. It returns the nearest-even binary64 value of exact `C - A @ B`. This residual is a separate, opt-in CPU operation. `DeferredDense` takes a dot product for every output. It leaves a product to the packed engine if that should save 30 percent of the time. `SparseOuter` is the packed engine, which keeps only the nonzero entries. `Auto` takes the engine with the lower expected time. In contrast, `C - gemm_dot2(A, B)` rounds the product before subtracting. That intermediate rounding can lose the residual entirely.

The matrices have shapes `(m, k)`, `(k, n)`, and `(m, n)` respectively. Python converts inputs to finite binary64 and returns a new array. The C ABI accepts row-major binary64 and disallows overlap between its output and any input. Nonfinite inputs are rejected. An exact zero is positive zero. Final underflow and overflow round to nearest-even.

## Verified solutions from a device Cholesky factor

`rgsafemath_solve.hpp` accepts a full symmetric positive definite matrix `A`, right-hand sides `B` and a function that solves in place. All matrices are column-major binary64. The function can keep a cuSOLVER or rocSOLVER Cholesky factor on the device. It checks the library status and device errors and synchronizes before returning. A failed call returns `SolveStatus::solver_failed`.

`rounded_spd_solve_cm` solves once for `H`, forms the correctly rounded residual `B - A H` and solves again for a correction `L`. If the bound is inconclusive the solver can use up to four more corrections, retaining every term to compute the residual and the final rounding. Each correction uses the same factor. The host keeps the exact residual between solves when its accumulators fit in 8 MiB. For a wider batch it recomputes each component from the saved terms. Both paths round once when passing the residual to the solver.

An exact zero can defeat a norm bound even in a well-conditioned system. For example, take `A` with rows `(4,1,0)`, `(1,3,0)` and `(0,0,3)`. The right-hand side `(1,3,1)` gives `(0,1,1/3)`. A binary expansion for `1/3` leaves a residual in the third row. Using that residual for the first row would require an error smaller than half the smallest subnormal.

For such a column, the solver tries a common denominator `q` up to `2^20` and an integer vector `p`. It checks every digit of `A p - q b` with the exact product accumulator. Only exact cancellation in every row and a certificate of positive definiteness justify rounding `p / q` component by component. The denominator limit bounds the search and never relaxes the equality. The direct check of a supplied high and low pair leaves the pair unchanged.

A caller with a worker pool can pass a final argument `rows(count, work)`. It must call `work(i)` once for each row from zero through `count - 1` and join all workers before returning. Each worker checks a row of the matrix or its residuals for all right-hand sides. The calling thread keeps the factor and invokes the solver. A missing row, duplicate row, out-of-range index or incompatible rounding environment stops the check without committing output. A serial caller can omit the argument.

`certify_spd_solution_cm` checks the pair against the original data on the host. It accumulates `B - A H - A L` exactly before bounding the error. For strictly diagonally dominant matrices the smallest row slack bounds the inverse infinity norm by its reciprocal. Otherwise a shifted Cholesky certificate bounds the smallest eigenvalue from below. The error bound must fit inside the gap to each nearest rounding boundary. At an exact midpoint the certificate requires an exact zero residual and uses ties to even.

Only `SolveStatus::certified` writes the output, with each component rounded to nearest, ties to even. An inconclusive bound leaves the output untouched. The guarantee applies to the solution of the original system. Intermediate factors, eigenvectors and other vendor operations have separate error bounds. Compile the host check with IEEE arithmetic, round to nearest and gradual underflow. With `-ffast-math` the routine returns `SolveStatus::inconclusive`; the compiler may reorder the bounds. The same rule applies to eigenpairs.

`integrations/gpu_ozaki/verified_spd.cpp` uses POTRF once per matrix and reuses that factor for four right-hand sides. Build with C++20 and link rgsafemath with cuSOLVER and the CUDA runtime, or use hipcc with rocSOLVER and rocBLAS. Pass its standard output and standard error as the two file arguments of `check_verified_spd.py`. It solves each dyadic rank-one update of the identity with rational arithmetic and checks every result bit. `verified_spd_host.cpp` runs the same matrices and checker with an Eigen factor. Compile either driver with OpenMP to distribute the verification rows across `OMP_NUM_THREADS` workers. Each solver call runs on the calling thread. The reported device medians include transfers and synchronization. Factorization is timed separately and each checked solve includes all POTRS calls.

### Adaptive correctly-rounded linear queries

When only linear predictions $`q_j^\top A^{-1} b`$ (such as GP posterior mean and gradient predictions) need correct binary64 rounding, `rounded_spd_queries_cm` and `rounded_spd_queries_diag_cm` avoid certifying every weight component. Both retain the exact sum of trial query contributions in `ExactAccumulator<2>` and bound the query error with the $`L_2`$ Cauchy-Schwarz inequality using either a verified scalar floor $`A \succeq g I > 0`$ or a heterogeneous positive diagonal floor $`A \succeq \operatorname{diag}(d) > 0`$ (verified via `proves_positive_definite` or `proves_noise_floor` when `options.verify_floor` is true).

The refinement ledger begins with `compensated_spd_residual_cm`, a twofold compensated residual $`r = b - A x \approx h + l \pm \mathrm{rad}`$ with contraction-safe outward componentwise error radii for orders up to $`2^{20}`$. Because componentwise rounding bars never decrease under cheap updates, the parameter-free impossibility test detects when twice the resulting minimum possible radius exceeds the rounding-cell width of any undecided query. When triggered on pass 0, only the initial residual is recomputed with `ExactAccumulator<2>` before continuing cheap updates from the reduced residual scale; if a later pass stalls or overflows, the ledger escalates to exact incremental residual accumulation for the remaining passes.

`certify_spd_queries_dual_cm` certifies one-shot primal and dual solves $`x \approx A^{-1} b`$, $`Z \approx A^{-1} Q`$ via the sharp signed contraction interval
``` math
s_j^\top A^{-1} r \in
\left[\frac{r^\top s_j - \|r\|_2 \|s_j\|_2}{2 g},\;
      \frac{r^\top s_j + \|r\|_2 \|s_j\|_2}{2 g}\right],
```
which has half the width of ordinary symmetric Cauchy-Schwarz and preserves the sign of $`r^\top s_j`$. For one-off right-hand sides, `rounded_spd_queries_cm` is faster because it avoids forming the $`k`$ dual solves and dual residuals; dual certification amortizes only when $`(A, Q, Z)`$ is reused across many right-hand sides.

## Correct rounding of simple symmetric eigenpairs

A host, cuSOLVER or rocSOLVER routine supplies a full basis and ascending values. Check its status and synchronize the device before calling `rounded_symmetric_eigen_cm` from `rgsafemath_eigensystem.hpp`. The inputs are the original full symmetric matrix, the values and the column-major vectors, in separate binary64 arrays. A column executor can distribute independent columns among workers. Visit each column exactly once and join every worker before returning. The routine rejects a missing, duplicate or out-of-range column. No two arrays may overlap.

Use the exact midpoints of adjacent input values as fixed boundaries. For each column the routine keeps a sum of up to six binary64 vectors and values. For their exact sums `v` and `mu` it bounds the one-norm `r` of `A v - mu v` and the defect `d` of the squared norm from one. Every product, including each cross term, enters an exact accumulator. A Newton correction in the supplied basis can improve a candidate. The routine retains the exact residual and norm defect across steps. For a correction `y` to `v` and `s` to `mu` it adds `A y - mu y - s (v + y)` to the residual and `2 v^T y + y^T y` to the signed norm defect. Only the new vector requires a matrix product.

For `d <` 1/2= at least one eigenvalue lies within `2 r` of `mu`. Require that interval to lie strictly inside the column's boundaries. If all columns pass, each interval accounts for exactly one eigenvalue. Let `g` be the distance to the closer boundary. The component of `v` perpendicular to its eigenvector has norm at most `r/g`. The unit eigenvector with positive overlap therefore lies within `d + 2 r/g` of `v`. These two bounds must lie inside the respective rounding cells of the value and every vector component. An exact result at a midpoint rounds to even. The first largest component in absolute value determines the sign of the rounded vector.

Only `SolveStatus::certified` replaces the values and vectors. Unresolved clusters, repeated values and insufficient precision leave both arrays untouched. A caller can use an independent solver when this happens. The certificate concerns the mathematical eigenpairs of the supplied matrix. It gives no guarantee about how a device computes intermediate values.

## Logical-order binary64 values (opt-in)

Order-independent `ReproAcc` / `repro_sum` remains the default reduction. Use opt-in `OrderedF64` only when explicit operand pairing order matters.

`OrderedF64` is a partial reduction over a fixed logical index range. Use the same stream identifier, length, and operator in each language. Give every value its stable logical index instead of its local arrival position. Ordinary `push` accepts binary64, and `push_bits` avoids input conversion. `push_span_bits` accepts a contiguous bit range efficiently. Partial states can be merged or transported in the little-endian RGO1 format.

Each node in the left-before-right balanced tree rounds once, nearest-even. Thus `sum` is not one exact sum rounded once. Likewise, `difference` is not a left fold. Logical indices fix pairing across insertion order, workers, or grouping. Duplicate indices, incomplete states, and incompatible streams error. NaNs are canonical. Signed zero and infinity follow the documented binary64 node rules. Finalizing a plain float discards ordering metadata.

The little-endian RGO1 buffer is that partial state across Python, the C++20 RAII wrapper (`rgsafemath::OrderedF64`), and the C ABI (`rgsafemath_ordered_*`). Each tree node rounds once, nearest even. That is not `repro_sum`, which rounds one exact sum. The three languages are backed by the same Rust engine. No BLAS, JAX, device execution, or compiler rewrite is involved here.

## Certified symmetric generalized eigenpairs and SPD refinement

The `eig_cert` module refines symmetric pencils `A x = lam B x`. `B` is symmetric positive definite. No binary64 Householder reduction runs here. A column residual `r = (A - lam B) x` is an exact triple product. It is held in a 100-limb superaccumulator (base `3 * (-1074)`). Each product is split into 53-bit chunks, added with no intermediate rounding, and rounded once, nearest even. That 100-limb accumulator is separate from `ReproAcc` and `two_prod_fma`.

- `sym_gev_exact_residual` and `sym_gev_exact_residual_colmajor` (C11 `rgsafemath_sym_gev_exact_residual` and `_cm`): `R = A X - B X diag(lambda)` for row-major or column-major `X`.
- `sym_gev_exact_rayleigh` (C11 `rgsafemath_sym_gev_exact_rayleigh`): `(lambda, x^T A x, x^T B x)`. The quotient rounds once after the two exact forms.
- `sym_gev_b_orthonormalize_colmajor` (C11 `rgsafemath_sym_gev_b_orthonormalize_cm`, Fortran `sym_gev_b_orthonormalize`): two-pass modified Gram-Schmidt in the exact `B`-inner product.
- `sym_gev_subset_refine` and `sym_gev_subset_refine_colmajor` share one step. C11 is `rgsafemath_sym_gev_subset_refine_cm`. Fortran is `sym_gev_subset_refine`. Python is `sym_gev_subset_refine`. The step is an equilibrated bordered Newton update. Factorization is symmetric Bunch-Kaufman `LDL^T`. The kernel is `no_std + alloc` and uses no external BLAS.
- `sym_gev_subset_refine_block2_colmajor` uses the same bordered Newton step. `B` is `blkdiag(S11, S11)` with `n = 2 * nb`. C11 is `rgsafemath_sym_gev_subset_refine_block2_cm`. Fortran is `sym_gev_subset_refine_block2`. Python is `sym_gev_subset_refine_block2`. `l11_cm` is the column-major Cholesky factor of `D_s S11 D_s`. The full overlap is not allocated. A dense pivot panel uses a contiguous axpy. A full Newton step can reuse its `LDL^T` factor. Reuse applies when `lambda` stays within `1e-8`. The relative residual must also stay within `1e-8`.
- `ogita_aishima_sygev_refine` is full-spectrum Ogita-Aishima `RefSyGev`. `ogita_aishima_sygev_refine_colmajor` is the column-major form. C11 is `rgsafemath_ogita_aishima_sygev_refine_cm`. Projected products use `gemm_exact_residual`.
- `spd_solve_refine` and `spd_solve_refine_colmajor` refine `A X = B`. C11 is `rgsafemath_spd_solve_refine_cm`. The solver is equilibrated SPD Cholesky plus `gemm_exact_residual`. Every inner product in the factor is rounded once.

`GevRefineReport` is `iters_used`, `max_rel_residual`, `max_b_orth_err`, `weyl_eig_bounds` (`||r_k||_{B^{-1}}`), `kato_temple_bounds`, and `converged`. `ExactGevError` is `Shape`, `NonFinite`, `NonPositiveOverlap`, `PivotBreakdown`, or `NotConverged` (a zero bordered symmetric pivot). C++20 adds pointer and `std::span` overloads of the `_cm` entry points. Fortran 2008 (`use rgsafemath`) passes column-major arrays. Python takes row-major NumPy arrays and returns the same report fields.

## Binary128 numbers

`rgsafemath_core::binary128` computes with IEEE 754 binary128 numbers in software. C11, C++20, Fortran and Python have it too. The results do not depend on the platform, on the vectors, or on the number of threads. See for its options and kernels, and for what it does with a NaN.

## Certified reduction options

`blue_norm2_with` and `dot2_with` take `ReduceOptions`. `share` 0 runs the serial kernel, which is the default. `share` 1 gives each worker lanes of the 16-lane topology and keeps those bits. `share` 2 gives each worker a contiguous block. Merging blocks can change the low bits. `proof` 1 uses Knuth's two-sum inside a block and on the serial dot. `proof` 2 runs the dominating dot on the calling thread. `merge` 1 merges blocks in a pairwise tree. `workers` 0 uses the pool. A tile list stays inside that worker count, in index order. `parallel_from` defaults to 16384. A shorter vector stays on the caller. `block_elems` 0 splits the vector evenly. A nonzero block length still uses only the requested workers. `lane_split` 0 keeps lane workers on SIMD groups. An 8-lane span stays one group when AVX-512F is present. Without AVX-512F that span is two AVX2 groups. `lane_split` 1 runs the requested count, up to 16. `prefetch` 0 to 3 is T0, T1, T2, and non-temporal. `prefetch_bytes` starts at zero. `twosum_prefix` is the aligned entries on Knuth's two-sum before a proved tail. The default is 256, and 2048 remains selectable. A later chunk that fails the bound check returns to Knuth's two-sum. `ReduceNormTail::TwoStep` loads two 16-element AVX-512 norm steps in one turn. `ReduceNormTail::OneStep` loads one step. The two-step tail is the default. On AVX-512, `dot2` uses one product step on a proved tail. The sign test is one or of the product sign bits. A negative lane or a negative product uses the mixed-sign bound. A chunk that fails that bound check returns to Knuth's two-sum. The step checks the bound after 32, 128 and 512 entries of a chunk. It stops there when the products so far rule the bound out. Rounding at the limit can leave the stop to a later look. In a large matrix, `gemv_dot2` then prefetches 1024 bytes ahead. The matrix takes at least 512 KiB and at least twice the second cache of a core. Its vector takes at most half of that cache. Rows of fewer than 1024 entries do not prefetch. No argument turns this prefetch off. `dot2` and `dot2_rows` do not prefetch. `dot2_tuned` does so only with `prefetch_bytes`. `ReduceProof::Knuth` still selects that two-sum tail. The default mode uses the proved tail and honors a non-default prefix. The dominating dot uses that proved tail and honors the prefix. Knuth's two-sum tail does not use the prefix. Fortran `blue_norm2_tuned` and `dot2_tuned` take these choices. Python `blue_norm2_tuned` and `dot2_tuned` take the same choices. C++ `ReduceTune` carries them into `blue_norm2_tuned` and `dot2_tuned`. An omitted argument keeps the default of `blue_norm2` or `dot2`. The default AVX-512 dominating dot uses the repaired product step. That step keeps the fused residual and the dropped part of the product. `dot2_tuned_floor` takes a product-floor code in each language binding. Code 0 is the magnitude minimum, 1 the mask, and 2 the rescan. Code 3 is the repaired step, 4 the dropped-product mask, and 5 the xored bits. Any other code, and an omitted code, selects the repaired step. Lane and block shares stay on Knuth's two-sum and do not read that code.

## Horn spectrum

`frame_horn_spectrum` returns `FrameSpectrum` for the covariance `H` of `frame_kabsch_rotation`. `H[j][k]` is the sum over `i` of `w_i * a_i[j] * b_i[k]`. The rotation `R` brings the rows `b_i R` onto the rows `a_i`. `values` stores four eigenvalues in descending order, in the units of `H`. `vectors[k]` is the quaternion `(w, x, y, z)` of `values[k]`. Read as a map of column vectors, `R` is the standard right-handed (Hamilton) rotation matrix of the stored quaternion `(w, x, y, z)`. Because `R` multiplies rows from the right, the stored quaternion equals the right-handed quaternion of the inverse rotation, which takes `a_i` onto `b_i`. The right-handed quaternion of the rotation from `b_i` onto `a_i` is its conjugate `(w, -x, -y, -z)`. For example, a right-handed quarter turn about `z` from `b = (1, 0, 0)` onto `a = (0, 1, 0)` is stored as `(sqrt(1/2), 0, 0, -sqrt(1/2))`. Each eigenvalue is `trace(H R)` of its quaternion. The last eigenpair is the proper rotation `R` of the best improper map `-R`. `rotation(k)` is the row-form matrix of quaternion `k`, and `k` above 3 returns NaN. `frame_quaternion_rotation` maps one quaternion to the same matrix. `signed_singular_values` returns `s0`, `s1`, and `s2`, with `s0` at least `s1` and `s1` at least `s2`. `s2` is negative when the determinant of `H` is negative. A zero matrix gives four zero values, and `rotation(0)` is the identity. An entry that is not finite gives NaN in every value and every vector. The solver scales `H` by a power of two and scales the eigenvalues back. Multiplying `H` by a power of two leaves the vectors unchanged when every nonzero entry of the product stays normal. The vectors are unit length and orthonormal, including inside a tie. The first nonzero component of each vector is positive. Exact ties keep that sign and a fixed order. When the largest eigenvalue is separated from the next, that eigenpair agrees with `frame_kabsch_rotation`. The tests reject an eigenvalue error above 32 roundoff units. A unit is roundoff of the largest absolute entry. They reject a residual above the same bound. The functions do not allocate and do not panic. `frame_symmetric_eigen` solves the leading `n` by `n` block of a symmetric matrix, `n` at most 4, and reads the upper triangle. It is the block solve used when a frame alignment refits a tie. It handles only small tie-refit blocks up to order 4. Values past that block are zero, and the matching vectors are unit vectors. `n` above 4, or an entry that is not finite, gives NaN in every value and every vector. No C or Python binding exposes it. , , and are the sources. `frame_symmetric_eigen` uses cyclic Jacobi and the relative rule of . The calls are in .

## Assignment

`rgsafemath_algo::assignment` solves a dense linear assignment problem. The functions are `solve_assignment` and `minimum_cost_assignment`. The types are `Assignment`, `AssignmentConfig`, `AssignmentWork`, `Certificate`, and `AssignmentError`. The choices are `Objective`, `Solver`, `Detail`, `NonFinite`, `Stall`, and `Guard`. `SHORTEST_PATH_FROM` is 98. C11 and Python export `solve_assignment`. See .

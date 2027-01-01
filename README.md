<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/OmniPotentRPC/rgsafemath/main/branding/logo/rgsafemath-logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/OmniPotentRPC/rgsafemath/main/branding/logo/rgsafemath-logo-light.svg" />
    <img alt="rgsafemath: Certified Numerical Kernels" src="https://raw.githubusercontent.com/OmniPotentRPC/rgsafemath/main/branding/logo/rgsafemath-logo-light.svg" height="84" />
  </picture>
</p>

<p align="center">
  <a href="https://github.com/OmniPotentRPC/rgsafemath/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/OmniPotentRPC/rgsafemath/ci.yml?branch=main" /></a>
  <a href="https://rgsafemath.rgoswami.me"><img alt="Docs" src="https://img.shields.io/badge/docs-rgsafemath.rgoswami.me-blue" /></a>
  <a href="https://crates.io/crates/rgsafemath-core"><img alt="crates.io" src="https://img.shields.io/crates/v/rgsafemath-core" /></a>
  <a href="https://pypi.org/project/rgsafemath/"><img alt="PyPI" src="https://img.shields.io/pypi/v/rgsafemath" /></a>
  <a href="https://github.com/OmniPotentRPC/rgsafemath/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-blue" /></a>
</p>

# rgsafemath

**Certified IEEE-754 numerical kernels, zero-FP64-loop `Q16.112` Ozaki Scheme II CRT GEMM/Cholesky across 8 CPU/GPU architectures, Kahan/SIAM safety primitives, and Sollya/AAA minimax special functions, from one zero-dependency Rust core to C11, C++20, Fortran 2008, Python, CUDA, and HIP.**

- **Homepage & Documentation:** <https://rgsafemath.rgoswami.me>
- **Ozaki-II, Emulation & Hardware Instruction Matrix:** <https://rgsafemath.rgoswami.me/explanation/ozaki_and_hardware.html>
- **Public Antics Dashboard:** <https://antics.turtletech.us/share/5cfd7f90-5d0f-4d97-a4f4-2c9640dfd9f2>
- **Repository:** <https://github.com/OmniPotentRPC/rgsafemath>
- **License:** MIT

## The C++ scalar headers

For a table-based binary64 exponential, include `rgsafemath_scalar.hpp` and
call `rgsafemath::exp_table(x)`. For the natural logarithm, include
`rgsafemath_log.hpp` and call `rgsafemath::log_table(x)`. Use
`rgsafemath::log1p_table(x)` for log(1 + x) when adding x to one can
lose significant digits. The headers need C++17 and no Rust library.
Meson exposes `rgsafemath_scalar_dep` with `-Dscalar_only=true`.
CMake exposes `rgsafemath::scalar` with `-DRGSAFEMATH_SCALAR_ONLY=ON`.

The kernel reduces the argument against 128 table entries and rounds the
final multiply-add once. An optional second argument supplies a function
with the rounding of `std::fma`. Use round-to-nearest and gradual underflow.
This path preserves a fixed evaluation order for numerical trajectories,
also when `-ffast-math` lets the compiler reassociate. Do not link with
that flag; it makes the processor flush subnormal numbers.
Call `exp_certified` from `rgsafemath.hpp` when the calculation requires
the certified exponential.

The same scalar header provides `rgsafemath::square_over(x, weight)` for
a weighted square. It evaluates `(x * x) / weight` when the square is
normal and divides first at the ends of the binary64 range. Each step
rounds separately. For example, `square_over(0x1p600, 0x1p1000)` returns
`0x1p200` even though the unscaled square overflows.

For exact sums and dot products, include `rgsafemath_exact.hpp` and call
`rgsafemath::portable::repro_sum(x, n)` or `rgsafemath::portable::repro_dot(x, y, n)`.
`ExactSum` and `ExactTripleSum` name the same accumulator. It retains
products of up to three binary64 factors, even below the smallest nonzero
product of two factors. For sums of single values, `ExactAccumulator<1>`
uses 69 reduction words. For dot products, `ExactAccumulator<2>` uses 135.
The general accumulator uses 200. All three round once to nearest with
ties to even when you call `value()`.

For loops over many points, include `rgsafemath_lanes.hpp`.
It has squared distances, periodic wraps, boxes, bins and sort orders.
Each call works on two, four or eight numbers at a time, as the processor can.
The results have the same bits at every width.
`rgsafemath_geometry.hpp` is for small matrices, on the host and on a GPU.
It has cross products, periodic cells and symmetric eigensystems.

For a complete dot product, `repro_dot` first accumulates the products and
their rounding errors in four lanes. It accepts a candidate when the error
interval lies strictly between the two rounding midpoints. A midpoint,
an uncertain sign or an operand outside the supported range sends the
calculation to the exact accumulator. The result rounds once to nearest,
with ties to even.

Use `rgsafemath::portable::try_certified_dot(x, y, n, result)` when the
caller can batch the remaining products. A return value of `false` leaves
`result` unchanged. For a dot product split across ranks, accumulate the
individual products before merging. Rounding each rank's partial dot loses
low bits that can determine the final answer.

To combine partial results, call `packReduction` on each accumulator.
Sum the `kReductionWords` signed 64-bit integers element by element across
at most 2^31 - 1 ranks, then call `assignReduction`. The last word carries
both infinity signs. Opposite infinities or any NaN produce a NaN.
Use the same accumulator type on every rank. These words are separate
from the C ABI representation of `rgsafemath_repro_acc_t`.

## Highlights

- **Optional IEEE binary128** rounds six basic operations correctly.
  The encoding is a portable 16-byte binary128.
  Conversions, text, reductions, and products are included.
  AVX2, AVX-512, and NEON add finite normals of either sign in registers.
  SSE2 loads and stores each value and adds those normals with the scalar add.
  On x86_64, a finite normal product stays in an SSE2, AVX2, or AVX-512
  register.
  AVX-512 square root normalizes a short subnormal in registers.
  A one-window product adds the exact products with AVX-512 IFMA.
  The float64 kernels remain the default path.
- **Integer recovery in Ozaki scheme II.** The GPRidge training product
  and the standalone GPU, AMX and VNNI drivers recover the integer before
  rescaling. A second 112-bit fraction reuses a prefix of the residues
  when one fraction loses small cancellation residuals. Host and device code
  can also use 64-bit sums. At 24 moduli,
  [paired24.hpp](integrations/gpu_ozaki/paired24.hpp) provides two-sum
  plans with 101-bit weights or 96-bit table entries.
  [paired_coefficients.hpp](integrations/gpu_ozaki/paired_coefficients.hpp)
  generates the same 96-bit entries from 504 bytes of coefficients,
  or the 98-bit entries in the given order from 648 bytes.
  [triple24.hpp](integrations/gpu_ozaki/triple24.hpp) uses three sums
  with 70-bit weights or 65-bit entries. These plans take the residues
  in the original order and return the full signed integer.
  [range24.hpp](integrations/gpu_ozaki/range24.hpp) uses 52 linear terms
  or 48 lookups when a bound on the dot product saves three range bits.
  A separate byte check recovers the full range when needed.
  The fixed tables have views that borrow a device copy of the entries.
  The [derivation and checks](docs/orgmode/explanation/ozaki_and_hardware.org)
  distinguish reconstruction from input rounding and state the range
  condition. For a correctly rounded dot over the full binary64 range,
  use the exact product accumulator.
- Kahan & SIAM numerical safety primitives (`siam.rs`, `v0.5.1`): 256-bit MPFR-verified `no_std` implementations of `solve_quadratic_real`, `kahan_triangle_area`, `angle_rad`, `acute_angle_rad`, `subspace_angles_rad`, `welford_stats`/`chan_merge`, `comp_horner`, `comp_clenshaw` (with forward error bound), `log1mexp`, `blue_norm2`, `ruiz_equilibrate`, `robust_complex_div`, `safe_givens`, and `mgs2_reorthogonalize`.

- Runtime-dispatched SIMD Error-Free Transformations (EFT): AVX-512F (8-wide dual-accumulator), AVX2+FMA (4-wide), AArch64 NEON, and 4-way unrolled scalar fallbacks for `sum2`, `dot2`, `gemv_dot2`, `gemm_dot2`, `csr_dot2_residual`, and arbitrary-order `sum_k` / `dot_k` (Ogita-Rump-Oishi).
- Bitwise-exact software FMA & FP-contraction CI guard: Boldo-Melquiond round-to-odd `exact_fma_ro` plus `verify_no_fp_contraction()` so `-O3 -ffp-contract=fast` / `-ffast-math` can never corrupt downstream builds without detection.
- SOTA Ozaki Scheme II CRT GEMM & Gram kernels: Flat contiguous transposed panels, 4x4 register-tiled `u64 * u64 -> u128` modular accumulation with zero inner-loop divisions, exact power-of-two scaling, compile-time 31-bit primes, certified entrywise outward-rounded error bounds (`OzakiMode::Certified`), and exact integer/SIMD Gram matrices (`gram_upper_u64`, `gram_upper_f64_simd`, `gram_upper_ozaki_ii`).
- Elementary, special, and statistics kernels without `libm` (`elem`, `circular`, `hyperbolic`, `power`, `special`, `statistics`, `no_std`): The output bits do not depend on the architecture. Each ULP figure is the largest error that a random search of 10^7 to 10^9 inputs per interval found; it is an empirical measurement rather than a certified bound. The [kernel reference](https://rgsafemath.rgoswami.me/reference/kernels.html) describes the search.
  - Elementary: `ln_certified`, `ln_reduced`, `ln1p_certified`, `log2_certified`, `log10_certified`, `atan_certified`, and `half_minus_atan_over_pi` (`0.501 ULP`), `exp_certified` and `expm1_certified` (`0.502 ULP`), and `one_minus_sum`.
  - Circular functions of an angle in radians, of any size: `sin_certified` and `cos_certified` (`0.52 ULP`), the fused `sincos_certified`, and `tan_certified` (`0.501 ULP`).
  - Hyperbolic functions: `sinh_certified` and `cosh_certified` (`0.502 ULP`), the fused `sinhcosh_certified`, `tanh_certified`, `asinh_certified`, `acosh_certified`, and `atanh_certified` (`0.501 ULP`).
  - Powers and roots: `pow_certified` with the special cases of C99, `hypot_certified`, and `cbrt_certified` (`0.501 ULP`).
  - Special: pole-free Mobius `(11, 11)` `erfcx_certified` (`0.510 ULP`) and its derivative `erfcx_deriv_certified` (`0.503 ULP`), `erfc_certified` (`0.511 ULP`, subnormal results included), `erf_certified` (`0.505 ULP`), `lambert_w0_certified` (`0.519 ULP`), `lambert_wm1_certified` (`0.509 ULP`), Kassam-Trefethen `phi1_certified` (`0.519 ULP`) and `phi2_certified` (`0.508 ULP`), IEEE 754-2019 `sinpi_certified` (`0.511 ULP`), `cospi_certified` (`0.511 ULP`), and fused `sincospi_certified`, `sinhc_pair_certified` (`sinh(x)/x` at `0.514 ULP` and `(x*cosh(x)-sinh(x))/x^3` at `0.510 ULP`), and Blanchard-Higham-Higham `log_add_exp_certified` and `log_sum_exp_certified`.
  - Statistics: `ln_gamma_certified` (`0.506 ULP`, next to its zeros at 1 and 2 too), `ln_beta_certified` (`0.501 ULP`), `beta_inc_certified`, which returns both tails of the incomplete beta function (`0.501 ULP` each), its inverse `beta_quantile_certified`, the quantile of the beta distribution (`0.501 ULP`), and `gamma_inc_certified`, which returns those of the incomplete gamma function (`0.502 ULP` each) and with them the tails of the gamma, chi-squared, and Poisson distributions. The Student t distribution for every real number of degrees of freedom has `student_t_cdf_certified` and `student_t_sf_certified` (`0.501 ULP`) and `student_t_quantile_certified` (`0.502 ULP`). The standard normal distribution has `normal_cdf_certified` and `normal_sf_certified` (`0.511 ULP`, down to subnormal tails), `normal_pdf_certified` (`0.502 ULP`), and the inverses `normal_quantile_certified` and `normal_isf_certified` (`0.508 ULP`). Rust, C11, and C++20 have them.
- Cholesky factorization (`spd`, `no_std`): `SpdFactor` factors a symmetric positive definite matrix in row-major or column-major order, with a shift of the diagonal or a list of shifts to try. Every inner product is compensated, so `|A - L L^T|` stays below 4 units of roundoff relative to the diagonal for every order up to `2^25`. A non-positive diagonal element returns an error with its column and value, never a floor. `from_lower` and `from_lower_packed` import an existing factor from LAPACK or a GPU and check its entries and diagonal elements. A residual against the original matrix is needed to verify its accuracy. The factor solves for multiple right-hand sides and gives the inverse, the log-determinant, and an estimate of the condition number. `proves_positive_definite` certifies that every eigenvalue is positive, and `proves_noise_floor` checks an entrywise positive diagonal floor. Rust, C11, and C++20 expose these operations.
- Simpson rule (`simpson`, `no_std`): `simpson_weights_certified` and `simpson_sum_certified` for equally spaced samples, with an even or an odd number of intervals. Every weight is within `0.501 ULP`, and the sum is rounded once. Rust has them.
- Double-double vectors (`double_double`, `no_std`): `dd_axpy`, `dd_divide` and `dd_dot` for slices of pairs `[f64; 2]`, with AVX-512F and AVX2+FMA. Every element of a sum or a quotient comes from the accurate scalar algorithms of Joldes, Muller and Popescu, with the same bits at any place of the slice. Rust has them.
- Verification primitives: Directed-rounding `Interval`, sums, products, quotients and roots rounded to one side (`outward`), `ErrorClass` error-budget algebra, and a zero-dependency infinite-precision dyadic-rational oracle (`exact_sum_f64`, `exact_dot_f64`) for property-based and MPFR-free ground-truth audits. Finite `Interval` `+`, `-`, `*`, `div_scalar`, and `square` each move an endpoint by at most 1 ULP, outward, on AVX-512F embedded rounding, on the portable residual path, and on `no_std`.
- Rank-invariant reductions (`repro`, v0.3.0): 552-byte `no_std`, `#[repr(C)]`, zero-heap signed radix-$2^{32}$ superaccumulator (`ReproAcc`) with associative `.merge()` for bit-exact OpenMP, Rayon, and MPI (`MPI_Op`) reductions independent of rank count, tree topology, or input permutation. `repro_sum` is that finite-summation contract. `repro_dot` is not; see below.
- Half-precision (`f16` / `bf16`) & Zero-copy DLPack (`v0.3.0`): Zero-dependency `no_std` IEEE 754 `binary16` & `bfloat16` overflow-free reductions and certified mixed-precision GEMM, plus zero-copy `DLTensor` / Python `__dlpack__` interoperability for NumPy, PyTorch, and JAX tensors.
- Zero-heap Eigen3 custom scalars (`include/rgsafemath_eigen.hpp`, v0.3.0): 16-byte trivially-copyable `rgsafemath::dd64` (106-bit) and `rgsafemath::Interval` with full `Eigen::NumTraits` and zero-copy Eigen matrix/vector adapters (`16-58x` faster than GNU MPFR 106-bit).
- HPC, Compiler/AD, RPC & ML Graph Drop-In Integrations (`v0.3.0`):
  - MPI & PMPI (`include/rgsafemath_mpi.h`, `src_mpi/rgsafemath_pmpi.c`): Reusable `MPI_Datatype`/`MPI_Op` reproducible collectives plus a zero-code-change `LD_PRELOAD=librgsafemath_pmpi.so` interposition library making legacy `MPI_Allreduce`/`MPI_Reduce(..., MPI_DOUBLE, MPI_SUM, ...)` bit-exact across all rank counts.
  - Direct UCX UCP (`include/rgsafemath_ucx.h`): Recursive-doubling tag-matched (`ucp_tag_send_nbx`) and inline Active-Message (`ucp_am_send_nbx`) reproducible collectives directly over UCX UCP.
  - Cap'n Proto (`schemas/rgsafemath.capnp`): Zero-copy 576-byte `ReproAccFrame`, `CertifiedMatrix`, `ErrorCertificate`, and `SafeMathService` RPC schema for bit-exact federated reductions across heterogeneous services.
  - MLIR & Enzyme AD (`integrations/mlir/`, `include/rgsafemath_enzyme.h`): Verified MLIR (`scf`/`math`/`memref` -> LLVM IR) lowering and Enzyme (`ClangEnzyme`) forward/reverse-mode custom derivative rules. The `erfcx` rule calls `rgsafemath_erfcx_deriv_slice`, as the JAX and PyTorch rules do. Below `x = 10` that is a double-double difference with a relative error up to `2e-14`, and from there on an asymptotic series that does not cancel (`0.510 ULP`).
  - PyTorch & JAX (`rgsafemath.torch_ops`, `rgsafemath.jax_ops`, `integrations/jax_ffi/`): Native `torch.library` custom ops (`torch.compile(fullgraph=True)` + `autograd` + DLPack) and zero-Python-overhead JAX XLA FFI (`jax.ffi` + `jax.jit`/`grad`/`vmap`). `mode="repro"` and `mode="accurate"` require strict `float64`. A device array is not copied to the host: PyTorch raises `DeviceContractError` when that device has no native kernel, and the CUDA XLA unit stays on the platform stream. The published `sum2` versus `jnp.sum` timing is the v0.4.0 CPU measurement rather than a device-contract result.
- Portable multi-ISA SIMD via Google Highway (`include/rgsafemath_highway.h`, v0.4.0): One target-agnostic C++17 source (`HWY_DYNAMIC_DISPATCH`, `-ffp-contract=off`) provides `exp`, `erfcx`, `phi1`, `phi2`, `sum2`, `dot2`, and `log_sum_exp`. Its test compares each of them bit for bit with the Rust kernel on every vector target of the CPU. It passes with Highway 1.0.7 and 1.4.0 on AVX-512, AVX2, and SSE, and under emulation on NEON and on SVE and SVE2 with vectors of 128 to 1024 bits. On one core of a Ryzen 9 9950X (`AVX3_ZEN4`, GCC 16.2) an element of a 1024-element slice takes `0.29 ns` for `phi1`, `1.0 ns` for `exp`, and `9.2 ns` for `erfcx` (median of three runs).
- SIMD-accelerated `ReproAcc` & 6-prime `ozaki2_gemm` (v0.4.0): AVX-512F/AVX2 branchless `ReproAcc` hits **2.00 Gelem/s** (`32.70 us` at `N = 65,536`, faster than uncompensated 53-bit scalar summation while 100% bit-exact across ranks/permutations), and 6x21-bit AVX-512F `vpmuludq` `ozaki2_gemm` hits **1.65 ms** at `n = 128` (**131 times faster than GNU MPFR-106** with zero error).
- Batched AVX-512F / AVX2+FMA slices: `exp`, `erfcx`, `phi1`, `phi2`, `sinpi`, `cospi`, `sincospi`, `sin`, `cos`, `sincos`, `sinh`, `cosh`, `sinhcosh`, and `tanh` run the scalar kernels on multiple vectors at a time and return the scalar bits. On one core of a Ryzen 9 9950X with AVX-512F, an element of a 1024-element slice takes `0.57 ns` for `exp` on `[-30, 30]`, `6.6 ns` for `erfcx` on `[0, 20]`, `0.31 ns` for `phi1` and `0.32 ns` for `phi2` on `[-0.5, 0.5]`, `0.52 ns` for `sinpi`, and `0.51 ns` for `cospi`. `log_sum_exp_certified` takes `2.1 ns` per term. These are medians from `benchmarks/results/v0.10.1_to_v0.11.0`, which also has a Xeon Gold 6248R and an EPYC 7713. Rust, C, C++, Fortran and Python have these slices. The JAX XLA FFI has `erfcx` and `log_sum_exp`.
- Full polyglot parity: Rust, C11, C++20 (`std::span`), Fortran 2008, and Python expose the same kernel families, except for `statistics`, `spd`, `simpson`, `outward`, and `double_double`, which are in Rust only: batched SIMD slices, Kahan/SIAM `siam.rs`, GIL-releasing array kernels, and PEP 561 `py.typed` stubs. Packaging remains `rgsafemath-core`, the C11 ABI (`include/rgsafemath.h`), the C++20 wrapper (`include/rgsafemath.hpp`), Fortran 2008 (`fortran/`), PyO3 wheels, CMake (`-DRGSAFEMATH_WITH_HIGHWAY=ON`), Meson (`-Dwith_highway=auto`), and Pixi.

## Exact products, intervals, and goal certificates

The [GPRidge Gram product](docs/orgmode/explanation/ozaki_and_hardware.org)
checks the rounding of each dot of the original binary64 rows. The C
interface marks undecided entries. The C++17 `certified_gram` wrapper
completes them with exact products. Both can use one extra byte matrix
product to correct the input rounding error before checking the bounds.

For the 24 byte-range moduli, choose the operation before the format.

- [deferred_dot.hpp](integrations/gpu_ozaki/deferred_dot.hpp) keeps
  the rounded dot and supports any later finite subtraction in 128
  bits. For only the two finite neighbors of the rounded dot,
  [adjacent_dot.hpp](integrations/gpu_ozaki/adjacent_dot.hpp) packs
  four 118-bit records in 59 bytes.
- [wire24.hpp](integrations/gpu_ozaki/wire24.hpp) combines complete
  subtotals modulo the product in 23 bytes, or 183 bytes for eight
  dots. The caller shares scales and checks the final range.
- [compact24.hpp](integrations/gpu_ozaki/compact24.hpp) generates rounded
  table entries from short coefficients. Construct a 256-column GPU
  Gram workspace with `Reader::compact` to avoid the lookup table.
- [word187.hpp](integrations/gpu_ozaki/word187.hpp) computes only the
  final binary64 word. Its intermediate integer can differ by one.
- [ordered256.cuh](integrations/gpu_ozaki/ordered256.cuh) matches the
  host panel and substitution order for a dense Cholesky solve on a GPU.
  Choose separate or fused rounding for the trailing updates. The result
  still needs its own error bound.

These contracts are separate from reproducible finite summation. The **2.00 Gelem/s** figure above is the v0.4.0 AVX-512 `repro_sum` measurement at `N = 65536`. The mixed-exponent comparison is `benchmarks/results/xsum_parity_9950x.json`.

- **`repro_sum` versus `repro_dot`.** `repro_sum` rounds the exact sum of its finite inputs once, to nearest even, and is invariant under permutation and MPI partition. Any NaN becomes the canonical quiet NaN `0x7ff8000000000000`. `repro_dot` is an exact dot, not that sum. For both of them, a compensated sum with a bound for its error decides most cases, and only the others need an accumulator. There, ordinary finite products stay on `two_prod` plus `ReproAcc`. Products that underflow or overflow the binary64 product, including `2^-1022 * 2^-53` and cancelling overflow such as `f64::MAX * 2 - f64::MAX * 2 + f64::MAX`, go to a lazy exact base-`2^-2148` accumulator, then the same single nearest-even rounding and the same canonical NaN. On AVX-512F hosts, `ReproAcc::add_slice` runs an adaptive 2-limb signed-mantissa vector loop for same-limb streams and automatically hands off mixed-exponent streams (`>= 2048` remaining elements) to a 4096-bucket exponent-indexed pass (`std`). On 2026-12-18, `benchmarks/results/xsum_parity_9950x.json` (Ryzen 9 9950X, `N = 1000000`, one thread, best of 15, Snakemake Slurm job 49952) has `bit_exact: true` on all five distributions, and the fast path beats both `xsum_large` and `xsum_small`. Versus `xsum_large`: `uniform_0_1` 0.1123 ms vs 0.9064 ms (factor 8.07), `narrow_signed` 0.1137 ms vs 0.6091 ms (factor 5.36), `wide_mixed_exp_500` 0.4333 ms vs 0.4357 ms, `wide_mixed_exp_1000` 0.4496 ms vs 0.4550 ms, and `adversarial_cancel` 0.4921 ms vs 0.4983 ms. The matching `xsum_small` times are 1.2144 ms, 1.1987 ms, 1.3922 ms, 1.3721 ms, and 1.5239 ms (3.05 to 10.81 times faster).
- **`gemm_exact_residual` and same-bit `exact_gemm`.** `gemm_exact_residual` is the nearest-even value of exact `C - A B`. A scan of both operands finds a common unit for all products. Up to 126 bits, the entries become 64-bit integers and an output is one 128-bit sum. Wider products add up on a fixed grid of words, and the carries run once per output. `SparseOuter` is the packed engine, which keeps only the nonzero entries. `DeferredDense` is the dense engine, which takes dot products, unless the packed engine is expected to save 30 percent of the time. `Auto` takes the engine with the lower expected time. `exact_gemm` rounds the exact product once, to nearest even. These five selectors agree on those bits: `auto`, `bounded_limbs` (the dense engine), `output_lattice_crt`, `output_lattice_sparse_low_byte`, and `sparse_panel` (the packed engine) (C codes 0 through 4; C++ `ExactGemmBackend`). `centered_crt_gemm_i64` is not one of those codes. It returns the exact integer product. Its six center modes (`zero`, `fp32`, `fp64`, `mean`, `mean_fp32`, `mean_fp64`) change the certified radius while leaving the integer unchanged. `rgsafemath_mpi_reduce_output_lattice_residues` is a commutative modular add of packed uint8 residues. The root rounds only after that reduction. `benchmarks/results/exact_gemm_9950x.json` is the Ryzen 9 9950X receipt (`bit_exact: true` on every engine). `ExactGemmSelect::Auto` computes most outputs with about twice the working precision and certifies their rounding, and an engine computes the others. With `std` and more than 16 outputs, it asks the process-wide `BayesianDispatcher` (`DispatchPolicy::BayesianLcb`, default `beta` 0.25) for one of `BoundedLimb`, `SparsePanel`, `OutputLatticeCrt`, or `OutputLatticeLowByte`. `BoundedLimb` is the one that tries the certificates first. The first choice of the dispatcher is the arm with the lowest expected time. The context contains the L2 size, which a short probe reads from sysfs. `HardwareTopology::detect` describes the whole machine: it `dlopen`s `libhwloc`, reads counts with `hwloc_get_type_depth` and `hwloc_get_nbobjs_by_depth`, and takes cache sizes from sysfs, falling back to sysfs plus `available_parallelism` and then `compile_time_default` on `no_std`. C11 exposes `rgsafemath_hardware_topology`, `rgsafemath_dispatcher_reset`, and `rgsafemath_dispatcher_set_policy` (0 analytical, 1 bayesian LCB, 2 Thompson seed `0x5A17C0DE`). Python exposes `hardware_topology`, `dispatcher_stats`, `dispatcher_reset`, and `dispatcher_set_policy` (`analytical`/`analytical_only`, `bayesian_lcb`/`lcb`, `thompson`). On one core, a dense `96x768x96` product takes 2.20 ms with `bounded_limbs`, 2.48 ms with `auto`, 3.66 ms with `sparse_panel`, and 12.5 ms with `output_lattice_crt`. Over the 451 products of `benchmarks/results/v0.10.1_to_v0.11.0`, v0.11.0 is 2.9 to 5.3 times as fast as v0.10.1 on one core (geometric means for three CPUs and three kernels). With `auto`, the first products of a process are 19 to 28 times as fast.
- **`Interval`.** Finite `+`, `-`, `*`, `div_scalar`, and dependency-aware `square` are tight to 1 ULP, outward. A build that compiles with AVX-512F and without the `portable` feature uses embedded rounding (`_mm_*_round_sd`) and does not change the process rounding mode. Every other build, including `no_std`, uses the portable residual (hardware FMA when FMA is a compile target, otherwise a scaled Dekker product, with integer significands on the subnormal and overflow fringe).
- **Opt-in `OrderedF64`.** Use this only when the balanced-tree pairing order is part of the result. Logical indices, not arrival order, fix the pairing. The little-endian `RGO1` buffer is the C, C++20, and Python partial state. Each node rounds once, nearest even. That is not `repro_sum`, which rounds one exact sum.
- **Goal certificates.** `goal_cert_gp_posterior` encloses a GP posterior mean and variance by a sharp Loewner interval when `K` is bounded below by a positive diagonal floor. The coarse factor may be an Ozaki-II Cholesky factor; it does not have to be a factor of `K`. The residual is `gemm_exact_residual`. Grams use `repro_dot`. `goal_cert_pcg_refine` runs PCG only on columns that still miss `(tau_mu, tau_var)`. A non-positive coarse pivot does not run PCG. `benchmarks/results/interval_tight_9950x.json` records 82064 passing exact rational oracle cases on a Ryzen 9 9950X across 5 builds (AVX-512F embedded rounding, portable and `no_std` Dekker residuals, and portable and `no_std` FMA intrinsics). `benchmarks/results/gpridge_e2e_rtx5070.json` and `benchmarks/results/gpridge_e2e_n8192_rtx5070.json` are the DD-verified RTX 5070 full-pipeline receipts (`sm_120`, CUDA 13.4, 14 right-hand sides) at `N = 1040`, `2048`, `4096`, and `8192`, against cuSOLVER FP64 and RIKEN GEMMul8. They are separate from the older factor-only 3.17 to 3.53 ratio figure. All 52 method rows return `info` 0 and `mean_err_within_half: true`, including `goal_cert_s8`. Certified Cauchy-Schwarz scaling tightened Q16.112 `s = 12` `max_mean_err` to `5.864e-13`, `2.022e-13`, `7.371e-12`, and `1.157e-12` (a factor of 49 to 86 versus the previous `N = 1040/2048/4096` values `2.865e-11`, `1.322e-11`, and `6.325e-10`). At `N = 8192`, Q16.112 `s = 14` is 167.360 ms with `max_mean_err` `1.575e-15`, against GEMMul8 `s = 14` fast 189.884 ms (`1.131e-14`) and accurate 197.231 ms (`1.270e-14`), and 2.76 times faster than cuSOLVER FP64 at 461.251 ms. `goal_cert_crt_pcg` is 161.415 ms, ahead of Q16.112 `s = 14` and every GEMMul8 setting (fastest of those is `s = 12` fast at 175.232 ms).
- **JAX and PyTorch.** `rgsafemath.jax_ops` is a row-batched XLA FFI (`axis`, `keepdims`, `jit`, nested `vmap`, `grad`). `mode="repro"` and `mode="accurate"` require `float64` and a registered backend for that array's platform. CPU row kernels are `integrations/jax_ffi/rgsafemath_jax_ffi.cpp`, compiled against `jax.ffi.include_dir()` and linked to `librgsafemath`. That shared library is not a default CMake or Meson target. CUDA handlers in `integrations/jax_ffi/rgsafemath_jax_cuda_ffi.cu` keep float64 buffers on the XLA stream and do not call `cudaMemcpy`. PyTorch raises `DeviceContractError` instead of copying an unsupported device to the host. `register_cuda_ops` loads `librgsafemath_cuda_ops.so` from `integrations/gpu_ozaki/rgsafemath_cuda_ops.cu`. CPU tensors use DLPack. `pytest tests/python/` collects `test_ordered.py`, `test_gemm_exact_residual.py`, `test_goal_cert.py`, `test_jax_ops.py`, and `test_torch_device_contract.py`. The JAX and CUDA tests skip unless the FFI library path is set. On a live RTX 5070 the JAX CUDA XLA FFI passed 6 and skipped 0 (CUDA 13.4, JAX 0.12.1), and the PyTorch CUDA zero-host-copy check passed 4.
- **NVRTC JIT and CUB baseline.** `integrations/gpu_ozaki/rgsafemath_nvrtc_jit.hpp` (`rgsm::nvrtc_jit`) JIT-specializes Q16.112 quantize, the Q16.112 CRT epilogue, and the 67-limb `ReproAcc` row sum. `NvrtcJit` caches PTX in memory and under `$XDG_CACHE_HOME/rgsafemath/nvrtc_ptx` (or `/tmp/rgsafemath_nvrtc_cache`). `GpuBayesianBandit` selects among 18 launch shapes. `benchmarks/results/gpu_nvrtc_cub_rtx5070.json` records 1.83x-1.89x faster warm quantize and 1.09x-1.16x faster CRT epilogue than AOT, with 0 mismatches, and bandit speedups 1.87161725, 2.67281104, and 3.49229811 on `(1, 1000000)`, `(256, 4096)`, and `(4096, 256)`. CUB `DeviceReduce::Sum` with `determinism::gpu_to_gpu` cancels to `0x0000000000000000` and `cub_max_abs_err` `1e+16` on adversarial cancellation, while GPU `ReproAcc` stays at 0 ULP and order-invariant.
- **Kernel Tuner profiles.** `integrations/autotune/` times a tile only after its oracle passes, and it must reject a deliberately lossy kernel. `emit_profiles.py` writes `tuned_profiles`. `default_cpu_profile` follows compile-time target features, not CPUID. `benchmarks/results/autotune_cpu_9950x.json` is the Ryzen 9 9950X AVX-512F sweep (`avx512f` true, lossy control rejected). On the largest measured length, `sum2` runs 6.18 times faster and `dot2` runs 2.29 times faster than the untuned tile; the verified CPU `ozaki2_crt` tile (`m = n = 96`, `k = 256`, `s = 14`) runs 1.38 times faster. `ZEN5_AVX512_PROFILE` is that measurement. `benchmarks/results/autotune_gpu_rtx5070.json` is the RTX 5070 (`sm_120`) Kernel Tuner sweep (lossy negative control rejected). The Ozaki-II CRT GPU kernel (`s = 14`, `128x128x256`) has 81 verified profiles; the winning tile is `(BLOCK_M = 32, BLOCK_N = 32, K_CHUNK = 128, CRT_UNROLL = 4)` at `0.724 ms`. The GPU `ReproAcc` 67-limb reduction (`N = 65536`) has 24 verified profiles; the winning config is `(BLOCK_SIZE = 512, ITEMS_PER_THREAD = 4, STAGE_STRATEGY = 0)` at `0.0487 ms`, bit-exact with CPU `repro_sum`. `RTX5070_SM120_PROFILE` in `tuned_profiles.rs` stores both winning configs. `X86_AVX2_PROFILE` stays a conservative AVX2 tile.

## Installation

### Rust

```bash
cargo add rgsafemath-core
```

### Python

```bash
pip install rgsafemath
```

### Pyodide

```bash
bash scripts/build_pyodide_wheel.sh
```

This writes a PEP 783 wheel (`cp314-cp314-pyemscripten_2026_0_wasm32`) for Pyodide 314.
The driver is CPython 3.14, which this environment must already provide.
The script also builds the core for `wasm32-unknown-unknown`.
`bash scripts/fresh_wasm.sh` loads that wheel in Pyodide 314 and compares the
kernels with a native build.
The Pyodide wheel stays single-threaded.
The `par` feature builds on both wasm targets.
An Emscripten build with atomics runs those loops on `std::thread`.
Every other wasm build runs the same loops in order.
CUDA and HIP registration raises `RuntimeError` in that wheel.

### CMake, Meson, and Fortran

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
# or
meson setup build --buildtype=release && meson compile -C build
```

For an installed CMake package, give CMake the prefix in `CMAKE_PREFIX_PATH`.
Request the component your target uses. The scalar component works with
C++17. The two verified solvers need the full package and C++20.

```cmake
find_package(rgsafemath CONFIG REQUIRED COMPONENTS rgsafemath)
target_compile_features(simulation PRIVATE cxx_std_20)
target_link_libraries(simulation PRIVATE rgsafemath::rgsafemath)
```

A program that needs only the scalar headers can request `COMPONENTS scalar`
and link `rgsafemath::scalar`. For Meson, add the installed
`lib/pkgconfig` directory to `PKG_CONFIG_PATH` (use your chosen `libdir`).
Use `dependency('rgsafemath')` for the archive or
`dependency('rgsafemath_scalar')` for headers alone. Set
`-Dpkgconfig.relocatable=true` when configuring a Meson installation that
will move to a new prefix. The [CMake example](tests/installed/CMakeLists.txt)
and [Meson example](tests/installed/meson.build) each build and run the
exact sum, rounded solve and rounded eigenpair tests against the installed
package.

Fortran consumers can embed the Meson subproject with `-Dwith_par=false` and depend on `rgsafemath_dep` and `rgsafemath_f90_dep`.

### HPC clusters (EESSI 2026.06 + stackhands)

On HPC clusters mounting EESSI 2026.06, use the pure EESSI + [stackhands](https://supersurf.rgoswami.me/stackhands/) Snakemake workflow (`workflow/Snakefile`) with zero conda-forge toolchains:

```bash
# Inside an existing Slurm allocation:
uv run --no-project --with snakemake --with pyyaml \
  snakemake -s workflow/Snakefile --profile profiles/slurm verify
# Paired generic vs EESSI native (-C target-cpu=native) A/B benchmark:
uv run --no-project --with snakemake --with pyyaml \
  snakemake -s workflow/Snakefile --profile profiles/slurm stackhands_native_ab
# Owned-prefix EasyBuild module + closure export:
uv run --no-project --with snakemake --with pyyaml \
  snakemake -s workflow/Snakefile --profile profiles/slurm \
  --config target=x86_64/amd/zen5 install_easybuild smoke export_closure
```

`config/stackhands-tools.yaml` pins `eb-local`, `eessi-arch-guard`, `eb-keep-logs`, `eb-staged-rebuild`, and `eb-stack` by SHA-256; every compute rule enforces status-checked `eessi-arch-guard --shell --strict`, `eb-local dev --pure --strict`, `eb-keep-logs run`, `config/eessi_no_host_cmake.ini`, and `eb-local check`. See [`docs/orgmode/howto/stackhands_hpc.org`](docs/orgmode/howto/stackhands_hpc.org).

## Quickstart

### Rust

```rust
use rgsafemath_core::{dot2, ozaki2_gemm, sum2, verify_no_fp_contraction, OzakiMode};

assert!(verify_no_fp_contraction());
let x = [1.0e16, 1.0, -1.0e16, 2.0];
assert_eq!(sum2(&x), 3.0);
let y = [1.0, 3.0, 1.0, 2.0];
assert_eq!(dot2(&x, &y), 7.0);

let res = ozaki2_gemm(&[1.0e16, 1.0, 2.0, 3.0], &[1.0, 0.0, -1.0e16, 1.0], 2, 2, 2, OzakiMode::Certified);
assert!(res.value[0].abs() <= res.abs_bound.as_ref().unwrap()[0]);
```

### Python

```python
import numpy as np
import rgsafemath as sm

assert sm.verify_no_fp_contraction()
x = np.array([1e16, 1.0, -1e16, 2.0])
y = np.array([1.0, 3.0, 1.0, 2.0])
assert sm.sum2(x) == 3.0
assert sm.dot2(x, y) == 7.0
c, bound = sm.ozaki2_gemm(np.eye(4), np.eye(4), certified=True)
```

### C11 / C++20 / Fortran 2008

Build via CMake or Meson:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build && ctest --test-dir build
# or
meson setup build --buildtype=release && meson compile -C build && meson test -C build
```

## Ecosystem

`rgsafemath` is the shared certified numerical kernel layer across:

- amsel uses certified dense and sparse solvers and verifies [Ozaki-II products](docs/orgmode/explanation/ozaki_and_hardware.org).
- [GaussJacobiQuad](https://gjq.rgoswami.me): Modern Fortran/C/Python/Rust Gauss-Jacobi quadrature with certified SIMD/EFT kernels
- [GPRidge](https://gpridge.rgoswami.me): Gaussian-process surrogate acceleration with GPU-resident Q16.112 blocked Cholesky
- [rsx-rs](https://rsx.rgoswami.me): Exact integer Gram & statistical genetics kernels
- [rgpot](https://rgpot.rgoswami.me): Potential-energy library and Cap'n Proto RPC server
- [rgmin](https://rgmin.rgoswami.me): Local first-order minimization over `eindir` objectives
- [rgsaddle](https://rgsaddle.rgoswami.me): Minimum-mode and nudged-elastic-band saddle searches
- [rgdesc](https://rgdesc.rgoswami.me): Atomistic structural descriptors (SOAP, ACE, pair)
